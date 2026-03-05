"""
Chain-of-Thought Distillation for ShallowSeek
==============================================

Distills reasoning capabilities from larger models (teacher) into ShallowSeek (student).

Key Techniques:
1. CoT Trace Distillation: Learn to generate reasoning steps
2. Hidden State Alignment: Match intermediate representations
3. Recursive Depth Matching: Align RLM recursion patterns
4. Selective Distillation: Focus on hard examples (HRM tokens)

Distillation Sources:
- GPT-4 / Claude: High-quality CoT traces
- DeepSeek-R1: Long-form reasoning
- o1: Extended thinking traces
- Self-distillation: ShallowSeek-3B → ShallowSeek-670M

Process:
    1. Generate CoT traces from teacher on training data
    2. Train student to mimic:
       - Token predictions (standard distillation)
       - Reasoning step structure
       - Hidden state patterns
       - Recursion depth decisions
    3. Route hard examples through HRM during training

References:
- Distilling Step-by-Step: arXiv:2305.02301
- Chain-of-Thought distillation
- Knowledge Distillation: arXiv:1503.02531
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List, Tuple, Callable
import json
import re


# ============================================================================
# CoT Trace Parsing
# ============================================================================

class CoTTraceParser:
    """
    Parse Chain-of-Thought traces from teacher models.

    Supports various formats:
    - GPT-4 style: "Let's think step by step..."
    - DeepSeek-R1 style: <think>...</think>
    - o1 style: Extended reasoning blocks
    """

    def __init__(
        self,
        format_type: str = 'auto',
    ):
        """
        Args:
            format_type: 'auto', 'gpt4', 'deepseek', 'o1'
        """
        self.format_type = format_type

    def parse(self, text: str) -> Dict[str, any]:
        """
        Parse CoT trace into structured format.

        Returns:
            {
                'reasoning_steps': List[str],
                'final_answer': str,
                'step_boundaries': List[int],  # Token positions
                'reasoning_depth': int,
            }
        """
        if self.format_type == 'auto':
            format_type = self._detect_format(text)
        else:
            format_type = self.format_type

        if format_type == 'deepseek':
            return self._parse_deepseek(text)
        elif format_type == 'o1':
            return self._parse_o1(text)
        else:  # gpt4 or default
            return self._parse_gpt4(text)

    def _detect_format(self, text: str) -> str:
        """Auto-detect CoT format."""
        if '<think>' in text:
            return 'deepseek'
        elif '**Thought' in text or '**Step' in text:
            return 'o1'
        else:
            return 'gpt4'

    def _parse_deepseek(self, text: str) -> Dict:
        """Parse DeepSeek-R1 style traces."""
        # Extract thinking section
        think_match = re.search(r'<think>(.*?)</think>', text, re.DOTALL)
        if think_match:
            thinking = think_match.group(1).strip()
            answer = text[think_match.end():].strip()
        else:
            thinking = text
            answer = ""

        # Split into steps (heuristic: by sentences or numbered steps)
        steps = self._split_into_steps(thinking)

        return {
            'reasoning_steps': steps,
            'final_answer': answer,
            'step_boundaries': self._estimate_boundaries(steps),
            'reasoning_depth': len(steps),
        }

    def _parse_o1(self, text: str) -> Dict:
        """Parse o1-style extended reasoning."""
        # Extract thought blocks
        thought_pattern = r'\*\*(?:Thought|Step)\s*\d*\*\*:?\s*(.*?)(?=\*\*(?:Thought|Step)|\Z)'
        thoughts = re.findall(thought_pattern, text, re.DOTALL)

        if not thoughts:
            thoughts = self._split_into_steps(text)

        # Last section is usually the answer
        steps = [t.strip() for t in thoughts[:-1]]
        answer = thoughts[-1].strip() if thoughts else ""

        return {
            'reasoning_steps': steps,
            'final_answer': answer,
            'step_boundaries': self._estimate_boundaries(steps),
            'reasoning_depth': len(steps),
        }

    def _parse_gpt4(self, text: str) -> Dict:
        """Parse GPT-4 style traces."""
        # Look for explicit step markers
        if 'Step 1:' in text or '1.' in text[:50]:
            steps = self._extract_numbered_steps(text)
        else:
            # Split by reasoning markers
            steps = self._split_into_steps(text)

        # Extract final answer
        answer = self._extract_final_answer(text)

        return {
            'reasoning_steps': steps,
            'final_answer': answer,
            'step_boundaries': self._estimate_boundaries(steps),
            'reasoning_depth': len(steps),
        }

    def _split_into_steps(self, text: str) -> List[str]:
        """Split text into reasoning steps (heuristic)."""
        # Split by sentence boundaries and reasoning markers
        markers = [
            'First,', 'Second,', 'Third,', 'Next,', 'Then,', 'Finally,',
            'Therefore,', 'Thus,', 'So,', 'Hence,',
        ]

        steps = []
        current_step = []

        sentences = re.split(r'(?<=[.!?])\s+', text)

        for sentence in sentences:
            # Check if sentence starts with a marker
            is_new_step = any(sentence.startswith(m) for m in markers)

            if is_new_step and current_step:
                steps.append(' '.join(current_step))
                current_step = [sentence]
            else:
                current_step.append(sentence)

        if current_step:
            steps.append(' '.join(current_step))

        return steps if steps else [text]

    def _extract_numbered_steps(self, text: str) -> List[str]:
        """Extract explicitly numbered steps."""
        # Match patterns like "1.", "Step 1:", etc.
        pattern = r'(?:Step\s+)?(\d+)[:.]\s*(.*?)(?=(?:Step\s+)?\d+[:.]|\Z)'
        matches = re.findall(pattern, text, re.DOTALL)

        steps = [m[1].strip() for m in matches]
        return steps if steps else [text]

    def _extract_final_answer(self, text: str) -> str:
        """Extract final answer from text."""
        # Look for answer markers
        answer_markers = ['answer:', 'final answer:', 'therefore,', '####']

        for marker in answer_markers:
            if marker in text.lower():
                parts = text.lower().split(marker)
                if len(parts) > 1:
                    return parts[-1].strip()

        # Fallback: last sentence
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return sentences[-1] if sentences else text

    def _estimate_boundaries(self, steps: List[str]) -> List[int]:
        """Estimate token boundaries for steps."""
        # Rough estimate: 4 chars per token
        boundaries = [0]
        total_chars = 0

        for step in steps:
            total_chars += len(step)
            boundaries.append(total_chars // 4)

        return boundaries


# ============================================================================
# Distillation Loss Functions
# ============================================================================

class CoTDistillationLoss(nn.Module):
    """
    Chain-of-Thought distillation loss.

    Combines:
    1. Token-level KL divergence (standard distillation)
    2. Step-level alignment (structural matching)
    3. Reasoning depth matching
    """

    def __init__(
        self,
        temperature: float = 2.0,
        alpha_token: float = 0.5,
        alpha_step: float = 0.3,
        alpha_depth: float = 0.2,
    ):
        """
        Args:
            temperature: Distillation temperature
            alpha_token: Weight for token-level loss
            alpha_step: Weight for step-level loss
            alpha_depth: Weight for depth matching loss
        """
        super().__init__()
        self.temperature = temperature
        self.alpha_token = alpha_token
        self.alpha_step = alpha_step
        self.alpha_depth = alpha_depth

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        student_steps: Optional[List[torch.Tensor]] = None,
        teacher_steps: Optional[List[torch.Tensor]] = None,
        student_depth: Optional[int] = None,
        teacher_depth: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Compute CoT distillation loss.

        Args:
            student_logits: [batch, seq_len, vocab_size]
            teacher_logits: [batch, seq_len, vocab_size]
            student_steps: Optional step representations
            teacher_steps: Optional step representations
            student_depth: RLM recursion depth
            teacher_depth: Expected recursion depth

        Returns:
            loss: Total distillation loss
            stats: Loss components
        """
        # Token-level KL divergence
        token_loss = self._token_kl_loss(student_logits, teacher_logits)

        # Step-level alignment
        step_loss = 0.0
        if student_steps and teacher_steps:
            step_loss = self._step_alignment_loss(student_steps, teacher_steps)

        # Depth matching
        depth_loss = 0.0
        if student_depth is not None and teacher_depth is not None:
            depth_loss = self._depth_matching_loss(student_depth, teacher_depth)

        # Total loss
        total_loss = (
            self.alpha_token * token_loss +
            self.alpha_step * step_loss +
            self.alpha_depth * depth_loss
        )

        stats = {
            'token_loss': token_loss.item(),
            'step_loss': step_loss.item() if isinstance(step_loss, torch.Tensor) else step_loss,
            'depth_loss': depth_loss.item() if isinstance(depth_loss, torch.Tensor) else depth_loss,
            'total_loss': total_loss.item(),
        }

        return total_loss, stats

    def _token_kl_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Standard KL divergence distillation."""
        # Apply temperature
        student_probs = F.log_softmax(student_logits / self.temperature, dim=-1)
        teacher_probs = F.softmax(teacher_logits / self.temperature, dim=-1)

        # KL divergence
        kl_div = F.kl_div(student_probs, teacher_probs, reduction='batchmean')

        # Scale by temperature squared (standard practice)
        return kl_div * (self.temperature ** 2)

    def _step_alignment_loss(
        self,
        student_steps: List[torch.Tensor],
        teacher_steps: List[torch.Tensor],
    ) -> torch.Tensor:
        """Align reasoning step representations."""
        # Pad to same length
        max_steps = max(len(student_steps), len(teacher_steps))

        losses = []
        for i in range(max_steps):
            s_step = student_steps[i] if i < len(student_steps) else student_steps[-1]
            t_step = teacher_steps[i] if i < len(teacher_steps) else teacher_steps[-1]

            # MSE between step representations
            loss = F.mse_loss(s_step, t_step)
            losses.append(loss)

        return torch.stack(losses).mean()

    def _depth_matching_loss(
        self,
        student_depth: int,
        teacher_depth: int,
    ) -> torch.Tensor:
        """Penalize depth mismatch."""
        return torch.tensor(abs(student_depth - teacher_depth), dtype=torch.float32)


class HiddenStateAlignment(nn.Module):
    """
    Align hidden states between teacher and student.

    Projects student hidden states to match teacher dimensions,
    then minimizes cosine distance.
    """

    def __init__(
        self,
        student_dim: int,
        teacher_dim: int,
        alignment_layers: Optional[List[int]] = None,
    ):
        """
        Args:
            student_dim: Student model hidden dimension
            teacher_dim: Teacher model hidden dimension
            alignment_layers: Which layers to align (None = all)
        """
        super().__init__()
        self.student_dim = student_dim
        self.teacher_dim = teacher_dim
        self.alignment_layers = alignment_layers

        # Projection layer (student → teacher dims)
        self.projection = nn.Linear(student_dim, teacher_dim, bias=False)

    def forward(
        self,
        student_hidden: torch.Tensor,
        teacher_hidden: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Compute alignment loss.

        Args:
            student_hidden: [batch, seq_len, student_dim]
            teacher_hidden: [batch, seq_len, teacher_dim]

        Returns:
            loss: Alignment loss
            stats: Alignment statistics
        """
        # Project student to teacher dimension
        student_proj = self.projection(student_hidden)

        # Cosine similarity loss
        cosine_sim = F.cosine_similarity(
            student_proj.flatten(0, 1),
            teacher_hidden.flatten(0, 1),
            dim=-1,
        ).mean()

        # Minimize negative similarity (maximize similarity)
        loss = 1 - cosine_sim

        stats = {
            'cosine_similarity': cosine_sim.item(),
            'alignment_loss': loss.item(),
        }

        return loss, stats


# ============================================================================
# Distillation Trainer
# ============================================================================

class CoTDistillationTrainer:
    """
    Train student model via CoT distillation from teacher.

    Supports:
    - Offline distillation (pre-generated traces)
    - Online distillation (generate during training)
    - Selective distillation (route hard examples to HRM)
    """

    def __init__(
        self,
        student_model: nn.Module,
        teacher_model: Optional[nn.Module] = None,
        distill_loss: CoTDistillationLoss = None,
        hidden_alignment: Optional[HiddenStateAlignment] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        learning_rate: float = 1e-4,
        # Selective distillation
        use_routing: bool = True,
        complexity_threshold: float = 0.7,  # Route to HRM if > threshold
        # CoT parsing
        cot_parser: Optional[CoTTraceParser] = None,
    ):
        """
        Args:
            student_model: ShallowSeek model to train
            teacher_model: Optional teacher (for online distillation)
            distill_loss: Distillation loss function
            hidden_alignment: Optional hidden state alignment
            optimizer: Optimizer (default: AdamW)
            learning_rate: Learning rate
            use_routing: Use cognitive routing for selective distillation
            complexity_threshold: Complexity threshold for HRM routing
            cot_parser: CoT trace parser
        """
        self.student_model = student_model
        self.teacher_model = teacher_model
        self.use_routing = use_routing
        self.complexity_threshold = complexity_threshold

        # Freeze teacher
        if teacher_model:
            for param in teacher_model.parameters():
                param.requires_grad = False
            teacher_model.eval()

        # Loss functions
        self.distill_loss = distill_loss or CoTDistillationLoss()
        self.hidden_alignment = hidden_alignment

        # Optimizer
        if optimizer is None:
            self.optimizer = torch.optim.AdamW(
                student_model.parameters(),
                lr=learning_rate,
            )
        else:
            self.optimizer = optimizer

        # CoT parser
        self.cot_parser = cot_parser or CoTTraceParser()

        # Statistics
        self.stats_history = []

    def train_step(
        self,
        input_ids: torch.Tensor,
        teacher_traces: Optional[List[str]] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict:
        """
        Single training step.

        Args:
            input_ids: Input token IDs [batch, seq_len]
            teacher_traces: Optional pre-generated CoT traces
            labels: Optional ground truth labels

        Returns:
            Training statistics
        """
        self.student_model.train()

        # Get teacher outputs
        if teacher_traces:
            # Offline: Use pre-generated traces
            parsed_traces = [self.cot_parser.parse(t) for t in teacher_traces]
            teacher_logits, teacher_hidden = self._process_teacher_traces(parsed_traces)
        elif self.teacher_model:
            # Online: Generate from teacher
            with torch.no_grad():
                teacher_output = self.teacher_model(input_ids)
                teacher_logits = teacher_output['logits']
                teacher_hidden = teacher_output.get('hidden_states')
        else:
            raise ValueError("Must provide either teacher_traces or teacher_model")

        # Determine routing (selective distillation)
        if self.use_routing:
            complexity = self._estimate_complexity(input_ids)
            use_hrm = complexity > self.complexity_threshold
        else:
            use_hrm = False

        # Student forward (with appropriate routing)
        if use_hrm:
            student_output = self.student_model(
                input_ids,
                force_mode='HRM',  # Force HRM for hard examples
                use_self_consistency=True,
                verify_reasoning=True,
                return_routing_stats=True,
            )
        else:
            student_output = self.student_model(
                input_ids,
                return_routing_stats=True,
            )

        student_logits = student_output['logits']
        student_hidden = student_output.get('hidden_states')
        routing_stats = student_output.get('routing_stats', {})

        # Compute distillation loss
        distill_loss, distill_stats = self.distill_loss(
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            student_depth=routing_stats.get('avg_recursion_depth'),
            teacher_depth=self._estimate_teacher_depth(teacher_traces) if teacher_traces else None,
        )

        # Hidden state alignment
        alignment_loss = 0.0
        if self.hidden_alignment and student_hidden is not None and teacher_hidden is not None:
            alignment_loss, align_stats = self.hidden_alignment(student_hidden, teacher_hidden)
            distill_stats.update(align_stats)

        # Total loss
        total_loss = distill_loss + alignment_loss

        # Backward and step
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.student_model.parameters(), 1.0)
        self.optimizer.step()

        # Collect statistics
        stats = {
            **distill_stats,
            'total_loss': total_loss.item(),
            'used_hrm': use_hrm,
            'complexity': complexity if self.use_routing else 0.0,
        }

        self.stats_history.append(stats)

        return stats

    def _estimate_complexity(self, input_ids: torch.Tensor) -> float:
        """
        Estimate input complexity for routing.

        Heuristics:
        - Sequence length
        - Token diversity
        - Presence of reasoning markers
        """
        seq_len = input_ids.shape[1]

        # Longer sequences = more complex
        length_score = min(1.0, seq_len / 512)

        # Token diversity (unique tokens / total)
        diversity = len(torch.unique(input_ids)) / input_ids.numel()

        # Combined score
        complexity = 0.6 * length_score + 0.4 * diversity

        return complexity

    def _estimate_teacher_depth(self, teacher_traces: List[str]) -> int:
        """Estimate expected reasoning depth from teacher traces."""
        if not teacher_traces:
            return 1

        parsed = [self.cot_parser.parse(t) for t in teacher_traces]
        avg_depth = sum(p['reasoning_depth'] for p in parsed) / len(parsed)

        # Map to RLM depth (1-4)
        if avg_depth <= 2:
            return 1
        elif avg_depth <= 4:
            return 2
        elif avg_depth <= 8:
            return 3
        else:
            return 4

    def _process_teacher_traces(
        self,
        parsed_traces: List[Dict],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Process parsed teacher traces into logits.

        This is a placeholder - in practice, you'd convert
        the text traces into token IDs and get logits from teacher.
        """
        # Placeholder: return dummy logits
        batch_size = len(parsed_traces)
        seq_len = 128
        vocab_size = 50000

        logits = torch.randn(batch_size, seq_len, vocab_size)
        hidden = torch.randn(batch_size, seq_len, 512)

        return logits, hidden

    def save_checkpoint(self, path: str):
        """Save training checkpoint."""
        checkpoint = {
            'student_model': self.student_model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'stats_history': self.stats_history,
        }

        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str):
        """Load training checkpoint."""
        checkpoint = torch.load(path)

        self.student_model.load_state_dict(checkpoint['student_model'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.stats_history = checkpoint['stats_history']


# ============================================================================
# Utilities
# ============================================================================

def generate_teacher_traces(
    teacher_model: nn.Module,
    prompts: List[str],
    max_length: int = 512,
    temperature: float = 0.7,
) -> List[str]:
    """
    Generate CoT traces from teacher model.

    Args:
        teacher_model: Teacher model (e.g., GPT-4 API)
        prompts: Input prompts
        max_length: Max generation length
        temperature: Sampling temperature

    Returns:
        List of generated traces
    """
    # Placeholder: In practice, call teacher API
    traces = []

    for prompt in prompts:
        # Example: GPT-4 API call
        # trace = openai.ChatCompletion.create(
        #     model="gpt-4",
        #     messages=[{"role": "user", "content": prompt}],
        #     max_tokens=max_length,
        #     temperature=temperature,
        # )['choices'][0]['message']['content']

        # Placeholder
        trace = f"<think>Step 1: Analyze {prompt}. Step 2: Compute result.</think> Final answer: 42"
        traces.append(trace)

    return traces


def save_traces_to_file(traces: List[Dict], path: str):
    """Save parsed traces to JSON file."""
    with open(path, 'w') as f:
        json.dump(traces, f, indent=2)


def load_traces_from_file(path: str) -> List[Dict]:
    """Load parsed traces from JSON file."""
    with open(path, 'r') as f:
        return json.load(f)


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == '__main__':
    """
    Example: CoT distillation pipeline
    """
    print("Example: CoT Distillation")
    print("=" * 50)

    # Parse example trace
    parser = CoTTraceParser()

    example_trace = """
    <think>
    First, I need to understand the problem.
    The question asks for 15 * 23.

    Step 1: Break down the multiplication.
    15 * 23 = 15 * (20 + 3) = 15 * 20 + 15 * 3

    Step 2: Calculate each part.
    15 * 20 = 300
    15 * 3 = 45

    Step 3: Add the results.
    300 + 45 = 345
    </think>

    Therefore, 15 * 23 = 345.
    """

    parsed = parser.parse(example_trace)

    print("\nParsed CoT Trace:")
    print(f"  Reasoning Steps: {len(parsed['reasoning_steps'])}")
    for i, step in enumerate(parsed['reasoning_steps'], 1):
        print(f"    Step {i}: {step[:50]}...")
    print(f"  Final Answer: {parsed['final_answer'][:50]}")
    print(f"  Reasoning Depth: {parsed['reasoning_depth']}")

    # Create distillation loss
    distill_loss = CoTDistillationLoss(temperature=2.0)

    # Dummy logits
    student_logits = torch.randn(2, 128, 50000)
    teacher_logits = torch.randn(2, 128, 50000)

    loss, stats = distill_loss(student_logits, teacher_logits, student_depth=2, teacher_depth=3)

    print("\nDistillation Loss:")
    for k, v in stats.items():
        print(f"  {k}: {v:.4f}")
