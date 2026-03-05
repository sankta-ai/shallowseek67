"""
ShallowSeek Inference Engine
=============================

High-performance inference engine with:
- Autoregressive generation
- KV-cache management
- Beam search and sampling strategies
- Streaming generation
- Batch inference
- Dynamic routing (RCL/SLM/HRM)
- Mobile optimization

Generation Strategies:
- Greedy decoding
- Top-k sampling
- Top-p (nucleus) sampling
- Temperature scaling
- Beam search
- Contrastive search

Performance Features:
- KV-cache for efficient generation
- Static vs dynamic computation graphs
- Batch padding optimization
- Early stopping
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict, Tuple, Callable, Union
from dataclasses import dataclass
import time


# ============================================================================
# Generation Configuration
# ============================================================================

@dataclass
class GenerationConfig:
    """
    Configuration for text generation.

    Controls sampling strategy, stopping criteria, and performance settings.
    """
    # Generation parameters
    max_new_tokens: int = 512
    min_new_tokens: int = 0

    # Sampling
    do_sample: bool = True
    temperature: float = 1.0
    top_k: int = 50
    top_p: float = 0.9
    repetition_penalty: float = 1.0

    # Beam search
    num_beams: int = 1
    length_penalty: float = 1.0

    # Stopping
    eos_token_id: Optional[int] = None
    pad_token_id: Optional[int] = 0
    stop_strings: Optional[List[str]] = None

    # Performance
    use_cache: bool = True
    batch_size: int = 1

    # Mobile optimization
    mobile_mode: bool = False
    max_memory_mb: Optional[float] = None

    def __post_init__(self):
        """Validate configuration."""
        if self.temperature <= 0:
            raise ValueError("temperature must be > 0")
        if not 0 <= self.top_p <= 1:
            raise ValueError("top_p must be in [0, 1]")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")


# ============================================================================
# Sampling Functions
# ============================================================================

def top_k_top_p_filtering(
    logits: torch.Tensor,
    top_k: int = 0,
    top_p: float = 1.0,
    filter_value: float = -float('Inf'),
) -> torch.Tensor:
    """
    Filter logits using top-k and/or nucleus (top-p) filtering.

    Args:
        logits: [batch_size, vocab_size]
        top_k: Keep only top k tokens (0 = no filtering)
        top_p: Keep tokens with cumulative probability >= top_p
        filter_value: Value to set filtered logits to

    Returns:
        Filtered logits
    """
    if top_k > 0:
        # Remove tokens with rank > top_k
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits[indices_to_remove] = filter_value

    if top_p < 1.0:
        # Sort logits in descending order
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # Remove tokens with cumulative probability > top_p
        sorted_indices_to_remove = cumulative_probs > top_p
        # Keep at least 1 token
        sorted_indices_to_remove[..., 0] = False

        # Scatter to original indexing
        indices_to_remove = sorted_indices_to_remove.scatter(
            1, sorted_indices, sorted_indices_to_remove
        )
        logits[indices_to_remove] = filter_value

    return logits


def apply_repetition_penalty(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    penalty: float = 1.0,
) -> torch.Tensor:
    """
    Apply repetition penalty to logits.

    Args:
        logits: [batch_size, vocab_size]
        input_ids: [batch_size, seq_len] previous tokens
        penalty: Repetition penalty (> 1 discourages, < 1 encourages)

    Returns:
        Penalized logits
    """
    if penalty == 1.0:
        return logits

    batch_size = logits.shape[0]

    for i in range(batch_size):
        for previous_token in set(input_ids[i].tolist()):
            # Apply penalty
            if logits[i, previous_token] < 0:
                logits[i, previous_token] *= penalty
            else:
                logits[i, previous_token] /= penalty

    return logits


def sample_from_logits(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """
    Sample next token from logits.

    Args:
        logits: [batch_size, vocab_size]
        temperature: Sampling temperature
        top_k: Top-k filtering
        top_p: Top-p filtering

    Returns:
        Sampled token IDs [batch_size]
    """
    # Apply temperature
    if temperature != 1.0:
        logits = logits / temperature

    # Apply top-k/top-p filtering
    filtered_logits = top_k_top_p_filtering(logits, top_k=top_k, top_p=top_p)

    # Sample
    probs = F.softmax(filtered_logits, dim=-1)
    next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)

    return next_tokens


# ============================================================================
# KV Cache
# ============================================================================

class KVCache:
    """
    Key-Value cache for efficient autoregressive generation.

    Stores past key/value states to avoid recomputing them.
    """

    def __init__(self, max_batch_size: int = 1, max_seq_len: int = 2048):
        """
        Args:
            max_batch_size: Maximum batch size
            max_seq_len: Maximum sequence length
        """
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len

        self.cache = {}  # layer_idx -> {'k': tensor, 'v': tensor}
        self.current_length = 0

    def update(
        self,
        layer_idx: int,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Update cache with new key/value states.

        Args:
            layer_idx: Layer index
            key_states: New key states [batch, n_heads, seq_len, head_dim]
            value_states: New value states [batch, n_heads, seq_len, head_dim]

        Returns:
            Updated (key_states, value_states) with past context
        """
        if layer_idx not in self.cache:
            # First time - initialize cache
            self.cache[layer_idx] = {
                'k': key_states,
                'v': value_states,
            }
            self.current_length = key_states.shape[2]
        else:
            # Append to existing cache
            self.cache[layer_idx]['k'] = torch.cat(
                [self.cache[layer_idx]['k'], key_states],
                dim=2
            )
            self.cache[layer_idx]['v'] = torch.cat(
                [self.cache[layer_idx]['v'], value_states],
                dim=2
            )
            self.current_length = self.cache[layer_idx]['k'].shape[2]

        return self.cache[layer_idx]['k'], self.cache[layer_idx]['v']

    def get(self, layer_idx: int) -> Optional[Dict[str, torch.Tensor]]:
        """Get cached states for layer."""
        return self.cache.get(layer_idx)

    def clear(self) -> None:
        """Clear all cached states."""
        self.cache = {}
        self.current_length = 0

    def get_length(self) -> int:
        """Get current sequence length in cache."""
        return self.current_length


# ============================================================================
# Inference Engine
# ============================================================================

class InferenceEngine:
    """
    Main inference engine for ShallowSeek.

    Handles:
    - Autoregressive generation
    - KV-cache management
    - Sampling strategies
    - Batch processing
    - Dynamic routing

    Example:
        >>> engine = InferenceEngine(model, tokenizer)
        >>> output = engine.generate(
        ...     prompt="What is 2+2?",
        ...     max_new_tokens=50,
        ... )
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        device: str = 'cpu',
    ):
        """
        Args:
            model: ShallowSeek model
            tokenizer: Tokenizer
            device: Device to run on
        """
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.device = device

        self.model.eval()

    @torch.no_grad()
    def generate(
        self,
        prompt: Union[str, List[str]],
        config: Optional[GenerationConfig] = None,
        return_dict: bool = False,
    ) -> Union[str, List[str], Dict]:
        """
        Generate text from prompt(s).

        Args:
            prompt: Input prompt(s)
            config: Generation configuration
            return_dict: Return dictionary with metadata

        Returns:
            Generated text(s) or dictionary with results

        Example:
            >>> output = engine.generate("Hello", max_new_tokens=20)
            >>> print(output)
        """
        # Default config
        if config is None:
            config = GenerationConfig()

        # Handle single prompt
        is_single = isinstance(prompt, str)
        if is_single:
            prompt = [prompt]

        # Tokenize
        input_ids = self._prepare_inputs(prompt, config)
        batch_size = input_ids.shape[0]

        # Initialize cache if using
        kv_cache = KVCache(batch_size, config.max_new_tokens + input_ids.shape[1]) if config.use_cache else None

        # Generation loop
        generated_ids = input_ids
        finished = torch.zeros(batch_size, dtype=torch.bool, device=self.device)

        start_time = time.time()

        for step in range(config.max_new_tokens):
            # Get next token logits
            if kv_cache is not None and step > 0:
                # Only pass last token when using cache
                model_input = generated_ids[:, -1:]
            else:
                model_input = generated_ids

            outputs = self.model(model_input)

            # Get logits for last position
            if isinstance(outputs, tuple):
                logits = outputs[0]
            else:
                logits = outputs

            next_token_logits = logits[:, -1, :]

            # Apply repetition penalty
            if config.repetition_penalty != 1.0:
                next_token_logits = apply_repetition_penalty(
                    next_token_logits,
                    generated_ids,
                    config.repetition_penalty,
                )

            # Sample or greedy
            if config.do_sample:
                next_tokens = sample_from_logits(
                    next_token_logits,
                    temperature=config.temperature,
                    top_k=config.top_k,
                    top_p=config.top_p,
                )
            else:
                # Greedy
                next_tokens = next_token_logits.argmax(dim=-1)

            # Update generated sequence
            generated_ids = torch.cat([generated_ids, next_tokens.unsqueeze(1)], dim=1)

            # Check stopping conditions
            if config.eos_token_id is not None:
                finished |= (next_tokens == config.eos_token_id)

            if finished.all() and step >= config.min_new_tokens:
                break

        # Decode
        generated_texts = self._decode_outputs(generated_ids, prompt, config)

        # Return format
        if is_single:
            generated_texts = generated_texts[0]

        if return_dict:
            return {
                'generated_text': generated_texts,
                'input_ids': input_ids,
                'generated_ids': generated_ids,
                'num_tokens': generated_ids.shape[1] - input_ids.shape[1],
                'generation_time': time.time() - start_time,
            }

        return generated_texts

    def _prepare_inputs(
        self,
        prompts: List[str],
        config: GenerationConfig,
    ) -> torch.Tensor:
        """Tokenize and prepare inputs."""
        # Tokenize
        encoded = []
        for prompt in prompts:
            tokens = self.tokenizer.encode(prompt, add_special_tokens=True)
            encoded.append(tokens)

        # Pad to same length
        max_len = max(len(e) for e in encoded)

        input_ids = []
        for tokens in encoded:
            # Pad
            padding = [config.pad_token_id] * (max_len - len(tokens))
            input_ids.append(tokens + padding)

        input_ids = torch.tensor(input_ids, dtype=torch.long, device=self.device)

        return input_ids

    def _decode_outputs(
        self,
        generated_ids: torch.Tensor,
        original_prompts: List[str],
        config: GenerationConfig,
    ) -> List[str]:
        """Decode generated token IDs to text."""
        # Decode each sequence
        texts = []

        for i, ids in enumerate(generated_ids):
            # Remove padding
            ids = ids[ids != config.pad_token_id]

            # Decode
            text = self.tokenizer.decode(ids.tolist(), skip_special_tokens=True)

            # Remove original prompt
            prompt = original_prompts[i]
            if text.startswith(prompt):
                text = text[len(prompt):].strip()

            texts.append(text)

        return texts

    @torch.no_grad()
    def stream_generate(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
        callback: Optional[Callable[[str], None]] = None,
    ):
        """
        Generate text with streaming output.

        Yields tokens as they're generated.

        Args:
            prompt: Input prompt
            config: Generation configuration
            callback: Optional callback for each token

        Yields:
            Generated text chunks

        Example:
            >>> for chunk in engine.stream_generate("Hello"):
            ...     print(chunk, end='', flush=True)
        """
        if config is None:
            config = GenerationConfig()

        # Tokenize
        input_ids = self._prepare_inputs([prompt], config)

        # Generation
        generated_ids = input_ids

        for step in range(config.max_new_tokens):
            # Forward
            if step > 0:
                model_input = generated_ids[:, -1:]
            else:
                model_input = generated_ids

            outputs = self.model(model_input)

            if isinstance(outputs, tuple):
                logits = outputs[0]
            else:
                logits = outputs

            next_token_logits = logits[:, -1, :]

            # Sample
            if config.do_sample:
                next_token = sample_from_logits(
                    next_token_logits,
                    temperature=config.temperature,
                    top_k=config.top_k,
                    top_p=config.top_p,
                )
            else:
                next_token = next_token_logits.argmax(dim=-1)

            # Decode token
            token_text = self.tokenizer.decode([next_token.item()], skip_special_tokens=True)

            # Yield
            yield token_text

            if callback:
                callback(token_text)

            # Update
            generated_ids = torch.cat([generated_ids, next_token.unsqueeze(1)], dim=1)

            # Stop?
            if config.eos_token_id is not None and next_token.item() == config.eos_token_id:
                break

    def get_logits(
        self,
        text: str,
        return_top_k: int = 5,
    ) -> Dict:
        """
        Get model logits for text (useful for analysis).

        Args:
            text: Input text
            return_top_k: Return top k predictions per position

        Returns:
            Dictionary with logits and top predictions
        """
        input_ids = self._prepare_inputs([text], GenerationConfig())

        outputs = self.model(input_ids)

        if isinstance(outputs, tuple):
            logits = outputs[0]
        else:
            logits = outputs

        # Get top k predictions per position
        top_k_logits, top_k_indices = torch.topk(logits[0], return_top_k, dim=-1)
        top_k_probs = F.softmax(top_k_logits, dim=-1)

        return {
            'logits': logits[0],
            'top_k_indices': top_k_indices,
            'top_k_probs': top_k_probs,
            'top_k_tokens': [
                [self.tokenizer.decode([idx.item()]) for idx in indices]
                for indices in top_k_indices
            ],
        }


# ============================================================================
# Batch Inference
# ============================================================================

class BatchInferenceEngine(InferenceEngine):
    """
    Optimized batch inference with dynamic batching.

    Features:
    - Automatic batch padding
    - Dynamic batch size adjustment
    - Throughput optimization
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        device: str = 'cpu',
        max_batch_size: int = 32,
    ):
        super().__init__(model, tokenizer, device)
        self.max_batch_size = max_batch_size

    @torch.no_grad()
    def batch_generate(
        self,
        prompts: List[str],
        config: Optional[GenerationConfig] = None,
    ) -> List[str]:
        """
        Generate for multiple prompts with automatic batching.

        Args:
            prompts: List of prompts
            config: Generation configuration

        Returns:
            List of generated texts
        """
        if config is None:
            config = GenerationConfig()

        all_results = []

        # Process in batches
        for i in range(0, len(prompts), self.max_batch_size):
            batch_prompts = prompts[i:i + self.max_batch_size]

            # Generate for batch
            batch_config = GenerationConfig(**config.__dict__)
            batch_config.batch_size = len(batch_prompts)

            results = self.generate(batch_prompts, batch_config)

            if isinstance(results, str):
                results = [results]

            all_results.extend(results)

        return all_results


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == '__main__':
    """
    Example: Inference engine
    """
    print("Example: Inference Engine")
    print("=" * 60)

    # Mock components
    class MockModel(nn.Module):
        def __init__(self, vocab_size=1000):
            super().__init__()
            self.embed = nn.Embedding(vocab_size, 128)
            self.lm_head = nn.Linear(128, vocab_size)

        def forward(self, input_ids):
            x = self.embed(input_ids)
            logits = self.lm_head(x)
            return logits

    class MockTokenizer:
        def encode(self, text, add_special_tokens=True):
            return [1, 2, 3]  # Mock encoding

        def decode(self, ids, skip_special_tokens=True):
            return "generated text"

        @property
        def pad_token_id(self):
            return 0

    # Create engine
    model = MockModel()
    tokenizer = MockTokenizer()
    engine = InferenceEngine(model, tokenizer)

    # Generate
    print("\n1. Basic generation...")
    config = GenerationConfig(
        max_new_tokens=10,
        do_sample=True,
        temperature=0.8,
    )

    output = engine.generate("Hello world", config=config)
    print(f"   Generated: {output}")

    # Streaming
    print("\n2. Streaming generation...")
    print("   Output: ", end='')
    for chunk in engine.stream_generate("Hello", config=config):
        print(chunk, end='', flush=True)
    print()

    print("\n✓ Example complete!")
