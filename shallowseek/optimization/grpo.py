"""
GRPO - Group Relative Policy Optimization
==========================================

Implements GRPO for training agentic capabilities in ShallowSeek.

GRPO is a variant of RLHF that:
1. Groups multiple rollouts per prompt
2. Uses relative rankings within groups (not absolute rewards)
3. Avoids reward model collapse
4. Enables stable multi-turn tool use training

Algorithm:
    For each prompt p:
        1. Sample N responses: {r_1, ..., r_N}
        2. Rank responses within group
        3. Compute advantage: A_i = rank(r_i) - mean_rank
        4. Update policy: ∇_θ Σ A_i · log π_θ(r_i | p)

Benefits for ShallowSeek:
- Trains tool orchestration (multi-step reasoning)
- No reward model needed (use outcome-based rewards)
- Stable training (relative comparisons)
- Works with sparse rewards (tool success/failure)

References:
- DeepSeek-R1 technical report (GRPO usage)
- Group Relative Policy Optimization
- PPO: arXiv:1707.06347
- Tool Learning: arXiv:2304.08354
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List, Tuple, Callable
import math
from dataclasses import dataclass


# ============================================================================
# GRPO Configuration
# ============================================================================

@dataclass
class GRPOConfig:
    """Configuration for GRPO training."""

    # Group sampling
    n_samples_per_prompt: int = 4  # Group size
    temperature: float = 0.8  # Sampling temperature

    # Optimization
    learning_rate: float = 1e-5
    batch_size: int = 8  # Number of prompts per batch
    n_epochs: int = 1  # PPO-style epochs per batch

    # PPO parameters
    clip_ratio: float = 0.2  # PPO clipping
    value_clip: float = 0.2  # Value function clipping
    entropy_coef: float = 0.01  # Entropy bonus
    vf_coef: float = 0.5  # Value function loss weight
    max_grad_norm: float = 0.5  # Gradient clipping

    # GRPO-specific
    advantage_normalization: bool = True
    use_baseline: bool = True  # Subtract baseline from advantages
    baseline_type: str = 'mean'  # 'mean' or 'value_net'

    # Ranking
    ranking_method: str = 'outcome'  # 'outcome', 'process', or 'mixed'
    outcome_weight: float = 0.7  # For mixed ranking

    # KL divergence constraint
    target_kl: float = 0.01  # Target KL from reference policy
    kl_coef: float = 0.1  # KL penalty weight


# ============================================================================
# Reward/Ranking Functions
# ============================================================================

class OutcomeRewardFunction:
    """
    Outcome-based reward: Did the task succeed?

    For tool use:
    - Correct final answer: +1
    - Wrong answer: -1
    - Parse error: -0.5
    - Timeout: -0.3
    """

    def __init__(
        self,
        correct_reward: float = 1.0,
        wrong_reward: float = -1.0,
        error_reward: float = -0.5,
    ):
        self.correct_reward = correct_reward
        self.wrong_reward = wrong_reward
        self.error_reward = error_reward

    def __call__(
        self,
        responses: List[str],
        ground_truth: str,
        execution_info: Optional[List[Dict]] = None,
    ) -> List[float]:
        """
        Compute outcome rewards for responses.

        Args:
            responses: Generated responses
            ground_truth: Correct answer
            execution_info: Tool execution metadata

        Returns:
            List of rewards
        """
        rewards = []

        for i, response in enumerate(responses):
            # Check for execution errors
            if execution_info and i < len(execution_info):
                if execution_info[i].get('error'):
                    rewards.append(self.error_reward)
                    continue

            # Check correctness
            if self._is_correct(response, ground_truth):
                rewards.append(self.correct_reward)
            else:
                rewards.append(self.wrong_reward)

        return rewards

    def _is_correct(self, response: str, ground_truth: str) -> bool:
        """Check if response matches ground truth."""
        # Extract answer from response (handle different formats)
        answer = self._extract_answer(response)
        gt = self._extract_answer(ground_truth)

        # Normalize and compare
        return self._normalize(answer) == self._normalize(gt)

    def _extract_answer(self, text: str) -> str:
        """Extract final answer from text."""
        # Look for answer tags
        if '#### ' in text:  # GSM8K style
            return text.split('#### ')[-1].strip()
        if 'answer:' in text.lower():
            return text.lower().split('answer:')[-1].strip()

        # Default: last line
        return text.strip().split('\n')[-1]

    def _normalize(self, text: str) -> str:
        """Normalize text for comparison."""
        # Remove whitespace, punctuation, lowercase
        import re
        text = re.sub(r'[^\w\s]', '', text.lower())
        text = ' '.join(text.split())
        return text


class ProcessRewardFunction:
    """
    Process-based reward: Was the reasoning process good?

    Checks:
    - Tool usage correctness
    - Reasoning coherence
    - Step-by-step logic
    """

    def __init__(
        self,
        tool_usage_weight: float = 0.4,
        coherence_weight: float = 0.3,
        efficiency_weight: float = 0.3,
    ):
        self.tool_usage_weight = tool_usage_weight
        self.coherence_weight = coherence_weight
        self.efficiency_weight = efficiency_weight

    def __call__(
        self,
        responses: List[str],
        execution_info: List[Dict],
    ) -> List[float]:
        """
        Compute process rewards.

        Args:
            responses: Generated responses
            execution_info: Tool execution metadata

        Returns:
            List of rewards
        """
        rewards = []

        for response, info in zip(responses, execution_info):
            # Tool usage score
            tool_score = self._score_tool_usage(info)

            # Coherence score (heuristic based on length, structure)
            coherence_score = self._score_coherence(response)

            # Efficiency score (fewer steps = better)
            efficiency_score = self._score_efficiency(info)

            # Weighted combination
            reward = (
                self.tool_usage_weight * tool_score +
                self.coherence_weight * coherence_score +
                self.efficiency_weight * efficiency_score
            )

            rewards.append(reward)

        return rewards

    def _score_tool_usage(self, info: Dict) -> float:
        """Score quality of tool usage."""
        if 'tools_used' not in info:
            return 0.0

        tools = info['tools_used']
        errors = info.get('tool_errors', [])

        # Penalize errors
        error_penalty = len(errors) * 0.2

        # Reward appropriate tool usage
        usage_score = min(1.0, len(tools) * 0.3)

        return max(0.0, usage_score - error_penalty)

    def _score_coherence(self, response: str) -> float:
        """Score reasoning coherence (heuristic)."""
        # Check for reasoning markers
        markers = ['because', 'therefore', 'thus', 'so', 'first', 'then', 'finally']
        marker_count = sum(1 for m in markers if m in response.lower())

        # Penalize very short or very long responses
        length = len(response.split())
        if length < 20:
            length_score = 0.3
        elif length > 500:
            length_score = 0.5
        else:
            length_score = 1.0

        marker_score = min(1.0, marker_count * 0.2)

        return 0.5 * (length_score + marker_score)

    def _score_efficiency(self, info: Dict) -> float:
        """Score efficiency of solution."""
        n_steps = info.get('n_steps', 1)

        # Fewer steps = better (but not too few)
        if n_steps <= 3:
            return 1.0
        elif n_steps <= 6:
            return 0.7
        elif n_steps <= 10:
            return 0.5
        else:
            return 0.3


def rank_responses(
    rewards: List[float],
    method: str = 'dense',
) -> List[int]:
    """
    Rank responses by rewards.

    Args:
        rewards: Reward values
        method: 'dense' (1,2,2,4) or 'ordinal' (1,2,3,4)

    Returns:
        Ranks (higher rank = better)
    """
    if method == 'dense':
        # Dense ranking (ties get same rank)
        sorted_rewards = sorted(enumerate(rewards), key=lambda x: x[1], reverse=True)
        ranks = [0] * len(rewards)
        current_rank = 1
        for i, (idx, reward) in enumerate(sorted_rewards):
            if i > 0 and reward < sorted_rewards[i-1][1]:
                current_rank = i + 1
            ranks[idx] = current_rank
        return ranks

    elif method == 'ordinal':
        # Ordinal ranking (ties broken arbitrarily)
        sorted_indices = sorted(range(len(rewards)), key=lambda i: rewards[i], reverse=True)
        ranks = [0] * len(rewards)
        for rank, idx in enumerate(sorted_indices, 1):
            ranks[idx] = rank
        return ranks

    else:
        raise ValueError(f"Unknown ranking method: {method}")


# ============================================================================
# GRPO Trainer
# ============================================================================

class GRPOTrainer:
    """
    GRPO trainer for agentic fine-tuning.

    Usage:
        trainer = GRPOTrainer(
            model=model,
            ref_model=ref_model,
            reward_fn=reward_fn,
            config=config,
        )

        for batch in dataloader:
            stats = trainer.step(batch)
    """

    def __init__(
        self,
        model: nn.Module,
        ref_model: nn.Module,
        reward_fn: Callable,
        config: GRPOConfig,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ):
        """
        Args:
            model: Policy model to train
            ref_model: Reference model (frozen) for KL penalty
            reward_fn: Reward/ranking function
            config: GRPO configuration
            optimizer: Optional optimizer (default: AdamW)
        """
        self.model = model
        self.ref_model = ref_model
        self.reward_fn = reward_fn
        self.config = config

        # Freeze reference model
        for param in self.ref_model.parameters():
            param.requires_grad = False
        self.ref_model.eval()

        # Create optimizer
        if optimizer is None:
            self.optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=config.learning_rate,
            )
        else:
            self.optimizer = optimizer

        # Value network (optional baseline)
        if config.use_baseline and config.baseline_type == 'value_net':
            self.value_net = nn.Sequential(
                nn.Linear(model.config.d_model, 256),
                nn.ReLU(),
                nn.Linear(256, 1),
            )
            self.value_optimizer = torch.optim.AdamW(
                self.value_net.parameters(),
                lr=config.learning_rate,
            )
        else:
            self.value_net = None

        # Statistics
        self.stats_history = []

    def step(
        self,
        prompts: List[str],
        ground_truths: Optional[List[str]] = None,
        execution_infos: Optional[List[List[Dict]]] = None,
    ) -> Dict:
        """
        Single GRPO training step.

        Args:
            prompts: List of prompts
            ground_truths: Optional ground truth answers
            execution_infos: Optional tool execution metadata

        Returns:
            Training statistics
        """
        self.model.train()

        # Sample responses for each prompt (create groups)
        all_responses = []
        all_log_probs = []
        all_values = []
        all_rewards = []

        for i, prompt in enumerate(prompts):
            # Sample N responses per prompt
            responses, log_probs, values = self._sample_group(
                prompt,
                n_samples=self.config.n_samples_per_prompt,
            )

            # Compute rewards
            gt = ground_truths[i] if ground_truths else None
            exec_info = execution_infos[i] if execution_infos else [{}] * len(responses)

            if gt:
                rewards = self.reward_fn(responses, gt, exec_info)
            else:
                rewards = self.reward_fn(responses, exec_info)

            all_responses.append(responses)
            all_log_probs.append(log_probs)
            all_values.append(values)
            all_rewards.append(rewards)

        # Compute advantages using group ranking
        advantages = self._compute_advantages(all_rewards, all_values)

        # PPO-style optimization
        stats = self._update_policy(
            all_log_probs,
            advantages,
            all_values,
            all_rewards,
        )

        # Track statistics
        self.stats_history.append(stats)

        return stats

    def _sample_group(
        self,
        prompt: str,
        n_samples: int,
    ) -> Tuple[List[str], torch.Tensor, Optional[torch.Tensor]]:
        """
        Sample multiple responses for a prompt.

        Returns:
            responses: List of generated responses
            log_probs: Log probabilities [n_samples]
            values: Value estimates [n_samples] (if using value net)
        """
        # Tokenize prompt (placeholder - would use actual tokenizer)
        # input_ids = self.tokenizer(prompt)

        responses = []
        log_probs_list = []
        values_list = []

        for _ in range(n_samples):
            # Sample response
            # with torch.no_grad():
            #     output = self.model.generate(
            #         input_ids,
            #         temperature=self.config.temperature,
            #         return_log_probs=True,
            #     )

            # Placeholder
            response = f"Sample response for: {prompt}"
            log_prob = torch.tensor(0.0)  # Would compute from model
            value = None

            if self.value_net:
                # Compute value estimate
                # hidden = self.model.get_hidden_state(input_ids)
                # value = self.value_net(hidden.mean(dim=1))
                value = torch.tensor(0.0)  # Placeholder

            responses.append(response)
            log_probs_list.append(log_prob)
            if value is not None:
                values_list.append(value)

        log_probs = torch.stack(log_probs_list) if log_probs_list else torch.zeros(n_samples)
        values = torch.stack(values_list) if values_list else None

        return responses, log_probs, values

    def _compute_advantages(
        self,
        all_rewards: List[List[float]],
        all_values: List[Optional[torch.Tensor]],
    ) -> List[torch.Tensor]:
        """
        Compute advantages using group-relative ranking.

        Args:
            all_rewards: Rewards for each group
            all_values: Value estimates for each group

        Returns:
            List of advantage tensors
        """
        advantages = []

        for group_idx, rewards in enumerate(all_rewards):
            # Rank responses within group
            ranks = rank_responses(rewards, method='dense')

            # Convert ranks to advantages
            # Higher rank = positive advantage
            mean_rank = sum(ranks) / len(ranks)
            group_advantages = torch.tensor([r - mean_rank for r in ranks], dtype=torch.float32)

            # Optionally subtract value baseline
            if self.config.use_baseline and all_values[group_idx] is not None:
                values = all_values[group_idx]
                group_advantages = group_advantages - values.detach()

            # Normalize advantages
            if self.config.advantage_normalization:
                group_advantages = (group_advantages - group_advantages.mean()) / (group_advantages.std() + 1e-8)

            advantages.append(group_advantages)

        return advantages

    def _update_policy(
        self,
        all_log_probs: List[torch.Tensor],
        advantages: List[torch.Tensor],
        all_values: List[Optional[torch.Tensor]],
        all_rewards: List[List[float]],
    ) -> Dict:
        """
        Update policy using PPO-style optimization.

        Returns:
            Training statistics
        """
        # Flatten batches
        old_log_probs = torch.cat(all_log_probs)
        advantages_flat = torch.cat(advantages)

        # Compute old probabilities with reference model
        with torch.no_grad():
            # ref_log_probs = self.ref_model.compute_log_probs(...)
            ref_log_probs = torch.zeros_like(old_log_probs)  # Placeholder

        total_loss = 0.0
        n_updates = 0

        # PPO epochs
        for epoch in range(self.config.n_epochs):
            # Re-compute log probs with current policy
            # new_log_probs = self.model.compute_log_probs(...)
            new_log_probs = old_log_probs  # Placeholder

            # Ratio for PPO
            ratio = torch.exp(new_log_probs - old_log_probs.detach())

            # Clipped surrogate objective
            surr1 = ratio * advantages_flat
            surr2 = torch.clamp(ratio, 1 - self.config.clip_ratio, 1 + self.config.clip_ratio) * advantages_flat
            policy_loss = -torch.min(surr1, surr2).mean()

            # Value function loss (if using value net)
            value_loss = 0.0
            if self.value_net and all_values[0] is not None:
                values_flat = torch.cat(all_values)
                rewards_flat = torch.tensor([r for group in all_rewards for r in group], dtype=torch.float32)

                # Predict values
                # new_values = self.value_net(...)
                new_values = values_flat  # Placeholder

                # Clipped value loss
                value_pred_clipped = values_flat.detach() + torch.clamp(
                    new_values - values_flat.detach(),
                    -self.config.value_clip,
                    self.config.value_clip,
                )
                value_loss_unclipped = (new_values - rewards_flat).pow(2)
                value_loss_clipped = (value_pred_clipped - rewards_flat).pow(2)
                value_loss = 0.5 * torch.max(value_loss_unclipped, value_loss_clipped).mean()

            # Entropy bonus (encourage exploration)
            entropy = -(torch.exp(new_log_probs) * new_log_probs).mean()
            entropy_loss = -self.config.entropy_coef * entropy

            # KL divergence penalty
            kl_div = (torch.exp(ref_log_probs) * (ref_log_probs - new_log_probs)).mean()
            kl_loss = self.config.kl_coef * kl_div

            # Total loss
            loss = policy_loss + self.config.vf_coef * value_loss + entropy_loss + kl_loss

            # Backward and step
            self.optimizer.zero_grad()
            if self.value_net:
                self.value_optimizer.zero_grad()

            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            if self.value_net:
                torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), self.config.max_grad_norm)

            self.optimizer.step()
            if self.value_net:
                self.value_optimizer.step()

            total_loss += loss.item()
            n_updates += 1

        # Statistics
        stats = {
            'loss': total_loss / n_updates,
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item() if isinstance(value_loss, torch.Tensor) else value_loss,
            'entropy': entropy.item(),
            'kl_div': kl_div.item(),
            'mean_advantage': advantages_flat.mean().item(),
            'mean_reward': sum(sum(group) for group in all_rewards) / sum(len(group) for group in all_rewards),
        }

        return stats

    def save_checkpoint(self, path: str):
        """Save training checkpoint."""
        checkpoint = {
            'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'config': self.config,
            'stats_history': self.stats_history,
        }

        if self.value_net:
            checkpoint['value_net'] = self.value_net.state_dict()
            checkpoint['value_optimizer'] = self.value_optimizer.state_dict()

        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str):
        """Load training checkpoint."""
        checkpoint = torch.load(path)

        self.model.load_state_dict(checkpoint['model'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.stats_history = checkpoint['stats_history']

        if self.value_net and 'value_net' in checkpoint:
            self.value_net.load_state_dict(checkpoint['value_net'])
            self.value_optimizer.load_state_dict(checkpoint['value_optimizer'])


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == '__main__':
    """
    Example: GRPO training for math word problems with tool use
    """
    print("Example: GRPO Training")
    print("=" * 50)

    # Config
    config = GRPOConfig(
        n_samples_per_prompt=4,
        learning_rate=1e-5,
        n_epochs=2,
    )

    # Reward function
    reward_fn = OutcomeRewardFunction()

    # Dummy models (would be actual ShallowSeek models)
    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type('Config', (), {'d_model': 512})()

        def forward(self, x):
            return x

    model = DummyModel()
    ref_model = DummyModel()

    # Create trainer
    trainer = GRPOTrainer(
        model=model,
        ref_model=ref_model,
        reward_fn=reward_fn,
        config=config,
    )

    # Example prompts
    prompts = [
        "What is 15 * 23?",
        "If John has 5 apples and buys 3 more, how many does he have?",
    ]
    ground_truths = ["345", "8"]

    # Training step
    stats = trainer.step(prompts, ground_truths)

    print("\nTraining Statistics:")
    for k, v in stats.items():
        print(f"  {k}: {v:.4f}")
