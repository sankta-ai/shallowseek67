"""
ZIP-RC: Zero-Overhead Introspective Prediction of Reward & Cost
================================================================

Implements ZIP-RC from "Zero-Overhead Introspection for Adaptive Test-Time Compute"
for ShallowSeek safety and adaptive inference.

Core Innovation:
- Reuses reserved/unused logits in output head
- No extra models, no architecture changes, no inference overhead
- Provides joint distribution over:
  * Expected final reward (correctness/safety)
  * Remaining generation length (cost)

Integration with ShallowSeek:
- Safety: Predict unsafe output probability mid-generation
- Efficiency: Early stopping for low-value generations
- Adaptive: Allocate more compute to difficult inputs
- Transparency: Real-time confidence signals

Quick Start:
    >>> from shallowseek.safety import ZIPRC, ZIPRCConfig
    >>>
    >>> # Add to model
    >>> config = ZIPRCConfig(
    ...     d_model=512,
    ...     n_reward_bins=8,
    ...     n_length_bins=7,
    ... )
    >>> zip_rc = ZIPRC(config)
    >>>
    >>> # Forward pass (during generation)
    >>> logits, reward_cost_dist = zip_rc(hidden_states)
    >>>
    >>> # Get predictions
    >>> expected_reward = zip_rc.get_expected_reward(reward_cost_dist)
    >>> expected_length = zip_rc.get_expected_length(reward_cost_dist)
    >>>
    >>> # Early stopping decision
    >>> if expected_reward < threshold:
    ...     break  # Stop generation

Mathematical Foundation:
    At each token t, predict joint distribution:

    P(reward, remaining_length | prefix_{1:t})

    Using reserved logits:
    - Map logits[reserved_indices] to (B_r × B_l) grid
    - Apply softmax to get valid probability distribution
    - Compute expectations for decision-making

References:
- ZIP-RC Paper: arXiv:2512.01457v4
- Adaptive Test-Time Compute
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Literal
import math
from dataclasses import dataclass
import warnings


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class ZIPRCConfig:
    """Configuration for ZIP-RC."""

    # Model architecture
    d_model: int = 512
    vocab_size: int = 50000

    # Reserved logits for ZIP
    n_reserved_tokens: int = 56  # Must be >= n_reward_bins × n_length_bins
    reserved_start_idx: Optional[int] = None  # Auto-compute if None

    # Discretization bins
    n_reward_bins: int = 8  # Bins for reward (e.g., 0.0-1.0)
    n_length_bins: int = 7  # Bins for remaining length

    # Reward range
    reward_min: float = 0.0
    reward_max: float = 1.0

    # Length range (logarithmic bins)
    length_min: int = 0
    length_max: int = 16384  # Max remaining tokens
    use_log_length_bins: bool = True

    # Training
    use_kl_regularization: bool = True
    kl_weight: float = 10.0  # Keep policy close to original

    # Inference
    enable_early_stopping: bool = True
    early_stop_threshold: float = 0.3  # Stop if expected reward < threshold

    def __post_init__(self):
        """Validate configuration."""
        required_tokens = self.n_reward_bins * self.n_length_bins
        if self.n_reserved_tokens < required_tokens:
            raise ValueError(
                f"Need at least {required_tokens} reserved tokens "
                f"for {self.n_reward_bins}×{self.n_length_bins} grid, "
                f"but only {self.n_reserved_tokens} provided"
            )

        if self.reserved_start_idx is None:
            # Use last tokens in vocabulary
            self.reserved_start_idx = self.vocab_size - self.n_reserved_tokens

    @classmethod
    def default_preset(cls, d_model: int = 512):
        """Default: 8×7 grid (56 reserved tokens)."""
        return cls(
            d_model=d_model,
            n_reward_bins=8,
            n_length_bins=7,
            n_reserved_tokens=56,
        )

    @classmethod
    def mobile_preset(cls, d_model: int = 512):
        """Mobile: 4×4 grid (16 reserved tokens) for speed."""
        return cls(
            d_model=d_model,
            n_reward_bins=4,
            n_length_bins=4,
            n_reserved_tokens=16,
        )

    @classmethod
    def safety_preset(cls, d_model: int = 512):
        """Safety-focused: Fine-grained reward bins."""
        return cls(
            d_model=d_model,
            n_reward_bins=16,  # Fine-grained safety scores
            n_length_bins=4,   # Coarse length
            n_reserved_tokens=64,
        )


# ============================================================================
# ZIP-RC Module
# ============================================================================

class ZIPRC(nn.Module):
    """
    Zero-overhead introspective prediction of reward and cost.

    This module repurposes reserved vocabulary logits to predict
    a joint distribution over final reward and remaining generation length.

    Architecture:
        Hidden States (from model)
          ↓
        Output Head (full vocab)
          ↓
        ├─ Regular Logits [vocab_size - n_reserved]  → Next-token prediction
        └─ Reserved Logits [n_reserved]              → ZIP-RC grid
          ↓
        Reshape & Softmax → P(reward, length)
    """

    def __init__(
        self,
        config: ZIPRCConfig,
        output_head: Optional[nn.Linear] = None,
    ):
        """
        Args:
            config: ZIP-RC configuration
            output_head: Optional existing output head to modify
        """
        super().__init__()
        self.config = config

        # Create or use existing output head
        if output_head is None:
            self.output_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        else:
            self.output_head = output_head

        # Build bin boundaries
        self.reward_bins = self._create_reward_bins()
        self.length_bins = self._create_length_bins()

        # Grid mapping: reserved token index → (reward_bin, length_bin)
        self.grid_mapping = self._create_grid_mapping()

        # Statistics tracking
        self.register_buffer('total_predictions', torch.tensor(0, dtype=torch.long))
        self.register_buffer('early_stops', torch.tensor(0, dtype=torch.long))

    def _create_reward_bins(self) -> torch.Tensor:
        """Create reward bin boundaries."""
        # Linear bins from reward_min to reward_max
        bins = torch.linspace(
            self.config.reward_min,
            self.config.reward_max,
            self.config.n_reward_bins + 1,
        )
        return bins

    def _create_length_bins(self) -> torch.Tensor:
        """Create length bin boundaries (logarithmic)."""
        if self.config.use_log_length_bins:
            # Logarithmic bins: [0, 2, 4, 8, 16, 32, ..., length_max]
            bins = [0]
            current = 2
            while current <= self.config.length_max and len(bins) < self.config.n_length_bins:
                bins.append(current)
                current *= 2
            bins.append(self.config.length_max)

            # Pad if needed
            while len(bins) <= self.config.n_length_bins:
                bins.append(self.config.length_max)

            bins = torch.tensor(bins[:self.config.n_length_bins + 1])
        else:
            # Linear bins
            bins = torch.linspace(
                self.config.length_min,
                self.config.length_max,
                self.config.n_length_bins + 1,
            )

        return bins.long()

    def _create_grid_mapping(self) -> torch.Tensor:
        """
        Create mapping from reserved token indices to (reward_bin, length_bin).

        Returns:
            Tensor of shape [n_reward_bins × n_length_bins, 2]
            where each row is [reward_bin_idx, length_bin_idx]
        """
        mapping = []
        for r in range(self.config.n_reward_bins):
            for l in range(self.config.n_length_bins):
                mapping.append([r, l])

        return torch.tensor(mapping)

    def forward(
        self,
        hidden_states: torch.Tensor,
        mask_reserved_for_generation: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with ZIP-RC prediction.

        Args:
            hidden_states: [batch, seq_len, d_model]
            mask_reserved_for_generation: Mask reserved logits for next-token

        Returns:
            logits: [batch, seq_len, vocab_size - n_reserved] (for next-token)
            joint_dist: [batch, seq_len, n_reward_bins, n_length_bins]
        """
        batch, seq_len, d_model = hidden_states.shape

        # Full vocabulary logits
        full_logits = self.output_head(hidden_states)  # [batch, seq_len, vocab_size]

        # Split into regular and reserved
        reserved_start = self.config.reserved_start_idx
        n_reserved = self.config.n_reserved_tokens

        regular_logits = full_logits[..., :reserved_start]  # For next-token prediction
        reserved_logits = full_logits[..., reserved_start:reserved_start + n_reserved]

        # Build joint distribution from reserved logits
        # reserved_logits: [batch, seq_len, n_reserved]
        # Reshape to grid
        n_bins_total = self.config.n_reward_bins * self.config.n_length_bins
        grid_logits = reserved_logits[..., :n_bins_total]  # Use first n_bins_total

        # Reshape to [batch, seq_len, n_reward_bins, n_length_bins]
        joint_logits = grid_logits.reshape(
            batch, seq_len,
            self.config.n_reward_bins,
            self.config.n_length_bins,
        )

        # Apply softmax to get valid probability distribution
        joint_dist = F.softmax(joint_logits.reshape(batch, seq_len, -1), dim=-1)
        joint_dist = joint_dist.reshape(batch, seq_len, self.config.n_reward_bins, self.config.n_length_bins)

        # For generation, mask reserved tokens to prevent sampling
        if mask_reserved_for_generation:
            generation_logits = regular_logits
        else:
            # Include reserved but mask their probabilities
            masked_reserved = torch.full_like(reserved_logits, float('-inf'))
            generation_logits = torch.cat([regular_logits, masked_reserved], dim=-1)

        return generation_logits, joint_dist

    def get_expected_reward(
        self,
        joint_dist: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute expected reward from joint distribution.

        E[reward] = Σ_r Σ_l P(r, l) × reward_r

        Args:
            joint_dist: [batch, seq_len, n_reward_bins, n_length_bins]

        Returns:
            expected_reward: [batch, seq_len]
        """
        # Get reward bin centers
        reward_centers = (self.reward_bins[:-1] + self.reward_bins[1:]) / 2
        reward_centers = reward_centers.to(joint_dist.device)

        # Marginalize over length: P(r) = Σ_l P(r, l)
        reward_marginal = joint_dist.sum(dim=-1)  # [batch, seq_len, n_reward_bins]

        # Expected value
        expected_reward = (reward_marginal * reward_centers).sum(dim=-1)

        return expected_reward

    def get_expected_length(
        self,
        joint_dist: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute expected remaining length from joint distribution.

        E[length] = Σ_r Σ_l P(r, l) × length_l

        Args:
            joint_dist: [batch, seq_len, n_reward_bins, n_length_bins]

        Returns:
            expected_length: [batch, seq_len]
        """
        # Get length bin centers
        length_centers = (self.length_bins[:-1] + self.length_bins[1:]) / 2
        length_centers = length_centers.float().to(joint_dist.device)

        # Marginalize over reward: P(l) = Σ_r P(r, l)
        length_marginal = joint_dist.sum(dim=-2)  # [batch, seq_len, n_length_bins]

        # Expected value
        expected_length = (length_marginal * length_centers).sum(dim=-1)

        return expected_length

    def get_reward_marginal(
        self,
        joint_dist: torch.Tensor,
    ) -> torch.Tensor:
        """Get P(reward) by marginalizing over length."""
        return joint_dist.sum(dim=-1)

    def get_length_marginal(
        self,
        joint_dist: torch.Tensor,
    ) -> torch.Tensor:
        """Get P(length) by marginalizing over reward."""
        return joint_dist.sum(dim=-2)

    def should_stop_generation(
        self,
        joint_dist: torch.Tensor,
        threshold: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Decide if generation should stop based on expected reward.

        Args:
            joint_dist: [batch, seq_len, n_reward_bins, n_length_bins]
            threshold: Reward threshold (use config if None)

        Returns:
            should_stop: [batch, seq_len] boolean tensor
        """
        if threshold is None:
            threshold = self.config.early_stop_threshold

        expected_reward = self.get_expected_reward(joint_dist)
        should_stop = expected_reward < threshold

        # Update statistics
        if self.training:
            self.total_predictions += joint_dist.shape[0] * joint_dist.shape[1]
            self.early_stops += should_stop.sum()

        return should_stop

    def get_confidence_scores(
        self,
        joint_dist: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Get interpretable confidence scores.

        Args:
            joint_dist: [batch, seq_len, n_reward_bins, n_length_bins]

        Returns:
            Dictionary with confidence metrics
        """
        expected_reward = self.get_expected_reward(joint_dist)
        expected_length = self.get_expected_length(joint_dist)

        # Entropy of reward distribution (uncertainty)
        reward_marginal = self.get_reward_marginal(joint_dist)
        reward_entropy = -(reward_marginal * (reward_marginal + 1e-10).log()).sum(dim=-1)

        # Confidence = 1 - normalized entropy
        max_entropy = math.log(self.config.n_reward_bins)
        confidence = 1 - (reward_entropy / max_entropy)

        return {
            'expected_reward': expected_reward,
            'expected_length': expected_length,
            'confidence': confidence,
            'reward_entropy': reward_entropy,
        }

    def get_early_stop_stats(self) -> Dict[str, float]:
        """Get early stopping statistics."""
        if self.total_predictions == 0:
            return {'early_stop_rate': 0.0}

        return {
            'total_predictions': self.total_predictions.item(),
            'early_stops': self.early_stops.item(),
            'early_stop_rate': (self.early_stops.float() / self.total_predictions).item(),
        }


# ============================================================================
# Training Utilities
# ============================================================================

class ZIPRCLoss(nn.Module):
    """
    Loss function for training ZIP-RC.

    Combines:
    1. Cross-entropy for joint distribution prediction
    2. KL divergence to keep policy close to original
    """

    def __init__(
        self,
        config: ZIPRCConfig,
        original_output_head: Optional[nn.Linear] = None,
    ):
        """
        Args:
            config: ZIP-RC configuration
            original_output_head: Original output head (for KL regularization)
        """
        super().__init__()
        self.config = config
        self.original_output_head = original_output_head

    def forward(
        self,
        joint_dist: torch.Tensor,
        target_reward: torch.Tensor,
        target_length: torch.Tensor,
        hidden_states: Optional[torch.Tensor] = None,
        zip_logits: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute ZIP-RC loss.

        Args:
            joint_dist: Predicted [batch, seq_len, n_reward, n_length]
            target_reward: Ground truth rewards [batch, seq_len]
            target_length: Ground truth remaining lengths [batch, seq_len]
            hidden_states: Hidden states (for KL regularization)
            zip_logits: ZIP-RC logits before softmax

        Returns:
            total_loss: Scalar loss
            loss_dict: Dictionary with loss components
        """
        batch, seq_len = target_reward.shape

        # Discretize targets to bins
        reward_bin_idx = self._discretize_rewards(target_reward)
        length_bin_idx = self._discretize_lengths(target_length)

        # Flatten for cross-entropy
        joint_dist_flat = joint_dist.reshape(-1, self.config.n_reward_bins * self.config.n_length_bins)
        target_flat = reward_bin_idx.reshape(-1) * self.config.n_length_bins + length_bin_idx.reshape(-1)

        # Cross-entropy loss
        ce_loss = F.cross_entropy(
            joint_dist_flat.log(),
            target_flat,
            reduction='mean',
        )

        # KL regularization (keep policy close to original)
        kl_loss = torch.tensor(0.0, device=joint_dist.device)
        if self.config.use_kl_regularization and self.original_output_head is not None and hidden_states is not None:
            with torch.no_grad():
                original_logits = self.original_output_head(hidden_states)

            if zip_logits is not None:
                # KL between policies
                kl_loss = F.kl_div(
                    F.log_softmax(zip_logits, dim=-1),
                    F.softmax(original_logits, dim=-1),
                    reduction='batchmean',
                )

        # Total loss
        total_loss = ce_loss + self.config.kl_weight * kl_loss

        loss_dict = {
            'ce_loss': ce_loss,
            'kl_loss': kl_loss,
            'total_loss': total_loss,
        }

        return total_loss, loss_dict

    def _discretize_rewards(self, rewards: torch.Tensor) -> torch.Tensor:
        """Map continuous rewards to bin indices."""
        # Clamp to valid range
        rewards_clamped = rewards.clamp(self.config.reward_min, self.config.reward_max)

        # Find bin
        bins = self.config.zip_rc.reward_bins if hasattr(self.config, 'zip_rc') else torch.linspace(
            self.config.reward_min, self.config.reward_max, self.config.n_reward_bins + 1
        ).to(rewards.device)

        # Digitize
        bin_idx = torch.searchsorted(bins, rewards_clamped, right=False)
        bin_idx = bin_idx.clamp(0, self.config.n_reward_bins - 1)

        return bin_idx

    def _discretize_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        """Map continuous lengths to bin indices."""
        # Find bin (logarithmic)
        bin_idx = torch.zeros_like(lengths, dtype=torch.long)

        if self.config.use_log_length_bins:
            # Logarithmic binning
            log_lengths = (lengths.float() + 1).log2()
            max_log = math.log2(self.config.length_max + 1)

            bin_idx = (log_lengths / max_log * self.config.n_length_bins).long()
            bin_idx = bin_idx.clamp(0, self.config.n_length_bins - 1)
        else:
            # Linear binning
            normalized = lengths.float() / self.config.length_max
            bin_idx = (normalized * self.config.n_length_bins).long()
            bin_idx = bin_idx.clamp(0, self.config.n_length_bins - 1)

        return bin_idx


# ============================================================================
# Integration with ShallowSeek
# ============================================================================

class ZIPRCIntegration:
    """
    Helper for integrating ZIP-RC with ShallowSeek models.

    Handles:
    - Adding ZIP-RC to existing models
    - Training with ZIP-RC supervision
    - Inference with early stopping
    """

    @staticmethod
    def add_to_model(
        model: nn.Module,
        config: Optional[ZIPRCConfig] = None,
    ) -> ZIPRC:
        """
        Add ZIP-RC to existing model.

        Args:
            model: Model with output head (lm_head or output_projection)
            config: ZIP-RC configuration

        Returns:
            ZIP-RC module

        Example:
            >>> zip_rc = ZIPRCIntegration.add_to_model(shallowseek_model)
            >>> # Now model has ZIP-RC capabilities
        """
        if config is None:
            config = ZIPRCConfig.default_preset()

        # Find output head
        output_head = None
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear) and module.out_features == config.vocab_size:
                output_head = module
                break

        if output_head is None:
            warnings.warn("Could not find output head, creating new one")
            output_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Create ZIP-RC
        zip_rc = ZIPRC(config, output_head)

        # Replace model's output head with ZIP-RC
        model.zip_rc = zip_rc

        return zip_rc

    @staticmethod
    def generate_with_early_stopping(
        model: nn.Module,
        zip_rc: ZIPRC,
        input_ids: torch.Tensor,
        max_length: int = 100,
        threshold: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Generate with ZIP-RC early stopping.

        Args:
            model: Model with ZIP-RC
            zip_rc: ZIP-RC module
            input_ids: [batch, seq_len]
            max_length: Maximum generation length
            threshold: Early stopping threshold

        Returns:
            generated_ids: [batch, max_length]
            stats: Generation statistics
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        # Initialize
        current_ids = input_ids
        stopped = torch.zeros(batch_size, dtype=torch.bool, device=device)
        early_stopped_at = torch.full((batch_size,), max_length, device=device)

        # Statistics
        expected_rewards = []
        expected_lengths = []

        # Generate
        for step in range(max_length):
            # Forward pass
            with torch.no_grad():
                outputs = model(current_ids)

                # Get hidden states (last layer)
                if hasattr(outputs, 'hidden_states'):
                    hidden_states = outputs.hidden_states[-1]
                else:
                    # Assume outputs are hidden states
                    hidden_states = outputs

                # ZIP-RC prediction
                logits, joint_dist = zip_rc(hidden_states)

                # Get next token
                next_token_logits = logits[:, -1, :]
                next_token = torch.argmax(next_token_logits, dim=-1)

                # Check early stopping
                current_joint = joint_dist[:, -1, :, :]  # Last position
                should_stop = zip_rc.should_stop_generation(
                    current_joint.unsqueeze(1),
                    threshold=threshold,
                ).squeeze(1)

                # Update stopped mask
                newly_stopped = should_stop & ~stopped
                stopped = stopped | should_stop
                early_stopped_at[newly_stopped] = step

                # Track statistics
                confidence = zip_rc.get_confidence_scores(current_joint.unsqueeze(1))
                expected_rewards.append(confidence['expected_reward'][:, 0].cpu())
                expected_lengths.append(confidence['expected_length'][:, 0].cpu())

                # Stop if all sequences stopped
                if stopped.all():
                    break

                # Append next token
                current_ids = torch.cat([current_ids, next_token.unsqueeze(1)], dim=1)

        stats = {
            'early_stop_positions': early_stopped_at.cpu(),
            'expected_rewards': torch.stack(expected_rewards, dim=1) if expected_rewards else None,
            'expected_lengths': torch.stack(expected_lengths, dim=1) if expected_lengths else None,
            'num_early_stopped': stopped.sum().item(),
        }

        return current_ids, stats


# ============================================================================
# Factory Functions
# ============================================================================

def create_ziprc(
    d_model: int = 512,
    preset: Literal['default', 'mobile', 'safety'] = 'default',
    **kwargs,
) -> ZIPRC:
    """
    Factory to create ZIP-RC module.

    Args:
        d_model: Model dimension
        preset: Configuration preset
        **kwargs: Override config parameters

    Returns:
        ZIP-RC module

    Example:
        >>> # Default configuration
        >>> zip_rc = create_ziprc(512)
        >>>
        >>> # Mobile-optimized
        >>> zip_rc = create_ziprc(512, preset='mobile')
    """
    if preset == 'default':
        config = ZIPRCConfig.default_preset(d_model)
    elif preset == 'mobile':
        config = ZIPRCConfig.mobile_preset(d_model)
    elif preset == 'safety':
        config = ZIPRCConfig.safety_preset(d_model)
    else:
        config = ZIPRCConfig(d_model=d_model)

    # Override with kwargs
    for key, value in kwargs.items():
        if hasattr(config, key):
            setattr(config, key, value)

    return ZIPRC(config)
