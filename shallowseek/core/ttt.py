"""
Test-Time Training (TTT) - Adaptive Test-Time Computation
==========================================================

Implements test-time adaptation and computation scaling for ShallowSeek.
Enables the model to "think longer" on difficult inputs by allocating
more compute at inference time.

Key Features:
- Test-time gradient descent on self-supervised objectives
- Adaptive computation allocation (like o1 reasoning)
- Energy-based early stopping
- Integration with RLM recursive loops
- Memory-efficient implementation for mobile

Theoretical Foundation:
    At test time, refine predictions by minimizing auxiliary loss:

    θ* = θ - η ∇_θ L_aux(x; θ)

    Where L_aux could be:
    - Self-consistency (different prompts same answer)
    - Masked language modeling on input
    - Contrastive prediction
    - Energy minimization

This is different from standard inference:
- Standard: Single forward pass
- TTT: Multiple gradient steps at inference

References:
- Test-Time Training: arXiv:1909.13231
- Adaptive Computation Time: arXiv:1603.08983
- OpenAI o1 (conceptual similarity)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Callable, Literal
import math
import copy


# ============================================================================
# Auxiliary Loss Functions
# ============================================================================

class AuxiliaryLoss(nn.Module):
    """
    Base class for auxiliary losses used in test-time training.

    Auxiliary losses should be self-supervised (no labels needed).
    """

    def __init__(self):
        super().__init__()

    def forward(self, model: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """
        Compute auxiliary loss.

        Args:
            model: The model to train
            x: Input tensor

        Returns:
            Scalar loss
        """
        raise NotImplementedError


class SelfConsistencyLoss(AuxiliaryLoss):
    """
    Self-consistency loss: Different inference paths should agree.

    Forward the same input through the model multiple times
    (exploiting stochasticity from recursion gates) and penalize
    disagreement.
    """

    def __init__(self, n_samples: int = 2, distance: str = 'mse'):
        """
        Args:
            n_samples: Number of stochastic forward passes
            distance: Distance metric ('mse', 'cosine', 'kl')
        """
        super().__init__()
        self.n_samples = n_samples
        self.distance = distance

    def forward(self, model: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """Compute self-consistency loss."""
        outputs = []

        # Multiple stochastic forward passes
        for _ in range(self.n_samples):
            # Enable dropout/stochastic gates
            model.train()
            out, *_ = model(x) if isinstance(model(x), tuple) else (model(x),)
            outputs.append(out)

        # Compute pairwise distances
        loss = 0.0
        count = 0

        for i in range(len(outputs)):
            for j in range(i + 1, len(outputs)):
                if self.distance == 'mse':
                    loss += F.mse_loss(outputs[i], outputs[j])
                elif self.distance == 'cosine':
                    # Cosine distance = 1 - cosine similarity
                    sim = F.cosine_similarity(
                        outputs[i].flatten(1),
                        outputs[j].flatten(1),
                        dim=1
                    ).mean()
                    loss += 1 - sim
                elif self.distance == 'kl':
                    # KL divergence (treat as probability distributions)
                    p = F.softmax(outputs[i].flatten(1), dim=1)
                    q = F.softmax(outputs[j].flatten(1), dim=1)
                    loss += F.kl_div(p.log(), q, reduction='batchmean')

                count += 1

        return loss / count if count > 0 else loss


class MaskedReconstructionLoss(AuxiliaryLoss):
    """
    Masked reconstruction: Mask part of input, reconstruct it.

    Similar to BERT-style masked language modeling but applied
    to continuous representations.
    """

    def __init__(self, mask_ratio: float = 0.15):
        """
        Args:
            mask_ratio: Fraction of tokens to mask
        """
        super().__init__()
        self.mask_ratio = mask_ratio

    def forward(self, model: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """Compute masked reconstruction loss."""
        # x: [n_streams, batch, seq_len, d_model] or [batch, seq_len, d_model]

        if x.dim() == 4:  # Stream format
            n_streams, batch, seq_len, d_model = x.shape
            x_flat = x.reshape(-1, seq_len, d_model)
        else:
            batch, seq_len, d_model = x.shape
            x_flat = x

        # Random masking
        mask = torch.rand(x_flat.shape[0], seq_len, device=x.device) < self.mask_ratio

        # Save original
        x_masked = x_flat.clone()
        x_masked[mask] = 0.0  # Zero out masked positions

        # Reshape back if needed
        if x.dim() == 4:
            x_masked = x_masked.reshape(n_streams, batch, seq_len, d_model)

        # Forward through model
        out, *_ = model(x_masked) if isinstance(model(x_masked), tuple) else (model(x_masked),)

        # Flatten for loss
        if out.dim() == 4:
            out_flat = out.reshape(-1, seq_len, d_model)
        else:
            out_flat = out

        # Reconstruction loss (only on masked positions)
        loss = F.mse_loss(out_flat[mask], x_flat[mask])

        return loss


class EnergyMinimizationLoss(AuxiliaryLoss):
    """
    Energy minimization: Push outputs toward low-energy states.

    Encourage the model to settle into stable, low-energy configurations.
    """

    def __init__(self, target_energy: float = 0.0):
        """
        Args:
            target_energy: Target energy level (typically 0)
        """
        super().__init__()
        self.target_energy = target_energy

    def forward(self, model: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """Compute energy minimization loss."""
        # Forward pass
        out, state, *extra = model(x, return_energy_loss=True) if hasattr(model, 'forward') else (model(x), None)

        # Extract energy loss if available
        if len(extra) > 0 and extra[0] is not None:
            energy_loss = extra[0]
        else:
            # Fallback: use output norm as energy proxy
            energy_loss = out.pow(2).mean()

        # Penalize deviation from target energy
        loss = (energy_loss - self.target_energy).abs()

        return loss


# ============================================================================
# TTT Loop
# ============================================================================

class TTTLoop(nn.Module):
    """
    Test-Time Training loop for adaptive computation.

    At inference time, performs gradient descent on auxiliary objectives
    to refine the model's predictions.

    Architecture:
        Input
          ↓
        Initial Forward (get baseline)
          ↓
        For n_steps:
          - Compute auxiliary loss
          - Gradient step
          - Forward again
          ↓
        Return refined output
    """

    def __init__(
        self,
        model: nn.Module,
        aux_loss: AuxiliaryLoss,
        n_steps: int = 5,
        learning_rate: float = 1e-4,
        early_stop_threshold: float = 1e-5,
        enable_gradients: bool = True,
        reset_after: bool = True,
    ):
        """
        Args:
            model: The model to refine (typically RecursiveBlock)
            aux_loss: Auxiliary loss function
            n_steps: Number of gradient steps
            learning_rate: Learning rate for test-time updates
            early_stop_threshold: Stop if loss change < threshold
            enable_gradients: Actually update weights (False for dry-run)
            reset_after: Reset weights after TTT (recommended for inference)
        """
        super().__init__()
        self.model = model
        self.aux_loss = aux_loss
        self.n_steps = n_steps
        self.learning_rate = learning_rate
        self.early_stop_threshold = early_stop_threshold
        self.enable_gradients = enable_gradients
        self.reset_after = reset_after

        # Save initial weights for reset
        if reset_after:
            self.initial_state_dict = None

    def forward(
        self,
        x: torch.Tensor,
        n_steps: Optional[int] = None,
        return_trajectory: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        """
        Test-time training forward pass.

        Args:
            x: Input tensor
            n_steps: Override default n_steps
            return_trajectory: Return loss trajectory

        Returns:
            output: Refined output
            trajectory: Optional training trajectory
        """
        n_steps = n_steps or self.n_steps

        # Save initial state if reset enabled
        if self.reset_after and self.initial_state_dict is None:
            self.initial_state_dict = copy.deepcopy(self.model.state_dict())

        # Initial forward (baseline)
        with torch.no_grad():
            initial_output, *_ = self._forward_model(x)

        # TTT loop
        trajectory = {'losses': [], 'outputs': [initial_output.detach()]}
        prev_loss = float('inf')

        for step in range(n_steps):
            # Enable gradients for this step
            if self.enable_gradients:
                self.model.train()

                # Compute auxiliary loss
                loss = self.aux_loss(self.model, x)

                # Gradient step
                loss.backward()

                # Manual gradient update (no optimizer needed)
                with torch.no_grad():
                    for param in self.model.parameters():
                        if param.grad is not None:
                            param.data -= self.learning_rate * param.grad
                            param.grad.zero_()

                # Track
                trajectory['losses'].append(loss.item())

                # Early stopping
                if abs(prev_loss - loss.item()) < self.early_stop_threshold:
                    break

                prev_loss = loss.item()

            # Forward with updated weights
            with torch.no_grad():
                output, *_ = self._forward_model(x)
                if return_trajectory:
                    trajectory['outputs'].append(output.detach())

        # Final output
        self.model.eval()
        final_output, *extra = self._forward_model(x)

        # Reset to initial weights
        if self.reset_after and self.initial_state_dict is not None:
            self.model.load_state_dict(self.initial_state_dict)

        # Return
        if return_trajectory:
            trajectory['n_steps_used'] = step + 1
            return final_output, trajectory
        return final_output, None

    def _forward_model(self, x: torch.Tensor):
        """Helper to handle different model output formats."""
        output = self.model(x)
        if isinstance(output, tuple):
            return output
        return (output,)


class AdaptiveTTT(nn.Module):
    """
    Adaptive TTT: Dynamically allocate compute based on difficulty.

    Similar to how o1 uses more compute for harder problems.

    Strategy:
    - Easy inputs: 0-1 TTT steps
    - Medium inputs: 2-5 TTT steps
    - Hard inputs: 5-10 TTT steps
    """

    def __init__(
        self,
        ttt_loop: TTTLoop,
        min_steps: int = 1,
        max_steps: int = 10,
        difficulty_estimator: Optional[nn.Module] = None,
    ):
        """
        Args:
            ttt_loop: Base TTT loop
            min_steps: Minimum TTT steps
            max_steps: Maximum TTT steps
            difficulty_estimator: Model to estimate input difficulty
        """
        super().__init__()
        self.ttt_loop = ttt_loop
        self.min_steps = min_steps
        self.max_steps = max_steps

        # Difficulty estimator
        if difficulty_estimator is None:
            # Default: use output entropy as difficulty proxy
            self.difficulty_estimator = None
        else:
            self.difficulty_estimator = difficulty_estimator

    def forward(
        self,
        x: torch.Tensor,
        return_difficulty: bool = False,
    ) -> Tuple[torch.Tensor, Optional[float]]:
        """
        Adaptive TTT forward.

        Args:
            x: Input tensor
            return_difficulty: Return estimated difficulty

        Returns:
            output: Refined output
            difficulty: Optional difficulty score
        """
        # Estimate difficulty
        difficulty = self._estimate_difficulty(x)

        # Map difficulty to n_steps (linear interpolation)
        n_steps = int(self.min_steps + difficulty * (self.max_steps - self.min_steps))
        n_steps = max(self.min_steps, min(self.max_steps, n_steps))

        # Run TTT with adaptive steps
        output, _ = self.ttt_loop(x, n_steps=n_steps)

        if return_difficulty:
            return output, difficulty
        return output, None

    def _estimate_difficulty(self, x: torch.Tensor) -> float:
        """
        Estimate input difficulty (0 = easy, 1 = hard).

        Default heuristic: Use input activation magnitude.
        Higher magnitude = more complex = harder.
        """
        if self.difficulty_estimator is not None:
            with torch.no_grad():
                return self.difficulty_estimator(x).item()

        # Fallback: activation-based heuristic
        # Normalize to [0, 1] range
        magnitude = x.abs().mean().item()
        difficulty = min(1.0, magnitude / 2.0)  # Assume magnitude ~2.0 is "hard"

        return difficulty


# ============================================================================
# Integration with RLM
# ============================================================================

class RLM_TTT_Block(nn.Module):
    """
    Combined RLM + TTT block.

    Flow:
        Input
          ↓
        RLM (recursive loops)
          ↓
        TTT (test-time refinement)
          ↓
        Output

    This is the "full reasoning mode" for ShallowSeek.
    """

    def __init__(
        self,
        rlm_block: nn.Module,
        ttt_loop: TTTLoop,
        enable_ttt: bool = True,
    ):
        """
        Args:
            rlm_block: RecursiveBlock from rlm.py
            ttt_loop: TTT loop for refinement
            enable_ttt: Whether to enable TTT (can disable for speed)
        """
        super().__init__()
        self.rlm_block = rlm_block
        self.ttt_loop = ttt_loop
        self.enable_ttt = enable_ttt

    def forward(
        self,
        x: torch.Tensor,
        use_ttt: Optional[bool] = None,
    ) -> torch.Tensor:
        """
        Forward with RLM + TTT.

        Args:
            x: Input tensor
            use_ttt: Override enable_ttt

        Returns:
            Refined output
        """
        use_ttt = use_ttt if use_ttt is not None else self.enable_ttt

        # Step 1: RLM recursion
        rlm_output, *_ = self.rlm_block(x)

        # Step 2: TTT refinement (optional)
        if use_ttt:
            final_output, _ = self.ttt_loop(rlm_output)
        else:
            final_output = rlm_output

        return final_output

    def set_ttt_steps(self, n_steps: int):
        """Set number of TTT steps dynamically."""
        self.ttt_loop.n_steps = n_steps


# ============================================================================
# Factory Functions
# ============================================================================

def create_ttt_block(
    model: nn.Module,
    mode: Literal['consistency', 'reconstruction', 'energy'] = 'consistency',
    n_steps: int = 5,
    learning_rate: float = 1e-4,
) -> TTTLoop:
    """
    Factory to create TTT loop with preset configurations.

    Args:
        model: Model to wrap with TTT
        mode: Auxiliary loss type
        n_steps: Number of TTT steps
        learning_rate: Learning rate

    Returns:
        Configured TTTLoop
    """
    # Select auxiliary loss
    if mode == 'consistency':
        aux_loss = SelfConsistencyLoss(n_samples=2, distance='mse')
    elif mode == 'reconstruction':
        aux_loss = MaskedReconstructionLoss(mask_ratio=0.15)
    elif mode == 'energy':
        aux_loss = EnergyMinimizationLoss(target_energy=0.0)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return TTTLoop(
        model=model,
        aux_loss=aux_loss,
        n_steps=n_steps,
        learning_rate=learning_rate,
        early_stop_threshold=1e-5,
        enable_gradients=True,
        reset_after=True,
    )


def create_adaptive_ttt(
    model: nn.Module,
    mode: Literal['consistency', 'reconstruction', 'energy'] = 'consistency',
    min_steps: int = 1,
    max_steps: int = 10,
) -> AdaptiveTTT:
    """
    Factory to create adaptive TTT.

    Args:
        model: Model to wrap
        mode: Auxiliary loss type
        min_steps: Minimum TTT steps
        max_steps: Maximum TTT steps

    Returns:
        AdaptiveTTT instance
    """
    base_ttt = create_ttt_block(model, mode=mode, n_steps=max_steps)

    return AdaptiveTTT(
        ttt_loop=base_ttt,
        min_steps=min_steps,
        max_steps=max_steps,
    )


# ============================================================================
# Configuration
# ============================================================================

class TTTConfig:
    """Configuration for TTT components."""

    def __init__(
        self,
        mode: Literal['consistency', 'reconstruction', 'energy'] = 'consistency',
        n_steps: int = 5,
        learning_rate: float = 1e-4,
        early_stop_threshold: float = 1e-5,
        enable_gradients: bool = True,
        reset_after: bool = True,
        adaptive: bool = False,
        min_steps: int = 1,
        max_steps: int = 10,
    ):
        self.mode = mode
        self.n_steps = n_steps
        self.learning_rate = learning_rate
        self.early_stop_threshold = early_stop_threshold
        self.enable_gradients = enable_gradients
        self.reset_after = reset_after
        self.adaptive = adaptive
        self.min_steps = min_steps
        self.max_steps = max_steps

    def to_dict(self) -> Dict:
        return self.__dict__

    @classmethod
    def from_dict(cls, config_dict: Dict):
        return cls(**config_dict)

    @classmethod
    def fast_preset(cls):
        """Fast TTT for mobile (1-3 steps)."""
        return cls(
            mode='energy',
            n_steps=3,
            learning_rate=1e-3,
            adaptive=True,
            min_steps=1,
            max_steps=3,
        )

    @classmethod
    def balanced_preset(cls):
        """Balanced TTT (5 steps)."""
        return cls(
            mode='consistency',
            n_steps=5,
            learning_rate=1e-4,
            adaptive=False,
        )

    @classmethod
    def deep_preset(cls):
        """Deep reasoning TTT (5-10 steps)."""
        return cls(
            mode='consistency',
            n_steps=10,
            learning_rate=5e-5,
            adaptive=True,
            min_steps=5,
            max_steps=10,
        )
