"""
Recursive Language Model (RLM)
==============================

Implements recursive state re-entry for chain-of-thought reasoning without attention.
Core component for enabling deep reasoning in ShallowSeek.

Key Features:
- Recursive state re-entry (model calls itself)
- Depth-aware gating (prevents infinite loops)
- Confidence-based recursion control
- Integration with RCL/SLM/HRM routing
- Memory-efficient state checkpointing

Architecture:
    Input
      ↓
    Should recurse? (gate)
      ↓ Yes
    Re-enter block (depth++)
      ↓
    Max depth reached?
      ↓ No → recurse again
      ↓ Yes → return

Mathematical Foundation:
    h^(d+1) = mHC(Mamba2(h^d))  where d = recursion depth

    Termination conditions:
    - depth >= max_depth
    - confidence(h^d) > threshold
    - energy drift too large

References:
- Deep Equilibrium Models: arXiv:1909.01377
- Neural ODEs: arXiv:1806.07366
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Callable
import math


class RecursionGate(nn.Module):
    """
    Learnable gate to decide whether to recurse.

    Decision factors:
    - Input complexity (high entropy → recurse)
    - Current confidence (low confidence → recurse)
    - Depth budget remaining
    """

    def __init__(
        self,
        d_model: int,
        threshold_init: float = 0.5,
        learnable: bool = True,
    ):
        """
        Args:
            d_model: Model dimension
            threshold_init: Initial threshold for recursion decision
            learnable: Whether threshold is learnable
        """
        super().__init__()
        self.d_model = d_model

        # Confidence estimator (maps hidden state to scalar confidence)
        self.confidence_proj = nn.Linear(d_model, 1, bias=False)

        # Complexity estimator (entropy-based)
        self.complexity_proj = nn.Linear(d_model, 1, bias=False)

        # Learnable threshold
        if learnable:
            self.threshold = nn.Parameter(torch.tensor(threshold_init))
        else:
            self.register_buffer('threshold', torch.tensor(threshold_init))

    def forward(
        self,
        h: torch.Tensor,
        depth: int,
        max_depth: int,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Decide whether to recurse.

        Args:
            h: Hidden state [batch, seq_len, d_model]
            depth: Current recursion depth
            max_depth: Maximum allowed depth

        Returns:
            should_recurse: [batch] boolean mask
            stats: Dictionary with gate statistics
        """
        batch, seq_len, d_model = h.shape

        # Hard stop at max depth
        if depth >= max_depth:
            return torch.zeros(batch, dtype=torch.bool, device=h.device), {}

        # Compute confidence (higher = more certain, less need to recurse)
        confidence = torch.sigmoid(self.confidence_proj(h)).mean(dim=1).squeeze(-1)  # [batch]

        # Compute complexity (higher = more complex, more need to recurse)
        # Use activation magnitude as proxy for complexity
        complexity = torch.sigmoid(self.complexity_proj(h.abs())).mean(dim=1).squeeze(-1)  # [batch]

        # Combined score: recurse if low confidence AND high complexity
        recurse_score = (1 - confidence) * complexity

        # Decision: recurse if score > threshold
        should_recurse = recurse_score > self.threshold

        stats = {
            'confidence': confidence.mean(),
            'complexity': complexity.mean(),
            'recurse_score': recurse_score.mean(),
            'recurse_ratio': should_recurse.float().mean(),
        }

        return should_recurse, stats


class RecursiveBlock(nn.Module):
    """
    Recursive block that can re-enter its own computation.

    This is the core of RLM - enables chain-of-thought without attention.

    Flow:
        1. Forward through wrapped block (mHC + Mamba2)
        2. Check recursion gate
        3. If should recurse AND depth < max: goto 1
        4. Return final output
    """

    def __init__(
        self,
        block: nn.Module,
        max_depth: int = 3,
        confidence_threshold: float = 0.5,
        enable_checkpointing: bool = True,
        track_trajectory: bool = False,
    ):
        """
        Args:
            block: The block to wrap (typically mHC-wrapped Mamba2)
            max_depth: Maximum recursion depth (3 for RLM, 1 for RCL)
            confidence_threshold: Threshold for early stopping
            enable_checkpointing: Save memory by not storing all intermediate states
            track_trajectory: Store full recursion trajectory (for analysis)
        """
        super().__init__()
        self.block = block
        self.max_depth = max_depth
        self.enable_checkpointing = enable_checkpointing
        self.track_trajectory = track_trajectory

        # Get d_model from block
        if hasattr(block, 'd_model'):
            d_model = block.d_model
        elif hasattr(block, 'layer_fn') and hasattr(block.layer_fn, 'd_model'):
            d_model = block.layer_fn.d_model
        else:
            raise ValueError("Cannot infer d_model from block")

        # Recursion gate
        self.gate = RecursionGate(
            d_model=d_model,
            threshold_init=confidence_threshold,
            learnable=True,
        )

        # Statistics tracking
        self.register_buffer('total_recursions', torch.tensor(0, dtype=torch.long))
        self.register_buffer('total_calls', torch.tensor(0, dtype=torch.long))

    def forward(
        self,
        x: torch.Tensor,
        depth: int = 0,
        state: Optional[torch.Tensor] = None,
        return_trajectory: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Dict]]:
        """
        Recursive forward pass.

        Args:
            x: Input [n_streams, batch, seq_len, d_model] or [batch, seq_len, d_model]
            depth: Current recursion depth
            state: Optional state from previous iteration
            return_trajectory: Return full recursion trajectory

        Returns:
            output: Final output after recursion
            state: Final state (if applicable)
            trajectory: Optional recursion trajectory
        """
        # Track statistics
        if self.training:
            self.total_calls += 1

        # Base case: max depth reached
        if depth >= self.max_depth:
            return self._forward_once(x, state)

        # Forward through block once
        output, new_state, *extra = self._forward_once(x, state)

        # Extract single tensor for gate (handle both stream and non-stream inputs)
        if output.dim() == 4:  # [n_streams, batch, seq_len, d_model]
            h_for_gate = output.mean(dim=0)  # Average over streams
        else:  # [batch, seq_len, d_model]
            h_for_gate = output

        # Check recursion gate
        should_recurse, gate_stats = self.gate(h_for_gate, depth, self.max_depth)

        # Recursive case
        if should_recurse.any() and depth < self.max_depth - 1:
            if self.training:
                self.total_recursions += should_recurse.sum()

            # Recurse on samples that need it
            if should_recurse.all():
                # All samples recurse - simple path
                return self.forward(output, depth + 1, new_state, return_trajectory)
            else:
                # Mixed batch - need to handle separately
                output_rec, state_rec, traj_rec = self.forward(
                    output, depth + 1, new_state, return_trajectory
                )

                # Merge recursive and non-recursive outputs
                # (In practice, for efficiency, we might just recurse all)
                # For now, simple implementation: recurse all if any need it
                output = output_rec
                new_state = state_rec

        # Build trajectory if requested
        trajectory = None
        if return_trajectory:
            trajectory = {
                'depth': depth,
                'gate_stats': gate_stats,
            }

        return output, new_state, trajectory

    def _forward_once(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Single forward pass through wrapped block.

        Returns:
            output, state, [extra outputs]
        """
        # Forward through block
        block_output = self.block(x, layer_kwargs={'state': state, 'use_cache': True})

        # Handle different output formats
        if isinstance(block_output, tuple):
            output, *rest = block_output
            new_state = rest[0] if len(rest) > 0 else None
            return output, new_state, *rest[1:]
        else:
            return block_output, None

    def get_recursion_stats(self) -> Dict[str, float]:
        """Get recursion statistics for monitoring."""
        if self.total_calls == 0:
            return {'avg_recursion_depth': 0.0, 'recursion_rate': 0.0}

        return {
            'avg_recursion_depth': (self.total_recursions.float() / self.total_calls).item(),
            'recursion_rate': (self.total_recursions > 0).float().mean().item(),
        }

    def reset_stats(self):
        """Reset statistics counters."""
        self.total_recursions.zero_()
        self.total_calls.zero_()


class RLMStack(nn.Module):
    """
    Stack of recursive blocks with hierarchical depth control.

    Implements the RCL → SLM → HRM hierarchy:
    - RCL layers: max_depth=1 (no recursion, fast)
    - SLM layers: max_depth=2 (moderate recursion)
    - HRM layers: max_depth=3+ (deep recursion for hard problems)
    """

    def __init__(
        self,
        blocks: list,
        depths: list,
        layer_types: Optional[list] = None,
    ):
        """
        Args:
            blocks: List of blocks to wrap with RLM
            depths: Max recursion depth for each block
            layer_types: Optional layer type labels ('RCL', 'SLM', 'HRM')
        """
        super().__init__()
        assert len(blocks) == len(depths), "blocks and depths must match"

        self.num_layers = len(blocks)
        self.layer_types = layer_types or ['UNK'] * self.num_layers

        # Wrap each block with RecursiveBlock
        self.layers = nn.ModuleList([
            RecursiveBlock(
                block=block,
                max_depth=depth,
                confidence_threshold=0.5 if depth > 1 else 1.0,  # RCL never recurses
            )
            for block, depth in zip(blocks, depths)
        ])

    def forward(
        self,
        x: torch.Tensor,
        return_layer_stats: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        """
        Forward through all layers with adaptive recursion.

        Args:
            x: Input tensor
            return_layer_stats: Return per-layer statistics

        Returns:
            output: Final output
            stats: Optional layer-wise statistics
        """
        state = None
        layer_stats = []

        for idx, layer in enumerate(self.layers):
            # Forward with recursion
            x, state, trajectory = layer(x, depth=0, state=state, return_trajectory=True)

            # Track stats
            if return_layer_stats and trajectory is not None:
                layer_stats.append({
                    'layer_idx': idx,
                    'layer_type': self.layer_types[idx],
                    **trajectory.get('gate_stats', {}),
                })

        stats = {'layer_stats': layer_stats} if return_layer_stats else None
        return x, stats

    def set_max_depths(self, depths: list):
        """Dynamically adjust max recursion depths."""
        assert len(depths) == self.num_layers
        for layer, depth in zip(self.layers, depths):
            layer.max_depth = depth

    def get_compute_budget(self) -> Dict[str, int]:
        """Estimate compute budget (depth × layers)."""
        total_depth = sum(layer.max_depth for layer in self.layers)
        return {
            'max_depth_budget': total_depth,
            'avg_depth_per_layer': total_depth / self.num_layers,
        }


class AdaptiveDepthController(nn.Module):
    """
    Dynamically adjust recursion depth based on task difficulty.

    Similar to adaptive computation time (ACT), but for recursion.
    """

    def __init__(
        self,
        rlm_stack: RLMStack,
        min_depths: list,
        max_depths: list,
    ):
        """
        Args:
            rlm_stack: The RLM stack to control
            min_depths: Minimum depth per layer
            max_depths: Maximum depth per layer
        """
        super().__init__()
        self.rlm_stack = rlm_stack
        self.min_depths = min_depths
        self.max_depths = max_depths

        # Task difficulty estimator
        d_model = 768  # TODO: infer from model
        self.difficulty_estimator = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward with adaptive depth.

        Args:
            x: Input tensor

        Returns:
            Output tensor
        """
        # Estimate task difficulty
        if x.dim() == 4:  # [n_streams, batch, seq_len, d_model]
            x_pooled = x.mean(dim=(0, 2))  # [batch, d_model]
        else:
            x_pooled = x.mean(dim=1)  # [batch, d_model]

        difficulty = self.difficulty_estimator(x_pooled).mean().item()

        # Interpolate depths based on difficulty
        depths = [
            int(min_d + difficulty * (max_d - min_d))
            for min_d, max_d in zip(self.min_depths, self.max_depths)
        ]

        # Set depths and forward
        self.rlm_stack.set_max_depths(depths)
        output, _ = self.rlm_stack(x)

        return output


# ============================================================================
# Factory Functions
# ============================================================================

def create_rlm_block(
    block: nn.Module,
    mode: Literal['RCL', 'SLM', 'HRM'] = 'SLM',
) -> RecursiveBlock:
    """
    Factory to create RLM block with preset configurations.

    Args:
        block: Block to wrap (mHC-wrapped Mamba2)
        mode: Cognitive mode
            - RCL: Reactive (no recursion)
            - SLM: Strategic (moderate recursion)
            - HRM: High Reasoning (deep recursion)

    Returns:
        Configured RecursiveBlock
    """
    depth_map = {
        'RCL': 1,   # No recursion (max_depth=1 means no re-entry)
        'SLM': 2,   # 1 recursion
        'HRM': 3,   # 2 recursions
    }

    threshold_map = {
        'RCL': 1.0,   # Never recurse (threshold too high)
        'SLM': 0.6,   # Moderate threshold
        'HRM': 0.3,   # Low threshold (recurse more often)
    }

    return RecursiveBlock(
        block=block,
        max_depth=depth_map[mode],
        confidence_threshold=threshold_map[mode],
        enable_checkpointing=True,
        track_trajectory=False,
    )


def create_hierarchical_stack(
    blocks: list,
    rcl_count: int = 4,
    slm_count: int = 4,
    hrm_count: int = 4,
) -> RLMStack:
    """
    Create hierarchical RCL → SLM → HRM stack.

    Args:
        blocks: List of all blocks (should be rcl_count + slm_count + hrm_count)
        rcl_count: Number of RCL layers (fast)
        slm_count: Number of SLM layers (medium)
        hrm_count: Number of HRM layers (deep reasoning)

    Returns:
        RLMStack with hierarchical configuration
    """
    assert len(blocks) == rcl_count + slm_count + hrm_count

    # Build depth configuration
    depths = [1] * rcl_count + [2] * slm_count + [3] * hrm_count

    # Build layer type labels
    layer_types = ['RCL'] * rcl_count + ['SLM'] * slm_count + ['HRM'] * hrm_count

    return RLMStack(
        blocks=blocks,
        depths=depths,
        layer_types=layer_types,
    )


# ============================================================================
# Configuration
# ============================================================================

class RLMConfig:
    """Configuration for RLM components."""

    def __init__(
        self,
        max_depth: int = 3,
        confidence_threshold: float = 0.5,
        enable_checkpointing: bool = True,
        track_trajectory: bool = False,
        # Hierarchical config
        rcl_layers: int = 4,
        slm_layers: int = 4,
        hrm_layers: int = 4,
    ):
        self.max_depth = max_depth
        self.confidence_threshold = confidence_threshold
        self.enable_checkpointing = enable_checkpointing
        self.track_trajectory = track_trajectory
        self.rcl_layers = rcl_layers
        self.slm_layers = slm_layers
        self.hrm_layers = hrm_layers

    def to_dict(self) -> Dict:
        return self.__dict__

    @classmethod
    def from_dict(cls, config_dict: Dict):
        return cls(**config_dict)
