"""
Dynamic Routing for Hierarchical Cognition
===========================================

Implements intelligent routing between RCL, SLM, and HRM layers based on:
- Token-level complexity estimation
- Context difficulty analysis
- Compute budget management

Routing Strategy:
    Simple tokens  → RCL (fast, 1× compute)
    Medium tokens  → SLM (medium, 2× compute)
    Complex tokens → HRM (deep, 3-30× compute)

This is inspired by:
- Mixture of Depths (MoD): arXiv:2404.02258
- Adaptive Computation Time: arXiv:1603.08983
- Early Exit Networks
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, List, Literal
import math


# ============================================================================
# Complexity Estimators
# ============================================================================

class TokenComplexityEstimator(nn.Module):
    """
    Estimate complexity of individual tokens.

    Factors considered:
    - Activation magnitude (high = complex)
    - Attention entropy (high = uncertain)
    - Positional context (early tokens easier)
    """

    def __init__(
        self,
        d_model: int,
        hidden_dim: int = 256,
        use_positional_bias: bool = True,
    ):
        """
        Args:
            d_model: Model dimension
            hidden_dim: Hidden dimension for estimator
            use_positional_bias: Bias toward simpler routing for early tokens
        """
        super().__init__()
        self.d_model = d_model
        self.use_positional_bias = use_positional_bias

        # Complexity estimation network
        self.estimator = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),  # Output in [0, 1]
        )

        # Positional bias (learnable)
        if use_positional_bias:
            self.pos_bias = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        x: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Estimate token complexity.

        Args:
            x: Token representations [batch, seq_len, d_model]
            position_ids: Position indices [batch, seq_len]

        Returns:
            Complexity scores [batch, seq_len] in [0, 1]
        """
        batch, seq_len, d_model = x.shape

        # Base complexity from activation magnitude
        complexity = self.estimator(x).squeeze(-1)  # [batch, seq_len]

        # Positional bias (early tokens tend to be simpler)
        if self.use_positional_bias and position_ids is not None:
            # Decay: earlier positions get negative bias (easier)
            pos_factor = (position_ids.float() / seq_len).clamp(0, 1)
            complexity = complexity - self.pos_bias * (1 - pos_factor)
            complexity = complexity.clamp(0, 1)

        return complexity


class ContextComplexityEstimator(nn.Module):
    """
    Estimate overall context complexity (sequence-level).

    Used for global routing decisions affecting entire batch.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model

        # Global pooling + estimator
        self.estimator = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Estimate context complexity.

        Args:
            x: [batch, seq_len, d_model]

        Returns:
            [batch] complexity scores in [0, 1]
        """
        # Mean pooling over sequence
        x_pooled = x.mean(dim=1)  # [batch, d_model]
        complexity = self.estimator(x_pooled).squeeze(-1)  # [batch]
        return complexity


# ============================================================================
# Routing Strategies
# ============================================================================

class RoutingStrategy(nn.Module):
    """
    Base class for routing strategies.

    A routing strategy decides which layer (RCL/SLM/HRM) to use
    for each token or sequence.
    """

    def forward(
        self,
        x: torch.Tensor,
        **kwargs,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Compute routing decisions.

        Args:
            x: Input tensor

        Returns:
            routing_indices: [batch, seq_len] with values in {0, 1, 2}
                0 = RCL, 1 = SLM, 2 = HRM
            stats: Routing statistics
        """
        raise NotImplementedError


class ThresholdRouting(RoutingStrategy):
    """
    Simple threshold-based routing.

    Routing logic:
        complexity < τ_low  → RCL
        τ_low ≤ complexity < τ_high → SLM
        complexity ≥ τ_high → HRM
    """

    def __init__(
        self,
        d_model: int,
        threshold_low: float = 0.3,
        threshold_high: float = 0.7,
        learnable: bool = True,
    ):
        """
        Args:
            d_model: Model dimension
            threshold_low: RCL → SLM threshold
            threshold_high: SLM → HRM threshold
            learnable: Whether thresholds are learnable
        """
        super().__init__()

        # Complexity estimator
        self.complexity_estimator = TokenComplexityEstimator(
            d_model=d_model,
            use_positional_bias=True,
        )

        # Thresholds
        if learnable:
            self.threshold_low = nn.Parameter(torch.tensor(threshold_low))
            self.threshold_high = nn.Parameter(torch.tensor(threshold_high))
        else:
            self.register_buffer('threshold_low', torch.tensor(threshold_low))
            self.register_buffer('threshold_high', torch.tensor(threshold_high))

    def forward(
        self,
        x: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Threshold-based routing.

        Returns:
            routing_indices: [batch, seq_len] with values {0, 1, 2}
            stats: Dictionary with routing statistics
        """
        # Estimate complexity
        complexity = self.complexity_estimator(x, position_ids)  # [batch, seq_len]

        # Routing decision
        routing_indices = torch.zeros_like(complexity, dtype=torch.long)
        routing_indices[complexity >= self.threshold_low] = 1  # SLM
        routing_indices[complexity >= self.threshold_high] = 2  # HRM

        # Statistics
        stats = {
            'avg_complexity': complexity.mean().item(),
            'rcl_ratio': (routing_indices == 0).float().mean().item(),
            'slm_ratio': (routing_indices == 1).float().mean().item(),
            'hrm_ratio': (routing_indices == 2).float().mean().item(),
            'threshold_low': self.threshold_low.item(),
            'threshold_high': self.threshold_high.item(),
        }

        return routing_indices, stats


class BudgetAwareRouting(RoutingStrategy):
    """
    Budget-aware routing with compute constraints.

    Allocates limited HRM slots to most complex tokens.
    Ensures overall compute stays within budget.
    """

    def __init__(
        self,
        d_model: int,
        hrm_budget: float = 0.1,  # 10% tokens to HRM
        slm_budget: float = 0.3,  # 30% tokens to SLM
    ):
        """
        Args:
            d_model: Model dimension
            hrm_budget: Fraction of tokens that can use HRM
            slm_budget: Fraction of tokens that can use SLM
        """
        super().__init__()
        self.hrm_budget = hrm_budget
        self.slm_budget = slm_budget

        # Complexity estimator
        self.complexity_estimator = TokenComplexityEstimator(d_model)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Budget-aware routing.

        Strategy:
        1. Estimate all token complexities
        2. Allocate top-k% to HRM (most complex)
        3. Allocate next-k% to SLM
        4. Rest to RCL
        """
        batch, seq_len, d_model = x.shape

        # Estimate complexity
        complexity = self.complexity_estimator(x, position_ids)  # [batch, seq_len]

        # Flatten for sorting
        complexity_flat = complexity.flatten()  # [batch * seq_len]

        # Compute budget thresholds
        total_tokens = batch * seq_len
        n_hrm = max(1, int(total_tokens * self.hrm_budget))
        n_slm = max(1, int(total_tokens * self.slm_budget))

        # Get top-k for HRM
        hrm_threshold = torch.kthvalue(complexity_flat, total_tokens - n_hrm).values

        # Get threshold for SLM
        slm_threshold = torch.kthvalue(complexity_flat, total_tokens - n_slm - n_hrm).values

        # Routing decision
        routing_indices = torch.zeros_like(complexity, dtype=torch.long)
        routing_indices[complexity >= slm_threshold] = 1  # SLM
        routing_indices[complexity >= hrm_threshold] = 2  # HRM

        # Statistics
        stats = {
            'avg_complexity': complexity.mean().item(),
            'rcl_ratio': (routing_indices == 0).float().mean().item(),
            'slm_ratio': (routing_indices == 1).float().mean().item(),
            'hrm_ratio': (routing_indices == 2).float().mean().item(),
            'hrm_threshold': hrm_threshold.item(),
            'slm_threshold': slm_threshold.item(),
        }

        return routing_indices, stats


class AdaptiveRouting(RoutingStrategy):
    """
    Adaptive routing that learns from task performance.

    Uses reinforcement learning to optimize routing decisions
    based on downstream task loss.
    """

    def __init__(
        self,
        d_model: int,
        baseline_ema: float = 0.99,
    ):
        """
        Args:
            d_model: Model dimension
            baseline_ema: EMA coefficient for baseline
        """
        super().__init__()

        # Routing policy network
        self.policy = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 3),  # 3 classes: RCL, SLM, HRM
        )

        # Baseline for variance reduction
        self.register_buffer('baseline', torch.tensor(0.0))
        self.baseline_ema = baseline_ema

    def forward(
        self,
        x: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Adaptive routing with policy gradient.

        Returns:
            routing_indices: Sampled routing decisions
            stats: Including log_probs for REINFORCE
        """
        batch, seq_len, d_model = x.shape

        # Compute routing logits
        logits = self.policy(x)  # [batch, seq_len, 3]

        # Sample routing decisions
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        routing_indices = dist.sample()  # [batch, seq_len]

        # Log probabilities (for REINFORCE)
        log_probs = dist.log_prob(routing_indices)

        # Statistics
        stats = {
            'log_probs': log_probs,
            'baseline': self.baseline.item(),
            'rcl_ratio': (routing_indices == 0).float().mean().item(),
            'slm_ratio': (routing_indices == 1).float().mean().item(),
            'hrm_ratio': (routing_indices == 2).float().mean().item(),
        }

        return routing_indices, stats

    def update_baseline(self, reward: float):
        """Update baseline with EMA."""
        self.baseline = self.baseline_ema * self.baseline + (1 - self.baseline_ema) * reward


# ============================================================================
# Cognitive Router
# ============================================================================

class CognitiveRouter(nn.Module):
    """
    Main routing module for ShallowSeek cognition hierarchy.

    Routes tokens to appropriate cognitive layers (RCL/SLM/HRM)
    based on complexity estimation.

    Architecture:
        Input
          ↓
        Complexity Estimation
          ↓
        Routing Decision
          ↓
        Execute RCL/SLM/HRM
          ↓
        Merge Outputs
    """

    def __init__(
        self,
        rcl_layers: nn.ModuleList,
        slm_layers: nn.ModuleList,
        hrm_layers: nn.ModuleList,
        d_model: int,
        routing_strategy: Literal['threshold', 'budget', 'adaptive'] = 'threshold',
        routing_kwargs: Optional[Dict] = None,
    ):
        """
        Args:
            rcl_layers: List of RCL blocks
            slm_layers: List of SLM blocks
            hrm_layers: List of HRM blocks
            d_model: Model dimension
            routing_strategy: Which routing strategy to use
            routing_kwargs: Additional kwargs for routing strategy
        """
        super().__init__()
        self.rcl_layers = rcl_layers
        self.slm_layers = slm_layers
        self.hrm_layers = hrm_layers
        self.d_model = d_model

        # Create routing strategy
        routing_kwargs = routing_kwargs or {}
        if routing_strategy == 'threshold':
            self.router = ThresholdRouting(d_model, **routing_kwargs)
        elif routing_strategy == 'budget':
            self.router = BudgetAwareRouting(d_model, **routing_kwargs)
        elif routing_strategy == 'adaptive':
            self.router = AdaptiveRouting(d_model, **routing_kwargs)
        else:
            raise ValueError(f"Unknown routing strategy: {routing_strategy}")

        # Statistics tracking
        self.register_buffer('total_routed', torch.tensor(0, dtype=torch.long))
        self.register_buffer('rcl_count', torch.tensor(0, dtype=torch.long))
        self.register_buffer('slm_count', torch.tensor(0, dtype=torch.long))
        self.register_buffer('hrm_count', torch.tensor(0, dtype=torch.long))

    def forward(
        self,
        x: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        return_routing_stats: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        """
        Route and process tokens through cognitive hierarchy.

        Args:
            x: Input [batch, seq_len, d_model] or [n_streams, batch, seq_len, d_model]
            position_ids: Optional position IDs
            return_routing_stats: Return routing statistics

        Returns:
            output: Processed output
            stats: Optional routing statistics
        """
        # Handle stream format
        if x.dim() == 4:
            n_streams, batch, seq_len, d_model = x.shape
            x_for_routing = x.mean(dim=0)  # Average over streams for routing
        else:
            batch, seq_len, d_model = x.shape
            x_for_routing = x
            n_streams = None

        # Get routing decisions
        routing_indices, routing_stats = self.router(x_for_routing, position_ids)

        # Process through layers based on routing
        output = self._execute_routing(x, routing_indices)

        # Update statistics
        if self.training:
            self.total_routed += batch * seq_len
            self.rcl_count += (routing_indices == 0).sum()
            self.slm_count += (routing_indices == 1).sum()
            self.hrm_count += (routing_indices == 2).sum()

        # Return
        if return_routing_stats:
            routing_stats['cumulative_rcl_ratio'] = (self.rcl_count.float() / self.total_routed).item()
            routing_stats['cumulative_slm_ratio'] = (self.slm_count.float() / self.total_routed).item()
            routing_stats['cumulative_hrm_ratio'] = (self.hrm_count.float() / self.total_routed).item()
            return output, routing_stats

        return output, None

    def _execute_routing(
        self,
        x: torch.Tensor,
        routing_indices: torch.Tensor,
    ) -> torch.Tensor:
        """
        Execute routing decisions.

        Strategy: Process all tokens through all layer types,
        then select outputs based on routing indices.

        (More efficient than dynamic batching for small models)
        """
        # Process through all layer types
        rcl_out = x
        for layer in self.rcl_layers:
            rcl_out, *_ = layer(rcl_out) if isinstance(layer(rcl_out), tuple) else (layer(rcl_out),)

        slm_out = x
        for layer in self.slm_layers:
            slm_out, *_ = layer(slm_out) if isinstance(layer(slm_out), tuple) else (layer(slm_out),)

        hrm_out = x
        for layer in self.hrm_layers:
            hrm_out, *_ = layer(hrm_out) if isinstance(layer(hrm_out), tuple) else (layer(hrm_out),)

        # Select based on routing
        # Handle both stream and non-stream formats
        if x.dim() == 4:
            n_streams, batch, seq_len, d_model = x.shape
            # Expand routing indices for streams
            routing_expanded = routing_indices.unsqueeze(0).unsqueeze(-1).expand(n_streams, -1, -1, d_model)

            # Stack outputs
            all_outputs = torch.stack([rcl_out, slm_out, hrm_out], dim=0)  # [3, n_streams, batch, seq, d]

            # Select
            output = torch.zeros_like(x)
            for i in range(3):
                mask = (routing_expanded == i).float()
                output += all_outputs[i] * mask
        else:
            batch, seq_len, d_model = x.shape
            routing_expanded = routing_indices.unsqueeze(-1).expand(-1, -1, d_model)

            all_outputs = torch.stack([rcl_out, slm_out, hrm_out], dim=0)  # [3, batch, seq, d]

            output = torch.zeros_like(x)
            for i in range(3):
                mask = (routing_expanded == i).float()
                output += all_outputs[i] * mask

        return output

    def get_routing_stats(self) -> Dict[str, float]:
        """Get cumulative routing statistics."""
        if self.total_routed == 0:
            return {'rcl_ratio': 0.0, 'slm_ratio': 0.0, 'hrm_ratio': 0.0}

        return {
            'rcl_ratio': (self.rcl_count.float() / self.total_routed).item(),
            'slm_ratio': (self.slm_count.float() / self.total_routed).item(),
            'hrm_ratio': (self.hrm_count.float() / self.total_routed).item(),
            'total_tokens_routed': self.total_routed.item(),
        }

    def reset_stats(self):
        """Reset routing statistics."""
        self.total_routed.zero_()
        self.rcl_count.zero_()
        self.slm_count.zero_()
        self.hrm_count.zero_()


# ============================================================================
# Factory Functions
# ============================================================================

def create_cognitive_router(
    rcl_layers: List[nn.Module],
    slm_layers: List[nn.Module],
    hrm_layers: List[nn.Module],
    d_model: int,
    strategy: Literal['threshold', 'budget', 'adaptive'] = 'threshold',
    **strategy_kwargs,
) -> CognitiveRouter:
    """
    Factory to create cognitive router.

    Args:
        rcl_layers: RCL blocks
        slm_layers: SLM blocks
        hrm_layers: HRM blocks
        d_model: Model dimension
        strategy: Routing strategy
        **strategy_kwargs: Additional args for strategy

    Returns:
        CognitiveRouter
    """
    return CognitiveRouter(
        rcl_layers=nn.ModuleList(rcl_layers),
        slm_layers=nn.ModuleList(slm_layers),
        hrm_layers=nn.ModuleList(hrm_layers),
        d_model=d_model,
        routing_strategy=strategy,
        routing_kwargs=strategy_kwargs,
    )


# ============================================================================
# Configuration
# ============================================================================

class RoutingConfig:
    """Configuration for cognitive routing."""

    def __init__(
        self,
        strategy: Literal['threshold', 'budget', 'adaptive'] = 'threshold',
        threshold_low: float = 0.3,
        threshold_high: float = 0.7,
        hrm_budget: float = 0.1,
        slm_budget: float = 0.3,
        learnable_thresholds: bool = True,
    ):
        self.strategy = strategy
        self.threshold_low = threshold_low
        self.threshold_high = threshold_high
        self.hrm_budget = hrm_budget
        self.slm_budget = slm_budget
        self.learnable_thresholds = learnable_thresholds

    def to_dict(self) -> Dict:
        return self.__dict__

    @classmethod
    def from_dict(cls, config_dict: Dict):
        return cls(**config_dict)

    @classmethod
    def mobile_preset(cls):
        """Mobile: aggressive budget control."""
        return cls(
            strategy='budget',
            hrm_budget=0.05,  # Only 5% HRM
            slm_budget=0.20,  # 20% SLM
        )

    @classmethod
    def balanced_preset(cls):
        """Balanced: threshold-based."""
        return cls(
            strategy='threshold',
            threshold_low=0.3,
            threshold_high=0.7,
            learnable_thresholds=True,
        )

    @classmethod
    def quality_preset(cls):
        """Quality: more HRM usage."""
        return cls(
            strategy='budget',
            hrm_budget=0.20,  # 20% HRM
            slm_budget=0.40,  # 40% SLM
        )
