"""
ShallowSeek Cognition Layer
============================

Hierarchical cognitive architecture with dynamic routing:
- RCL (Reactive Cognition Layer): Fast, simple tokens
- SLM (Strategic Language Module): Medium reasoning
- HRM (High-Reasoning Module): Deep, complex reasoning

This package implements intelligent routing between cognitive layers
based on token complexity, enabling adaptive compute allocation.

Quick Start:
    >>> from shallowseek.cognition import create_cognitive_model
    >>>
    >>> # Create full hierarchical model
    >>> model = create_cognitive_model(
    ...     d_model=512,
    ...     rcl_layers=4,
    ...     slm_layers=4,
    ...     hrm_layers=4,
    ... )
    >>>
    >>> # Forward with automatic routing
    >>> output, stats = model(x, return_stats=True)
    >>> print(f"RCL: {stats['rcl_ratio']:.1%}")
    >>> print(f"SLM: {stats['slm_ratio']:.1%}")
    >>> print(f"HRM: {stats['hrm_ratio']:.1%}")

Architecture:
    Input
      ↓
    Complexity Estimation
      ↓
    ┌─────────────────────────┐
    │  Dynamic Routing        │
    │  ┌────┬────┬────┐       │
    │  │RCL │SLM │HRM │       │
    │  └────┴────┴────┘       │
    └─────────────────────────┘
      ↓
    Output

Design Philosophy:
    "Allocate compute where it matters"

    Most tokens (60-70%) are simple → RCL
    Some tokens (20-30%) need strategy → SLM
    Few tokens (5-10%) need deep thought → HRM
"""

# ============================================================================
# Version Information
# ============================================================================

__version__ = '0.1.0'
__author__ = 'ShallowSeek Team'
__all__ = [
    # ========================================================================
    # Main API
    # ========================================================================
    'create_cognitive_model',
    'create_cognitive_router',
    'CognitiveModel',

    # ========================================================================
    # Routing
    # ========================================================================
    'CognitiveRouter',
    'RoutingStrategy',
    'ThresholdRouting',
    'BudgetAwareRouting',
    'AdaptiveRouting',
    'TokenComplexityEstimator',
    'ContextComplexityEstimator',
    'RoutingConfig',

    # ========================================================================
    # RCL (Reactive Cognition Layer)
    # ========================================================================
    'RCLBlock',
    'RCLStack',
    'RCLWithSkip',
    'RCLConfig',
    'create_rcl_block',
    'create_rcl_stack',

    # ========================================================================
    # SLM (Strategic Language Module)
    # ========================================================================
    'SLMBlock',
    'SLMStack',
    'SLMWithFallback',
    'SLMConfig',
    'LMCache',
    'PlanningModule',
    'create_slm_block',
    'create_slm_stack',

    # ========================================================================
    # HRM (High-Reasoning Module)
    # ========================================================================
    'HRMBlock',
    'HRMStack',
    'HRMConfig',
    'ReasoningVerifier',
    'SelfConsistency',
    'create_hrm_block',
    'create_hrm_stack',

    # ========================================================================
    # Utilities
    # ========================================================================
    'estimate_cognitive_compute',
    'compare_reasoning_modes',
    'benchmark_routing',
]


# ============================================================================
# Imports
# ============================================================================

import torch
import torch.nn as nn
from typing import Optional, Dict, List, Literal, Tuple

# Routing
from .routing import (
    CognitiveRouter,
    RoutingStrategy,
    ThresholdRouting,
    BudgetAwareRouting,
    AdaptiveRouting,
    TokenComplexityEstimator,
    ContextComplexityEstimator,
    RoutingConfig,
    create_cognitive_router,
)

# RCL
from .rcl import (
    RCLBlock,
    RCLStack,
    RCLWithSkip,
    RCLConfig,
    create_rcl_block,
    create_rcl_stack,
    estimate_rcl_throughput,
    benchmark_rcl_latency,
)

# SLM
from .slm import (
    SLMBlock,
    SLMStack,
    SLMWithFallback,
    SLMConfig,
    LMCache,
    PlanningModule,
    create_slm_block,
    create_slm_stack,
    estimate_slm_throughput,
    estimate_cache_size,
)

# HRM
from .hrm import (
    HRMBlock,
    HRMStack,
    HRMConfig,
    ReasoningVerifier,
    SelfConsistency,
    create_hrm_block,
    create_hrm_stack,
    estimate_hrm_compute,
    compare_reasoning_modes,
)


# ============================================================================
# Unified Cognitive Model
# ============================================================================

class CognitiveModel(nn.Module):
    """
    Complete cognitive model with hierarchical routing.

    Combines RCL, SLM, and HRM with intelligent routing.

    Architecture:
        Input → Routing → [RCL | SLM | HRM] → Output

    This is the main interface for ShallowSeek's cognitive layer.
    """

    def __init__(
        self,
        rcl_stack: RCLStack,
        slm_stack: SLMStack,
        hrm_stack: HRMStack,
        router: CognitiveRouter,
        d_model: int,
    ):
        """
        Args:
            rcl_stack: Reactive cognition layers
            slm_stack: Strategic language layers
            hrm_stack: High-reasoning layers
            router: Cognitive router
            d_model: Model dimension
        """
        super().__init__()
        self.rcl_stack = rcl_stack
        self.slm_stack = slm_stack
        self.hrm_stack = hrm_stack
        self.router = router
        self.d_model = d_model

        # Mode control
        self.force_mode = None  # Can force specific mode for testing

        # Statistics
        self.register_buffer('total_tokens', torch.tensor(0, dtype=torch.long))
        self.register_buffer('rcl_tokens', torch.tensor(0, dtype=torch.long))
        self.register_buffer('slm_tokens', torch.tensor(0, dtype=torch.long))
        self.register_buffer('hrm_tokens', torch.tensor(0, dtype=torch.long))

    def forward(
        self,
        x: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        conversation_id: Optional[str] = None,
        force_mode: Optional[Literal['RCL', 'SLM', 'HRM']] = None,
        use_planning: bool = False,
        use_self_consistency: bool = False,
        verify_reasoning: bool = False,
        return_routing_stats: bool = False,
        return_layer_stats: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        """
        Forward with hierarchical routing.

        Args:
            x: Input tensor [batch, seq_len, d_model] or [n_streams, batch, seq_len, d_model]
            position_ids: Optional position IDs
            conversation_id: For cache lookup
            force_mode: Force specific mode (bypass routing)
            use_planning: Enable planning in SLM/HRM
            use_self_consistency: Enable self-consistency in HRM
            verify_reasoning: Enable verification in HRM
            return_routing_stats: Return routing statistics
            return_layer_stats: Return per-layer statistics

        Returns:
            output: Processed output
            stats: Optional statistics
        """
        # Track input stats
        if x.dim() == 4:
            batch_size, seq_len = x.shape[1], x.shape[2]
        else:
            batch_size, seq_len = x.shape[0], x.shape[1]

        if self.training:
            self.total_tokens += batch_size * seq_len

        # Override or use router
        mode = force_mode or self.force_mode

        if mode is not None:
            # Forced mode (no routing)
            output, layer_stats = self._forward_mode(
                x, mode, conversation_id, use_planning,
                use_self_consistency, verify_reasoning,
                return_layer_stats,
            )
            routing_stats = {'forced_mode': mode}
        else:
            # Dynamic routing
            output, routing_stats = self.router(
                x,
                position_ids=position_ids,
                return_routing_stats=True,
            )
            layer_stats = None

        # Update token counts
        if self.training and routing_stats:
            total_batch_tokens = batch_size * seq_len
            self.rcl_tokens += int(total_batch_tokens * routing_stats.get('rcl_ratio', 0))
            self.slm_tokens += int(total_batch_tokens * routing_stats.get('slm_ratio', 0))
            self.hrm_tokens += int(total_batch_tokens * routing_stats.get('hrm_ratio', 0))

        # Combine stats
        stats = None
        if return_routing_stats or return_layer_stats:
            stats = {}
            if return_routing_stats and routing_stats:
                stats.update(routing_stats)
                stats['cumulative_rcl_ratio'] = (self.rcl_tokens.float() / self.total_tokens).item() if self.total_tokens > 0 else 0
                stats['cumulative_slm_ratio'] = (self.slm_tokens.float() / self.total_tokens).item() if self.total_tokens > 0 else 0
                stats['cumulative_hrm_ratio'] = (self.hrm_tokens.float() / self.total_tokens).item() if self.total_tokens > 0 else 0
            if return_layer_stats and layer_stats:
                stats['layer_stats'] = layer_stats

        return output, stats

    def _forward_mode(
        self,
        x: torch.Tensor,
        mode: Literal['RCL', 'SLM', 'HRM'],
        conversation_id: Optional[str],
        use_planning: bool,
        use_self_consistency: bool,
        verify_reasoning: bool,
        return_stats: bool,
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        """Forward through specific mode."""
        if mode == 'RCL':
            output, _, stats = self.rcl_stack(x, return_stats=return_stats)
        elif mode == 'SLM':
            output, stats = self.slm_stack(
                x,
                conversation_id=conversation_id,
                use_planning=use_planning,
                return_stats=return_stats,
            )
        elif mode == 'HRM':
            output, stats = self.hrm_stack(
                x,
                conversation_id=conversation_id,
                use_self_consistency=use_self_consistency,
                verify_reasoning=verify_reasoning,
                return_stats=return_stats,
            )
        else:
            raise ValueError(f"Unknown mode: {mode}")

        return output, stats

    def set_mode(self, mode: Optional[Literal['RCL', 'SLM', 'HRM']]):
        """Force specific mode (for testing/benchmarking)."""
        self.force_mode = mode

    def get_stats(self) -> Dict[str, float]:
        """Get cumulative statistics."""
        total = self.total_tokens.item()
        if total == 0:
            return {'rcl_ratio': 0, 'slm_ratio': 0, 'hrm_ratio': 0}

        return {
            'total_tokens_processed': total,
            'rcl_ratio': self.rcl_tokens.item() / total,
            'slm_ratio': self.slm_tokens.item() / total,
            'hrm_ratio': self.hrm_tokens.item() / total,
            'rcl_stats': self.rcl_stack.get_stats() if hasattr(self.rcl_stack, 'get_stats') else {},
            'slm_stats': self.slm_stack.get_stats() if hasattr(self.slm_stack, 'get_stats') else {},
            'hrm_stats': self.hrm_stack.get_stats() if hasattr(self.hrm_stack, 'get_stats') else {},
            'routing_stats': self.router.get_routing_stats() if hasattr(self.router, 'get_routing_stats') else {},
        }

    def reset_stats(self):
        """Reset all statistics."""
        self.total_tokens.zero_()
        self.rcl_tokens.zero_()
        self.slm_tokens.zero_()
        self.hrm_tokens.zero_()

        if hasattr(self.router, 'reset_stats'):
            self.router.reset_stats()


# ============================================================================
# Factory Functions
# ============================================================================

def create_cognitive_model(
    d_model: int = 512,
    n_streams: int = 4,
    rcl_layers: int = 4,
    slm_layers: int = 4,
    hrm_layers: int = 4,
    routing_strategy: Literal['threshold', 'budget', 'adaptive'] = 'threshold',
    rcl_config: Optional[RCLConfig] = None,
    slm_config: Optional[SLMConfig] = None,
    hrm_config: Optional[HRMConfig] = None,
    routing_config: Optional[RoutingConfig] = None,
    mobile_optimized: bool = False,
) -> CognitiveModel:
    """
    Create complete cognitive model with routing.

    This is the main factory function for building ShallowSeek's
    cognitive architecture.

    Args:
        d_model: Model dimension
        n_streams: Number of parallel streams
        rcl_layers: Number of RCL layers
        slm_layers: Number of SLM layers
        hrm_layers: Number of HRM layers
        routing_strategy: Routing strategy
        rcl_config: Optional RCL configuration
        slm_config: Optional SLM configuration
        hrm_config: Optional HRM configuration
        routing_config: Optional routing configuration
        mobile_optimized: Use mobile presets

    Returns:
        CognitiveModel with full routing

    Examples:
        >>> # Balanced model
        >>> model = create_cognitive_model(d_model=512)
        >>>
        >>> # Mobile-optimized
        >>> model = create_cognitive_model(d_model=512, mobile_optimized=True)
        >>>
        >>> # Server (quality-first)
        >>> model = create_cognitive_model(
        ...     d_model=1024,
        ...     rcl_config=RCLConfig.balanced_preset(1024),
        ...     slm_config=SLMConfig.server_preset(1024),
        ...     hrm_config=HRMConfig.o1_preset(1024),
        ... )
    """
    # Get configurations
    if mobile_optimized:
        rcl_config = rcl_config or RCLConfig.mobile_preset(d_model)
        slm_config = slm_config or SLMConfig.mobile_preset(d_model)
        hrm_config = hrm_config or HRMConfig.mobile_preset(d_model)
        routing_config = routing_config or RoutingConfig.mobile_preset()
    else:
        rcl_config = rcl_config or RCLConfig.balanced_preset(d_model)
        slm_config = slm_config or SLMConfig.balanced_preset(d_model)
        hrm_config = hrm_config or HRMConfig.balanced_preset(d_model)
        routing_config = routing_config or RoutingConfig.balanced_preset()

    # Override layer counts
    rcl_config.n_layers = rcl_layers
    slm_config.n_layers = slm_layers
    hrm_config.n_layers = hrm_layers

    # Create stacks
    rcl_stack = create_rcl_stack(
        d_model=d_model,
        n_streams=n_streams,
        config=rcl_config,
    )

    slm_stack = create_slm_stack(
        d_model=d_model,
        n_streams=n_streams,
        config=slm_config,
    )

    hrm_stack = create_hrm_stack(
        d_model=d_model,
        n_streams=n_streams,
        config=hrm_config,
    )

    # Create router
    router = create_cognitive_router(
        rcl_layers=[rcl_stack],
        slm_layers=[slm_stack],
        hrm_layers=[hrm_stack],
        d_model=d_model,
        strategy=routing_strategy,
        **routing_config.to_dict(),
    )

    # Create cognitive model
    return CognitiveModel(
        rcl_stack=rcl_stack,
        slm_stack=slm_stack,
        hrm_stack=hrm_stack,
        router=router,
        d_model=d_model,
    )


# ============================================================================
# Utilities
# ============================================================================

def estimate_cognitive_compute(
    rcl_config: RCLConfig,
    slm_config: SLMConfig,
    hrm_config: HRMConfig,
    routing_distribution: Dict[str, float] = None,
    batch_size: int = 1,
    seq_len: int = 2048,
) -> Dict[str, float]:
    """
    Estimate compute for cognitive model given routing distribution.

    Args:
        rcl_config: RCL configuration
        slm_config: SLM configuration
        hrm_config: HRM configuration
        routing_distribution: {'rcl': 0.6, 'slm': 0.3, 'hrm': 0.1}
        batch_size: Batch size
        seq_len: Sequence length

    Returns:
        Compute estimates
    """
    # Default distribution
    if routing_distribution is None:
        routing_distribution = {'rcl': 0.6, 'slm': 0.3, 'hrm': 0.1}

    # Get individual estimates
    rcl_est = estimate_rcl_throughput(rcl_config, batch_size, seq_len)
    slm_est = estimate_slm_throughput(slm_config, batch_size, seq_len)
    hrm_est = estimate_hrm_compute(hrm_config, batch_size, seq_len)

    # Weighted average
    avg_flops_per_token = (
        rcl_est['flops_per_token'] * routing_distribution['rcl'] +
        slm_est['flops_per_token'] * routing_distribution['slm'] +
        hrm_est['flops_per_token'] * routing_distribution['hrm']
    )

    total_tokens = batch_size * seq_len
    total_flops = avg_flops_per_token * total_tokens

    return {
        'avg_flops_per_token': avg_flops_per_token,
        'total_flops': total_flops,
        'total_gflops': total_flops / 1e9,
        'routing_distribution': routing_distribution,
        'rcl_contribution': rcl_est['flops_per_token'] * routing_distribution['rcl'],
        'slm_contribution': slm_est['flops_per_token'] * routing_distribution['slm'],
        'hrm_contribution': hrm_est['flops_per_token'] * routing_distribution['hrm'],
    }


def benchmark_routing(
    model: CognitiveModel,
    test_inputs: List[torch.Tensor],
    expected_modes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Benchmark routing decisions.

    Args:
        model: Cognitive model
        test_inputs: List of test inputs (varying complexity)
        expected_modes: Optional expected routing modes

    Returns:
        Routing accuracy and statistics
    """
    model.eval()

    routing_decisions = []
    correct = 0

    with torch.no_grad():
        for i, x in enumerate(test_inputs):
            _, stats = model(x, return_routing_stats=True)

            # Determine routed mode
            if stats['rcl_ratio'] > 0.5:
                routed = 'RCL'
            elif stats['slm_ratio'] > 0.5:
                routed = 'SLM'
            else:
                routed = 'HRM'

            routing_decisions.append(routed)

            if expected_modes and i < len(expected_modes):
                if routed == expected_modes[i]:
                    correct += 1

    accuracy = correct / len(expected_modes) if expected_modes else None

    return {
        'routing_decisions': routing_decisions,
        'accuracy': accuracy,
        'rcl_count': routing_decisions.count('RCL'),
        'slm_count': routing_decisions.count('SLM'),
        'hrm_count': routing_decisions.count('HRM'),
    }


def print_cognitive_summary():
    """Print cognitive architecture summary."""
    summary = """
    ╔═══════════════════════════════════════════════════════════════╗
    ║        ShallowSeek Cognitive Architecture                     ║
    ╚═══════════════════════════════════════════════════════════════╝

    Hierarchical Routing System:

      ┌─────────────────────────────────────────────────────────┐
      │  Input → Complexity Estimation → Dynamic Routing        │
      └─────────────────────────────────────────────────────────┘
                            ↓
      ┌──────────────┬──────────────┬──────────────────────────┐
      │    RCL       │     SLM      │         HRM              │
      │  (Fast)      │  (Medium)    │      (Deep)              │
      ├──────────────┼──────────────┼──────────────────────────┤
      │ • No recur   │ • 1 recur    │ • 2-4 recur              │
      │ • No cache   │ • LMCache    │ • LMCache                │
      │ • No plan    │ • Planning   │ • Planning               │
      │ • 30% params │ • 50% params │ • 70% params             │
      │ • 0.3× comp  │ • 2× compute │ • 10-300× compute        │
      │ • ~60% tok   │ • ~30% tok   │ • ~10% tok               │
      └──────────────┴──────────────┴──────────────────────────┘

    Routing Strategies:
      • Threshold:  Fixed complexity thresholds
      • Budget:     Allocate limited HRM slots
      • Adaptive:   Learn from task performance

    Quick Start:
      >>> from shallowseek.cognition import create_cognitive_model
      >>> model = create_cognitive_model(d_model=512)
      >>> output, stats = model(x, return_routing_stats=True)

    For mobile:
      >>> model = create_cognitive_model(
      ...     d_model=512,
      ...     mobile_optimized=True,
      ... )

    For o1-style reasoning:
      >>> from shallowseek.cognition import HRMConfig
      >>> model = create_cognitive_model(
      ...     d_model=1024,
      ...     hrm_config=HRMConfig.o1_preset(1024),
      ... )
    """
    print(summary)


# ============================================================================
# Presets
# ============================================================================

def create_mobile_cognitive_model(d_model: int = 512) -> CognitiveModel:
    """Shortcut for mobile-optimized model."""
    return create_cognitive_model(
        d_model=d_model,
        mobile_optimized=True,
        routing_strategy='budget',  # Strict budget on mobile
    )


def create_server_cognitive_model(d_model: int = 1024) -> CognitiveModel:
    """Shortcut for server-optimized model."""
    return create_cognitive_model(
        d_model=d_model,
        rcl_config=RCLConfig.balanced_preset(d_model),
        slm_config=SLMConfig.server_preset(d_model),
        hrm_config=HRMConfig.balanced_preset(d_model),
        routing_strategy='adaptive',  # Learn routing
    )


def create_o1_cognitive_model(d_model: int = 1024) -> CognitiveModel:
    """Shortcut for o1-style reasoning model."""
    return create_cognitive_model(
        d_model=d_model,
        rcl_layers=2,  # Fewer RCL
        slm_layers=4,
        hrm_layers=6,  # More HRM
        hrm_config=HRMConfig.o1_preset(d_model),
        routing_strategy='budget',
        routing_config=RoutingConfig.quality_preset(),
    )


# Add to __all__
__all__ += [
    'create_mobile_cognitive_model',
    'create_server_cognitive_model',
    'create_o1_cognitive_model',
    'print_cognitive_summary',
]
