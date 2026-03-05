"""
ShallowSeek Core Components
===========================

Core architectural building blocks for ShallowSeek:
- Mamba-2 backbone with TSEP optimization
- mHC (Manifold-Constrained Hyper-Connections)
- RLM (Recursive Language Model)
- TTT (Test-Time Training)

This package provides the foundational components for building
a 670M parameter sparse agentic language model optimized for mobile inference.

Quick Start:
    >>> from shallowseek.core import create_shallowseek_block
    >>>
    >>> # Create a complete block (Mamba2 + mHC + RLM)
    >>> block = create_shallowseek_block(
    ...     d_model=512,
    ...     n_streams=4,
    ...     mode='SLM',
    ... )
    >>>
    >>> # Add test-time training for deep reasoning
    >>> from shallowseek.core import create_ttt_block
    >>> ttt_block = create_ttt_block(block, mode='consistency')

Architecture Stack:
    Level 0: Mamba2Block (base computation)
    Level 1: mHCWrapper (stable multi-stream)
    Level 2: RecursiveBlock (chain-of-thought)
    Level 3: TTTLoop (test-time refinement)

    Full Stack: TTT(RLM(mHC(Mamba2)))
"""

# ============================================================================
# Version Information
# ============================================================================

__version__ = '0.1.0'
__author__ = 'ShallowSeek Team'
__all__ = [
    # ========================================================================
    # Core Modules
    # ========================================================================
    'Mamba2Block',
    'mHCWrapper',
    'RecursiveBlock',
    'RLMStack',
    'TTTLoop',
    'AdaptiveTTT',
    'RLM_TTT_Block',

    # ========================================================================
    # Factory Functions (Main API)
    # ========================================================================
    'create_shallowseek_block',
    'create_hierarchical_model',
    'create_mobile_optimized_block',
    'create_ttt_block',
    'create_adaptive_ttt',
    'create_full_reasoning_block',

    # ========================================================================
    # Configurations
    # ========================================================================
    'Mamba2Config',
    'mHCConfig',
    'RLMConfig',
    'TTTConfig',
    'ShallowSeekConfig',

    # ========================================================================
    # Components (Advanced Users)
    # ========================================================================
    # Mamba2
    'S6Kernel',
    'TSEPKernel',
    'SparseLinear',
    'SpectralNormalizer',
    'EnergyTracker',

    # mHC
    'DoublyStochasticMatrix',
    'NonNegativeMatrix',
    'SinkhornKnopp',

    # RLM
    'RecursionGate',
    'AdaptiveDepthController',

    # TTT
    'SelfConsistencyLoss',
    'MaskedReconstructionLoss',
    'EnergyMinimizationLoss',

    # ========================================================================
    # Utilities
    # ========================================================================
    'verify_doubly_stochastic',
    'get_model_stats',
    'estimate_memory_footprint',
    'estimate_compute_budget',
    'print_architecture_summary',
]


# ============================================================================
# Imports
# ============================================================================

import torch
import torch.nn as nn
from typing import Optional, Literal, Dict, List, Tuple

# Core components - Mamba2
from .mamba2 import (
    Mamba2Block,
    Mamba2Config,
    S6Kernel,
    TSEPKernel,
    SparseLinear,
    SpectralNormalizer,
    EnergyTracker,
    SparseMaskGenerator,
    create_mamba2_block,
)

# Core components - mHC
from .mhc import (
    mHCWrapper,
    mHCConfig,
    DoublyStochasticMatrix,
    NonNegativeMatrix,
    SinkhornKnopp,
    create_mhc_layer,
    verify_doubly_stochastic,
)

# Core components - RLM
from .rlm import (
    RecursiveBlock,
    RLMStack,
    RLMConfig,
    RecursionGate,
    AdaptiveDepthController,
    create_rlm_block,
    create_hierarchical_stack,
)

# Core components - TTT
from .ttt import (
    TTTLoop,
    AdaptiveTTT,
    RLM_TTT_Block,
    TTTConfig,
    SelfConsistencyLoss,
    MaskedReconstructionLoss,
    EnergyMinimizationLoss,
    create_ttt_block,
    create_adaptive_ttt,
)


# ============================================================================
# High-Level Configuration
# ============================================================================

class ShallowSeekConfig:
    """
    Complete configuration for ShallowSeek block.

    Combines Mamba2, mHC, RLM, and TTT configurations.
    """

    def __init__(
        self,
        # ====================================================================
        # Model Architecture
        # ====================================================================
        d_model: int = 512,
        n_streams: int = 4,
        d_state: int = 16,

        # ====================================================================
        # Mamba2 Settings
        # ====================================================================
        expand_factor: int = 2,
        d_conv: int = 4,
        use_tsep: bool = True,
        use_sparse: bool = True,
        alpha_residual: float = 0.1,
        spectral_norm: bool = True,
        state_sparsity: float = 0.4,

        # ====================================================================
        # mHC Settings
        # ====================================================================
        use_dynamic: bool = True,
        sinkhorn_iters: int = 20,
        mhc_alpha_init: float = 0.01,

        # ====================================================================
        # RLM Settings
        # ====================================================================
        max_depth: int = 2,
        confidence_threshold: float = 0.5,
        enable_checkpointing: bool = True,

        # ====================================================================
        # TTT Settings (optional)
        # ====================================================================
        enable_ttt: bool = False,
        ttt_mode: Literal['consistency', 'reconstruction', 'energy'] = 'consistency',
        ttt_steps: int = 5,
        ttt_learning_rate: float = 1e-4,
        ttt_adaptive: bool = False,
        ttt_min_steps: int = 1,
        ttt_max_steps: int = 10,

        # ====================================================================
        # Optimization
        # ====================================================================
        dropout: float = 0.0,
        mobile_optimized: bool = True,
    ):
        # Architecture
        self.d_model = d_model
        self.n_streams = n_streams
        self.d_state = d_state

        # Mamba2
        self.expand_factor = expand_factor
        self.d_conv = d_conv
        self.use_tsep = use_tsep
        self.use_sparse = use_sparse
        self.alpha_residual = alpha_residual
        self.spectral_norm = spectral_norm
        self.state_sparsity = state_sparsity

        # mHC
        self.use_dynamic = use_dynamic
        self.sinkhorn_iters = sinkhorn_iters
        self.mhc_alpha_init = mhc_alpha_init

        # RLM
        self.max_depth = max_depth
        self.confidence_threshold = confidence_threshold
        self.enable_checkpointing = enable_checkpointing

        # TTT
        self.enable_ttt = enable_ttt
        self.ttt_mode = ttt_mode
        self.ttt_steps = ttt_steps
        self.ttt_learning_rate = ttt_learning_rate
        self.ttt_adaptive = ttt_adaptive
        self.ttt_min_steps = ttt_min_steps
        self.ttt_max_steps = ttt_max_steps

        # Optimization
        self.dropout = dropout
        self.mobile_optimized = mobile_optimized

    def to_dict(self) -> Dict:
        """Convert config to dictionary."""
        return self.__dict__.copy()

    @classmethod
    def from_dict(cls, config_dict: Dict):
        """Create config from dictionary."""
        return cls(**config_dict)

    # ========================================================================
    # Presets
    # ========================================================================

    @classmethod
    def mobile_preset(cls, d_model: int = 512):
        """Preset for mobile deployment (fast, efficient)."""
        return cls(
            d_model=d_model,
            n_streams=4,
            d_state=16,
            expand_factor=2,
            use_tsep=True,
            use_sparse=True,
            use_dynamic=False,  # Static only
            sinkhorn_iters=10,
            max_depth=2,
            enable_ttt=False,  # No TTT on mobile by default
            dropout=0.0,
            mobile_optimized=True,
        )

    @classmethod
    def server_preset(cls, d_model: int = 2048):
        """Preset for server deployment (quality, deep reasoning)."""
        return cls(
            d_model=d_model,
            n_streams=4,
            d_state=32,
            expand_factor=4,
            use_tsep=False,
            use_sparse=False,
            use_dynamic=True,
            sinkhorn_iters=20,
            max_depth=3,
            enable_ttt=True,  # Enable TTT for server
            ttt_adaptive=True,
            ttt_max_steps=10,
            dropout=0.1,
            mobile_optimized=False,
        )

    @classmethod
    def rcl_preset(cls, d_model: int = 512):
        """Preset for RCL (Reactive) layers - fast path."""
        config = cls.mobile_preset(d_model)
        config.max_depth = 1
        config.confidence_threshold = 1.0
        config.enable_ttt = False
        return config

    @classmethod
    def slm_preset(cls, d_model: int = 512):
        """Preset for SLM (Strategic) layers - balanced."""
        config = cls.mobile_preset(d_model)
        config.max_depth = 2
        config.confidence_threshold = 0.6
        config.enable_ttt = False  # TTT optional
        return config

    @classmethod
    def hrm_preset(cls, d_model: int = 512):
        """Preset for HRM (High Reasoning) layers - deep thinking."""
        config = cls.mobile_preset(d_model)
        config.max_depth = 3
        config.confidence_threshold = 0.3
        config.d_state = 24
        config.enable_ttt = True  # Enable TTT for deep reasoning
        config.ttt_adaptive = True
        config.ttt_min_steps = 3
        config.ttt_max_steps = 10
        return config

    @classmethod
    def o1_mode_preset(cls, d_model: int = 1024):
        """Preset mimicking o1-style reasoning (RLM + TTT)."""
        return cls(
            d_model=d_model,
            n_streams=4,
            d_state=32,
            expand_factor=3,
            use_tsep=True,
            use_sparse=True,
            max_depth=4,  # Deep recursion
            confidence_threshold=0.2,
            enable_ttt=True,
            ttt_adaptive=True,
            ttt_mode='consistency',
            ttt_min_steps=5,
            ttt_max_steps=15,  # Up to 15 refinement steps
            mobile_optimized=False,
        )


# ============================================================================
# Factory Functions
# ============================================================================

def create_shallowseek_block(
    d_model: int = 512,
    n_streams: int = 4,
    mode: Literal['RCL', 'SLM', 'HRM'] = 'SLM',
    mobile_optimized: bool = True,
    enable_ttt: bool = False,
    config: Optional[ShallowSeekConfig] = None,
) -> nn.Module:
    """
    Create a complete ShallowSeek block.

    Returns either:
    - RecursiveBlock (if enable_ttt=False)
    - RLM_TTT_Block (if enable_ttt=True)

    Args:
        d_model: Model dimension
        n_streams: Number of parallel residual streams
        mode: Cognitive mode ('RCL', 'SLM', 'HRM')
        mobile_optimized: Use mobile-friendly settings
        enable_ttt: Add test-time training layer
        config: Optional explicit configuration

    Returns:
        RecursiveBlock or RLM_TTT_Block

    Examples:
        >>> # Basic SLM block
        >>> block = create_shallowseek_block(d_model=512, mode='SLM')
        >>>
        >>> # HRM with TTT (deep reasoning)
        >>> block = create_shallowseek_block(
        ...     d_model=512,
        ...     mode='HRM',
        ...     enable_ttt=True
        ... )
    """
    # Get configuration
    if config is None:
        if mode == 'RCL':
            config = ShallowSeekConfig.rcl_preset(d_model)
        elif mode == 'SLM':
            config = ShallowSeekConfig.slm_preset(d_model)
        elif mode == 'HRM':
            config = ShallowSeekConfig.hrm_preset(d_model)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        if not mobile_optimized:
            config.mobile_optimized = False
            config.use_dynamic = True
            config.sinkhorn_iters = 20

        if enable_ttt:
            config.enable_ttt = True

    # Step 1: Create Mamba2 block
    mamba2 = Mamba2Block(
        d_model=config.d_model,
        d_state=config.d_state,
        d_conv=config.d_conv,
        expand_factor=config.expand_factor,
        use_tsep=config.use_tsep,
        use_sparse=config.use_sparse,
        alpha_residual=config.alpha_residual,
        spectral_norm=config.spectral_norm,
        state_sparsity=config.state_sparsity,
        dropout=config.dropout,
    )

    # Step 2: Wrap with mHC
    mhc_block = mHCWrapper(
        layer_fn=mamba2,
        n_streams=config.n_streams,
        d_model=config.d_model,
        use_dynamic=config.use_dynamic,
        sinkhorn_iters=config.sinkhorn_iters,
        alpha_init=config.mhc_alpha_init,
        dropout=config.dropout,
    )

    # Step 3: Wrap with RLM
    rlm_block = RecursiveBlock(
        block=mhc_block,
        max_depth=config.max_depth,
        confidence_threshold=config.confidence_threshold,
        enable_checkpointing=config.enable_checkpointing,
        track_trajectory=False,
    )

    # Step 4: Optionally wrap with TTT
    if config.enable_ttt:
        if config.ttt_adaptive:
            ttt_loop = create_adaptive_ttt(
                model=rlm_block,
                mode=config.ttt_mode,
                min_steps=config.ttt_min_steps,
                max_steps=config.ttt_max_steps,
            )
            # Wrap in RLM_TTT_Block
            return RLM_TTT_Block(
                rlm_block=rlm_block,
                ttt_loop=ttt_loop.ttt_loop,  # Extract base TTT
                enable_ttt=True,
            )
        else:
            ttt_loop = create_ttt_block(
                model=rlm_block,
                mode=config.ttt_mode,
                n_steps=config.ttt_steps,
                learning_rate=config.ttt_learning_rate,
            )
            return RLM_TTT_Block(
                rlm_block=rlm_block,
                ttt_loop=ttt_loop,
                enable_ttt=True,
            )

    return rlm_block


def create_mobile_optimized_block(
    d_model: int = 512,
    mode: Literal['RCL', 'SLM', 'HRM'] = 'SLM',
) -> RecursiveBlock:
    """
    Shortcut for mobile-optimized blocks (no TTT).

    Args:
        d_model: Model dimension
        mode: Cognitive mode

    Returns:
        Mobile-optimized RecursiveBlock
    """
    return create_shallowseek_block(
        d_model=d_model,
        mode=mode,
        mobile_optimized=True,
        enable_ttt=False,
    )


def create_full_reasoning_block(
    d_model: int = 512,
    mode: Literal['SLM', 'HRM'] = 'HRM',
    ttt_mode: Literal['consistency', 'reconstruction', 'energy'] = 'consistency',
) -> RLM_TTT_Block:
    """
    Create block with full reasoning capabilities (RLM + TTT).

    This is the "o1-style" reasoning mode.

    Args:
        d_model: Model dimension
        mode: Base mode ('SLM' or 'HRM')
        ttt_mode: TTT auxiliary loss type

    Returns:
        RLM_TTT_Block with deep reasoning

    Example:
        >>> # Create o1-style reasoning block
        >>> block = create_full_reasoning_block(
        ...     d_model=1024,
        ...     mode='HRM',
        ...     ttt_mode='consistency',
        ... )
    """
    return create_shallowseek_block(
        d_model=d_model,
        mode=mode,
        enable_ttt=True,
        mobile_optimized=False,
        config=None,
    )


def create_hierarchical_model(
    d_model: int = 512,
    n_streams: int = 4,
    rcl_layers: int = 4,
    slm_layers: int = 4,
    hrm_layers: int = 4,
    mobile_optimized: bool = True,
    enable_ttt_on_hrm: bool = False,
) -> RLMStack:
    """
    Create a complete hierarchical ShallowSeek model.

    Stack structure:
    - RCL layers (fast, no recursion)
    - SLM layers (medium, moderate recursion)
    - HRM layers (slow, deep recursion + optional TTT)

    Args:
        d_model: Model dimension
        n_streams: Number of streams
        rcl_layers: Number of RCL layers
        slm_layers: Number of SLM layers
        hrm_layers: Number of HRM layers
        mobile_optimized: Use mobile settings
        enable_ttt_on_hrm: Add TTT to HRM layers only

    Returns:
        RLMStack with hierarchical configuration

    Example:
        >>> # 12-layer model (4+4+4) with TTT on HRM
        >>> model = create_hierarchical_model(
        ...     d_model=512,
        ...     rcl_layers=4,
        ...     slm_layers=4,
        ...     hrm_layers=4,
        ...     enable_ttt_on_hrm=True,
        ... )
    """
    blocks = []

    # RCL layers (fast)
    for _ in range(rcl_layers):
        block = create_shallowseek_block(
            d_model=d_model,
            n_streams=n_streams,
            mode='RCL',
            mobile_optimized=mobile_optimized,
            enable_ttt=False,
        )
        blocks.append(block)

    # SLM layers (medium)
    for _ in range(slm_layers):
        block = create_shallowseek_block(
            d_model=d_model,
            n_streams=n_streams,
            mode='SLM',
            mobile_optimized=mobile_optimized,
            enable_ttt=False,
        )
        blocks.append(block)

    # HRM layers (deep reasoning)
    for _ in range(hrm_layers):
        block = create_shallowseek_block(
            d_model=d_model,
            n_streams=n_streams,
            mode='HRM',
            mobile_optimized=mobile_optimized,
            enable_ttt=enable_ttt_on_hrm,
        )
        blocks.append(block)

    # Create stack
    depths = [1] * rcl_layers + [2] * slm_layers + [3] * hrm_layers
    layer_types = ['RCL'] * rcl_layers + ['SLM'] * slm_layers + ['HRM'] * hrm_layers

    return RLMStack(
        blocks=blocks,
        depths=depths,
        layer_types=layer_types,
    )


# ============================================================================
# Utility Functions
# ============================================================================

def get_model_stats(model: nn.Module) -> Dict:
    """
    Get comprehensive statistics about a ShallowSeek model.

    Args:
        model: ShallowSeek model or component

    Returns:
        Dictionary with model statistics
    """
    stats = {
        'total_params': sum(p.numel() for p in model.parameters()),
        'trainable_params': sum(p.numel() for p in model.parameters() if p.requires_grad),
    }

    # RLMStack specific
    if isinstance(model, RLMStack):
        stats['num_layers'] = model.num_layers
        stats['layer_types'] = model.layer_types
        stats['compute_budget'] = model.get_compute_budget()

    # RecursiveBlock specific
    if isinstance(model, RecursiveBlock):
        stats['recursion_stats'] = model.get_recursion_stats()

    # TTT specific
    if isinstance(model, (TTTLoop, RLM_TTT_Block)):
        stats['ttt_enabled'] = True
        if hasattr(model, 'n_steps'):
            stats['ttt_steps'] = model.n_steps

    return stats


def estimate_memory_footprint(
    config: ShallowSeekConfig,
    batch_size: int = 1,
    seq_len: int = 2048,
) -> Dict[str, float]:
    """
    Estimate memory footprint for a given configuration.

    Args:
        config: ShallowSeek configuration
        batch_size: Batch size
        seq_len: Sequence length

    Returns:
        Memory estimates (in MB)
    """
    d_inner = config.d_model * config.expand_factor

    # Parameters per layer
    params_per_layer = (
        config.d_model * d_inner * 2 +  # in_proj
        d_inner * config.d_model +      # out_proj
        config.d_state ** 2 +            # A
        config.d_state * 2 +             # B, C
        config.d_model +                 # D
        config.n_streams ** 2 * 3        # mHC
    )

    if config.use_sparse:
        params_per_layer *= 0.5

    # Activations per token
    activation_per_token = (
        config.n_streams * config.d_model +
        d_inner +
        config.d_state * config.d_model
    )

    # Convert to MB
    param_mb = params_per_layer * 4 / (1024 ** 2)
    activation_mb = activation_per_token * batch_size * seq_len * 4 / (1024 ** 2)

    # TTT overhead
    ttt_mb = 0.0
    if config.enable_ttt:
        ttt_mb = param_mb * config.ttt_max_steps * 0.1  # Gradient buffers

    return {
        'params_mb': param_mb,
        'activations_mb': activation_mb,
        'ttt_overhead_mb': ttt_mb,
        'total_mb': param_mb + activation_mb + ttt_mb,
    }


def estimate_compute_budget(
    config: ShallowSeekConfig,
    num_layers: int = 12,
) -> Dict[str, float]:
    """
    Estimate compute budget (FLOPs multiplier).

    Args:
        config: ShallowSeek configuration
        num_layers: Number of layers

    Returns:
        Compute estimates
    """
    # Base compute
    base_flops = 1.0

    # RLM multiplier
    rlm_mult = config.max_depth

    # TTT multiplier
    ttt_mult = 1.0
    if config.enable_ttt:
        if config.ttt_adaptive:
            ttt_mult = (config.ttt_min_steps + config.ttt_max_steps) / 2
        else:
            ttt_mult = config.ttt_steps

    # Total
    total_mult = base_flops * rlm_mult * ttt_mult * num_layers

    return {
        'base_flops': base_flops,
        'rlm_multiplier': rlm_mult,
        'ttt_multiplier': ttt_mult,
        'total_multiplier': total_mult,
        'approx_relative_to_transformer': total_mult * 0.5,  # Mamba is ~2x faster
    }


def print_architecture_summary():
    """Print ShallowSeek architecture summary."""
    summary = """
    ╔═══════════════════════════════════════════════════════════════╗
    ║          ShallowSeek Architecture Summary                     ║
    ╚═══════════════════════════════════════════════════════════════╝

    Core Stack (Bottom → Top):
      Layer 0: Mamba2Block      → State space backbone (linear time)
      Layer 1: mHCWrapper        → Manifold-constrained connections
      Layer 2: RecursiveBlock    → Chain-of-thought reasoning
      Layer 3: TTTLoop (opt)     → Test-time refinement

    Cognitive Hierarchy:
      RCL (Reactive)    → depth=1, no TTT  → 1× compute
      SLM (Strategic)   → depth=2, no TTT  → 2× compute
      HRM (High Reason) → depth=3, +TTT    → 3-30× compute

    Key Innovations:
      ✓ No attention (linear complexity)
      ✓ Stable gradients (spectral + mHC)
      ✓ Turbo Sparse (30-70% active params)
      ✓ TSEP (mobile-optimized state evolution)
      ✓ TTT (adaptive test-time compute)

    Quick Start:
      # Basic block
      >>> from shallowseek.core import create_shallowseek_block
      >>> block = create_shallowseek_block(d_model=512, mode='SLM')

      # Full reasoning (RLM + TTT)
      >>> from shallowseek.core import create_full_reasoning_block
      >>> block = create_full_reasoning_block(d_model=512, mode='HRM')

      # Complete model
      >>> from shallowseek.core import create_hierarchical_model
      >>> model = create_hierarchical_model(d_model=512)

    For detailed docs: https://github.com/shallowseek/shallowseek
    """
    print(summary)


# ============================================================================
# Version Check
# ============================================================================

def check_dependencies():
    """Check required dependencies."""
    try:
        import torch
        assert torch.__version__ >= '2.0.0', "PyTorch >= 2.0.0 required"
    except ImportError:
        raise ImportError("PyTorch not found. Install: pip install torch>=2.0.0")

    return True


# Run check on import
check_dependencies()
