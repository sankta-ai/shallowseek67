"""
RCL - Reactive Cognition Layer
================================

Fast-path processing for simple tokens that don't require deep reasoning.

Characteristics:
- No recursion (max_depth=1)
- Minimal compute (1× base cost)
- High throughput
- Handles ~60-70% of tokens in typical workloads

Use Cases:
- Syntactic processing (grammar, punctuation)
- Common words and patterns
- Continuation of established context
- Low-complexity predictions

Design Philosophy:
    "Not every token needs deep thought"

RCL is optimized for speed and efficiency, sacrificing reasoning
depth for throughput. It's the "System 1" of ShallowSeek.

References:
- Dual Process Theory (Kahneman): Fast vs Slow thinking
- Mixture of Depths: arXiv:2404.02258
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, List


# ============================================================================
# RCL Configuration
# ============================================================================

class RCLConfig:
    """Configuration for RCL layers."""

    def __init__(
        self,
        d_model: int = 512,
        n_streams: int = 4,
        d_state: int = 12,  # Smaller state for RCL
        expand_factor: int = 2,
        n_layers: int = 4,
        # RCL-specific
        use_lightweight_mhc: bool = True,  # Static mHC only
        use_tsep: bool = True,  # TSEP essential for mobile
        dropout: float = 0.0,
        # Sparsity (aggressive for RCL)
        state_sparsity: float = 0.5,  # 50% sparse state
        param_sparsity: float = 0.6,  # 60% sparse params
        active_ratio: float = 0.3,  # Only 30% params active per token
    ):
        self.d_model = d_model
        self.n_streams = n_streams
        self.d_state = d_state
        self.expand_factor = expand_factor
        self.n_layers = n_layers

        self.use_lightweight_mhc = use_lightweight_mhc
        self.use_tsep = use_tsep
        self.dropout = dropout

        self.state_sparsity = state_sparsity
        self.param_sparsity = param_sparsity
        self.active_ratio = active_ratio

    def to_dict(self) -> Dict:
        return self.__dict__.copy()

    @classmethod
    def from_dict(cls, config_dict: Dict):
        return cls(**config_dict)

    @classmethod
    def mobile_preset(cls, d_model: int = 512):
        """Ultra-fast preset for mobile."""
        return cls(
            d_model=d_model,
            n_streams=4,
            d_state=12,
            expand_factor=2,
            n_layers=4,
            state_sparsity=0.6,
            active_ratio=0.25,  # Only 25% active
        )

    @classmethod
    def balanced_preset(cls, d_model: int = 512):
        """Balanced speed/quality."""
        return cls(
            d_model=d_model,
            n_streams=4,
            d_state=16,
            expand_factor=2,
            n_layers=4,
            state_sparsity=0.5,
            active_ratio=0.3,
        )


# ============================================================================
# RCL Block
# ============================================================================

class RCLBlock(nn.Module):
    """
    Single RCL processing block.

    Composition:
        Mamba2 (lightweight) + mHC (static) + No Recursion

    This is a thin wrapper that enforces RCL constraints.
    """

    def __init__(
        self,
        base_block: nn.Module,
        active_ratio: float = 0.3,
    ):
        """
        Args:
            base_block: Pre-configured ShallowSeek block (from core)
            active_ratio: Fraction of parameters to activate (Turbo Sparse)
        """
        super().__init__()
        self.block = base_block
        self.active_ratio = active_ratio

        # Ensure RCL constraints
        self._enforce_rcl_constraints()

    def _enforce_rcl_constraints(self):
        """
        Enforce RCL constraints on the block:
        - Max depth = 1 (no recursion)
        - No TTT
        - Set active ratio for sparsity
        """
        # Disable recursion
        if hasattr(self.block, 'max_depth'):
            self.block.max_depth = 1

        # Disable TTT if present
        if hasattr(self.block, 'enable_ttt'):
            self.block.enable_ttt = False

        # Set active ratio (Turbo Sparse)
        if hasattr(self.block, 'set_active_ratio'):
            self.block.set_active_ratio(self.active_ratio)

    def forward(
        self,
        x: torch.Tensor,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Fast forward pass (no recursion).

        Args:
            x: Input tensor
            **kwargs: Additional arguments

        Returns:
            output: Processed output
            state: Optional state (if caching)
        """
        # Force depth=0 (no recursion)
        if 'depth' in kwargs:
            kwargs['depth'] = 0

        output = self.block(x, **kwargs)

        # Handle tuple output
        if isinstance(output, tuple):
            return output[:2]  # (output, state)
        return output, None


# ============================================================================
# RCL Stack
# ============================================================================

class RCLStack(nn.Module):
    """
    Stack of RCL layers for fast processing.

    This is the "fast path" of ShallowSeek's cognitive hierarchy.

    Architecture:
        Input
          ↓
        RCL Layer 1
          ↓
        RCL Layer 2
          ↓
        ...
          ↓
        RCL Layer N
          ↓
        Output
    """

    def __init__(
        self,
        layers: List[nn.Module],
        d_model: int,
        use_cache: bool = True,
    ):
        """
        Args:
            layers: List of RCL blocks
            d_model: Model dimension
            use_cache: Enable state caching for efficiency
        """
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.d_model = d_model
        self.use_cache = use_cache
        self.n_layers = len(layers)

        # Performance tracking
        self.register_buffer('total_tokens_processed', torch.tensor(0, dtype=torch.long))
        self.register_buffer('total_forward_calls', torch.tensor(0, dtype=torch.long))

    def forward(
        self,
        x: torch.Tensor,
        cache: Optional[List[torch.Tensor]] = None,
        return_cache: bool = False,
        return_stats: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List], Optional[Dict]]:
        """
        Forward through RCL stack.

        Args:
            x: Input [batch, seq_len, d_model] or [n_streams, batch, seq_len, d_model]
            cache: Optional list of cached states (one per layer)
            return_cache: Return updated cache
            return_stats: Return performance statistics

        Returns:
            output: Processed output
            cache: Optional updated cache
            stats: Optional statistics
        """
        # Initialize cache if needed
        if cache is None and self.use_cache:
            cache = [None] * self.n_layers

        # Track stats
        if x.dim() == 4:
            batch_size, seq_len = x.shape[1], x.shape[2]
        else:
            batch_size, seq_len = x.shape[0], x.shape[1]

        if self.training:
            self.total_tokens_processed += batch_size * seq_len
            self.total_forward_calls += 1

        # Forward through layers
        new_cache = []
        for i, layer in enumerate(self.layers):
            layer_cache = cache[i] if cache is not None else None

            x, state = layer(
                x,
                state=layer_cache,
                use_cache=self.use_cache,
            )

            if return_cache and state is not None:
                new_cache.append(state)

        # Statistics
        stats = None
        if return_stats:
            stats = {
                'n_layers': self.n_layers,
                'tokens_processed': batch_size * seq_len,
                'avg_tokens_per_call': (
                    self.total_tokens_processed.float() / self.total_forward_calls
                ).item() if self.total_forward_calls > 0 else 0,
            }

        # Return
        final_cache = new_cache if return_cache else None
        return x, final_cache, stats

    def reset_cache(self):
        """Reset all layer caches."""
        # Cache is managed externally, this is a no-op
        pass

    def get_stats(self) -> Dict[str, float]:
        """Get performance statistics."""
        return {
            'total_tokens_processed': self.total_tokens_processed.item(),
            'total_forward_calls': self.total_forward_calls.item(),
            'avg_tokens_per_call': (
                self.total_tokens_processed.float() / self.total_forward_calls
            ).item() if self.total_forward_calls > 0 else 0,
        }


# ============================================================================
# RCL with Skip Connections
# ============================================================================

class RCLWithSkip(nn.Module):
    """
    RCL with learnable skip connections for very simple tokens.

    Some tokens are so simple they don't even need RCL processing.
    This module learns to skip them entirely.

    Skip Logic:
        confidence > threshold → skip RCL, use residual
        confidence ≤ threshold → process through RCL
    """

    def __init__(
        self,
        rcl_stack: RCLStack,
        d_model: int,
        skip_threshold: float = 0.9,
        learnable: bool = True,
    ):
        """
        Args:
            rcl_stack: RCL processing stack
            d_model: Model dimension
            skip_threshold: Confidence threshold for skipping
            learnable: Whether threshold is learnable
        """
        super().__init__()
        self.rcl_stack = rcl_stack
        self.d_model = d_model

        # Skip decision network
        self.skip_predictor = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.ReLU(),
            nn.Linear(d_model // 4, 1),
            nn.Sigmoid(),
        )

        # Threshold
        if learnable:
            self.skip_threshold = nn.Parameter(torch.tensor(skip_threshold))
        else:
            self.register_buffer('skip_threshold', torch.tensor(skip_threshold))

        # Statistics
        self.register_buffer('total_tokens', torch.tensor(0, dtype=torch.long))
        self.register_buffer('skipped_tokens', torch.tensor(0, dtype=torch.long))

    def forward(
        self,
        x: torch.Tensor,
        return_stats: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        """
        Forward with skip logic.

        Args:
            x: Input tensor
            return_stats: Return skip statistics

        Returns:
            output: Processed output
            stats: Optional skip statistics
        """
        # Predict skip confidence
        if x.dim() == 4:
            x_for_pred = x.mean(dim=0)  # Average over streams
        else:
            x_for_pred = x

        skip_confidence = self.skip_predictor(x_for_pred).squeeze(-1)  # [batch, seq_len]
        should_skip = skip_confidence > self.skip_threshold

        # Update stats
        if self.training:
            total = should_skip.numel()
            skipped = should_skip.sum()
            self.total_tokens += total
            self.skipped_tokens += skipped

        # Process
        if should_skip.all():
            # All tokens skip - just return input (residual)
            output = x
        elif (~should_skip).all():
            # All tokens process - go through RCL
            output, _, _ = self.rcl_stack(x)
        else:
            # Mixed - need to process separately
            # For simplicity, process all and blend
            rcl_output, _, _ = self.rcl_stack(x)

            # Blend based on skip decision
            if x.dim() == 4:
                skip_mask = should_skip.unsqueeze(0).unsqueeze(-1)  # [1, batch, seq, 1]
            else:
                skip_mask = should_skip.unsqueeze(-1)  # [batch, seq, 1]

            output = torch.where(skip_mask, x, rcl_output)

        # Stats
        stats = None
        if return_stats:
            stats = {
                'skip_ratio': should_skip.float().mean().item(),
                'cumulative_skip_ratio': (
                    self.skipped_tokens.float() / self.total_tokens
                ).item() if self.total_tokens > 0 else 0,
                'avg_confidence': skip_confidence.mean().item(),
            }

        return output, stats


# ============================================================================
# Factory Functions
# ============================================================================

def create_rcl_block(
    d_model: int = 512,
    n_streams: int = 4,
    config: Optional[RCLConfig] = None,
) -> RCLBlock:
    """
    Create a single RCL block.

    Args:
        d_model: Model dimension
        n_streams: Number of streams
        config: Optional RCL configuration

    Returns:
        RCLBlock
    """
    from shallowseek.core import create_shallowseek_block, ShallowSeekConfig

    # Get config
    if config is None:
        config = RCLConfig.balanced_preset(d_model)

    # Create base ShallowSeek block with RCL preset
    base_config = ShallowSeekConfig.rcl_preset(d_model)
    base_config.n_streams = config.n_streams
    base_config.d_state = config.d_state
    base_config.expand_factor = config.expand_factor
    base_config.use_tsep = config.use_tsep
    base_config.state_sparsity = config.state_sparsity
    base_config.dropout = config.dropout

    base_block = create_shallowseek_block(config=base_config)

    # Wrap in RCLBlock
    return RCLBlock(
        base_block=base_block,
        active_ratio=config.active_ratio,
    )


def create_rcl_stack(
    d_model: int = 512,
    n_streams: int = 4,
    n_layers: int = 4,
    config: Optional[RCLConfig] = None,
    use_skip: bool = False,
) -> nn.Module:
    """
    Create RCL processing stack.

    Args:
        d_model: Model dimension
        n_streams: Number of streams
        n_layers: Number of RCL layers
        config: Optional RCL configuration
        use_skip: Add skip connections

    Returns:
        RCLStack or RCLWithSkip
    """
    # Get config
    if config is None:
        config = RCLConfig.balanced_preset(d_model)
        config.n_layers = n_layers

    # Create layers
    layers = [
        create_rcl_block(d_model, n_streams, config)
        for _ in range(config.n_layers)
    ]

    # Create stack
    stack = RCLStack(layers=layers, d_model=d_model, use_cache=True)

    # Optionally wrap with skip
    if use_skip:
        return RCLWithSkip(
            rcl_stack=stack,
            d_model=d_model,
            skip_threshold=0.9,
            learnable=True,
        )

    return stack


# ============================================================================
# Performance Utilities
# ============================================================================

def estimate_rcl_throughput(
    config: RCLConfig,
    batch_size: int = 1,
    seq_len: int = 2048,
) -> Dict[str, float]:
    """
    Estimate RCL throughput.

    Args:
        config: RCL configuration
        batch_size: Batch size
        seq_len: Sequence length

    Returns:
        Throughput estimates
    """
    # Base FLOPs per token (Mamba2 is ~6 * d_model^2 * expand_factor)
    d_inner = config.d_model * config.expand_factor
    flops_per_token = 6 * config.d_model * d_inner

    # Apply sparsity reduction
    flops_per_token *= (1 - config.param_sparsity)
    flops_per_token *= config.active_ratio  # Turbo Sparse

    # Total FLOPs
    total_tokens = batch_size * seq_len * config.n_layers
    total_flops = flops_per_token * total_tokens

    return {
        'flops_per_token': flops_per_token,
        'total_flops': total_flops,
        'total_gflops': total_flops / 1e9,
        'relative_to_dense_mamba': config.active_ratio * (1 - config.param_sparsity),
    }


def benchmark_rcl_latency(
    model: nn.Module,
    batch_size: int = 1,
    seq_len: int = 128,
    n_runs: int = 100,
    device: str = 'cpu',
) -> Dict[str, float]:
    """
    Benchmark RCL latency.

    Args:
        model: RCL model
        batch_size: Batch size
        seq_len: Sequence length
        n_runs: Number of benchmark runs
        device: Device to run on

    Returns:
        Latency statistics (ms)
    """
    import time

    model = model.to(device).eval()

    # Dummy input
    if hasattr(model, 'd_model'):
        d_model = model.d_model
    else:
        d_model = 512

    x = torch.randn(batch_size, seq_len, d_model, device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model(x)

    # Benchmark
    latencies = []
    with torch.no_grad():
        for _ in range(n_runs):
            if device == 'cuda':
                torch.cuda.synchronize()

            start = time.perf_counter()
            _ = model(x)

            if device == 'cuda':
                torch.cuda.synchronize()

            end = time.perf_counter()
            latencies.append((end - start) * 1000)  # Convert to ms

    latencies = torch.tensor(latencies)

    return {
        'mean_ms': latencies.mean().item(),
        'std_ms': latencies.std().item(),
        'min_ms': latencies.min().item(),
        'max_ms': latencies.max().item(),
        'p50_ms': latencies.median().item(),
        'p95_ms': latencies.quantile(0.95).item(),
        'p99_ms': latencies.quantile(0.99).item(),
        'tokens_per_second': (batch_size * seq_len * 1000) / latencies.mean().item(),
    }
