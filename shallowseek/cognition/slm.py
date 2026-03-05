"""
SLM - Strategic Language Module
=================================

Medium-depth processing for tokens requiring strategic reasoning.

Characteristics:
- Moderate recursion (max_depth=2, one re-entry)
- Balanced compute (2× base cost)
- Handles ~20-30% of tokens
- Uses LMCache for context retention

Use Cases:
- Multi-step reasoning (simple)
- Planning and strategy
- Disambiguation and inference
- Pattern matching across context
- Tool decision-making

Design Philosophy:
    "Most problems need thinking, not deep thinking"

SLM is the workhorse of ShallowSeek - it handles the majority
of non-trivial tasks without the overhead of HRM.

This is the "System 1.5" - deliberate but not exhaustive.

References:
- Strategic Reasoning in LLMs
- Adaptive Computation Time
- Context-dependent computation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, List, Any
import json


# ============================================================================
# SLM Configuration
# ============================================================================

class SLMConfig:
    """Configuration for SLM layers."""

    def __init__(
        self,
        d_model: int = 512,
        n_streams: int = 4,
        d_state: int = 16,  # Standard state size
        expand_factor: int = 2,
        n_layers: int = 4,
        # SLM-specific
        max_recursion_depth: int = 2,  # 1 re-entry
        use_lmcache: bool = True,  # Enable Redis caching
        cache_strategy: str = 'selective',  # 'all', 'selective', 'none'
        use_dynamic_mhc: bool = True,  # Dynamic mHC mappings
        use_tsep: bool = True,
        dropout: float = 0.0,
        # Sparsity (moderate)
        state_sparsity: float = 0.4,
        param_sparsity: float = 0.5,
        active_ratio: float = 0.5,  # 50% params active
        # Planning
        enable_planning: bool = True,
        plan_lookahead: int = 3,  # Plan 3 tokens ahead
    ):
        self.d_model = d_model
        self.n_streams = n_streams
        self.d_state = d_state
        self.expand_factor = expand_factor
        self.n_layers = n_layers

        self.max_recursion_depth = max_recursion_depth
        self.use_lmcache = use_lmcache
        self.cache_strategy = cache_strategy
        self.use_dynamic_mhc = use_dynamic_mhc
        self.use_tsep = use_tsep
        self.dropout = dropout

        self.state_sparsity = state_sparsity
        self.param_sparsity = param_sparsity
        self.active_ratio = active_ratio

        self.enable_planning = enable_planning
        self.plan_lookahead = plan_lookahead

    def to_dict(self) -> Dict:
        return self.__dict__.copy()

    @classmethod
    def from_dict(cls, config_dict: Dict):
        return cls(**config_dict)

    @classmethod
    def mobile_preset(cls, d_model: int = 512):
        """Mobile: minimal cache, moderate compute."""
        return cls(
            d_model=d_model,
            n_streams=4,
            d_state=16,
            max_recursion_depth=2,
            use_lmcache=False,  # No Redis on mobile
            use_dynamic_mhc=False,  # Static for speed
            active_ratio=0.4,
            enable_planning=False,
        )

    @classmethod
    def balanced_preset(cls, d_model: int = 512):
        """Balanced speed/quality."""
        return cls(
            d_model=d_model,
            n_streams=4,
            d_state=16,
            max_recursion_depth=2,
            use_lmcache=True,
            cache_strategy='selective',
            active_ratio=0.5,
            enable_planning=True,
        )

    @classmethod
    def server_preset(cls, d_model: int = 512):
        """Server: full features."""
        return cls(
            d_model=d_model,
            n_streams=4,
            d_state=20,
            max_recursion_depth=2,
            use_lmcache=True,
            cache_strategy='all',
            use_dynamic_mhc=True,
            active_ratio=0.6,
            enable_planning=True,
            plan_lookahead=5,
        )


# ============================================================================
# LMCache Interface (Placeholder for Redis)
# ============================================================================

class LMCache:
    """
    LMCache interface for storing intermediate reasoning states.

    In production, this connects to Redis. For now, in-memory dict.

    Cache Structure:
        Key: "{conversation_id}:{layer_id}:{position}"
        Value: {
            'state': tensor,
            'plan': dict,
            'tool_results': list,
            'timestamp': float,
        }
    """

    def __init__(
        self,
        use_redis: bool = False,
        redis_host: str = 'localhost',
        redis_port: int = 6379,
        ttl: int = 3600,  # 1 hour TTL
    ):
        """
        Args:
            use_redis: Use Redis backend (else in-memory)
            redis_host: Redis host
            redis_port: Redis port
            ttl: Time-to-live for cache entries (seconds)
        """
        self.use_redis = use_redis
        self.ttl = ttl

        if use_redis:
            try:
                import redis
                self.client = redis.Redis(host=redis_host, port=redis_port, decode_responses=False)
                self.client.ping()
            except Exception as e:
                print(f"Warning: Redis connection failed, using in-memory cache. Error: {e}")
                self.use_redis = False
                self.cache = {}
        else:
            self.cache = {}

    def get(self, key: str) -> Optional[Dict]:
        """Retrieve cached value."""
        if self.use_redis:
            try:
                import pickle
                value = self.client.get(key)
                if value is not None:
                    return pickle.loads(value)
            except Exception as e:
                print(f"Cache get error: {e}")
        else:
            return self.cache.get(key)
        return None

    def set(self, key: str, value: Dict):
        """Store value in cache."""
        if self.use_redis:
            try:
                import pickle
                self.client.setex(key, self.ttl, pickle.dumps(value))
            except Exception as e:
                print(f"Cache set error: {e}")
        else:
            self.cache[key] = value

    def delete(self, key: str):
        """Delete cached value."""
        if self.use_redis:
            try:
                self.client.delete(key)
            except:
                pass
        else:
            self.cache.pop(key, None)

    def clear(self):
        """Clear all cache."""
        if self.use_redis:
            try:
                self.client.flushdb()
            except:
                pass
        else:
            self.cache.clear()


# ============================================================================
# Planning Module
# ============================================================================

class PlanningModule(nn.Module):
    """
    Simple planning module for strategic lookahead.

    Plans next N tokens based on current context.
    Not full tree search, just linear lookahead.
    """

    def __init__(
        self,
        d_model: int,
        lookahead: int = 3,
    ):
        """
        Args:
            d_model: Model dimension
            lookahead: Number of tokens to plan ahead
        """
        super().__init__()
        self.d_model = d_model
        self.lookahead = lookahead

        # Planning network (predicts future token representations)
        self.planner = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model * lookahead),
        )

        # Plan embedding (to condition on plan)
        self.plan_embed = nn.Linear(d_model * lookahead, d_model)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate plan and plan embedding.

        Args:
            x: Current state [batch, seq_len, d_model]

        Returns:
            plan: Future token predictions [batch, lookahead, d_model]
            plan_embed: Plan embedding [batch, 1, d_model]
        """
        batch, seq_len, d_model = x.shape

        # Use last token as planning context
        context = x[:, -1, :]  # [batch, d_model]

        # Generate plan
        plan_flat = self.planner(context)  # [batch, d_model * lookahead]
        plan = plan_flat.reshape(batch, self.lookahead, d_model)

        # Create plan embedding (to inject into processing)
        plan_embed = self.plan_embed(plan_flat).unsqueeze(1)  # [batch, 1, d_model]

        return plan, plan_embed


# ============================================================================
# SLM Block
# ============================================================================

class SLMBlock(nn.Module):
    """
    Single SLM processing block.

    Composition:
        Mamba2 + mHC (dynamic) + Moderate Recursion + Optional Planning
    """

    def __init__(
        self,
        base_block: nn.Module,
        active_ratio: float = 0.5,
        max_recursion_depth: int = 2,
        enable_planning: bool = True,
        plan_lookahead: int = 3,
    ):
        """
        Args:
            base_block: Pre-configured ShallowSeek block
            active_ratio: Turbo Sparse activation ratio
            max_recursion_depth: Max recursion (typically 2)
            enable_planning: Enable planning module
            plan_lookahead: Planning horizon
        """
        super().__init__()
        self.block = base_block
        self.active_ratio = active_ratio
        self.max_recursion_depth = max_recursion_depth
        self.enable_planning = enable_planning

        # Enforce SLM constraints
        self._enforce_slm_constraints()

        # Planning module
        if enable_planning:
            d_model = getattr(base_block, 'd_model', 512)
            self.planner = PlanningModule(d_model, plan_lookahead)
        else:
            self.planner = None

    def _enforce_slm_constraints(self):
        """Enforce SLM constraints."""
        # Set recursion depth
        if hasattr(self.block, 'max_depth'):
            self.block.max_depth = self.max_recursion_depth

        # Disable TTT (SLM doesn't use it by default)
        if hasattr(self.block, 'enable_ttt'):
            self.block.enable_ttt = False

        # Set active ratio
        if hasattr(self.block, 'set_active_ratio'):
            self.block.set_active_ratio(self.active_ratio)

    def forward(
        self,
        x: torch.Tensor,
        use_planning: bool = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Dict]]:
        """
        SLM forward with optional planning.

        Args:
            x: Input tensor
            use_planning: Generate and use plan
            **kwargs: Additional arguments

        Returns:
            output: Processed output
            state: Optional state
            plan_info: Optional planning information
        """
        plan_info = None

        # Generate plan if enabled
        if use_planning and self.planner is not None:
            # Handle stream format
            if x.dim() == 4:
                x_for_plan = x.mean(dim=0)  # Average over streams
            else:
                x_for_plan = x

            plan, plan_embed = self.planner(x_for_plan)

            # Inject plan into input
            if x.dim() == 4:
                plan_embed_expanded = plan_embed.unsqueeze(0).expand(x.shape[0], -1, -1, -1)
                x = x + plan_embed_expanded * 0.1  # Weak conditioning
            else:
                x = x + plan_embed * 0.1

            plan_info = {
                'plan': plan.detach(),
                'plan_embed': plan_embed.detach(),
            }

        # Forward through base block (with recursion)
        output = self.block(x, **kwargs)

        # Handle tuple output
        if isinstance(output, tuple):
            return output[0], output[1] if len(output) > 1 else None, plan_info
        return output, None, plan_info


# ============================================================================
# SLM Stack with LMCache
# ============================================================================

class SLMStack(nn.Module):
    """
    Stack of SLM layers with LMCache integration.

    This is the "strategic path" - handles medium-complexity tokens
    with planning and context caching.
    """

    def __init__(
        self,
        layers: List[nn.Module],
        d_model: int,
        use_lmcache: bool = True,
        cache_strategy: str = 'selective',
        lmcache_config: Optional[Dict] = None,
    ):
        """
        Args:
            layers: List of SLM blocks
            d_model: Model dimension
            use_lmcache: Enable LMCache
            cache_strategy: 'all', 'selective', 'none'
            lmcache_config: LMCache configuration
        """
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.d_model = d_model
        self.use_lmcache = use_lmcache
        self.cache_strategy = cache_strategy
        self.n_layers = len(layers)

        # LMCache
        if use_lmcache:
            lmcache_config = lmcache_config or {}
            self.lmcache = LMCache(**lmcache_config)
        else:
            self.lmcache = None

        # Statistics
        self.register_buffer('total_tokens_processed', torch.tensor(0, dtype=torch.long))
        self.register_buffer('cache_hits', torch.tensor(0, dtype=torch.long))
        self.register_buffer('cache_misses', torch.tensor(0, dtype=torch.long))

    def forward(
        self,
        x: torch.Tensor,
        conversation_id: Optional[str] = None,
        position_offset: int = 0,
        use_planning: bool = False,
        return_stats: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        """
        Forward through SLM stack with caching.

        Args:
            x: Input tensor
            conversation_id: ID for cache lookup
            position_offset: Position offset for cache keys
            use_planning: Enable planning in SLM blocks
            return_stats: Return processing statistics

        Returns:
            output: Processed output
            stats: Optional statistics
        """
        # Track stats
        if x.dim() == 4:
            batch_size, seq_len = x.shape[1], x.shape[2]
        else:
            batch_size, seq_len = x.shape[0], x.shape[1]

        if self.training:
            self.total_tokens_processed += batch_size * seq_len

        # Process through layers
        state = None
        all_plans = []

        for layer_idx, layer in enumerate(self.layers):
            # Check cache
            cache_key = None
            if self.use_lmcache and conversation_id is not None:
                cache_key = f"{conversation_id}:{layer_idx}:{position_offset}"
                cached = self.lmcache.get(cache_key)

                if cached is not None:
                    # Cache hit
                    if self.training:
                        self.cache_hits += 1

                    if self.cache_strategy == 'all':
                        # Use cached output directly
                        x = cached['output']
                        state = cached.get('state')
                        continue

            # Cache miss or selective - compute
            if self.training and self.use_lmcache:
                self.cache_misses += 1

            # Forward
            x, state, plan_info = layer(
                x,
                state=state,
                use_planning=use_planning,
            )

            if plan_info is not None:
                all_plans.append(plan_info)

            # Update cache
            if self.use_lmcache and cache_key is not None and self.cache_strategy != 'none':
                cache_value = {
                    'output': x.detach(),
                    'state': state.detach() if state is not None else None,
                }
                self.lmcache.set(cache_key, cache_value)

        # Statistics
        stats = None
        if return_stats:
            stats = {
                'n_layers': self.n_layers,
                'tokens_processed': batch_size * seq_len,
                'plans_generated': len(all_plans),
            }

            if self.use_lmcache:
                total_cache = self.cache_hits + self.cache_misses
                stats['cache_hit_rate'] = (
                    self.cache_hits.float() / total_cache
                ).item() if total_cache > 0 else 0.0
                stats['cache_hits'] = self.cache_hits.item()
                stats['cache_misses'] = self.cache_misses.item()

        return x, stats

    def clear_cache(self, conversation_id: Optional[str] = None):
        """Clear LMCache (all or specific conversation)."""
        if self.lmcache is not None:
            if conversation_id is None:
                self.lmcache.clear()
            else:
                # Clear conversation-specific keys
                # (In production Redis, use pattern matching)
                pass

    def get_stats(self) -> Dict[str, float]:
        """Get cache and performance statistics."""
        total_cache = self.cache_hits + self.cache_misses
        return {
            'total_tokens_processed': self.total_tokens_processed.item(),
            'cache_hits': self.cache_hits.item(),
            'cache_misses': self.cache_misses.item(),
            'cache_hit_rate': (
                self.cache_hits.float() / total_cache
            ).item() if total_cache > 0 else 0.0,
        }


# ============================================================================
# SLM with Fallback
# ============================================================================

class SLMWithFallback(nn.Module):
    """
    SLM with automatic fallback to RCL for simple cases.

    If SLM detects a token is too simple, it can delegate to RCL
    for efficiency.
    """

    def __init__(
        self,
        slm_stack: SLMStack,
        rcl_stack: Optional[nn.Module] = None,
        fallback_threshold: float = 0.3,
    ):
        """
        Args:
            slm_stack: SLM processing stack
            rcl_stack: Optional RCL stack for fallback
            fallback_threshold: Complexity threshold for fallback
        """
        super().__init__()
        self.slm_stack = slm_stack
        self.rcl_stack = rcl_stack
        self.fallback_threshold = fallback_threshold

        # Complexity estimator
        d_model = slm_stack.d_model
        self.complexity_estimator = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid(),
        )

        # Statistics
        self.register_buffer('fallback_count', torch.tensor(0, dtype=torch.long))
        self.register_buffer('slm_count', torch.tensor(0, dtype=torch.long))

    def forward(
        self,
        x: torch.Tensor,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        """
        Forward with automatic fallback.

        Args:
            x: Input tensor
            **kwargs: Arguments for SLM/RCL

        Returns:
            output: Processed output
            stats: Processing statistics
        """
        # Estimate complexity
        if x.dim() == 4:
            x_for_est = x.mean(dim=0)
        else:
            x_for_est = x

        complexity = self.complexity_estimator(x_for_est.mean(dim=1)).squeeze(-1)  # [batch]
        avg_complexity = complexity.mean().item()

        # Decide routing
        if avg_complexity < self.fallback_threshold and self.rcl_stack is not None:
            # Use RCL (fast path)
            if self.training:
                self.fallback_count += 1

            output, _, rcl_stats = self.rcl_stack(x, return_stats=True)
            stats = {'used': 'RCL', 'complexity': avg_complexity}
            if rcl_stats:
                stats.update(rcl_stats)
        else:
            # Use SLM (strategic path)
            if self.training:
                self.slm_count += 1

            output, slm_stats = self.slm_stack(x, **kwargs, return_stats=True)
            stats = {'used': 'SLM', 'complexity': avg_complexity}
            if slm_stats:
                stats.update(slm_stats)

        return output, stats


# ============================================================================
# Factory Functions
# ============================================================================

def create_slm_block(
    d_model: int = 512,
    n_streams: int = 4,
    config: Optional[SLMConfig] = None,
) -> SLMBlock:
    """
    Create single SLM block.

    Args:
        d_model: Model dimension
        n_streams: Number of streams
        config: Optional SLM configuration

    Returns:
        SLMBlock
    """
    from shallowseek.core import create_shallowseek_block, ShallowSeekConfig

    # Get config
    if config is None:
        config = SLMConfig.balanced_preset(d_model)

    # Create base block
    base_config = ShallowSeekConfig.slm_preset(d_model)
    base_config.n_streams = config.n_streams
    base_config.d_state = config.d_state
    base_config.expand_factor = config.expand_factor
    base_config.max_depth = config.max_recursion_depth
    base_config.use_dynamic = config.use_dynamic_mhc
    base_config.use_tsep = config.use_tsep
    base_config.state_sparsity = config.state_sparsity
    base_config.dropout = config.dropout

    base_block = create_shallowseek_block(config=base_config)

    # Wrap in SLMBlock
    return SLMBlock(
        base_block=base_block,
        active_ratio=config.active_ratio,
        max_recursion_depth=config.max_recursion_depth,
        enable_planning=config.enable_planning,
        plan_lookahead=config.plan_lookahead,
    )


def create_slm_stack(
    d_model: int = 512,
    n_streams: int = 4,
    n_layers: int = 4,
    config: Optional[SLMConfig] = None,
    use_fallback: bool = False,
    rcl_stack: Optional[nn.Module] = None,
) -> nn.Module:
    """
    Create SLM processing stack.

    Args:
        d_model: Model dimension
        n_streams: Number of streams
        n_layers: Number of SLM layers
        config: Optional SLM configuration
        use_fallback: Add RCL fallback
        rcl_stack: RCL stack for fallback

    Returns:
        SLMStack or SLMWithFallback
    """
    # Get config
    if config is None:
        config = SLMConfig.balanced_preset(d_model)
        config.n_layers = n_layers

    # Create layers
    layers = [
        create_slm_block(d_model, n_streams, config)
        for _ in range(config.n_layers)
    ]

    # Create stack
    lmcache_config = None
    if config.use_lmcache:
        lmcache_config = {'use_redis': False}  # Default to in-memory

    stack = SLMStack(
        layers=layers,
        d_model=d_model,
        use_lmcache=config.use_lmcache,
        cache_strategy=config.cache_strategy,
        lmcache_config=lmcache_config,
    )

    # Optionally wrap with fallback
    if use_fallback and rcl_stack is not None:
        return SLMWithFallback(
            slm_stack=stack,
            rcl_stack=rcl_stack,
            fallback_threshold=0.3,
        )

    return stack


# ============================================================================
# Performance Utilities
# ============================================================================

def estimate_slm_throughput(
    config: SLMConfig,
    batch_size: int = 1,
    seq_len: int = 2048,
) -> Dict[str, float]:
    """
    Estimate SLM throughput.

    Args:
        config: SLM configuration
        batch_size: Batch size
        seq_len: Sequence length

    Returns:
        Throughput estimates
    """
    # Base FLOPs
    d_inner = config.d_model * config.expand_factor
    flops_per_token = 6 * config.d_model * d_inner

    # Recursion multiplier
    flops_per_token *= config.max_recursion_depth

    # Sparsity reduction
    flops_per_token *= (1 - config.param_sparsity)
    flops_per_token *= config.active_ratio

    # Total
    total_tokens = batch_size * seq_len * config.n_layers
    total_flops = flops_per_token * total_tokens

    return {
        'flops_per_token': flops_per_token,
        'total_flops': total_flops,
        'total_gflops': total_flops / 1e9,
        'relative_to_rcl': config.max_recursion_depth / 1.0,
        'cache_overhead_mb': estimate_cache_size(config, seq_len),
    }


def estimate_cache_size(config: SLMConfig, seq_len: int) -> float:
    """
    Estimate LMCache memory footprint.

    Args:
        config: SLM configuration
        seq_len: Sequence length

    Returns:
        Cache size in MB
    """
    # Per-token cache: state + metadata
    bytes_per_token = (
        config.d_state * config.d_model * 4 +  # State (float32)
        config.d_model * config.plan_lookahead * 4 if config.enable_planning else 0 +  # Plan
        1024  # Metadata overhead
    )

    # Total for sequence
    total_bytes = bytes_per_token * seq_len * config.n_layers

    return total_bytes / (1024 ** 2)  # Convert to MB
