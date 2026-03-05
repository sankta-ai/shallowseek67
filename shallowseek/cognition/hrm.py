"""
HRM - High-Reasoning Module
============================

Deep reasoning layer for complex problems requiring extensive computation.

Characteristics:
- Deep recursion (max_depth=3+, multiple re-entries)
- Test-time training (TTT) enabled
- Heavy compute (3-30× base cost)
- Handles ~5-10% of tokens (hardest problems)
- Uses advanced planning and verification

Use Cases:
- Mathematical reasoning
- Multi-hop inference
- Code generation and debugging
- Complex instruction following
- Novel problem solving
- Chain-of-Thought reasoning

Design Philosophy:
    "Some problems need exhaustive search"

HRM is the "slow thinking" mode - it allocates maximum compute
to tokens that require deep, careful reasoning. This is where
ShallowSeek approximates o1-style behavior.

This is "System 2" - deliberate, analytical, exhaustive.

References:
- OpenAI o1 (conceptual)
- AlphaGo tree search
- Chain-of-Thought prompting
- Self-consistency decoding
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, List, Any, Literal
import math


# ============================================================================
# HRM Configuration
# ============================================================================

class HRMConfig:
    """Configuration for HRM layers."""

    def __init__(
        self,
        d_model: int = 512,
        n_streams: int = 4,
        d_state: int = 24,  # Larger state for complex reasoning
        expand_factor: int = 3,  # Wider intermediate
        n_layers: int = 4,
        # HRM-specific
        max_recursion_depth: int = 3,  # 2 re-entries
        use_ttt: bool = True,  # Enable test-time training
        ttt_steps: int = 10,  # TTT refinement steps
        ttt_mode: Literal['consistency', 'reconstruction', 'energy'] = 'consistency',
        ttt_adaptive: bool = True,  # Adaptive TTT steps
        # Planning
        enable_planning: bool = True,
        plan_lookahead: int = 5,
        enable_verification: bool = True,  # Verify reasoning steps
        # Cache
        use_lmcache: bool = True,
        cache_strategy: str = 'all',  # Cache everything for HRM
        # Sparsity (less aggressive for HRM)
        state_sparsity: float = 0.3,
        param_sparsity: float = 0.4,
        active_ratio: float = 0.7,  # 70% params active
        # Advanced
        use_dynamic_mhc: bool = True,
        use_tsep: bool = True,
        dropout: float = 0.1,  # More regularization
        # Self-consistency
        enable_self_consistency: bool = True,
        n_samples: int = 3,  # Multiple reasoning paths
    ):
        self.d_model = d_model
        self.n_streams = n_streams
        self.d_state = d_state
        self.expand_factor = expand_factor
        self.n_layers = n_layers

        self.max_recursion_depth = max_recursion_depth
        self.use_ttt = use_ttt
        self.ttt_steps = ttt_steps
        self.ttt_mode = ttt_mode
        self.ttt_adaptive = ttt_adaptive

        self.enable_planning = enable_planning
        self.plan_lookahead = plan_lookahead
        self.enable_verification = enable_verification

        self.use_lmcache = use_lmcache
        self.cache_strategy = cache_strategy

        self.state_sparsity = state_sparsity
        self.param_sparsity = param_sparsity
        self.active_ratio = active_ratio

        self.use_dynamic_mhc = use_dynamic_mhc
        self.use_tsep = use_tsep
        self.dropout = dropout

        self.enable_self_consistency = enable_self_consistency
        self.n_samples = n_samples

    def to_dict(self) -> Dict:
        return self.__dict__.copy()

    @classmethod
    def from_dict(cls, config_dict: Dict):
        return cls(**config_dict)

    @classmethod
    def mobile_preset(cls, d_model: int = 512):
        """Mobile: reduced HRM features."""
        return cls(
            d_model=d_model,
            n_streams=4,
            d_state=20,
            max_recursion_depth=2,  # Less recursion
            use_ttt=False,  # No TTT on mobile
            ttt_steps=0,
            enable_planning=True,
            plan_lookahead=3,
            enable_verification=False,
            enable_self_consistency=False,
            active_ratio=0.6,
        )

    @classmethod
    def balanced_preset(cls, d_model: int = 512):
        """Balanced: moderate HRM."""
        return cls(
            d_model=d_model,
            n_streams=4,
            d_state=24,
            max_recursion_depth=3,
            use_ttt=True,
            ttt_steps=5,
            ttt_adaptive=True,
            enable_planning=True,
            enable_verification=True,
            enable_self_consistency=False,
            active_ratio=0.7,
        )

    @classmethod
    def o1_preset(cls, d_model: int = 1024):
        """o1-style: maximum reasoning."""
        return cls(
            d_model=d_model,
            n_streams=4,
            d_state=32,
            expand_factor=4,
            max_recursion_depth=4,  # Deep recursion
            use_ttt=True,
            ttt_steps=15,
            ttt_adaptive=True,
            enable_planning=True,
            plan_lookahead=10,
            enable_verification=True,
            enable_self_consistency=True,
            n_samples=5,  # 5 reasoning paths
            active_ratio=0.8,
        )


# ============================================================================
# Verification Module
# ============================================================================

class ReasoningVerifier(nn.Module):
    """
    Verifies reasoning consistency and correctness.

    Checks:
    - Logical consistency across steps
    - Contradiction detection
    - Confidence scoring
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model

        # Consistency checker
        self.consistency_net = nn.Sequential(
            nn.Linear(d_model * 2, d_model),  # Compare two states
            nn.ReLU(),
            nn.Linear(d_model, 1),
            nn.Sigmoid(),  # Consistency score
        )

        # Confidence estimator
        self.confidence_net = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid(),
        )

    def verify_step(
        self,
        state_prev: torch.Tensor,
        state_current: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Verify reasoning step transition.

        Args:
            state_prev: Previous reasoning state [batch, d_model]
            state_current: Current reasoning state [batch, d_model]

        Returns:
            consistency_score: [batch] consistency between states
            confidence: [batch] confidence in current state
        """
        # Check consistency
        combined = torch.cat([state_prev, state_current], dim=-1)
        consistency = self.consistency_net(combined).squeeze(-1)

        # Check confidence
        confidence = self.confidence_net(state_current).squeeze(-1)

        return consistency, confidence

    def detect_contradiction(
        self,
        states: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        Detect contradictions across multiple reasoning states.

        Args:
            states: List of reasoning states [batch, d_model]

        Returns:
            contradiction_score: [batch] higher = more contradiction
        """
        if len(states) < 2:
            return torch.zeros(states[0].shape[0], device=states[0].device)

        # Pairwise consistency
        contradictions = []
        for i in range(len(states)):
            for j in range(i + 1, len(states)):
                consistency, _ = self.verify_step(states[i], states[j])
                contradictions.append(1 - consistency)  # Invert for contradiction

        # Average contradiction
        contradiction = torch.stack(contradictions).mean(dim=0)
        return contradiction


# ============================================================================
# Self-Consistency Module
# ============================================================================

class SelfConsistency(nn.Module):
    """
    Generate multiple reasoning paths and select most consistent.

    Similar to self-consistency decoding in CoT.
    """

    def __init__(
        self,
        hrm_block: nn.Module,
        n_samples: int = 3,
        temperature: float = 0.8,
    ):
        """
        Args:
            hrm_block: HRM processing block
            n_samples: Number of reasoning paths to sample
            temperature: Sampling temperature (higher = more diverse)
        """
        super().__init__()
        self.hrm_block = hrm_block
        self.n_samples = n_samples
        self.temperature = temperature

        # Consistency scorer
        d_model = getattr(hrm_block, 'd_model', 512)
        self.scorer = nn.Sequential(
            nn.Linear(d_model * n_samples, d_model),
            nn.ReLU(),
            nn.Linear(d_model, n_samples),
            nn.Softmax(dim=-1),
        )

    def forward(
        self,
        x: torch.Tensor,
        **kwargs,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]:
        """
        Generate multiple reasoning paths and select best.

        Args:
            x: Input tensor
            **kwargs: Arguments for HRM block

        Returns:
            output: Best reasoning path
            all_outputs: All sampled paths
            selection_weights: Weights for each path
        """
        # Generate multiple paths
        all_outputs = []
        for i in range(self.n_samples):
            # Add noise for diversity
            if i > 0:
                noise = torch.randn_like(x) * self.temperature * 0.1
                x_sample = x + noise
            else:
                x_sample = x

            # Forward
            out, *_ = self.hrm_block(x_sample, **kwargs)
            all_outputs.append(out)

        # Score consistency
        # Flatten outputs for scoring
        if x.dim() == 4:
            batch, seq_len = x.shape[1], x.shape[2]
            outputs_flat = [o.mean(dim=(0, 2)) for o in all_outputs]  # [batch, d_model]
        else:
            batch, seq_len = x.shape[0], x.shape[1]
            outputs_flat = [o.mean(dim=1) for o in all_outputs]  # [batch, d_model]

        # Concatenate and score
        outputs_concat = torch.cat(outputs_flat, dim=-1)  # [batch, d_model * n_samples]
        weights = self.scorer(outputs_concat)  # [batch, n_samples]

        # Select best path (weighted average)
        output = torch.zeros_like(all_outputs[0])
        for i, out in enumerate(all_outputs):
            weight = weights[:, i:i+1]
            if x.dim() == 4:
                weight = weight.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
            else:
                weight = weight.unsqueeze(-1).unsqueeze(-1)
            output += out * weight

        return output, all_outputs, weights


# ============================================================================
# HRM Block
# ============================================================================

class HRMBlock(nn.Module):
    """
    Single HRM processing block.

    Composition:
        Mamba2 (full) + mHC (dynamic) + Deep Recursion + TTT + Verification
    """

    def __init__(
        self,
        base_block: nn.Module,
        active_ratio: float = 0.7,
        max_recursion_depth: int = 3,
        enable_verification: bool = True,
    ):
        """
        Args:
            base_block: Pre-configured ShallowSeek block (with TTT)
            active_ratio: Turbo Sparse activation ratio
            max_recursion_depth: Deep recursion depth
            enable_verification: Enable reasoning verification
        """
        super().__init__()
        self.block = base_block
        self.active_ratio = active_ratio
        self.max_recursion_depth = max_recursion_depth
        self.enable_verification = enable_verification

        # Enforce HRM constraints
        self._enforce_hrm_constraints()

        # Verification
        if enable_verification:
            d_model = getattr(base_block, 'd_model', 512)
            self.verifier = ReasoningVerifier(d_model)
        else:
            self.verifier = None

        # Track reasoning trajectory
        self.reasoning_states = []

    def _enforce_hrm_constraints(self):
        """Enforce HRM constraints."""
        # Set deep recursion
        if hasattr(self.block, 'max_depth'):
            self.block.max_depth = self.max_recursion_depth

        # Enable TTT if available
        if hasattr(self.block, 'enable_ttt'):
            self.block.enable_ttt = True

        # Set active ratio
        if hasattr(self.block, 'set_active_ratio'):
            self.block.set_active_ratio(self.active_ratio)

    def forward(
        self,
        x: torch.Tensor,
        track_reasoning: bool = False,
        verify: bool = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Dict]]:
        """
        HRM forward with deep reasoning and verification.

        Args:
            x: Input tensor
            track_reasoning: Track reasoning trajectory
            verify: Verify reasoning consistency
            **kwargs: Additional arguments

        Returns:
            output: Processed output
            state: Optional state
            reasoning_info: Optional reasoning information
        """
        reasoning_info = None

        # Clear previous trajectory
        if track_reasoning:
            self.reasoning_states = []

        # Forward through base block (deep recursion + TTT)
        output = self.block(x, **kwargs)

        # Extract outputs
        if isinstance(output, tuple):
            out, state = output[0], output[1] if len(output) > 1 else None
        else:
            out, state = output, None

        # Verification
        if verify and self.verifier is not None and len(self.reasoning_states) > 1:
            # Verify consistency across recursion steps
            # Extract state representations
            if out.dim() == 4:
                current_state = out.mean(dim=(0, 2))  # [batch, d_model]
                prev_state = self.reasoning_states[-1].mean(dim=(0, 2))
            else:
                current_state = out.mean(dim=1)
                prev_state = self.reasoning_states[-1].mean(dim=1)

            consistency, confidence = self.verifier.verify_step(prev_state, current_state)
            contradiction = self.verifier.detect_contradiction(
                [s.mean(dim=(0, 2) if s.dim() == 4 else 1) for s in self.reasoning_states]
            )

            reasoning_info = {
                'consistency': consistency.mean().item(),
                'confidence': confidence.mean().item(),
                'contradiction': contradiction.mean().item(),
                'n_reasoning_steps': len(self.reasoning_states),
            }

        # Track state
        if track_reasoning:
            self.reasoning_states.append(out.detach())

        return out, state, reasoning_info


# ============================================================================
# HRM Stack with Advanced Features
# ============================================================================

class HRMStack(nn.Module):
    """
    Stack of HRM layers with full reasoning capabilities.

    This is the "deep thinking" path - maximum compute,
    verification, self-consistency, etc.
    """

    def __init__(
        self,
        layers: List[nn.Module],
        d_model: int,
        enable_self_consistency: bool = True,
        n_samples: int = 3,
        use_lmcache: bool = True,
        cache_strategy: str = 'all',
        lmcache_config: Optional[Dict] = None,
    ):
        """
        Args:
            layers: List of HRM blocks
            d_model: Model dimension
            enable_self_consistency: Enable multi-path reasoning
            n_samples: Number of reasoning paths
            use_lmcache: Enable caching
            cache_strategy: Cache strategy
            lmcache_config: LMCache configuration
        """
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.d_model = d_model
        self.enable_self_consistency = enable_self_consistency
        self.n_layers = len(layers)

        # Self-consistency
        if enable_self_consistency:
            # Wrap first layer with self-consistency
            self.self_consistency = SelfConsistency(
                hrm_block=layers[0],
                n_samples=n_samples,
            )
        else:
            self.self_consistency = None

        # LMCache
        if use_lmcache:
            from shallowseek.cognition.slm import LMCache
            lmcache_config = lmcache_config or {}
            self.lmcache = LMCache(**lmcache_config)
        else:
            self.lmcache = None

        self.cache_strategy = cache_strategy

        # Statistics
        self.register_buffer('total_tokens_processed', torch.tensor(0, dtype=torch.long))
        self.register_buffer('total_reasoning_steps', torch.tensor(0, dtype=torch.long))
        self.register_buffer('total_ttt_steps', torch.tensor(0, dtype=torch.long))

    def forward(
        self,
        x: torch.Tensor,
        conversation_id: Optional[str] = None,
        use_self_consistency: bool = False,
        track_reasoning: bool = False,
        verify_reasoning: bool = False,
        return_stats: bool = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        """
        Forward through HRM stack with full reasoning.

        Args:
            x: Input tensor
            conversation_id: For cache lookup
            use_self_consistency: Use multi-path reasoning
            track_reasoning: Track reasoning trajectory
            verify_reasoning: Verify consistency
            return_stats: Return statistics
            **kwargs: Additional arguments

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

        # Self-consistency on first layer
        all_paths = None
        selection_weights = None

        if use_self_consistency and self.self_consistency is not None:
            x, all_paths, selection_weights = self.self_consistency(
                x,
                track_reasoning=track_reasoning,
                verify=verify_reasoning,
                **kwargs,
            )
            start_layer = 1  # Skip first layer (already processed)
        else:
            start_layer = 0

        # Process through remaining layers
        state = None
        reasoning_infos = []

        for layer_idx in range(start_layer, self.n_layers):
            layer = self.layers[layer_idx]

            # Check cache
            cache_key = None
            if self.lmcache and conversation_id:
                cache_key = f"{conversation_id}:hrm:{layer_idx}"
                cached = self.lmcache.get(cache_key)
                if cached and self.cache_strategy == 'all':
                    x = cached['output']
                    state = cached.get('state')
                    continue

            # Forward
            x, state, reasoning_info = layer(
                x,
                state=state,
                track_reasoning=track_reasoning,
                verify=verify_reasoning,
                **kwargs,
            )

            if reasoning_info:
                reasoning_infos.append(reasoning_info)
                if self.training:
                    self.total_reasoning_steps += reasoning_info.get('n_reasoning_steps', 0)

            # Update cache
            if self.lmcache and cache_key and self.cache_strategy != 'none':
                self.lmcache.set(cache_key, {
                    'output': x.detach(),
                    'state': state.detach() if state is not None else None,
                })

        # Statistics
        stats = None
        if return_stats:
            stats = {
                'n_layers': self.n_layers,
                'tokens_processed': batch_size * seq_len,
                'used_self_consistency': use_self_consistency,
            }

            if use_self_consistency:
                stats['n_reasoning_paths'] = len(all_paths) if all_paths else 0
                if selection_weights is not None:
                    stats['path_weights'] = selection_weights.mean(dim=0).tolist()

            if reasoning_infos:
                stats['avg_consistency'] = sum(r.get('consistency', 0) for r in reasoning_infos) / len(reasoning_infos)
                stats['avg_confidence'] = sum(r.get('confidence', 0) for r in reasoning_infos) / len(reasoning_infos)
                stats['avg_contradiction'] = sum(r.get('contradiction', 0) for r in reasoning_infos) / len(reasoning_infos)

            if self.total_tokens_processed > 0:
                stats['avg_reasoning_steps_per_token'] = (
                    self.total_reasoning_steps.float() / self.total_tokens_processed
                ).item()

        return x, stats

    def clear_cache(self, conversation_id: Optional[str] = None):
        """Clear HRM cache."""
        if self.lmcache:
            if conversation_id:
                # Clear conversation-specific
                for i in range(self.n_layers):
                    self.lmcache.delete(f"{conversation_id}:hrm:{i}")
            else:
                self.lmcache.clear()

    def get_stats(self) -> Dict[str, float]:
        """Get HRM statistics."""
        return {
            'total_tokens_processed': self.total_tokens_processed.item(),
            'total_reasoning_steps': self.total_reasoning_steps.item(),
            'avg_reasoning_steps_per_token': (
                self.total_reasoning_steps.float() / self.total_tokens_processed
            ).item() if self.total_tokens_processed > 0 else 0,
        }


# ============================================================================
# Factory Functions
# ============================================================================

def create_hrm_block(
    d_model: int = 512,
    n_streams: int = 4,
    config: Optional[HRMConfig] = None,
) -> HRMBlock:
    """
    Create single HRM block.

    Args:
        d_model: Model dimension
        n_streams: Number of streams
        config: Optional HRM configuration

    Returns:
        HRMBlock
    """
    from shallowseek.core import create_shallowseek_block, ShallowSeekConfig

    # Get config
    if config is None:
        config = HRMConfig.balanced_preset(d_model)

    # Create base block with TTT
    base_config = ShallowSeekConfig.hrm_preset(d_model)
    base_config.n_streams = config.n_streams
    base_config.d_state = config.d_state
    base_config.expand_factor = config.expand_factor
    base_config.max_depth = config.max_recursion_depth
    base_config.enable_ttt = config.use_ttt
    base_config.ttt_mode = config.ttt_mode
    base_config.ttt_steps = config.ttt_steps
    base_config.ttt_adaptive = config.ttt_adaptive
    base_config.use_dynamic = config.use_dynamic_mhc
    base_config.use_tsep = config.use_tsep
    base_config.state_sparsity = config.state_sparsity
    base_config.dropout = config.dropout

    base_block = create_shallowseek_block(config=base_config)

    # Wrap in HRMBlock
    return HRMBlock(
        base_block=base_block,
        active_ratio=config.active_ratio,
        max_recursion_depth=config.max_recursion_depth,
        enable_verification=config.enable_verification,
    )


def create_hrm_stack(
    d_model: int = 512,
    n_streams: int = 4,
    n_layers: int = 4,
    config: Optional[HRMConfig] = None,
) -> HRMStack:
    """
    Create HRM processing stack.

    Args:
        d_model: Model dimension
        n_streams: Number of streams
        n_layers: Number of HRM layers
        config: Optional HRM configuration

    Returns:
        HRMStack
    """
    # Get config
    if config is None:
        config = HRMConfig.balanced_preset(d_model)
        config.n_layers = n_layers

    # Create layers
    layers = [
        create_hrm_block(d_model, n_streams, config)
        for _ in range(config.n_layers)
    ]

    # LMCache config
    lmcache_config = None
    if config.use_lmcache:
        lmcache_config = {'use_redis': False}  # Default in-memory

    # Create stack
    return HRMStack(
        layers=layers,
        d_model=d_model,
        enable_self_consistency=config.enable_self_consistency,
        n_samples=config.n_samples,
        use_lmcache=config.use_lmcache,
        cache_strategy=config.cache_strategy,
        lmcache_config=lmcache_config,
    )


# ============================================================================
# Performance Utilities
# ============================================================================

def estimate_hrm_compute(
    config: HRMConfig,
    batch_size: int = 1,
    seq_len: int = 2048,
) -> Dict[str, float]:
    """
    Estimate HRM compute budget.

    Args:
        config: HRM configuration
        batch_size: Batch size
        seq_len: Sequence length

    Returns:
        Compute estimates
    """
    # Base FLOPs
    d_inner = config.d_model * config.expand_factor
    flops_per_token = 6 * config.d_model * d_inner

    # Recursion multiplier
    flops_per_token *= config.max_recursion_depth

    # TTT multiplier
    ttt_mult = 1.0
    if config.use_ttt:
        ttt_mult = config.ttt_steps if not config.ttt_adaptive else config.ttt_steps / 2

    flops_per_token *= ttt_mult

    # Self-consistency multiplier
    if config.enable_self_consistency:
        flops_per_token *= config.n_samples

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
        'relative_to_rcl': config.max_recursion_depth * ttt_mult,
        'relative_to_slm': (config.max_recursion_depth / 2) * ttt_mult,
        'recursion_mult': config.max_recursion_depth,
        'ttt_mult': ttt_mult,
        'self_consistency_mult': config.n_samples if config.enable_self_consistency else 1,
    }


def compare_reasoning_modes(d_model: int = 512) -> Dict[str, Dict]:
    """
    Compare RCL vs SLM vs HRM compute budgets.

    Args:
        d_model: Model dimension

    Returns:
        Comparison dictionary
    """
    from shallowseek.cognition.rcl import RCLConfig, estimate_rcl_throughput
    from shallowseek.cognition.slm import SLMConfig, estimate_slm_throughput

    rcl_config = RCLConfig.balanced_preset(d_model)
    slm_config = SLMConfig.balanced_preset(d_model)
    hrm_config = HRMConfig.balanced_preset(d_model)

    rcl_stats = estimate_rcl_throughput(rcl_config)
    slm_stats = estimate_slm_throughput(slm_config)
    hrm_stats = estimate_hrm_compute(hrm_config)

    return {
        'RCL': {
            'flops_per_token': rcl_stats['flops_per_token'],
            'relative_compute': 1.0,
            'use_case': 'Simple, syntactic',
        },
        'SLM': {
            'flops_per_token': slm_stats['flops_per_token'],
            'relative_compute': slm_stats['flops_per_token'] / rcl_stats['flops_per_token'],
            'use_case': 'Strategic, medium reasoning',
        },
        'HRM': {
            'flops_per_token': hrm_stats['flops_per_token'],
            'relative_compute': hrm_stats['flops_per_token'] / rcl_stats['flops_per_token'],
            'use_case': 'Deep reasoning, complex',
        },
    }

def count_character(char: str, *words: str, case_sensitive: bool = False) -> dict:
    """
    Count how many times a character appears in one or more words.

    Args:
        char: Character to count (e.g. 'r')
        *words: Any number of words/strings
        case_sensitive: Whether counting is case-sensitive

    Returns:
        Dictionary mapping word -> count
    """
    if len(char) != 1:
        raise ValueError("char must be a single character")

    results = {}

    for word in words:
        if not case_sensitive:
            count = word.lower().count(char.lower())
        else:
            count = word.count(char)

        results[word] = count

    return results
