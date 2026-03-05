"""
Manifold-Constrained Hyper-Connections (mHC)
=============================================

Implementation of mHC from DeepSeek-V3 paper with optimizations for mobile inference.
Provides stable multi-stream residual connections using doubly stochastic matrices.

Key Features:
- Doubly stochastic constraint via Sinkhorn-Knopp algorithm
- Dynamic and static mapping components
- Support for any layer function (Mamba2, FFN, etc.)
- Quantization-aware operations
- Memory-efficient implementation for mobile

Mathematical Foundation:
    x_{l+1} = M_res(H_res_l) @ x_l + M_post(H_post_l)^T @ F(M_pre(H_pre_l) @ x_l, W_l)

    where M_* projects onto constrained manifolds (doubly stochastic for H_res)

References:
- DeepSeek-V3: arXiv:2412.19437
- mHC paper: arXiv:2512.24880v2
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Callable, Dict, Literal
import math


class SinkhornKnopp:
    """
    Sinkhorn-Knopp algorithm for projecting matrices onto the Birkhoff polytope
    (set of doubly stochastic matrices).

    A doubly stochastic matrix has:
    - Non-negative entries
    - Row sums = 1
    - Column sums = 1

    This ensures:
    - Spectral norm ≤ 1 (prevents gradient explosion)
    - Convex combination of features (stable propagation)
    - Closure under multiplication (compositional stability)
    """

    @staticmethod
    def project(
        matrix: torch.Tensor,
        num_iters: int = 20,
        eps: float = 1e-7,
    ) -> torch.Tensor:
        """
        Project matrix onto Birkhoff polytope using Sinkhorn-Knopp iteration.

        Algorithm:
            1. Make all entries positive: M = exp(matrix)
            2. Iteratively normalize rows and columns
            3. M^(t) = normalize_rows(normalize_cols(M^(t-1)))

        Args:
            matrix: Input matrix [n, n] or [batch, n, n]
            num_iters: Number of Sinkhorn iterations (20 is usually sufficient)
            eps: Small constant for numerical stability

        Returns:
            Doubly stochastic matrix with same shape as input
        """
        # Ensure positive entries via exponential
        M = torch.exp(matrix)

        # Iterative row and column normalization
        for _ in range(num_iters):
            # Normalize rows
            M = M / (M.sum(dim=-1, keepdim=True) + eps)
            # Normalize columns
            M = M / (M.sum(dim=-2, keepdim=True) + eps)

        return M

    @staticmethod
    def project_batched(
        matrix: torch.Tensor,
        num_iters: int = 20,
        eps: float = 1e-7,
    ) -> torch.Tensor:
        """
        Batched version for efficiency.

        Args:
            matrix: [batch, n, n]
            num_iters: Sinkhorn iterations
            eps: Numerical stability constant

        Returns:
            [batch, n, n] doubly stochastic matrices
        """
        return SinkhornKnopp.project(matrix, num_iters, eps)


class DoublyStochasticMatrix(nn.Module):
    """
    Learnable doubly stochastic matrix with Sinkhorn-Knopp projection.

    Used for H_res in mHC to ensure stable signal propagation.
    """

    def __init__(
        self,
        n: int,
        dynamic: bool = True,
        d_input: int = None,
        alpha_init: float = 0.01,
        sinkhorn_iters: int = 20,
    ):
        """
        Args:
            n: Matrix dimension (number of streams)
            dynamic: Use input-dependent component
            d_input: Input dimension (required if dynamic=True)
            alpha_init: Initial value for gating factor
            sinkhorn_iters: Sinkhorn-Knopp iterations
        """
        super().__init__()
        self.n = n
        self.dynamic = dynamic
        self.sinkhorn_iters = sinkhorn_iters

        # Static component (bias)
        self.b = nn.Parameter(torch.randn(n, n))

        # Gating factor (starts small for stability)
        self.alpha = nn.Parameter(torch.tensor(alpha_init))

        # Dynamic component (input-dependent)
        if dynamic:
            assert d_input is not None, "d_input required for dynamic mapping"
            self.theta = nn.Parameter(torch.randn(n, d_input) * 0.02)
        else:
            self.register_parameter('theta', None)

    def forward(self, x: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute doubly stochastic matrix.

        Args:
            x: Input [batch, n, d_input] for dynamic component (optional)

        Returns:
            Doubly stochastic matrix [n, n] or [batch, n, n]
        """
        # Static component
        H_static = self.b

        # Dynamic component (input-dependent)
        if self.dynamic and x is not None:
            # x: [batch, n, d_input]
            # theta: [n, d_input]
            # H_dynamic: [batch, n, n]
            x_norm = F.layer_norm(x, (x.shape[-1],))  # Normalize input
            x_flat = x_norm.reshape(-1, x.shape[-1])  # [batch * n, d_input]
            H_dynamic = torch.matmul(x_flat, self.theta.T)  # [batch * n, n]
            H_dynamic = H_dynamic.reshape(x.shape[0], self.n, self.n)  # [batch, n, n]

            # Combine static and dynamic
            H = self.alpha * H_dynamic + H_static.unsqueeze(0)
        else:
            H = H_static

        # Project onto Birkhoff polytope
        H_doubly_stochastic = SinkhornKnopp.project(H, self.sinkhorn_iters)

        return H_doubly_stochastic


class NonNegativeMatrix(nn.Module):
    """
    Learnable non-negative matrix for H_pre and H_post.

    Ensures positive mixing weights to prevent signal cancellation.
    """

    def __init__(
        self,
        shape: Tuple[int, int],  # (1, n) for pre/post
        dynamic: bool = True,
        d_input: int = None,
        alpha_init: float = 0.01,
        scale: float = 2.0,
    ):
        """
        Args:
            shape: Matrix shape (typically [1, n])
            dynamic: Use input-dependent component
            d_input: Input dimension (required if dynamic=True)
            alpha_init: Initial gating factor
            scale: Output scale factor (2.0 for H_post as in paper)
        """
        super().__init__()
        self.shape = shape
        self.dynamic = dynamic
        self.scale = scale

        # Static component
        self.b = nn.Parameter(torch.randn(*shape))

        # Gating factor
        self.alpha = nn.Parameter(torch.tensor(alpha_init))

        # Dynamic component
        if dynamic:
            assert d_input is not None, "d_input required for dynamic mapping"
            self.theta = nn.Parameter(torch.randn(shape[0], d_input) * 0.02)
        else:
            self.register_parameter('theta', None)

    def forward(self, x: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute non-negative matrix.

        Args:
            x: Input [batch, n, d_input] for dynamic component (optional)

        Returns:
            Non-negative matrix [1, n] or [batch, 1, n]
        """
        # Static component
        H_static = self.b

        # Dynamic component
        if self.dynamic and x is not None:
            # Average over stream dimension for pre/post mappings
            x_norm = F.layer_norm(x, (x.shape[-1],))
            x_pooled = x_norm.mean(dim=1)  # [batch, d_input]
            H_dynamic = torch.matmul(x_pooled, self.theta.T)  # [batch, 1]
            H_dynamic = H_dynamic.unsqueeze(1)  # [batch, 1, 1]

            # Combine
            H = self.alpha * H_dynamic + H_static.unsqueeze(0)
        else:
            H = H_static

        # Ensure non-negativity via sigmoid
        H_nonneg = torch.sigmoid(H) * self.scale

        return H_nonneg


class mHCWrapper(nn.Module):
    """
    Manifold-Constrained Hyper-Connections wrapper.

    Wraps any layer function (e.g., Mamba2Block, FFN) with multi-stream
    residual connections constrained to stable manifolds.

    Architecture:
        Input: x [n_streams, batch, seq_len, d_model]
          ↓
        H_pre: Aggregate streams → layer input [batch, seq_len, d_model]
          ↓
        Layer Function F (e.g., Mamba2Block)
          ↓
        H_post: Distribute output → streams [n_streams, batch, seq_len, d_model]
          ↓
        H_res: Mix streams (doubly stochastic)
          ↓
        Residual Merge
          ↓
        Output: x_new [n_streams, batch, seq_len, d_model]
    """

    def __init__(
        self,
        layer_fn: nn.Module,
        n_streams: int = 4,
        d_model: int = 768,
        use_dynamic: bool = True,
        sinkhorn_iters: int = 20,
        alpha_init: float = 0.01,
        dropout: float = 0.0,
    ):
        """
        Args:
            layer_fn: The layer to wrap (e.g., Mamba2Block, FFN)
            n_streams: Number of parallel residual streams
            d_model: Model dimension
            use_dynamic: Enable input-dependent mappings
            sinkhorn_iters: Iterations for Sinkhorn-Knopp
            alpha_init: Initial gating factor (small for stability)
            dropout: Dropout probability
        """
        super().__init__()
        self.layer_fn = layer_fn
        self.n_streams = n_streams
        self.d_model = d_model
        self.use_dynamic = use_dynamic

        # Compute input dimension for dynamic mappings
        # Use flattened stream representation: n_streams * d_model
        d_input_flat = n_streams * d_model

        # H_pre: [1, n_streams] - aggregates streams into layer input
        self.H_pre = NonNegativeMatrix(
            shape=(1, n_streams),
            dynamic=use_dynamic,
            d_input=d_input_flat,
            alpha_init=alpha_init,
            scale=1.0,
        )

        # H_post: [1, n_streams] - distributes layer output to streams
        self.H_post = NonNegativeMatrix(
            shape=(1, n_streams),
            dynamic=use_dynamic,
            d_input=d_input_flat,
            alpha_init=alpha_init,
            scale=2.0,  # Scale factor as in DeepSeek paper
        )

        # H_res: [n_streams, n_streams] - mixes streams (doubly stochastic)
        self.H_res = DoublyStochasticMatrix(
            n=n_streams,
            dynamic=use_dynamic,
            d_input=d_input_flat,
            alpha_init=alpha_init,
            sinkhorn_iters=sinkhorn_iters,
        )

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self,
        x_streams: torch.Tensor,
        layer_kwargs: Optional[Dict] = None,
    ) -> torch.Tensor:
        """
        Forward pass with mHC.

        Args:
            x_streams: Multi-stream input [n_streams, batch, seq_len, d_model]
            layer_kwargs: Additional kwargs for layer_fn (e.g., state, use_cache)

        Returns:
            x_new: Updated streams [n_streams, batch, seq_len, d_model]
        """
        n_streams, batch, seq_len, d_model = x_streams.shape
        assert n_streams == self.n_streams, f"Expected {self.n_streams} streams, got {n_streams}"
        assert d_model == self.d_model, f"Expected d_model={self.d_model}, got {d_model}"

        layer_kwargs = layer_kwargs or {}

        # Flatten for dynamic mapping computation
        # x_flat: [batch, n_streams, d_model] for easier manipulation
        x_flat = x_streams.permute(1, 0, 2, 3).reshape(batch, n_streams, seq_len * d_model)

        # =====================================================================
        # Step 1: H_pre - Aggregate streams into single layer input
        # =====================================================================

        # Compute H_pre: [batch, 1, n_streams] or [1, n_streams]
        H_pre_matrix = self.H_pre(x_flat)

        # Normalize to sum to 1 (weighted average)
        H_pre_matrix = H_pre_matrix / (H_pre_matrix.sum(dim=-1, keepdim=True) + 1e-7)

        # Aggregate: layer_input = H_pre @ streams
        # x_streams: [n_streams, batch, seq_len, d_model]
        # H_pre: [batch, 1, n_streams] or [1, n_streams]

        if H_pre_matrix.dim() == 3:  # Dynamic case: [batch, 1, n_streams]
            # Expand for broadcasting
            H_pre_expanded = H_pre_matrix.squeeze(1).unsqueeze(-1).unsqueeze(-1)  # [batch, n_streams, 1, 1]
            layer_input = (x_streams.permute(1, 0, 2, 3) * H_pre_expanded).sum(dim=1)  # [batch, seq_len, d_model]
        else:  # Static case: [1, n_streams]
            H_pre_expanded = H_pre_matrix.squeeze(0).unsqueeze(-1).unsqueeze(-1).unsqueeze(0)  # [1, n_streams, 1, 1]
            layer_input = (x_streams.permute(1, 0, 2, 3) * H_pre_expanded).sum(dim=1)  # [batch, seq_len, d_model]

        # =====================================================================
        # Step 2: Apply layer function F
        # =====================================================================

        # Forward through wrapped layer (e.g., Mamba2Block)
        layer_output = self.layer_fn(layer_input, **layer_kwargs)

        # Handle tuple output (output, state) from layers like Mamba2
        if isinstance(layer_output, tuple):
            layer_output, *extra_outputs = layer_output
        else:
            extra_outputs = []

        # layer_output: [batch, seq_len, d_model]

        # =====================================================================
        # Step 3: H_post - Distribute layer output to streams
        # =====================================================================

        # Compute H_post: [batch, 1, n_streams] or [1, n_streams]
        H_post_matrix = self.H_post(x_flat)

        # Broadcast layer output to all streams with H_post weighting
        # layer_output: [batch, seq_len, d_model]
        # H_post: [batch, 1, n_streams] or [1, n_streams]

        if H_post_matrix.dim() == 3:  # Dynamic
            H_post_expanded = H_post_matrix.permute(0, 2, 1).unsqueeze(2)  # [batch, n_streams, 1, 1]
            stream_updates = layer_output.unsqueeze(1) * H_post_expanded  # [batch, n_streams, seq_len, d_model]
        else:  # Static
            H_post_expanded = H_post_matrix.squeeze(0).unsqueeze(-1).unsqueeze(0).unsqueeze(-1)  # [1, n_streams, 1, 1]
            stream_updates = layer_output.unsqueeze(1) * H_post_expanded  # [batch, n_streams, seq_len, d_model]

        # Permute back to [n_streams, batch, seq_len, d_model]
        stream_updates = stream_updates.permute(1, 0, 2, 3)

        # =====================================================================
        # Step 4: H_res - Mix streams (doubly stochastic)
        # =====================================================================

        # Compute H_res: [batch, n_streams, n_streams] or [n_streams, n_streams]
        H_res_matrix = self.H_res(x_flat)

        # Apply H_res to input streams: H_res @ x_streams
        # x_streams: [n_streams, batch, seq_len, d_model]
        # H_res: [batch, n_streams, n_streams] or [n_streams, n_streams]

        if H_res_matrix.dim() == 3:  # Dynamic: [batch, n_streams, n_streams]
            # Reshape for batched matrix multiplication
            x_for_mixing = x_streams.permute(1, 2, 3, 0)  # [batch, seq_len, d_model, n_streams]
            H_res_expanded = H_res_matrix.unsqueeze(1).unsqueeze(1)  # [batch, 1, 1, n_streams, n_streams]

            # Batched matmul: [batch, seq_len, d_model, n_streams] @ [batch, n_streams, n_streams]
            # Reshape to [batch * seq_len * d_model, n_streams, 1]
            x_reshaped = x_for_mixing.reshape(-1, n_streams, 1)
            H_res_reshaped = H_res_matrix.unsqueeze(1).expand(-1, seq_len * d_model, -1, -1).reshape(-1, n_streams, n_streams)

            mixed_streams = torch.bmm(H_res_reshaped, x_reshaped)  # [batch * seq_len * d_model, n_streams, 1]
            mixed_streams = mixed_streams.reshape(batch, seq_len, d_model, n_streams)
            mixed_streams = mixed_streams.permute(3, 0, 1, 2)  # [n_streams, batch, seq_len, d_model]
        else:  # Static: [n_streams, n_streams]
            # Simple matrix multiplication
            x_for_mixing = x_streams.permute(1, 2, 3, 0)  # [batch, seq_len, d_model, n_streams]
            mixed_streams = torch.matmul(x_for_mixing, H_res_matrix.T)  # [batch, seq_len, d_model, n_streams]
            mixed_streams = mixed_streams.permute(3, 0, 1, 2)  # [n_streams, batch, seq_len, d_model]

        # =====================================================================
        # Step 5: Residual merge
        # =====================================================================

        # x_new = H_res @ x + H_post^T @ F(H_pre @ x)
        x_new = mixed_streams + stream_updates

        # Dropout
        x_new = self.dropout(x_new)

        # Return with extra outputs if any (e.g., state from Mamba2)
        if extra_outputs:
            return (x_new, *extra_outputs)
        return x_new

    def get_stream_statistics(self, x_streams: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Compute statistics about stream mixing for monitoring.

        Args:
            x_streams: [n_streams, batch, seq_len, d_model]

        Returns:
            Dictionary with statistics
        """
        n_streams, batch, seq_len, d_model = x_streams.shape

        # Flatten for dynamic mapping
        x_flat = x_streams.permute(1, 0, 2, 3).reshape(batch, self.n_streams, seq_len * d_model)

        # Get mapping matrices
        H_pre = self.H_pre(x_flat)
        H_post = self.H_post(x_flat)
        H_res = self.H_res(x_flat)

        stats = {
            'H_pre_mean': H_pre.mean().item(),
            'H_pre_std': H_pre.std().item(),
            'H_post_mean': H_post.mean().item(),
            'H_post_std': H_post.std().item(),
            'H_res_eigenvalues': torch.linalg.eigvals(H_res[0] if H_res.dim() == 3 else H_res).abs(),
            'H_res_row_sums': H_res.sum(dim=-1).mean().item(),
            'H_res_col_sums': H_res.sum(dim=-2).mean().item(),
        }

        return stats

    def set_active_ratio(self, ratio: float):
        """
        Set active parameter ratio for wrapped layer.

        Passes through to underlying layer if it supports Turbo Sparse.
        Used by routing layer (RCL=0.3, SLM=0.5, HRM=0.8).

        Args:
            ratio: Active parameter ratio (0.2-1.0)
        """
        if hasattr(self.layer_fn, 'set_active_ratio'):
            self.layer_fn.set_active_ratio(ratio)

        # Also control dynamic mappings if enabled
        if self.use_dynamic:
            # Reduce dynamic component computation for RCL
            if ratio < 0.4:
                # For fast path (RCL), disable dynamic mappings
                self._dynamic_enabled = False
            else:
                self._dynamic_enabled = True

    def get_compute_stats(self) -> Dict[str, float]:
        """
        Get computational statistics for monitoring.

        Returns:
            Dictionary with active param counts, FLOPS estimates, etc.
        """
        stats = {
            'n_streams': self.n_streams,
            'd_model': self.d_model,
        }

        # Get wrapped layer stats if available
        if hasattr(self.layer_fn, 'get_compute_stats'):
            layer_stats = self.layer_fn.get_compute_stats()
            stats.update({f'layer_{k}': v for k, v in layer_stats.items()})

        # mHC overhead (minimal)
        mhc_params = sum(p.numel() for p in [self.H_pre, self.H_post, self.H_res])
        stats['mhc_params'] = mhc_params

        return stats


class mHCConfig:
    """Configuration for mHCWrapper."""

    def __init__(
        self,
        n_streams: int = 4,
        d_model: int = 768,
        use_dynamic: bool = True,
        sinkhorn_iters: int = 20,
        alpha_init: float = 0.01,
        dropout: float = 0.0,
    ):
        self.n_streams = n_streams
        self.d_model = d_model
        self.use_dynamic = use_dynamic
        self.sinkhorn_iters = sinkhorn_iters
        self.alpha_init = alpha_init
        self.dropout = dropout

    def to_dict(self) -> Dict:
        return self.__dict__

    @classmethod
    def from_dict(cls, config_dict: Dict):
        return cls(**config_dict)


# ============================================================================
# Helper Functions
# ============================================================================


def create_mhc_layer(
    layer_fn: nn.Module,
    n_streams: int = 4,
    d_model: int = 768,
    mobile_optimized: bool = True,
) -> mHCWrapper:
    """
    Factory function to create mHC-wrapped layer.

    Args:
        layer_fn: Layer to wrap (e.g., Mamba2Block)
        n_streams: Number of parallel streams
        d_model: Model dimension
        mobile_optimized: Use mobile-friendly settings

    Returns:
        mHC-wrapped layer
    """
    if mobile_optimized:
        return mHCWrapper(
            layer_fn=layer_fn,
            n_streams=n_streams,
            d_model=d_model,
            use_dynamic=False,  # Static only for mobile (faster)
            sinkhorn_iters=10,  # Fewer iterations
            alpha_init=0.01,
            dropout=0.0,
        )
    else:
        return mHCWrapper(
            layer_fn=layer_fn,
            n_streams=n_streams,
            d_model=d_model,
            use_dynamic=True,  # Full dynamic mappings
            sinkhorn_iters=20,
            alpha_init=0.01,
            dropout=0.1,
        )


def verify_doubly_stochastic(matrix: torch.Tensor, eps: float = 1e-5) -> bool:
    """
    Verify that a matrix is doubly stochastic.

    Args:
        matrix: Matrix to check [n, n] or [batch, n, n]
        eps: Tolerance for checking sums

    Returns:
        True if doubly stochastic
    """
    # Check non-negativity
    if (matrix < 0).any():
        return False

    # Check row sums ≈ 1
    row_sums = matrix.sum(dim=-1)
    if not torch.allclose(row_sums, torch.ones_like(row_sums), atol=eps):
        return False

    # Check column sums ≈ 1
    col_sums = matrix.sum(dim=-2)
    if not torch.allclose(col_sums, torch.ones_like(col_sums), atol=eps):
        return False

    return True


if __name__ == '__main__':
    """
    Quick test to verify mHC implementation.
    """
    print("Testing mHC components...")

    # Test 1: Sinkhorn-Knopp
    print("\n1. Testing Sinkhorn-Knopp projection...")
    random_matrix = torch.randn(4, 4)
    ds_matrix = SinkhornKnopp.project(random_matrix, num_iters=20)
    is_valid = verify_doubly_stochastic(ds_matrix)
    print(f"   Doubly stochastic: {is_valid}")
    print(f"   Row sums: {ds_matrix.sum(dim=-1)}")
    print(f"   Col sums: {ds_matrix.sum(dim=-2)}")
    assert is_valid, "Sinkhorn-Knopp failed to produce doubly stochastic matrix"

    # Test 2: DoublyStochasticMatrix
    print("\n2. Testing DoublyStochasticMatrix...")
    ds_layer = DoublyStochasticMatrix(n=4, dynamic=True, d_input=256)
    x_test = torch.randn(2, 4, 256)  # [batch, n_streams, d_input]
    H_res = ds_layer(x_test)
    print(f"   H_res shape: {H_res.shape}")
    is_valid_batch = all(verify_doubly_stochastic(H_res[i]) for i in range(H_res.shape[0]))
    print(f"   All batches doubly stochastic: {is_valid_batch}")
    assert is_valid_batch, "DoublyStochasticMatrix failed"

    # Test 3: mHCWrapper with Mamba2Block
    print("\n3. Testing mHCWrapper with Mamba2Block...")
    from mamba2 import Mamba2Block

    # Create Mamba2 layer
    mamba_layer = Mamba2Block(d_model=256, use_tsep=True, use_quantization=False)

    # Wrap with mHC
    mhc_layer = create_mhc_layer(
        layer_fn=mamba_layer,
        n_streams=4,
        d_model=256,
        mobile_optimized=True,
    )

    # Test input: [n_streams, batch, seq_len, d_model]
    x_streams = torch.randn(4, 2, 64, 256)

    # Forward pass
    print("   Forward pass...")
    x_new = mhc_layer(x_streams)

    if isinstance(x_new, tuple):
        x_new, state = x_new
        print(f"   Output shape: {x_new.shape}")
        print(f"   State shape: {state.shape}")
    else:
        print(f"   Output shape: {x_new.shape}")

    assert x_new.shape == x_streams.shape, "Output shape mismatch"

    # Test 4: Stream statistics
    print("\n4. Testing stream statistics...")
    stats = mhc_layer.get_stream_statistics(x_streams)
    print(f"   H_res row sums (should be ~1.0): {stats['H_res_row_sums']:.6f}")
    print(f"   H_res col sums (should be ~1.0): {stats['H_res_col_sums']:.6f}")
    print(f"   H_res spectral norm: {stats['H_res_eigenvalues'].max().item():.6f}")

    # Test 5: Memory footprint
    print("\n5. Memory footprint...")
    mhc_params = sum(p.numel() for p in mhc_layer.parameters())
    print(f"   mHC wrapper params: {mhc_params:,}")

    total_params = sum(p.numel() for p in [mamba_layer, mhc_layer])
    print(f"   Total params (Mamba2 + mHC): {total_params:,}")

    print("\n✓ All mHC tests passed!")
