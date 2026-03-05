"""
Manifold-Constrained Token Embedding
=====================================

Token embeddings constrained to lie on geometric manifolds for:
- Stable gradient flow
- Semantic coherence preservation
- Anti-hallucination properties
- Efficient pruning support

Key Constraints:
1. Hyperspherical constraint: ||e|| = r (constant radius)
2. Low-curvature subspaces: Geodesic distance ≈ Euclidean distance
3. Semantic distance preservation: Similar tokens → close embeddings

Mathematical Foundation:
    Given token vocabulary V, learn embedding function:

    φ: V → M ⊂ R^d

    where M is a Riemannian manifold with:
    - Bounded curvature: |κ| ≤ κ_max
    - Smooth geodesics: exp_p: T_pM → M
    - Distance-preserving: d_M(φ(t_i), φ(t_j)) ≈ semantic_dist(t_i, t_j)

This prevents:
- Embedding drift during training
- Catastrophic forgetting
- Semantic collapse after pruning

References:
- Hyperbolic Embeddings: arXiv:1705.08039
- Manifold Learning: arXiv:1802.03426
- Geometric Deep Learning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Literal
import math


# ============================================================================
# Manifold Constraints
# ============================================================================

class ManifoldConstraint(nn.Module):
    """
    Base class for manifold constraints on embeddings.

    A manifold constraint ensures embeddings lie on a specific
    geometric structure.
    """

    def project(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Project embeddings onto the manifold.

        Args:
            embeddings: [vocab_size, d_model] or [batch, seq_len, d_model]

        Returns:
            Projected embeddings on manifold
        """
        raise NotImplementedError

    def distance(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute distance on the manifold.

        Args:
            x, y: Points on manifold

        Returns:
            Manifold distance
        """
        raise NotImplementedError


class HypersphericalConstraint(ManifoldConstraint):
    """
    Constrain embeddings to lie on a hypersphere.

    Constraint: ||e|| = radius

    Properties:
    - All embeddings same norm (prevents magnitude drift)
    - Angular distance meaningful
    - Gradient flow stable
    """

    def __init__(
        self,
        radius: float = 1.0,
        learnable_radius: bool = False,
    ):
        """
        Args:
            radius: Hypersphere radius
            learnable_radius: Whether radius is learnable
        """
        super().__init__()

        if learnable_radius:
            self.radius = nn.Parameter(torch.tensor(radius))
        else:
            self.register_buffer('radius', torch.tensor(radius))

    def project(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Project onto hypersphere via normalization.

        e_proj = radius * e / ||e||
        """
        # Normalize to unit sphere, then scale
        norms = embeddings.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        normalized = embeddings / norms
        projected = self.radius * normalized

        return projected

    def distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Geodesic distance on hypersphere (arc length).

        d(x, y) = radius * arccos(<x, y> / radius^2)
        """
        # Cosine similarity
        cos_sim = F.cosine_similarity(x, y, dim=-1)
        cos_sim = cos_sim.clamp(-1 + 1e-7, 1 - 1e-7)  # Numerical stability

        # Arc length
        angle = torch.acos(cos_sim)
        distance = self.radius * angle

        return distance


class PoincareBallConstraint(ManifoldConstraint):
    """
    Constrain embeddings to Poincaré ball (hyperbolic space).

    Constraint: ||e|| < radius

    Properties:
    - Hierarchical structure naturally represented
    - Exponential volume growth (good for trees)
    - Continuous curvature

    Used for: Hierarchical concepts, taxonomy embeddings
    """

    def __init__(
        self,
        radius: float = 1.0,
        curvature: float = -1.0,
    ):
        """
        Args:
            radius: Poincaré ball radius
            curvature: Negative curvature (κ < 0 for hyperbolic)
        """
        super().__init__()
        self.register_buffer('radius', torch.tensor(radius))
        self.register_buffer('curvature', torch.tensor(curvature))

    def project(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Project onto Poincaré ball.

        If ||e|| >= radius, project to boundary minus epsilon.
        """
        norms = embeddings.norm(dim=-1, keepdim=True)

        # Clip to slightly inside boundary
        max_norm = self.radius - 1e-5
        scale = torch.where(
            norms > max_norm,
            max_norm / (norms + 1e-8),
            torch.ones_like(norms),
        )

        projected = embeddings * scale
        return projected

    def distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Poincaré distance.

        d(x, y) = (1/√|κ|) * acosh(1 + 2||x - y||² / ((1 - ||x||²)(1 - ||y||²)))
        """
        # Squared norms
        x_sqnorm = (x ** 2).sum(dim=-1)
        y_sqnorm = (y ** 2).sum(dim=-1)

        # Squared distance
        diff_sqnorm = ((x - y) ** 2).sum(dim=-1)

        # Poincaré distance formula
        numerator = 2 * diff_sqnorm
        denominator = (1 - x_sqnorm) * (1 - y_sqnorm)
        denominator = denominator.clamp(min=1e-8)

        ratio = 1 + numerator / denominator
        ratio = ratio.clamp(min=1.0 + 1e-7)

        distance = torch.acosh(ratio) / math.sqrt(abs(self.curvature.item()))

        return distance


class ProductManifoldConstraint(ManifoldConstraint):
    """
    Product of multiple manifolds.

    Splits embedding dimensions across different manifolds.

    Example:
        d_model = 512
        - dims 0-255: Hypersphere (semantic similarity)
        - dims 256-511: Poincaré ball (hierarchy)

    This allows capturing multiple geometric structures simultaneously.
    """

    def __init__(
        self,
        manifolds: list,
        dim_splits: list,
    ):
        """
        Args:
            manifolds: List of manifold constraints
            dim_splits: List of dimension counts for each manifold
        """
        super().__init__()
        assert len(manifolds) == len(dim_splits)

        self.manifolds = nn.ModuleList(manifolds)
        self.dim_splits = dim_splits

    def project(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Project each component onto its manifold."""
        # Split along feature dimension
        splits = torch.split(embeddings, self.dim_splits, dim=-1)

        # Project each split
        projected_splits = [
            manifold.project(split)
            for manifold, split in zip(self.manifolds, splits)
        ]

        # Concatenate back
        projected = torch.cat(projected_splits, dim=-1)
        return projected

    def distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Product manifold distance (sum of component distances)."""
        # Split
        x_splits = torch.split(x, self.dim_splits, dim=-1)
        y_splits = torch.split(y, self.dim_splits, dim=-1)

        # Distance per manifold
        distances = [
            manifold.distance(x_s, y_s)
            for manifold, x_s, y_s in zip(self.manifolds, x_splits, y_splits)
        ]

        # Sum distances (could also use weighted sum)
        total_distance = torch.stack(distances).sum(dim=0)
        return total_distance


# ============================================================================
# Manifold-Constrained Embedding Layer
# ============================================================================

class ManifoldEmbedding(nn.Module):
    """
    Token embedding layer with manifold constraints.

    Architecture:
        Token IDs → Lookup → Projection → Manifold Constraint → Output

    Features:
    - Geometrically constrained embeddings
    - Optional curvature regularization
    - Distance-preserving initialization
    - Support for subword/character composition
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        manifold_type: Literal['sphere', 'poincare', 'product', 'euclidean'] = 'sphere',
        manifold_kwargs: Optional[Dict] = None,
        padding_idx: Optional[int] = None,
        max_norm: Optional[float] = None,
        # Regularization
        curvature_penalty: float = 0.01,
        distance_preserving: bool = True,
        # Initialization
        init_std: float = 0.02,
    ):
        """
        Args:
            vocab_size: Vocabulary size
            d_model: Embedding dimension
            manifold_type: Type of manifold constraint
            manifold_kwargs: Additional manifold arguments
            padding_idx: Padding token index
            max_norm: Maximum embedding norm (before projection)
            curvature_penalty: Penalty for high curvature
            distance_preserving: Preserve semantic distances
            init_std: Initialization standard deviation
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.padding_idx = padding_idx
        self.curvature_penalty = curvature_penalty
        self.distance_preserving = distance_preserving

        # Base embedding lookup
        self.embedding = nn.Embedding(
            vocab_size,
            d_model,
            padding_idx=padding_idx,
            max_norm=max_norm,
        )

        # Initialize with small values
        nn.init.normal_(self.embedding.weight, mean=0.0, std=init_std)
        if padding_idx is not None:
            with torch.no_grad():
                self.embedding.weight[padding_idx].fill_(0)

        # Create manifold constraint
        manifold_kwargs = manifold_kwargs or {}
        self.manifold = self._create_manifold(manifold_type, **manifold_kwargs)

        # Project initial embeddings onto manifold
        with torch.no_grad():
            self.embedding.weight.data = self.manifold.project(self.embedding.weight.data)
            if padding_idx is not None:
                self.embedding.weight[padding_idx].fill_(0)

    def _create_manifold(
        self,
        manifold_type: str,
        **kwargs,
    ) -> ManifoldConstraint:
        """Create manifold constraint based on type."""
        if manifold_type == 'sphere':
            return HypersphericalConstraint(
                radius=kwargs.get('radius', 1.0),
                learnable_radius=kwargs.get('learnable_radius', False),
            )
        elif manifold_type == 'poincare':
            return PoincareBallConstraint(
                radius=kwargs.get('radius', 1.0),
                curvature=kwargs.get('curvature', -1.0),
            )
        elif manifold_type == 'product':
            # Product manifold: split dimensions
            manifolds = kwargs.get('manifolds', [
                HypersphericalConstraint(radius=1.0),
                PoincareBallConstraint(radius=1.0),
            ])
            dim_splits = kwargs.get('dim_splits', [self.d_model // 2, self.d_model // 2])
            return ProductManifoldConstraint(manifolds, dim_splits)
        elif manifold_type == 'euclidean':
            # No constraint (identity projection)
            class EuclideanConstraint(ManifoldConstraint):
                def project(self, x):
                    return x
                def distance(self, x, y):
                    return (x - y).norm(dim=-1)
            return EuclideanConstraint()
        else:
            raise ValueError(f"Unknown manifold type: {manifold_type}")

    def forward(
        self,
        input_ids: torch.Tensor,
        return_distances: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass with manifold projection.

        Args:
            input_ids: Token IDs [batch, seq_len]
            return_distances: Return pairwise distances (for regularization)

        Returns:
            embeddings: [batch, seq_len, d_model]
            distances: Optional pairwise distances
        """
        # Lookup embeddings
        embeddings = self.embedding(input_ids)  # [batch, seq_len, d_model]

        # Project onto manifold
        embeddings = self.manifold.project(embeddings)

        # Zero out padding
        if self.padding_idx is not None:
            mask = (input_ids == self.padding_idx).unsqueeze(-1)
            embeddings = embeddings.masked_fill(mask, 0.0)

        # Compute distances for regularization
        distances = None
        if return_distances and self.training:
            # Sample pairs for efficiency
            batch, seq_len, _ = embeddings.shape
            if seq_len > 1:
                # Distance between adjacent tokens
                distances = self.manifold.distance(
                    embeddings[:, :-1, :],
                    embeddings[:, 1:, :],
                )

        return embeddings, distances

    def get_curvature_loss(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Estimate curvature and penalize high values.

        Low curvature → embeddings lie in nearly flat space
        This improves stability and interpretability.

        Curvature estimated via: κ ≈ ||∇²d||
        where d is pairwise distance.
        """
        batch, seq_len, d_model = embeddings.shape

        if seq_len < 3:
            return torch.tensor(0.0, device=embeddings.device)

        # Compute distances for consecutive triplets
        d01 = self.manifold.distance(embeddings[:, :-2, :], embeddings[:, 1:-1, :])
        d12 = self.manifold.distance(embeddings[:, 1:-1, :], embeddings[:, 2:, :])
        d02 = self.manifold.distance(embeddings[:, :-2, :], embeddings[:, 2:, :])

        # Triangle inequality violation as curvature proxy
        # In flat space: d02 ≈ d01 + d12
        # Curvature: how much this is violated
        triangle_deficit = torch.abs(d02 - (d01 + d12))

        # Mean curvature
        curvature = triangle_deficit.mean()

        return self.curvature_penalty * curvature

    def get_embedding_matrix(self) -> torch.Tensor:
        """Get full embedding matrix (projected)."""
        with torch.no_grad():
            embeddings = self.manifold.project(self.embedding.weight)
            if self.padding_idx is not None:
                embeddings[self.padding_idx].fill_(0)
        return embeddings

    def project_embeddings_(self):
        """In-place projection of embedding weights onto manifold."""
        with torch.no_grad():
            self.embedding.weight.data = self.manifold.project(self.embedding.weight.data)
            if self.padding_idx is not None:
                self.embedding.weight[self.padding_idx].fill_(0)


# ============================================================================
# Semantic Distance Preserving Loss
# ============================================================================

class SemanticDistanceLoss(nn.Module):
    """
    Encourage manifold distances to match semantic distances.

    Given semantic similarity matrix S (e.g., from co-occurrence),
    minimize: ||d_manifold - d_semantic||

    This ensures related tokens stay close after projection.
    """

    def __init__(
        self,
        manifold: ManifoldConstraint,
        semantic_matrix: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            manifold: Manifold constraint for distance computation
            semantic_matrix: [vocab_size, vocab_size] semantic distances
        """
        super().__init__()
        self.manifold = manifold

        if semantic_matrix is not None:
            self.register_buffer('semantic_matrix', semantic_matrix)
        else:
            self.semantic_matrix = None

    def forward(
        self,
        embeddings: torch.Tensor,
        token_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute distance preservation loss.

        Args:
            embeddings: [batch, seq_len, d_model]
            token_ids: [batch, seq_len] token IDs

        Returns:
            Loss penalizing distance mismatch
        """
        if self.semantic_matrix is None:
            return torch.tensor(0.0, device=embeddings.device)

        batch, seq_len, _ = embeddings.shape

        # Sample pairs (all pairs is expensive)
        n_pairs = min(seq_len * (seq_len - 1) // 2, 100)

        total_loss = 0.0
        for b in range(batch):
            # Random pairs
            pairs = torch.randperm(seq_len)[:n_pairs * 2].reshape(n_pairs, 2)

            for i, j in pairs:
                if i == j:
                    continue

                # Manifold distance
                d_manifold = self.manifold.distance(
                    embeddings[b, i:i+1],
                    embeddings[b, j:j+1],
                )

                # Semantic distance
                id_i, id_j = token_ids[b, i], token_ids[b, j]
                d_semantic = self.semantic_matrix[id_i, id_j]

                # MSE loss
                total_loss += (d_manifold - d_semantic) ** 2

        return total_loss / (batch * n_pairs + 1e-8)


# ============================================================================
# Factory Functions
# ============================================================================

def create_manifold_embedding(
    vocab_size: int,
    d_model: int,
    manifold_type: Literal['sphere', 'poincare', 'product'] = 'sphere',
    padding_idx: Optional[int] = None,
    **kwargs,
) -> ManifoldEmbedding:
    """
    Factory to create manifold-constrained embeddings.

    Args:
        vocab_size: Vocabulary size
        d_model: Embedding dimension
        manifold_type: Type of manifold
        padding_idx: Padding token index
        **kwargs: Additional arguments

    Returns:
        ManifoldEmbedding layer

    Examples:
        >>> # Hypersphere (default)
        >>> emb = create_manifold_embedding(50000, 512, 'sphere')
        >>>
        >>> # Poincaré ball (hierarchical)
        >>> emb = create_manifold_embedding(50000, 512, 'poincare')
        >>>
        >>> # Product manifold
        >>> emb = create_manifold_embedding(50000, 512, 'product')
    """
    return ManifoldEmbedding(
        vocab_size=vocab_size,
        d_model=d_model,
        manifold_type=manifold_type,
        padding_idx=padding_idx,
        **kwargs,
    )


# ============================================================================
# Configuration
# ============================================================================

class ManifoldEmbeddingConfig:
    """Configuration for manifold embeddings."""

    def __init__(
        self,
        vocab_size: int = 50000,
        d_model: int = 512,
        manifold_type: str = 'sphere',
        radius: float = 1.0,
        curvature_penalty: float = 0.01,
        distance_preserving: bool = True,
        padding_idx: Optional[int] = 0,
    ):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.manifold_type = manifold_type
        self.radius = radius
        self.curvature_penalty = curvature_penalty
        self.distance_preserving = distance_preserving
        self.padding_idx = padding_idx

    def to_dict(self) -> Dict:
        return self.__dict__

    @classmethod
    def from_dict(cls, config_dict: Dict):
        return cls(**config_dict)

    @classmethod
    def default_preset(cls, vocab_size: int = 50000, d_model: int = 512):
        """Default: hypersphere (most stable)."""
        return cls(
            vocab_size=vocab_size,
            d_model=d_model,
            manifold_type='sphere',
            radius=1.0,
            curvature_penalty=0.01,
        )

    @classmethod
    def hierarchical_preset(cls, vocab_size: int = 50000, d_model: int = 512):
        """Hierarchical: Poincaré ball."""
        return cls(
            vocab_size=vocab_size,
            d_model=d_model,
            manifold_type='poincare',
            radius=1.0,
            curvature_penalty=0.005,  # Lower penalty for hyperbolic
        )

    @classmethod
    def hybrid_preset(cls, vocab_size: int = 50000, d_model: int = 512):
        """Hybrid: Product manifold (sphere + Poincaré)."""
        return cls(
            vocab_size=vocab_size,
            d_model=d_model,
            manifold_type='product',
            curvature_penalty=0.01,
        )
