"""
ShallowSeek Embedding Layer
============================

Multi-level semantic embeddings with geometric constraints.

This package implements the embedding layer for ShallowSeek, which converts
token IDs into rich semantic representations through:

1. Manifold-Constrained Embeddings: Geometric constraints for stability
2. Semantic Layering: Multi-level semantic projection
   - Lexical: Surface form
   - Conceptual: Entities, actions, relations
   - Logical: Causality, entailment
   - Agentic: Goals, tools, actions

Quick Start:
    >>> from shallowseek.embedding import create_shallowseek_embedding
    >>>
    >>> # Create complete embedding layer
    >>> embedding = create_shallowseek_embedding(
    ...     vocab_size=50000,
    ...     d_model=512,
    ...     manifold_type='sphere',
    ...     use_semantic_layers=True,
    ... )
    >>>
    >>> # Forward pass
    >>> input_ids = torch.randint(0, 50000, (2, 128))
    >>> embeddings = embedding(input_ids)

Architecture:
    Token IDs
      ↓
    Manifold Embedding (geometric constraint)
      ↓
    ├─ Lexical Layer
    ├─ Conceptual Layer
    ├─ Logical Layer
    └─ Agentic Layer
      ↓
    Fusion
      ↓
    Final Embeddings

Design Philosophy:
    "Embeddings are not just vectors, they're geometric objects
     with semantic structure"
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
    'create_shallowseek_embedding',
    'ShallowSeekEmbedding',

    # ========================================================================
    # Manifold Embeddings
    # ========================================================================
    'ManifoldEmbedding',
    'ManifoldConstraint',
    'HypersphericalConstraint',
    'PoincareBallConstraint',
    'ProductManifoldConstraint',
    'SemanticDistanceLoss',
    'create_manifold_embedding',
    'ManifoldEmbeddingConfig',

    # ========================================================================
    # Semantic Layers
    # ========================================================================
    'MultiLayerSemanticEmbedding',
    'SemanticLayer',
    'LexicalLayer',
    'ConceptualLayer',
    'LogicalLayer',
    'AgenticLayer',
    'SemanticLayerFusion',
    'create_semantic_embedding',
    'SemanticLayerConfig',

    # ========================================================================
    # Configurations
    # ========================================================================
    'EmbeddingConfig',

    # ========================================================================
    # Utilities
    # ========================================================================
    'estimate_embedding_memory',
    'visualize_embedding_manifold',
]


# ============================================================================
# Imports
# ============================================================================

import torch
import torch.nn as nn
from typing import Optional, Dict, Literal, Tuple

# Manifold embeddings
from .manifold_embed import (
    ManifoldEmbedding,
    ManifoldConstraint,
    HypersphericalConstraint,
    PoincareBallConstraint,
    ProductManifoldConstraint,
    SemanticDistanceLoss,
    create_manifold_embedding,
    ManifoldEmbeddingConfig,
)

# Semantic layers
from .semantic_layers import (
    MultiLayerSemanticEmbedding,
    SemanticLayer,
    LexicalLayer,
    ConceptualLayer,
    LogicalLayer,
    AgenticLayer,
    SemanticLayerFusion,
    create_semantic_embedding,
    SemanticLayerConfig,
)


# ============================================================================
# Unified Configuration
# ============================================================================

class EmbeddingConfig:
    """
    Complete configuration for ShallowSeek embeddings.

    Combines manifold and semantic layer configurations.
    """

    def __init__(
        self,
        # Basic
        vocab_size: int = 50000,
        d_model: int = 512,
        padding_idx: Optional[int] = 0,

        # Manifold
        manifold_type: Literal['sphere', 'poincare', 'product', 'euclidean'] = 'sphere',
        manifold_radius: float = 1.0,
        curvature_penalty: float = 0.01,

        # Semantic layers
        use_semantic_layers: bool = True,
        fusion_strategy: Literal['concat', 'weighted', 'attention'] = 'attention',
        enable_lexical: bool = True,
        enable_conceptual: bool = True,
        enable_logical: bool = True,
        enable_agentic: bool = True,

        # Optimization
        dropout: float = 0.1,
        init_std: float = 0.02,
    ):
        # Basic
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.padding_idx = padding_idx

        # Manifold
        self.manifold_type = manifold_type
        self.manifold_radius = manifold_radius
        self.curvature_penalty = curvature_penalty

        # Semantic
        self.use_semantic_layers = use_semantic_layers
        self.fusion_strategy = fusion_strategy
        self.enable_lexical = enable_lexical
        self.enable_conceptual = enable_conceptual
        self.enable_logical = enable_logical
        self.enable_agentic = enable_agentic

        # Optimization
        self.dropout = dropout
        self.init_std = init_std

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return self.__dict__.copy()

    @classmethod
    def from_dict(cls, config_dict: Dict):
        """Create from dictionary."""
        return cls(**config_dict)

    @classmethod
    def default_preset(cls, vocab_size: int = 50000, d_model: int = 512):
        """Default: sphere + full semantic layers."""
        return cls(
            vocab_size=vocab_size,
            d_model=d_model,
            manifold_type='sphere',
            use_semantic_layers=True,
            fusion_strategy='attention',
        )

    @classmethod
    def mobile_preset(cls, vocab_size: int = 50000, d_model: int = 512):
        """Mobile: sphere + limited semantic layers."""
        return cls(
            vocab_size=vocab_size,
            d_model=d_model,
            manifold_type='sphere',
            use_semantic_layers=True,
            fusion_strategy='weighted',  # Faster
            enable_lexical=True,
            enable_conceptual=True,
            enable_logical=False,  # Skip
            enable_agentic=False,  # Skip
            dropout=0.0,
        )

    @classmethod
    def agentic_preset(cls, vocab_size: int = 50000, d_model: int = 512):
        """Agentic: full layers with enhanced agentic."""
        return cls(
            vocab_size=vocab_size,
            d_model=d_model,
            manifold_type='sphere',
            use_semantic_layers=True,
            fusion_strategy='attention',
            enable_lexical=True,
            enable_conceptual=True,
            enable_logical=True,
            enable_agentic=True,
        )

    @classmethod
    def hierarchical_preset(cls, vocab_size: int = 50000, d_model: int = 512):
        """Hierarchical: Poincaré + full semantic."""
        return cls(
            vocab_size=vocab_size,
            d_model=d_model,
            manifold_type='poincare',  # Hyperbolic for hierarchy
            use_semantic_layers=True,
            fusion_strategy='attention',
        )

    @classmethod
    def simple_preset(cls, vocab_size: int = 50000, d_model: int = 512):
        """Simple: just manifold, no semantic layers."""
        return cls(
            vocab_size=vocab_size,
            d_model=d_model,
            manifold_type='sphere',
            use_semantic_layers=False,
        )


# ============================================================================
# Unified Embedding Layer
# ============================================================================

class ShallowSeekEmbedding(nn.Module):
    """
    Complete ShallowSeek embedding layer.

    Combines manifold constraints and semantic layering into
    a single, unified embedding module.

    This is the main interface for ShallowSeek embeddings.
    """

    def __init__(
        self,
        config: EmbeddingConfig,
    ):
        """
        Args:
            config: Complete embedding configuration
        """
        super().__init__()
        self.config = config

        # Create manifold embedding
        self.manifold_embedding = create_manifold_embedding(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            manifold_type=config.manifold_type,
            padding_idx=config.padding_idx,
            manifold_kwargs={
                'radius': config.manifold_radius,
            },
            curvature_penalty=config.curvature_penalty,
            init_std=config.init_std,
        )

        # Optionally add semantic layers
        if config.use_semantic_layers:
            self.semantic_layers = create_semantic_embedding(
                vocab_size=config.vocab_size,
                d_model=config.d_model,
                base_embedding=self.manifold_embedding,
                fusion_strategy=config.fusion_strategy,
                mobile_optimized=not (config.enable_logical and config.enable_agentic),
            )
        else:
            self.semantic_layers = None

    def forward(
        self,
        input_ids: torch.Tensor,
        return_manifold_only: bool = False,
        return_layer_outputs: bool = False,
        return_losses: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        """
        Forward pass through embedding layer.

        Args:
            input_ids: Token IDs [batch, seq_len]
            return_manifold_only: Return only manifold embeddings
            return_layer_outputs: Return individual semantic layers
            return_losses: Return regularization losses

        Returns:
            embeddings: Final embeddings [batch, seq_len, d_model]
            info: Optional dictionary with additional info
        """
        # Get manifold embeddings
        manifold_emb, distances = self.manifold_embedding(
            input_ids,
            return_distances=return_losses,
        )

        # Return early if no semantic layers
        if return_manifold_only or self.semantic_layers is None:
            info = None
            if return_losses:
                info = {
                    'curvature_loss': self.manifold_embedding.get_curvature_loss(manifold_emb),
                }
            return manifold_emb, info

        # Forward through semantic layers
        embeddings, layer_outputs = self.semantic_layers(
            input_ids,
            return_layer_outputs=return_layer_outputs,
        )

        # Collect info
        info = None
        if return_layer_outputs or return_losses:
            info = {}

            if return_layer_outputs and layer_outputs:
                info['layer_outputs'] = layer_outputs

            if return_losses:
                info['curvature_loss'] = self.manifold_embedding.get_curvature_loss(manifold_emb)
                # Could add more losses here

        return embeddings, info

    def get_embedding_matrix(self) -> torch.Tensor:
        """Get full embedding matrix (for output projection)."""
        return self.manifold_embedding.get_embedding_matrix()

    def project_embeddings_(self):
        """Project embeddings back onto manifold (for training stability)."""
        self.manifold_embedding.project_embeddings_()


# ============================================================================
# Factory Functions
# ============================================================================

def create_shallowseek_embedding(
    vocab_size: int = 50000,
    d_model: int = 512,
    manifold_type: Literal['sphere', 'poincare', 'product'] = 'sphere',
    use_semantic_layers: bool = True,
    padding_idx: Optional[int] = 0,
    config: Optional[EmbeddingConfig] = None,
    preset: Optional[Literal['default', 'mobile', 'agentic', 'hierarchical', 'simple']] = None,
) -> ShallowSeekEmbedding:
    """
    Factory to create ShallowSeek embedding layer.

    This is the main entry point for creating embeddings.

    Args:
        vocab_size: Vocabulary size
        d_model: Embedding dimension
        manifold_type: Type of manifold constraint
        use_semantic_layers: Enable semantic layering
        padding_idx: Padding token index
        config: Optional explicit configuration
        preset: Use preset configuration

    Returns:
        ShallowSeekEmbedding layer

    Examples:
        >>> # Default (sphere + semantic layers)
        >>> emb = create_shallowseek_embedding(50000, 512)
        >>>
        >>> # Mobile preset
        >>> emb = create_shallowseek_embedding(50000, 512, preset='mobile')
        >>>
        >>> # Custom config
        >>> config = EmbeddingConfig.agentic_preset(50000, 512)
        >>> emb = create_shallowseek_embedding(config=config)
    """
    # Use preset if specified
    if preset is not None:
        if preset == 'default':
            config = EmbeddingConfig.default_preset(vocab_size, d_model)
        elif preset == 'mobile':
            config = EmbeddingConfig.mobile_preset(vocab_size, d_model)
        elif preset == 'agentic':
            config = EmbeddingConfig.agentic_preset(vocab_size, d_model)
        elif preset == 'hierarchical':
            config = EmbeddingConfig.hierarchical_preset(vocab_size, d_model)
        elif preset == 'simple':
            config = EmbeddingConfig.simple_preset(vocab_size, d_model)
        else:
            raise ValueError(f"Unknown preset: {preset}")

    # Create config if not provided
    if config is None:
        config = EmbeddingConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            manifold_type=manifold_type,
            use_semantic_layers=use_semantic_layers,
            padding_idx=padding_idx,
        )

    # Create embedding
    return ShallowSeekEmbedding(config)


# ============================================================================
# Utilities
# ============================================================================

def estimate_embedding_memory(
    config: EmbeddingConfig,
) -> Dict[str, float]:
    """
    Estimate memory footprint of embedding layer.

    Args:
        config: Embedding configuration

    Returns:
        Memory estimates (in MB)
    """
    # Base manifold embedding
    manifold_params = config.vocab_size * config.d_model

    # Semantic layers (approximate)
    semantic_params = 0
    if config.use_semantic_layers:
        # Each layer roughly doubles params
        n_active_layers = sum([
            config.enable_lexical,
            config.enable_conceptual,
            config.enable_logical,
            config.enable_agentic,
        ])
        semantic_params = config.d_model * config.d_model * n_active_layers * 3

    # Total
    total_params = manifold_params + semantic_params

    # Convert to MB (float32)
    params_mb = total_params * 4 / (1024 ** 2)

    return {
        'manifold_params': manifold_params,
        'semantic_params': semantic_params,
        'total_params': total_params,
        'memory_mb': params_mb,
    }


def visualize_embedding_manifold(
    embedding: ShallowSeekEmbedding,
    token_ids: torch.Tensor,
    method: Literal['pca', 'tsne', 'umap'] = 'pca',
    n_components: int = 2,
) -> Tuple[torch.Tensor, Dict]:
    """
    Visualize embedding manifold in 2D/3D.

    Args:
        embedding: ShallowSeek embedding layer
        token_ids: Tokens to visualize [n_tokens]
        method: Dimensionality reduction method
        n_components: Number of components (2 or 3)

    Returns:
        coordinates: Reduced coordinates [n_tokens, n_components]
        info: Visualization info
    """
    # Get embeddings
    with torch.no_grad():
        emb, _ = embedding(token_ids.unsqueeze(0))
        emb = emb.squeeze(0)  # [n_tokens, d_model]

    # Dimensionality reduction
    emb_np = emb.cpu().numpy()

    if method == 'pca':
        from sklearn.decomposition import PCA
        reducer = PCA(n_components=n_components)
    elif method == 'tsne':
        from sklearn.manifold import TSNE
        reducer = TSNE(n_components=n_components)
    elif method == 'umap':
        try:
            import umap
            reducer = umap.UMAP(n_components=n_components)
        except ImportError:
            print("UMAP not installed, falling back to PCA")
            from sklearn.decomposition import PCA
            reducer = PCA(n_components=n_components)

    coords = reducer.fit_transform(emb_np)
    coords = torch.from_numpy(coords)

    info = {
        'method': method,
        'n_components': n_components,
        'n_tokens': len(token_ids),
    }

    if method == 'pca' and hasattr(reducer, 'explained_variance_ratio_'):
        info['explained_variance'] = reducer.explained_variance_ratio_.tolist()

    return coords, info


def print_embedding_summary():
    """Print embedding architecture summary."""
    summary = """
    ╔═══════════════════════════════════════════════════════════════╗
    ║         ShallowSeek Embedding Architecture                    ║
    ╚═══════════════════════════════════════════════════════════════╝

    Two-Stage Design:

    ┌─────────────────────────────────────────────────────────────┐
    │  Stage 1: Manifold-Constrained Embedding                    │
    │  ─────────────────────────────────────                      │
    │  • Geometric constraint (sphere/Poincaré)                   │
    │  • Stable gradient flow                                     │
    │  • Prevents drift during pruning                            │
    │  • Anti-hallucination properties                            │
    └─────────────────────────────────────────────────────────────┘
                            ↓
    ┌─────────────────────────────────────────────────────────────┐
    │  Stage 2: Multi-Layer Semantic Projection                   │
    │  ────────────────────────────────────────                   │
    │  • Lexical:     Surface form, morphology                    │
    │  • Conceptual:  Entities, actions, relations                │
    │  • Logical:     Causality, entailment                       │
    │  • Agentic:     Goals, tools, actions                       │
    │                                                             │
    │  Fusion: Attention/Weighted/Concat                          │
    └─────────────────────────────────────────────────────────────┘

    Manifold Types:
      • Sphere:     Most stable, general purpose
      • Poincaré:   Hierarchical structures, taxonomy
      • Product:    Hybrid (sphere + Poincaré)
      • Euclidean:  No constraint (baseline)

    Quick Start:
      >>> from shallowseek.embedding import create_shallowseek_embedding
      >>>
      >>> # Default (recommended)
      >>> emb = create_shallowseek_embedding(50000, 512)
      >>>
      >>> # Mobile-optimized
      >>> emb = create_shallowseek_embedding(50000, 512, preset='mobile')
      >>>
      >>> # Agentic (for tool use)
      >>> emb = create_shallowseek_embedding(50000, 512, preset='agentic')

    Presets:
      • default:      Sphere + full semantic layers
      • mobile:       Sphere + lexical/conceptual only
      • agentic:      Full layers, enhanced agentic
      • hierarchical: Poincaré + full semantic
      • simple:       Just manifold, no semantic layers
    """
    print(summary)


# Add to __all__
__all__ += ['print_embedding_summary']


# ============================================================================
# Presets (Convenience Functions)
# ============================================================================

def create_mobile_embedding(vocab_size: int = 50000, d_model: int = 512) -> ShallowSeekEmbedding:
    """Shortcut for mobile preset."""
    return create_shallowseek_embedding(vocab_size, d_model, preset='mobile')


def create_agentic_embedding(vocab_size: int = 50000, d_model: int = 512) -> ShallowSeekEmbedding:
    """Shortcut for agentic preset."""
    return create_shallowseek_embedding(vocab_size, d_model, preset='agentic')


def create_hierarchical_embedding(vocab_size: int = 50000, d_model: int = 512) -> ShallowSeekEmbedding:
    """Shortcut for hierarchical preset."""
    return create_shallowseek_embedding(vocab_size, d_model, preset='hierarchical')


# Add to __all__
__all__ += [
    'create_mobile_embedding',
    'create_agentic_embedding',
    'create_hierarchical_embedding',
]
