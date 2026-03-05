"""
ShallowSeek Topology Module
============================

TOON (Topology-Optimized Ordered Network) - Sparse network topology management.

Implements three complementary approaches to sparsity:

1. **Lottery Ticket Hypothesis**: Find winning subnetworks at initialization
   - Magnitude pruning with rewinding
   - Iterative magnitude pruning (IMP)
   - Movement-based and gradient-based pruning

2. **Structured Topology**: Hardware-friendly sparse patterns
   - Block-sparse matrices (GPU tile-aligned)
   - Channel/neuron pruning
   - Attention head pruning
   - Topology optimization (preserve critical paths)

3. **Functional Clustering**: Semantic compression via neuron similarity
   - Activation-based clustering
   - Weight-based clustering
   - Cluster merging and pruning
   - Interpretability analysis

Quick Start:
    >>> from shallowseek.topology import (
    ...     extract_lottery_ticket,
    ...     create_sparse_topology,
    ...     cluster_and_prune,
    ... )

    >>> # Extract lottery ticket
    >>> ticket_mask, ticket_model = extract_lottery_ticket(
    ...     model=pretrained_model,
    ...     target_sparsity=0.7,  # 70% sparse
    ... )

    >>> # Create structured topology
    >>> topology = create_sparse_topology(
    ...     model=model,
    ...     topology_type='block',
    ...     sparsity=0.5,
    ... )

    >>> # Cluster-based pruning
    >>> pruned_model = cluster_and_prune(
    ...     model=model,
    ...     n_clusters=64,
    ...     dataloader=train_loader,
    ... )

ShallowSeek Sparse Architecture:
    Dense 670M → Lottery Ticket 200M → Quantize 4-bit → ~50MB model

    Effective compression:
    - 70% lottery ticket sparsity
    - 4-bit quantization (8x)
    - Total: ~100x compression
    - Memory: 670M × 4 bytes → ~50MB

Integration with Other Modules:
    topology/ ← Defines WHAT to prune
    optimization/ ← Defines HOW to train sparse
    quantization/ ← Further compresses sparse model
"""

__version__ = '0.1.0'
__author__ = 'ShallowSeek Team'

# ============================================================================
# Imports
# ============================================================================

from typing import Optional, Dict, List, Tuple, Literal
import torch
import torch.nn as nn

# Lottery Ticket
from .lottery_ticket import (
    LotteryTicketExtractor,
    MagnitudePruner,
    IterativeMagnitudePruner,
    GradientBasedPruner,
    MovementPruner,
    PruningMask,
    count_parameters,
    visualize_sparsity_distribution,
)

# Topology Masks
from .topology_mask import (
    TopologyType,
    TopologyConfig,
    BlockSparseMask,
    ChannelPruner,
    AttentionHeadPruner,
    TopologyOptimizer,
    visualize_topology,
)

# Clustering
from .clusters import (
    ActivationClusterer,
    WeightClusterer,
    ClusterBasedPruner,
    ClusterMerger,
    ClusterAnalyzer,
)


# ============================================================================
# Public API
# ============================================================================

__all__ = [
    # Lottery Ticket
    'LotteryTicketExtractor',
    'MagnitudePruner',
    'IterativeMagnitudePruner',
    'GradientBasedPruner',
    'MovementPruner',
    'PruningMask',
    'count_parameters',
    'visualize_sparsity_distribution',

    # Topology
    'TopologyType',
    'TopologyConfig',
    'BlockSparseMask',
    'ChannelPruner',
    'AttentionHeadPruner',
    'TopologyOptimizer',
    'visualize_topology',

    # Clustering
    'ActivationClusterer',
    'WeightClusterer',
    'ClusterBasedPruner',
    'ClusterMerger',
    'ClusterAnalyzer',

    # High-level functions
    'extract_lottery_ticket',
    'create_sparse_topology',
    'cluster_and_prune',
    'apply_combined_sparsity',
]


# ============================================================================
# High-Level API Functions
# ============================================================================

def extract_lottery_ticket(
    model: nn.Module,
    target_sparsity: float = 0.7,
    method: str = 'magnitude',
    use_iterative: bool = True,
    n_rounds: int = 10,
    initial_state: Optional[Dict] = None,
) -> Tuple[PruningMask, nn.Module]:
    """
    Extract lottery ticket from trained model.

    Args:
        model: Trained model
        target_sparsity: Target sparsity (0.7 = 70% pruned)
        method: 'magnitude', 'gradient', 'movement'
        use_iterative: Use iterative magnitude pruning
        n_rounds: Number of IMP rounds
        initial_state: Optional initial state for rewinding

    Returns:
        mask: Pruning mask (the "ticket")
        ticketed_model: Model with ticket applied

    Example:
        >>> # Extract 70% sparse lottery ticket
        >>> mask, ticket_model = extract_lottery_ticket(
        ...     model=trained_model,
        ...     target_sparsity=0.7,
        ...     use_iterative=True,
        ... )
        >>>
        >>> # Train the ticket
        >>> optimizer = torch.optim.AdamW(ticket_model.parameters())
        >>> # ... training loop ...
    """
    extractor = LotteryTicketExtractor(
        model=model,
        initial_state=initial_state,
        pruning_method=method,
        target_sparsity=target_sparsity,
    )

    mask, ticketed_model = extractor.extract_ticket(
        trained_model=model,
        use_iterative=use_iterative,
        n_rounds=n_rounds,
    )

    return mask, ticketed_model


def create_sparse_topology(
    model: nn.Module,
    topology_type: Literal['block', 'channel', 'head'] = 'block',
    sparsity: float = 0.5,
    block_size: Tuple[int, int] = (16, 16),
    optimize_topology: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Create structured sparse topology.

    Args:
        model: Model to create topology for
        topology_type: Type of structured sparsity
        sparsity: Target sparsity
        block_size: Block size (for block topology)
        optimize_topology: Optimize to preserve critical paths

    Returns:
        Dictionary of masks {layer_name: mask}

    Example:
        >>> # Block-sparse topology
        >>> masks = create_sparse_topology(
        ...     model=model,
        ...     topology_type='block',
        ...     block_size=(16, 16),
        ...     sparsity=0.5,
        ... )
        >>>
        >>> # Apply masks
        >>> for name, param in model.named_parameters():
        ...     if name in masks:
        ...         param.data *= masks[name]
    """
    masks = {}

    if topology_type == 'block':
        # Block-sparse masks
        for name, param in model.named_parameters():
            if 'weight' in name and param.dim() >= 2:
                block_mask = BlockSparseMask(
                    weight_shape=param.shape[:2],
                    block_size=block_size,
                    sparsity=sparsity,
                )
                block_mask.prune_blocks(param, method='magnitude')
                masks[name] = block_mask.get_weight_mask()

    elif topology_type == 'channel':
        # Channel pruning
        pruner = ChannelPruner(sparsity=sparsity)

        prev_kept = None
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                weight = module.weight.data
                bias = module.bias.data if module.bias is not None else None

                # Prune output channels
                _, _, kept = pruner.prune_output_channels(weight, bias)

                # Create mask
                mask = torch.zeros_like(weight)
                mask[kept] = 1.0

                # Handle input pruning from previous layer
                if prev_kept is not None:
                    in_mask = torch.zeros(weight.shape[1])
                    in_mask[prev_kept] = 1.0
                    mask = mask * in_mask.unsqueeze(0)

                masks[f'{name}.weight'] = mask
                prev_kept = kept

    elif topology_type == 'head':
        # Attention head pruning
        # (Would identify attention layers and prune heads)
        pass

    # Optimize topology
    if optimize_topology:
        config = TopologyConfig(
            preserve_skip_connections=True,
            preserve_bottlenecks=True,
        )
        optimizer = TopologyOptimizer(model, config)
        masks = optimizer.optimize_topology(masks)

    return masks


def cluster_and_prune(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    n_clusters: int = 64,
    cluster_method: str = 'activation',
    layer_names: Optional[List[str]] = None,
) -> nn.Module:
    """
    Prune model using functional clustering.

    Args:
        model: Model to prune
        dataloader: Data for activation collection
        n_clusters: Number of clusters (= output neurons after pruning)
        cluster_method: 'activation' or 'weight'
        layer_names: Layers to prune (None = all)

    Returns:
        Pruned model

    Example:
        >>> # Cluster-based pruning
        >>> pruned_model = cluster_and_prune(
        ...     model=model,
        ...     dataloader=train_loader,
        ...     n_clusters=64,
        ... )
    """
    pruner = ClusterBasedPruner(
        n_clusters=n_clusters,
        cluster_method=cluster_method,
    )

    pruned_model = model

    # Prune each layer
    for name, module in model.named_modules():
        if layer_names and name not in layer_names:
            continue

        if isinstance(module, nn.Linear):
            weight = module.weight.data
            bias = module.bias.data if module.bias is not None else None

            # Collect activations if needed
            if cluster_method == 'activation':
                clusterer = ActivationClusterer(n_clusters=n_clusters)
                activations = clusterer.collect_activations(
                    model, dataloader, name
                )
            else:
                activations = None

            # Prune
            pruned_weight, pruned_bias, kept = pruner.prune(
                weight, bias, activations
            )

            # Update module
            module.weight.data = pruned_weight
            if pruned_bias is not None:
                module.bias.data = pruned_bias

    return pruned_model


def apply_combined_sparsity(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    # Lottery ticket
    lottery_sparsity: float = 0.7,
    use_lottery: bool = True,
    # Structured topology
    topology_type: str = 'block',
    topology_sparsity: float = 0.5,
    use_topology: bool = True,
    # Clustering
    n_clusters: Optional[int] = None,
    use_clustering: bool = False,
) -> Tuple[nn.Module, Dict]:
    """
    Apply combined sparsity techniques.

    Combines lottery ticket, structured topology, and clustering.

    Args:
        model: Model to sparsify
        dataloader: Training data
        lottery_sparsity: Lottery ticket sparsity
        use_lottery: Apply lottery ticket
        topology_type: Type of structured sparsity
        topology_sparsity: Topology sparsity
        use_topology: Apply structured topology
        n_clusters: Number of clusters
        use_clustering: Apply clustering

    Returns:
        sparse_model: Sparsified model
        stats: Sparsity statistics

    Example:
        >>> # Full sparsification pipeline
        >>> sparse_model, stats = apply_combined_sparsity(
        ...     model=model,
        ...     dataloader=train_loader,
        ...     lottery_sparsity=0.7,
        ...     topology_type='block',
        ...     topology_sparsity=0.5,
        ... )
        >>>
        >>> print(f"Effective sparsity: {stats['total_sparsity']:.1%}")
    """
    sparse_model = model
    masks = {}
    stats = {}

    # 1. Lottery ticket
    if use_lottery:
        lottery_mask, sparse_model = extract_lottery_ticket(
            model=sparse_model,
            target_sparsity=lottery_sparsity,
        )
        masks['lottery'] = lottery_mask

        lottery_stats = count_parameters(sparse_model, lottery_mask)
        stats['lottery'] = lottery_stats

    # 2. Structured topology
    if use_topology:
        topology_masks = create_sparse_topology(
            model=sparse_model,
            topology_type=topology_type,
            sparsity=topology_sparsity,
        )

        # Apply topology masks
        for name, param in sparse_model.named_parameters():
            if name in topology_masks:
                param.data *= topology_masks[name].to(param.device)

        masks['topology'] = topology_masks

    # 3. Clustering
    if use_clustering and n_clusters:
        sparse_model = cluster_and_prune(
            model=sparse_model,
            dataloader=dataloader,
            n_clusters=n_clusters,
        )

        stats['clustering'] = {'n_clusters': n_clusters}

    # Compute total sparsity
    total_stats = count_parameters(sparse_model)
    stats['total'] = total_stats
    stats['total_sparsity'] = total_stats.get('sparsity', 0.0)

    return sparse_model, stats


# ============================================================================
# Visualization and Analysis
# ============================================================================

def analyze_sparsity_pattern(
    model: nn.Module,
    masks: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict:
    """
    Analyze sparsity patterns in model.

    Args:
        model: Model to analyze
        masks: Optional pruning masks

    Returns:
        Analysis results
    """
    analysis = {
        'layer_sparsity': {},
        'total_params': 0,
        'active_params': 0,
    }

    for name, param in model.named_parameters():
        n_params = param.numel()
        analysis['total_params'] += n_params

        if masks and name in masks:
            mask = masks[name]
            n_active = mask.sum().item()
        else:
            n_active = (param != 0).sum().item()

        analysis['active_params'] += n_active

        layer_sparsity = 1.0 - (n_active / n_params)
        analysis['layer_sparsity'][name] = layer_sparsity

    analysis['overall_sparsity'] = 1.0 - (
        analysis['active_params'] / analysis['total_params']
    )

    return analysis


def print_sparsity_summary(analysis: Dict):
    """Print human-readable sparsity summary."""
    print("=" * 60)
    print("Sparsity Analysis")
    print("=" * 60)

    print(f"\nTotal parameters: {analysis['total_params']:,}")
    print(f"Active parameters: {analysis['active_params']:,}")
    print(f"Overall sparsity: {analysis['overall_sparsity']:.1%}")

    print(f"\nLayer-wise sparsity:")
    for name, sparsity in sorted(analysis['layer_sparsity'].items()):
        bar_length = 40
        active = int(bar_length * (1 - sparsity))
        bar = "█" * active + "░" * (bar_length - active)
        print(f"  {name:40s} [{bar}] {sparsity:.1%}")


# ============================================================================
# Training Utilities
# ============================================================================

def get_sparse_parameters(
    model: nn.Module,
    masks: Dict[str, torch.Tensor],
) -> List[torch.Tensor]:
    """
    Get only the active (non-masked) parameters for optimization.

    Args:
        model: Sparse model
        masks: Pruning masks

    Returns:
        List of active parameters
    """
    active_params = []

    for name, param in model.named_parameters():
        if name in masks:
            # Only return param if it has active weights
            if masks[name].sum() > 0:
                active_params.append(param)
        else:
            active_params.append(param)

    return active_params


# ============================================================================
# Version Check
# ============================================================================

def check_dependencies():
    """Check required dependencies."""
    try:
        import torch
        assert torch.__version__ >= '2.0.0'
    except ImportError:
        raise ImportError("PyTorch >= 2.0.0 required")

    try:
        import sklearn
    except ImportError:
        print("Warning: scikit-learn not found. Clustering features will be limited.")

    return True


# Run check
check_dependencies()
