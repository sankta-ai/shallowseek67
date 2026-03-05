"""
Functional Clustering for Sparse Networks
==========================================

Groups neurons/channels by functional similarity for structured pruning.

Key Ideas:
- Similar neurons can be merged/pruned together
- Functional clusters preserve representational capacity
- Cluster-based pruning maintains model expressiveness
- Enables semantic compression

Clustering Methods:
1. Activation-based: Group by similar activation patterns
2. Weight-based: Group by similar weight vectors
3. Gradient-based: Group by similar gradient patterns
4. Functional: Group by task-specific behavior

Applications:
- Identify redundant neurons
- Guide structured pruning
- Create efficient ensembles
- Interpretability analysis

References:
- Neural Network Pruning via Similarity: arXiv:1611.06440
- Clustering for Model Compression
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, List, Tuple, Callable
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from collections import defaultdict


# ============================================================================
# Activation-based Clustering
# ============================================================================

class ActivationClusterer:
    """
    Cluster neurons by activation patterns.

    Similar neurons → similar responses to inputs → can be merged.
    """

    def __init__(
        self,
        n_clusters: int = 8,
        n_samples: int = 1000,
        distance_metric: str = 'cosine',  # 'cosine', 'euclidean'
    ):
        """
        Args:
            n_clusters: Number of clusters to form
            n_samples: Number of samples for activation collection
            distance_metric: Distance metric for clustering
        """
        self.n_clusters = n_clusters
        self.n_samples = n_samples
        self.distance_metric = distance_metric

    def collect_activations(
        self,
        model: nn.Module,
        dataloader: torch.utils.data.DataLoader,
        layer_name: str,
    ) -> torch.Tensor:
        """
        Collect activations for a specific layer.

        Args:
            model: Model to analyze
            dataloader: Data for activation collection
            layer_name: Name of layer to collect from

        Returns:
            Activations [n_samples, n_neurons]
        """
        activations = []

        # Hook to capture activations
        def hook_fn(module, input, output):
            # Flatten spatial dimensions if conv
            if output.dim() > 2:
                # [batch, channels, ...] -> [batch, channels]
                act = output.mean(dim=tuple(range(2, output.dim())))
            else:
                act = output

            activations.append(act.detach().cpu())

        # Register hook
        layer = dict(model.named_modules())[layer_name]
        handle = layer.register_forward_hook(hook_fn)

        # Collect activations
        model.eval()
        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                if i >= self.n_samples // batch[0].shape[0]:
                    break

                # Forward pass (placeholder)
                # model(batch['input'])

                # For demo, generate random activation
                if not activations:
                    n_neurons = 256  # Placeholder
                    activations.append(torch.randn(batch[0].shape[0], n_neurons))

        # Remove hook
        handle.remove()

        # Concatenate
        all_activations = torch.cat(activations, dim=0)[:self.n_samples]

        return all_activations

    def cluster(
        self,
        activations: torch.Tensor,
    ) -> Tuple[np.ndarray, Dict]:
        """
        Cluster neurons by activation patterns.

        Args:
            activations: [n_samples, n_neurons]

        Returns:
            labels: Cluster assignment for each neuron [n_neurons]
            stats: Clustering statistics
        """
        # Transpose: [n_neurons, n_samples]
        neuron_patterns = activations.T.cpu().numpy()

        # Normalize if using cosine distance
        if self.distance_metric == 'cosine':
            from sklearn.preprocessing import normalize
            neuron_patterns = normalize(neuron_patterns, norm='l2', axis=1)

        # Cluster
        if self.distance_metric == 'cosine':
            # Use KMeans for cosine (after normalization)
            clusterer = KMeans(
                n_clusters=self.n_clusters,
                random_state=42,
                n_init=10,
            )
        else:
            # Use Agglomerative for other metrics
            clusterer = AgglomerativeClustering(
                n_clusters=self.n_clusters,
                metric=self.distance_metric,
                linkage='average',
            )

        labels = clusterer.fit_predict(neuron_patterns)

        # Compute statistics
        stats = self._compute_stats(neuron_patterns, labels)

        return labels, stats

    def _compute_stats(
        self,
        patterns: np.ndarray,
        labels: np.ndarray,
    ) -> Dict:
        """Compute clustering quality statistics."""
        # Silhouette score (higher = better separated clusters)
        if len(np.unique(labels)) > 1:
            silhouette = silhouette_score(patterns, labels)
        else:
            silhouette = 0.0

        # Cluster sizes
        unique, counts = np.unique(labels, return_counts=True)
        cluster_sizes = dict(zip(unique, counts))

        # Intra-cluster variance
        variances = {}
        for cluster_id in unique:
            cluster_mask = labels == cluster_id
            cluster_patterns = patterns[cluster_mask]

            if len(cluster_patterns) > 1:
                variance = cluster_patterns.var(axis=0).mean()
                variances[cluster_id] = float(variance)

        return {
            'silhouette_score': float(silhouette),
            'cluster_sizes': cluster_sizes,
            'avg_cluster_size': float(np.mean(counts)),
            'intra_cluster_variance': variances,
        }


# ============================================================================
# Weight-based Clustering
# ============================================================================

class WeightClusterer:
    """
    Cluster neurons by weight similarity.

    Similar weight vectors → similar function → can be merged.
    """

    def __init__(
        self,
        n_clusters: int = 8,
        distance_metric: str = 'cosine',
    ):
        """
        Args:
            n_clusters: Number of clusters
            distance_metric: 'cosine' or 'euclidean'
        """
        self.n_clusters = n_clusters
        self.distance_metric = distance_metric

    def cluster(
        self,
        weight: torch.Tensor,
    ) -> Tuple[np.ndarray, Dict]:
        """
        Cluster neurons by weight vectors.

        Args:
            weight: Weight matrix [out_features, in_features]

        Returns:
            labels: Cluster labels [out_features]
            stats: Statistics
        """
        # Convert to numpy
        weight_np = weight.detach().cpu().numpy()

        # Normalize if cosine
        if self.distance_metric == 'cosine':
            from sklearn.preprocessing import normalize
            weight_np = normalize(weight_np, norm='l2', axis=1)

        # Cluster
        clusterer = KMeans(
            n_clusters=self.n_clusters,
            random_state=42,
            n_init=10,
        )

        labels = clusterer.fit_predict(weight_np)

        # Statistics
        stats = {
            'cluster_sizes': dict(zip(*np.unique(labels, return_counts=True))),
            'n_neurons': weight.shape[0],
        }

        return labels, stats


# ============================================================================
# Functional Pruning via Clustering
# ============================================================================

class ClusterBasedPruner:
    """
    Prune neurons based on functional clusters.

    Strategy:
    1. Cluster neurons by similarity
    2. Keep most important neuron per cluster
    3. Prune rest → N clusters = N neurons
    """

    def __init__(
        self,
        n_clusters: int = 64,
        cluster_method: str = 'activation',  # 'activation', 'weight'
        importance_metric: str = 'magnitude',  # 'magnitude', 'gradient', 'activation'
    ):
        """
        Args:
            n_clusters: Target number of clusters (= neurons after pruning)
            cluster_method: Clustering method
            importance_metric: How to rank neurons within cluster
        """
        self.n_clusters = n_clusters
        self.cluster_method = cluster_method
        self.importance_metric = importance_metric

    def prune(
        self,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        activations: Optional[torch.Tensor] = None,
        gradients: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], List[int]]:
        """
        Prune via clustering.

        Args:
            weight: [out_features, in_features]
            bias: Optional [out_features]
            activations: Optional [n_samples, out_features]
            gradients: Optional [out_features, in_features]

        Returns:
            pruned_weight: Pruned weight
            pruned_bias: Pruned bias
            kept_indices: Indices of kept neurons
        """
        # Cluster neurons
        if self.cluster_method == 'activation' and activations is not None:
            clusterer = ActivationClusterer(n_clusters=self.n_clusters)
            labels, _ = clusterer.cluster(activations)
        else:  # weight-based
            clusterer = WeightClusterer(n_clusters=self.n_clusters)
            labels, _ = clusterer.cluster(weight)

        # Compute neuron importance
        if self.importance_metric == 'magnitude':
            importance = weight.abs().mean(dim=1).cpu().numpy()
        elif self.importance_metric == 'gradient' and gradients is not None:
            importance = gradients.abs().mean(dim=1).cpu().numpy()
        elif self.importance_metric == 'activation' and activations is not None:
            importance = activations.abs().mean(dim=0).cpu().numpy()
        else:
            # Fallback
            importance = weight.abs().mean(dim=1).cpu().numpy()

        # Select most important neuron per cluster
        kept_indices = []
        for cluster_id in range(self.n_clusters):
            cluster_mask = labels == cluster_id
            cluster_neurons = np.where(cluster_mask)[0]

            if len(cluster_neurons) > 0:
                # Find most important in this cluster
                cluster_importance = importance[cluster_neurons]
                best_idx = cluster_neurons[cluster_importance.argmax()]
                kept_indices.append(best_idx)

        kept_indices = sorted(kept_indices)

        # Prune
        pruned_weight = weight[kept_indices]
        pruned_bias = bias[kept_indices] if bias is not None else None

        return pruned_weight, pruned_bias, kept_indices


# ============================================================================
# Cluster Merging
# ============================================================================

class ClusterMerger:
    """
    Merge similar clusters/neurons to reduce redundancy.

    Instead of pruning, average similar neurons → maintains capacity.
    """

    def __init__(
        self,
        merge_strategy: str = 'average',  # 'average', 'weighted', 'best'
    ):
        """
        Args:
            merge_strategy: How to merge neurons in same cluster
        """
        self.merge_strategy = merge_strategy

    def merge(
        self,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        labels: np.ndarray,
        importance: Optional[np.ndarray] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Merge neurons within same cluster.

        Args:
            weight: [out_features, in_features]
            bias: Optional [out_features]
            labels: Cluster labels [out_features]
            importance: Optional importance scores [out_features]

        Returns:
            merged_weight: [n_clusters, in_features]
            merged_bias: [n_clusters]
        """
        n_clusters = len(np.unique(labels))
        in_features = weight.shape[1]

        merged_weight = torch.zeros(n_clusters, in_features, device=weight.device)
        merged_bias = torch.zeros(n_clusters, device=weight.device) if bias is not None else None

        for cluster_id in range(n_clusters):
            cluster_mask = labels == cluster_id
            cluster_neurons = np.where(cluster_mask)[0]

            if len(cluster_neurons) == 0:
                continue

            # Get weights for this cluster
            cluster_weights = weight[cluster_neurons]

            # Merge based on strategy
            if self.merge_strategy == 'average':
                merged_weight[cluster_id] = cluster_weights.mean(dim=0)
                if bias is not None:
                    merged_bias[cluster_id] = bias[cluster_neurons].mean()

            elif self.merge_strategy == 'weighted' and importance is not None:
                # Weighted average by importance
                cluster_importance = importance[cluster_neurons]
                weights_norm = cluster_importance / cluster_importance.sum()

                for i, idx in enumerate(cluster_neurons):
                    merged_weight[cluster_id] += cluster_weights[i] * weights_norm[i]
                    if bias is not None:
                        merged_bias[cluster_id] += bias[idx] * weights_norm[i]

            elif self.merge_strategy == 'best' and importance is not None:
                # Keep best neuron in cluster
                cluster_importance = importance[cluster_neurons]
                best_idx = cluster_neurons[cluster_importance.argmax()]

                merged_weight[cluster_id] = weight[best_idx]
                if bias is not None:
                    merged_bias[cluster_id] = bias[best_idx]

        return merged_weight, merged_bias


# ============================================================================
# Cluster Analysis
# ============================================================================

class ClusterAnalyzer:
    """
    Analyze functional clusters for interpretability.

    Helps understand what each cluster represents.
    """

    def __init__(self):
        pass

    def analyze_clusters(
        self,
        labels: np.ndarray,
        activations: torch.Tensor,
        class_labels: Optional[torch.Tensor] = None,
    ) -> Dict:
        """
        Analyze what each cluster responds to.

        Args:
            labels: Cluster labels [n_neurons]
            activations: [n_samples, n_neurons]
            class_labels: Optional [n_samples] task labels

        Returns:
            Analysis results
        """
        n_clusters = len(np.unique(labels))
        n_samples, n_neurons = activations.shape

        analysis = {
            'cluster_selectivity': {},
            'cluster_activations': {},
        }

        for cluster_id in range(n_clusters):
            cluster_mask = labels == cluster_id
            cluster_neurons = np.where(cluster_mask)[0]

            if len(cluster_neurons) == 0:
                continue

            # Get activations for this cluster
            cluster_acts = activations[:, cluster_neurons]

            # Average activation pattern
            avg_activation = cluster_acts.mean(dim=1)  # [n_samples]

            analysis['cluster_activations'][cluster_id] = {
                'mean': float(avg_activation.mean()),
                'std': float(avg_activation.std()),
                'sparsity': float((avg_activation == 0).float().mean()),
            }

            # If we have class labels, compute selectivity
            if class_labels is not None:
                selectivity = self._compute_selectivity(
                    avg_activation,
                    class_labels,
                )
                analysis['cluster_selectivity'][cluster_id] = selectivity

        return analysis

    def _compute_selectivity(
        self,
        activations: torch.Tensor,
        class_labels: torch.Tensor,
    ) -> Dict:
        """
        Compute cluster selectivity for different classes.

        Returns which classes this cluster responds to most.
        """
        unique_classes = class_labels.unique()

        class_activations = {}
        for class_id in unique_classes:
            class_mask = class_labels == class_id
            class_acts = activations[class_mask]

            class_activations[int(class_id)] = float(class_acts.mean())

        # Find most selective class
        best_class = max(class_activations, key=class_activations.get)

        return {
            'class_activations': class_activations,
            'most_selective': best_class,
            'selectivity_ratio': class_activations[best_class] / (sum(class_activations.values()) / len(class_activations) + 1e-8),
        }


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == '__main__':
    """
    Example: Cluster-based pruning
    """
    print("Example: Functional Clustering & Pruning")
    print("=" * 50)

    # Simulate a layer
    n_neurons = 256
    in_features = 512
    n_samples = 100

    weight = torch.randn(n_neurons, in_features)
    bias = torch.randn(n_neurons)
    activations = torch.randn(n_samples, n_neurons)

    # Cluster neurons
    print("\n1. Clustering neurons...")
    clusterer = ActivationClusterer(n_clusters=8)
    labels, stats = clusterer.cluster(activations)

    print(f"   Silhouette score: {stats['silhouette_score']:.3f}")
    print(f"   Cluster sizes: {stats['cluster_sizes']}")
    print(f"   Avg cluster size: {stats['avg_cluster_size']:.1f}")

    # Prune via clustering
    print("\n2. Pruning via clustering...")
    pruner = ClusterBasedPruner(
        n_clusters=64,  # Reduce to 64 neurons
        cluster_method='activation',
    )

    pruned_weight, pruned_bias, kept = pruner.prune(
        weight, bias, activations
    )

    print(f"   Original neurons: {n_neurons}")
    print(f"   Pruned neurons: {pruned_weight.shape[0]}")
    print(f"   Compression: {n_neurons / pruned_weight.shape[0]:.2f}x")

    # Merge clusters
    print("\n3. Merging clusters...")
    merger = ClusterMerger(merge_strategy='average')

    merged_weight, merged_bias = merger.merge(
        weight, bias, labels
    )

    print(f"   Merged neurons: {merged_weight.shape[0]}")

    # Analyze clusters
    print("\n4. Analyzing clusters...")
    analyzer = ClusterAnalyzer()

    # Simulate class labels
    class_labels = torch.randint(0, 10, (n_samples,))

    analysis = analyzer.analyze_clusters(labels, activations, class_labels)

    print(f"   Clusters analyzed: {len(analysis['cluster_activations'])}")
    print(f"   Sample cluster stats:")
    for cid in list(analysis['cluster_activations'].keys())[:3]:
        stats = analysis['cluster_activations'][cid]
        print(f"     Cluster {cid}: mean={stats['mean']:.3f}, "
              f"std={stats['std']:.3f}, sparsity={stats['sparsity']:.1%}")
