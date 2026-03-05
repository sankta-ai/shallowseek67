"""
Lottery Ticket Hypothesis Implementation
=========================================

Implements the Lottery Ticket Hypothesis for finding sparse subnetworks
that can train to comparable accuracy as dense networks.

Key Findings:
- Dense networks contain sparse "winning tickets"
- Tickets: subnetworks at initialization that train to full accuracy
- Can achieve 90% of dense performance with 10-30% of parameters
- Critical: Must rewind to early initialization values

Algorithm:
    1. Train dense network for n iterations
    2. Prune p% of smallest magnitude weights
    3. Reset remaining weights to initial values
    4. Train sparse network from scratch
    5. Repeat (iterative magnitude pruning)

ShallowSeek Application:
- Start: 670M dense parameters
- Target: 200M active parameters (70% sparse)
- Strategy: Structured + unstructured pruning
- Preservation: Keep critical paths for reasoning

References:
- Lottery Ticket Hypothesis: arXiv:1803.03635
- Stabilizing the Lottery Ticket: arXiv:1903.01611
- Linear Mode Connectivity: arXiv:1912.05671
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List, Tuple, Set, Callable
import numpy as np
from collections import defaultdict
import copy


# ============================================================================
# Pruning Masks
# ============================================================================

class PruningMask:
    """
    Sparse mask for lottery ticket pruning.

    Stores binary masks indicating which weights to keep/prune.
    """

    def __init__(
        self,
        masks: Dict[str, torch.Tensor],
        sparsity: float,
        method: str = 'magnitude',
    ):
        """
        Args:
            masks: Dictionary {layer_name: binary_mask}
            sparsity: Overall sparsity level (0.7 = 70% pruned)
            method: Pruning method used
        """
        self.masks = masks
        self.sparsity = sparsity
        self.method = method

    def apply(self, model: nn.Module) -> nn.Module:
        """Apply masks to model weights."""
        for name, param in model.named_parameters():
            if name in self.masks:
                mask = self.masks[name].to(param.device)
                param.data *= mask
        return model

    def register_hooks(self, model: nn.Module):
        """
        Register backward hooks to zero gradients of pruned weights.

        This ensures pruned weights stay at zero during training.
        """
        for name, param in model.named_parameters():
            if name in self.masks:
                mask = self.masks[name].to(param.device)

                def hook_factory(mask):
                    def hook(grad):
                        return grad * mask
                    return hook

                param.register_hook(hook_factory(mask))

    def get_sparsity_stats(self) -> Dict[str, float]:
        """Get sparsity statistics per layer."""
        stats = {}

        total_params = 0
        total_pruned = 0

        for name, mask in self.masks.items():
            n_params = mask.numel()
            n_pruned = (mask == 0).sum().item()

            total_params += n_params
            total_pruned += n_pruned

            layer_sparsity = n_pruned / n_params
            stats[name] = layer_sparsity

        stats['overall'] = total_pruned / total_params if total_params > 0 else 0

        return stats

    def save(self, path: str):
        """Save mask to file."""
        state = {
            'masks': {k: v.cpu() for k, v in self.masks.items()},
            'sparsity': self.sparsity,
            'method': self.method,
        }
        torch.save(state, path)

    @classmethod
    def load(cls, path: str) -> 'PruningMask':
        """Load mask from file."""
        state = torch.load(path)
        return cls(
            masks=state['masks'],
            sparsity=state['sparsity'],
            method=state.get('method', 'magnitude'),
        )


# ============================================================================
# Magnitude-based Pruning
# ============================================================================

class MagnitudePruner:
    """
    Magnitude-based pruning: Remove weights with smallest absolute values.

    Simple but effective baseline for lottery ticket extraction.
    """

    def __init__(
        self,
        sparsity: float = 0.5,
        structured: bool = False,
        granularity: str = 'weight',  # 'weight', 'neuron', 'channel', 'head'
    ):
        """
        Args:
            sparsity: Target sparsity (0.5 = prune 50%)
            structured: Use structured pruning
            granularity: Pruning granularity
        """
        self.sparsity = sparsity
        self.structured = structured
        self.granularity = granularity

    def prune(
        self,
        model: nn.Module,
        layer_names: Optional[List[str]] = None,
    ) -> PruningMask:
        """
        Prune model based on weight magnitudes.

        Args:
            model: Model to prune
            layer_names: Optional list of layers to prune (None = all)

        Returns:
            PruningMask with binary masks
        """
        # Collect all weights
        all_weights = []
        weight_dict = {}

        for name, param in model.named_parameters():
            if 'weight' not in name:
                continue

            if layer_names and not any(ln in name for ln in layer_names):
                continue

            weight_dict[name] = param.data.clone()
            all_weights.append(param.data.abs().flatten())

        if not all_weights:
            raise ValueError("No weights found to prune")

        # Global threshold
        all_weights_cat = torch.cat(all_weights)
        k = int(all_weights_cat.numel() * self.sparsity)
        threshold = torch.kthvalue(all_weights_cat, k).values

        # Create masks
        masks = {}
        for name, weight in weight_dict.items():
            if self.structured:
                mask = self._structured_mask(weight, threshold)
            else:
                mask = (weight.abs() > threshold).float()

            masks[name] = mask

        return PruningMask(masks, self.sparsity, method='magnitude')

    def _structured_mask(
        self,
        weight: torch.Tensor,
        threshold: float,
    ) -> torch.Tensor:
        """
        Create structured mask (neuron/channel level).

        Args:
            weight: Weight tensor [out_features, in_features]
            threshold: Pruning threshold

        Returns:
            Binary mask
        """
        if self.granularity == 'neuron':
            # Prune entire output neurons
            neuron_norms = weight.abs().sum(dim=1)  # [out_features]
            keep_neurons = neuron_norms > threshold

            mask = keep_neurons.unsqueeze(1).expand_as(weight).float()

        elif self.granularity == 'channel':
            # Prune entire input channels
            channel_norms = weight.abs().sum(dim=0)  # [in_features]
            keep_channels = channel_norms > threshold

            mask = keep_channels.unsqueeze(0).expand_as(weight).float()

        else:  # 'weight'
            # Fall back to unstructured
            mask = (weight.abs() > threshold).float()

        return mask


# ============================================================================
# Iterative Magnitude Pruning (IMP)
# ============================================================================

class IterativeMagnitudePruner:
    """
    Iterative Magnitude Pruning: Gradually increase sparsity.

    More stable than one-shot pruning for high sparsity targets.

    Algorithm:
        1. Train model for n iterations
        2. Prune p% of remaining weights
        3. Reset to initial weights
        4. Repeat for k rounds
    """

    def __init__(
        self,
        initial_sparsity: float = 0.0,
        final_sparsity: float = 0.9,
        n_rounds: int = 20,
        pruning_schedule: str = 'exponential',  # 'linear', 'exponential'
    ):
        """
        Args:
            initial_sparsity: Starting sparsity
            final_sparsity: Target final sparsity
            n_rounds: Number of pruning rounds
            pruning_schedule: How to schedule sparsity increase
        """
        self.initial_sparsity = initial_sparsity
        self.final_sparsity = final_sparsity
        self.n_rounds = n_rounds
        self.pruning_schedule = pruning_schedule

        # Compute sparsity schedule
        self.sparsity_schedule = self._compute_schedule()

    def _compute_schedule(self) -> List[float]:
        """Compute sparsity for each round."""
        if self.pruning_schedule == 'linear':
            # Linear increase
            sparsities = np.linspace(
                self.initial_sparsity,
                self.final_sparsity,
                self.n_rounds + 1
            )[1:]  # Skip initial

        elif self.pruning_schedule == 'exponential':
            # Exponential increase (more gradual early, aggressive late)
            # s_t = s_f - (s_f - s_0) * (1 - t/T)^3
            t = np.arange(1, self.n_rounds + 1)
            T = self.n_rounds
            sparsities = self.final_sparsity - (
                (self.final_sparsity - self.initial_sparsity) *
                ((1 - t / T) ** 3)
            )

        else:
            raise ValueError(f"Unknown schedule: {self.pruning_schedule}")

        return sparsities.tolist()

    def prune_round(
        self,
        model: nn.Module,
        round_idx: int,
    ) -> PruningMask:
        """
        Prune model for a specific round.

        Args:
            model: Model to prune
            round_idx: Current round (0-indexed)

        Returns:
            PruningMask for this round
        """
        target_sparsity = self.sparsity_schedule[round_idx]

        pruner = MagnitudePruner(sparsity=target_sparsity)
        mask = pruner.prune(model)

        return mask

    def get_schedule(self) -> List[float]:
        """Get full pruning schedule."""
        return self.sparsity_schedule


# ============================================================================
# Lottery Ticket Extraction
# ============================================================================

class LotteryTicketExtractor:
    """
    Extract lottery tickets from trained models.

    Full workflow:
    1. Train dense model
    2. Identify winning ticket (pruning mask)
    3. Rewind to initialization
    4. Apply mask and retrain
    """

    def __init__(
        self,
        model: nn.Module,
        initial_state: Optional[Dict] = None,
        pruning_method: str = 'magnitude',
        target_sparsity: float = 0.7,
    ):
        """
        Args:
            model: Model to extract ticket from
            initial_state: Initial model state (for rewinding)
            pruning_method: 'magnitude', 'gradient', 'movement'
            target_sparsity: Target sparsity level
        """
        self.model = model
        self.initial_state = initial_state
        self.pruning_method = pruning_method
        self.target_sparsity = target_sparsity

        # Store initial weights if not provided
        if self.initial_state is None:
            self.initial_state = copy.deepcopy(model.state_dict())

    def extract_ticket(
        self,
        trained_model: Optional[nn.Module] = None,
        use_iterative: bool = True,
        n_rounds: int = 10,
    ) -> Tuple[PruningMask, nn.Module]:
        """
        Extract lottery ticket from trained model.

        Args:
            trained_model: Trained model (uses self.model if None)
            use_iterative: Use iterative magnitude pruning
            n_rounds: Number of IMP rounds

        Returns:
            mask: Pruning mask (the "ticket")
            rewound_model: Model reset to initialization with mask
        """
        if trained_model is None:
            trained_model = self.model

        # Extract mask
        if use_iterative:
            imp = IterativeMagnitudePruner(
                initial_sparsity=0.0,
                final_sparsity=self.target_sparsity,
                n_rounds=n_rounds,
            )

            # Use final round mask
            mask = imp.prune_round(trained_model, n_rounds - 1)
        else:
            pruner = MagnitudePruner(sparsity=self.target_sparsity)
            mask = pruner.prune(trained_model)

        # Rewind to initialization
        rewound_model = copy.deepcopy(trained_model)
        rewound_model.load_state_dict(self.initial_state)

        # Apply mask
        mask.apply(rewound_model)
        mask.register_hooks(rewound_model)

        return mask, rewound_model

    def save_ticket(
        self,
        mask: PruningMask,
        path: str,
    ):
        """Save lottery ticket."""
        state = {
            'mask': mask,
            'initial_state': self.initial_state,
            'sparsity': self.target_sparsity,
            'method': self.pruning_method,
        }
        torch.save(state, path)

    @classmethod
    def load_ticket(
        cls,
        path: str,
        model: nn.Module,
    ) -> Tuple[PruningMask, nn.Module]:
        """
        Load lottery ticket and apply to model.

        Args:
            path: Path to saved ticket
            model: Model to apply ticket to

        Returns:
            mask: Loaded mask
            ticketed_model: Model with ticket applied
        """
        state = torch.load(path)

        mask = state['mask']
        initial_state = state['initial_state']

        # Apply initial state
        model.load_state_dict(initial_state)

        # Apply mask
        mask.apply(model)
        mask.register_hooks(model)

        return mask, model


# ============================================================================
# Advanced Pruning Methods
# ============================================================================

class GradientBasedPruner:
    """
    Prune based on gradient information.

    Intuition: Weights with large gradients are important for training.
    """

    def __init__(
        self,
        sparsity: float = 0.5,
        n_samples: int = 100,
    ):
        """
        Args:
            sparsity: Target sparsity
            n_samples: Number of samples to estimate gradients
        """
        self.sparsity = sparsity
        self.n_samples = n_samples

    def prune(
        self,
        model: nn.Module,
        dataloader: torch.utils.data.DataLoader,
        loss_fn: Callable,
    ) -> PruningMask:
        """
        Prune based on gradient magnitudes.

        Args:
            model: Model to prune
            dataloader: Data for gradient estimation
            loss_fn: Loss function

        Returns:
            PruningMask
        """
        model.train()

        # Accumulate gradients
        grad_accum = defaultdict(lambda: 0)

        for i, batch in enumerate(dataloader):
            if i >= self.n_samples:
                break

            model.zero_grad()

            # Forward and backward
            # (Placeholder - actual implementation would use real data)
            # loss = loss_fn(model(batch['input']), batch['target'])
            # loss.backward()

            # Accumulate gradient magnitudes
            for name, param in model.named_parameters():
                if param.grad is not None:
                    grad_accum[name] += param.grad.abs()

        # Average gradients
        for name in grad_accum:
            grad_accum[name] /= self.n_samples

        # Prune based on gradient magnitudes
        all_grads = torch.cat([g.flatten() for g in grad_accum.values()])
        k = int(all_grads.numel() * self.sparsity)
        threshold = torch.kthvalue(all_grads, k).values

        masks = {}
        for name, grad in grad_accum.items():
            masks[name] = (grad > threshold).float()

        return PruningMask(masks, self.sparsity, method='gradient')


class MovementPruner:
    """
    Movement pruning: Remove weights that move least during training.

    Reference: arXiv:2005.07683
    """

    def __init__(
        self,
        sparsity: float = 0.5,
    ):
        """
        Args:
            sparsity: Target sparsity
        """
        self.sparsity = sparsity

    def prune(
        self,
        initial_weights: Dict[str, torch.Tensor],
        final_weights: Dict[str, torch.Tensor],
    ) -> PruningMask:
        """
        Prune based on weight movement.

        Args:
            initial_weights: Weights at initialization
            final_weights: Weights after training

        Returns:
            PruningMask
        """
        # Compute movement
        movements = {}
        all_movements = []

        for name in initial_weights:
            if name in final_weights:
                movement = (final_weights[name] - initial_weights[name]).abs()
                movements[name] = movement
                all_movements.append(movement.flatten())

        # Global threshold
        all_movements_cat = torch.cat(all_movements)
        k = int(all_movements_cat.numel() * self.sparsity)
        threshold = torch.kthvalue(all_movements_cat, k).values

        # Create masks
        masks = {}
        for name, movement in movements.items():
            masks[name] = (movement > threshold).float()

        return PruningMask(masks, self.sparsity, method='movement')


# ============================================================================
# Utility Functions
# ============================================================================

def count_parameters(
    model: nn.Module,
    mask: Optional[PruningMask] = None,
) -> Dict[str, int]:
    """
    Count model parameters.

    Args:
        model: Model to count
        mask: Optional pruning mask

    Returns:
        Dictionary with parameter counts
    """
    total = sum(p.numel() for p in model.parameters())

    if mask is None:
        return {
            'total': total,
            'active': total,
            'pruned': 0,
            'sparsity': 0.0,
        }

    active = 0
    for name, param in model.named_parameters():
        if name in mask.masks:
            active += mask.masks[name].sum().item()
        else:
            active += param.numel()

    return {
        'total': total,
        'active': int(active),
        'pruned': total - int(active),
        'sparsity': 1.0 - (active / total),
    }


def visualize_sparsity_distribution(
    mask: PruningMask,
    bins: int = 20,
) -> Dict:
    """
    Analyze sparsity distribution across layers.

    Args:
        mask: Pruning mask
        bins: Number of histogram bins

    Returns:
        Sparsity distribution statistics
    """
    sparsities = []
    layer_names = []

    for name, m in mask.masks.items():
        sparsity = 1.0 - (m.sum() / m.numel()).item()
        sparsities.append(sparsity)
        layer_names.append(name)

    sparsities = np.array(sparsities)

    return {
        'mean_sparsity': float(sparsities.mean()),
        'std_sparsity': float(sparsities.std()),
        'min_sparsity': float(sparsities.min()),
        'max_sparsity': float(sparsities.max()),
        'layer_sparsities': dict(zip(layer_names, sparsities.tolist())),
        'histogram': np.histogram(sparsities, bins=bins)[0].tolist(),
    }


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == '__main__':
    """
    Example: Extract lottery ticket from a simple model
    """
    print("Example: Lottery Ticket Extraction")
    print("=" * 50)

    # Simple model
    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(128, 256)
            self.fc2 = nn.Linear(256, 256)
            self.fc3 = nn.Linear(256, 10)

        def forward(self, x):
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            return self.fc3(x)

    model = SimpleModel()

    print(f"\nOriginal model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create extractor (saves initial state)
    extractor = LotteryTicketExtractor(
        model=model,
        target_sparsity=0.7,
    )

    # Simulate training (just random weight changes for demo)
    for param in model.parameters():
        param.data += torch.randn_like(param) * 0.01

    # Extract ticket
    print("\nExtracting lottery ticket...")
    mask, ticketed_model = extractor.extract_ticket(
        trained_model=model,
        use_iterative=True,
        n_rounds=5,
    )

    # Statistics
    stats = count_parameters(ticketed_model, mask)
    print(f"\nLottery Ticket Statistics:")
    print(f"  Total parameters: {stats['total']:,}")
    print(f"  Active parameters: {stats['active']:,}")
    print(f"  Pruned parameters: {stats['pruned']:,}")
    print(f"  Sparsity: {stats['sparsity']:.1%}")

    # Layer-wise sparsity
    layer_stats = mask.get_sparsity_stats()
    print(f"\nLayer-wise Sparsity:")
    for name, sparsity in layer_stats.items():
        if name != 'overall':
            print(f"  {name}: {sparsity:.1%}")

    # Sparsity distribution
    dist = visualize_sparsity_distribution(mask)
    print(f"\nSparsity Distribution:")
    print(f"  Mean: {dist['mean_sparsity']:.3f}")
    print(f"  Std: {dist['std_sparsity']:.3f}")
    print(f"  Range: [{dist['min_sparsity']:.3f}, {dist['max_sparsity']:.3f}]")
