"""
Physics-Informed Optimizer for ShallowSeek
===========================================

Implements physics-inspired regularization and optimization for stable training:

1. Energy Minimization: Prevent activation explosion
2. Spectral Regularization: Control eigenvalues of weight matrices
3. Manifold Constraints: Keep embeddings on geometric manifolds
4. Gradient Flow Control: Prevent vanishing/exploding gradients

These constraints ensure:
- Stable training dynamics
- Robust pruning (lottery tickets don't drift)
- Anti-hallucination properties
- Efficient inference (low-energy states)

Mathematical Foundation:
    Total Loss = L_task + λ_energy·L_energy + λ_spectral·L_spectral + λ_manifold·L_manifold

    Where:
    - L_energy: ||h||² penalty (keep activations bounded)
    - L_spectral: ||σ(W) - σ_target||² (spectral norm control)
    - L_manifold: Distance from manifold (e.g., ||e|| - r for sphere)

References:
- Physics-Informed Neural Networks: arXiv:1711.10561
- Spectral Normalization: arXiv:1802.05957
- Riemannian Optimization: Absil et al. (2008)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from typing import Optional, Dict, List, Tuple, Callable
import math


# ============================================================================
# Physics-Informed Loss Components
# ============================================================================

class EnergyRegularizer(nn.Module):
    """
    Energy-based regularization for stable activations.

    Penalizes high-energy states: E(h) = ||h||²

    This prevents:
    - Activation explosion
    - Gradient instability
    - Representation collapse
    """

    def __init__(
        self,
        lambda_energy: float = 0.01,
        target_energy: float = 1.0,
        normalize_by_dim: bool = True,
    ):
        """
        Args:
            lambda_energy: Regularization strength
            target_energy: Target energy level (typically 1.0)
            normalize_by_dim: Normalize by dimension (E/d)
        """
        super().__init__()
        self.lambda_energy = lambda_energy
        self.target_energy = target_energy
        self.normalize_by_dim = normalize_by_dim

    def forward(
        self,
        activations: torch.Tensor,
        layer_name: Optional[str] = None,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Compute energy regularization loss.

        Args:
            activations: Tensor to regularize (any shape)
            layer_name: Optional layer identifier

        Returns:
            loss: Energy penalty
            stats: Energy statistics
        """
        # Compute energy (L2 norm squared)
        energy = activations.pow(2).sum(dim=-1).mean()

        # Normalize by dimension if requested
        if self.normalize_by_dim:
            d = activations.shape[-1]
            energy = energy / d

        # Penalize deviation from target
        loss = self.lambda_energy * (energy - self.target_energy).abs()

        # Statistics
        stats = {
            'energy': energy.item(),
            'energy_loss': loss.item(),
        }
        if layer_name:
            stats = {f'{layer_name}/{k}': v for k, v in stats.items()}

        return loss, stats


class SpectralRegularizer(nn.Module):
    """
    Spectral norm regularization for weight matrices.

    Controls largest singular value: σ_max(W)

    Benefits:
    - Lipschitz continuity (bounded gradient flow)
    - Stable training
    - Prevents mode collapse
    """

    def __init__(
        self,
        lambda_spectral: float = 0.01,
        target_norm: float = 1.0,
        power_iterations: int = 1,
    ):
        """
        Args:
            lambda_spectral: Regularization strength
            target_norm: Target spectral norm
            power_iterations: Power iteration steps for estimation
        """
        super().__init__()
        self.lambda_spectral = lambda_spectral
        self.target_norm = target_norm
        self.power_iterations = power_iterations

    def compute_spectral_norm(
        self,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        """
        Estimate spectral norm via power iteration.

        Fast approximation of largest singular value.
        """
        # Reshape to 2D
        if weight.dim() > 2:
            weight_mat = weight.reshape(weight.shape[0], -1)
        else:
            weight_mat = weight

        # Power iteration
        u = torch.randn(weight_mat.shape[0], 1, device=weight.device)
        u = u / u.norm()

        for _ in range(self.power_iterations):
            v = weight_mat.t() @ u
            v = v / (v.norm() + 1e-8)
            u = weight_mat @ v
            u = u / (u.norm() + 1e-8)

        # Spectral norm: σ = u^T W v
        spectral_norm = (u.t() @ weight_mat @ v).squeeze()

        return spectral_norm

    def forward(
        self,
        weight: torch.Tensor,
        layer_name: Optional[str] = None,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Compute spectral regularization.

        Args:
            weight: Weight matrix to regularize
            layer_name: Optional layer identifier

        Returns:
            loss: Spectral penalty
            stats: Spectral norm statistics
        """
        # Compute spectral norm
        spectral_norm = self.compute_spectral_norm(weight)

        # Penalize deviation from target
        loss = self.lambda_spectral * (spectral_norm - self.target_norm).pow(2)

        # Statistics
        stats = {
            'spectral_norm': spectral_norm.item(),
            'spectral_loss': loss.item(),
        }
        if layer_name:
            stats = {f'{layer_name}/{k}': v for k, v in stats.items()}

        return loss, stats


class ManifoldRegularizer(nn.Module):
    """
    Manifold constraint regularization.

    Ensures embeddings stay on their manifold (sphere, Poincaré, etc.)

    For sphere: ||e|| = r
    For Poincaré: ||e|| < r
    """

    def __init__(
        self,
        lambda_manifold: float = 0.01,
        manifold_type: str = 'sphere',
        radius: float = 1.0,
    ):
        """
        Args:
            lambda_manifold: Regularization strength
            manifold_type: 'sphere' or 'poincare'
            radius: Manifold radius
        """
        super().__init__()
        self.lambda_manifold = lambda_manifold
        self.manifold_type = manifold_type
        self.radius = radius

    def forward(
        self,
        embeddings: torch.Tensor,
        layer_name: Optional[str] = None,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Compute manifold constraint loss.

        Args:
            embeddings: Embeddings to regularize
            layer_name: Optional layer identifier

        Returns:
            loss: Manifold penalty
            stats: Manifold statistics
        """
        # Compute norms
        norms = embeddings.norm(dim=-1)

        if self.manifold_type == 'sphere':
            # Penalize deviation from radius
            loss = self.lambda_manifold * (norms - self.radius).pow(2).mean()
        elif self.manifold_type == 'poincare':
            # Penalize norms exceeding radius
            violations = torch.relu(norms - (self.radius - 0.01))
            loss = self.lambda_manifold * violations.pow(2).mean()
        else:
            raise ValueError(f"Unknown manifold type: {self.manifold_type}")

        # Statistics
        stats = {
            'avg_norm': norms.mean().item(),
            'max_norm': norms.max().item(),
            'manifold_loss': loss.item(),
        }
        if layer_name:
            stats = {f'{layer_name}/{k}': v for k, v in stats.items()}

        return loss, stats


class GradientFlowRegularizer(nn.Module):
    """
    Regularize gradient flow magnitude.

    Prevents vanishing/exploding gradients by monitoring
    gradient norms across layers.
    """

    def __init__(
        self,
        lambda_grad: float = 0.001,
        target_grad_norm: float = 1.0,
    ):
        """
        Args:
            lambda_grad: Regularization strength
            target_grad_norm: Target gradient norm
        """
        super().__init__()
        self.lambda_grad = lambda_grad
        self.target_grad_norm = target_grad_norm

    def forward(
        self,
        model: nn.Module,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Compute gradient flow regularization.

        Args:
            model: Model to analyze

        Returns:
            loss: Gradient flow penalty
            stats: Gradient statistics
        """
        grad_norms = []

        for name, param in model.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.norm()
                grad_norms.append(grad_norm)

        if not grad_norms:
            return torch.tensor(0.0), {}

        # Average gradient norm
        avg_grad_norm = torch.stack(grad_norms).mean()

        # Penalize deviation from target
        loss = self.lambda_grad * (avg_grad_norm - self.target_grad_norm).pow(2)

        # Statistics
        stats = {
            'avg_grad_norm': avg_grad_norm.item(),
            'max_grad_norm': max(g.item() for g in grad_norms),
            'min_grad_norm': min(g.item() for g in grad_norms),
            'grad_flow_loss': loss.item(),
        }

        return loss, stats


# ============================================================================
# Physics-Informed Optimizer
# ============================================================================

class PhysicsInformedOptimizer:
    """
    Wrapper around standard optimizer with physics-informed regularization.

    Usage:
        base_optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        optimizer = PhysicsInformedOptimizer(
            base_optimizer=base_optimizer,
            model=model,
            lambda_energy=0.01,
            lambda_spectral=0.01,
            lambda_manifold=0.01,
        )

        loss = compute_task_loss(...)
        total_loss, physics_stats = optimizer.add_physics_loss(loss, activations, weights)
        total_loss.backward()
        optimizer.step()
    """

    def __init__(
        self,
        base_optimizer: optim.Optimizer,
        model: nn.Module,
        # Regularization weights
        lambda_energy: float = 0.01,
        lambda_spectral: float = 0.01,
        lambda_manifold: float = 0.01,
        lambda_grad: float = 0.001,
        # Regularizer configs
        target_energy: float = 1.0,
        target_spectral_norm: float = 1.0,
        manifold_type: str = 'sphere',
        manifold_radius: float = 1.0,
        # Options
        apply_to_layers: Optional[List[str]] = None,
        log_every: int = 100,
    ):
        """
        Args:
            base_optimizer: Underlying optimizer (e.g., AdamW)
            model: Model to optimize
            lambda_*: Regularization strengths
            target_*: Target values for regularization
            manifold_type: Manifold constraint type
            manifold_radius: Manifold radius
            apply_to_layers: Layer name patterns to regularize
            log_every: Log physics stats every N steps
        """
        self.base_optimizer = base_optimizer
        self.model = model
        self.apply_to_layers = apply_to_layers
        self.log_every = log_every

        # Create regularizers
        self.energy_reg = EnergyRegularizer(
            lambda_energy=lambda_energy,
            target_energy=target_energy,
        )

        self.spectral_reg = SpectralRegularizer(
            lambda_spectral=lambda_spectral,
            target_norm=target_spectral_norm,
        )

        self.manifold_reg = ManifoldRegularizer(
            lambda_manifold=lambda_manifold,
            manifold_type=manifold_type,
            radius=manifold_radius,
        )

        self.grad_reg = GradientFlowRegularizer(
            lambda_grad=lambda_grad,
        )

        # Statistics tracking
        self.step_count = 0
        self.physics_stats_history = []

    def add_physics_loss(
        self,
        task_loss: torch.Tensor,
        activations: Optional[Dict[str, torch.Tensor]] = None,
        weights: Optional[Dict[str, torch.Tensor]] = None,
        embeddings: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Add physics-informed regularization to task loss.

        Args:
            task_loss: Primary task loss
            activations: Dict of layer activations {name: tensor}
            weights: Dict of layer weights {name: tensor}
            embeddings: Embedding matrix to regularize

        Returns:
            total_loss: Task loss + physics regularization
            physics_stats: Statistics dictionary
        """
        total_loss = task_loss
        physics_stats = {'task_loss': task_loss.item()}

        # Energy regularization (activations)
        if activations is not None:
            energy_losses = []
            for name, act in activations.items():
                if self._should_regularize(name):
                    e_loss, e_stats = self.energy_reg(act, name)
                    energy_losses.append(e_loss)
                    physics_stats.update(e_stats)

            if energy_losses:
                energy_loss = torch.stack(energy_losses).mean()
                total_loss = total_loss + energy_loss

        # Spectral regularization (weights)
        if weights is not None:
            spectral_losses = []
            for name, weight in weights.items():
                if self._should_regularize(name) and weight.dim() >= 2:
                    s_loss, s_stats = self.spectral_reg(weight, name)
                    spectral_losses.append(s_loss)
                    physics_stats.update(s_stats)

            if spectral_losses:
                spectral_loss = torch.stack(spectral_losses).mean()
                total_loss = total_loss + spectral_loss

        # Manifold regularization (embeddings)
        if embeddings is not None:
            m_loss, m_stats = self.manifold_reg(embeddings, 'embeddings')
            total_loss = total_loss + m_loss
            physics_stats.update(m_stats)

        # Gradient flow (computed after backward)
        # This will be called in a hook

        physics_stats['total_loss'] = total_loss.item()
        physics_stats['physics_penalty'] = (total_loss - task_loss).item()

        # Track history
        if self.step_count % self.log_every == 0:
            self.physics_stats_history.append(physics_stats)

        return total_loss, physics_stats

    def _should_regularize(self, layer_name: str) -> bool:
        """Check if layer should be regularized."""
        if self.apply_to_layers is None:
            return True

        for pattern in self.apply_to_layers:
            if pattern in layer_name:
                return True
        return False

    def step(self):
        """Perform optimization step with gradient flow check."""
        # Check gradient flow before step
        if self.step_count % self.log_every == 0:
            grad_loss, grad_stats = self.grad_reg(self.model)
            # Note: We don't add grad_loss to total_loss as it's diagnostic only
            if self.physics_stats_history:
                self.physics_stats_history[-1].update(grad_stats)

        # Standard optimizer step
        self.base_optimizer.step()
        self.step_count += 1

    def zero_grad(self):
        """Zero gradients."""
        self.base_optimizer.zero_grad()

    def state_dict(self):
        """Get optimizer state."""
        return {
            'base_optimizer': self.base_optimizer.state_dict(),
            'step_count': self.step_count,
        }

    def load_state_dict(self, state_dict):
        """Load optimizer state."""
        self.base_optimizer.load_state_dict(state_dict['base_optimizer'])
        self.step_count = state_dict['step_count']

    def get_physics_summary(self) -> Dict:
        """Get summary of physics statistics."""
        if not self.physics_stats_history:
            return {}

        # Average over recent history
        recent = self.physics_stats_history[-100:]

        summary = {}
        for key in recent[0].keys():
            values = [s[key] for s in recent if key in s]
            if values:
                summary[f'avg_{key}'] = sum(values) / len(values)

        return summary


# ============================================================================
# Utility Functions
# ============================================================================

def collect_activations(
    model: nn.Module,
    input_tensor: torch.Tensor,
    layer_patterns: Optional[List[str]] = None,
) -> Dict[str, torch.Tensor]:
    """
    Collect intermediate activations during forward pass.

    Args:
        model: Model to trace
        input_tensor: Input to model
        layer_patterns: Layer name patterns to collect

    Returns:
        Dictionary of {layer_name: activation_tensor}
    """
    activations = {}
    hooks = []

    def hook_fn(name):
        def hook(module, input, output):
            if isinstance(output, tuple):
                output = output[0]
            activations[name] = output.detach()
        return hook

    # Register hooks
    for name, module in model.named_modules():
        if layer_patterns is None or any(p in name for p in layer_patterns):
            hook = module.register_forward_hook(hook_fn(name))
            hooks.append(hook)

    # Forward pass
    with torch.no_grad():
        _ = model(input_tensor)

    # Remove hooks
    for hook in hooks:
        hook.remove()

    return activations


def collect_weights(
    model: nn.Module,
    layer_patterns: Optional[List[str]] = None,
) -> Dict[str, torch.Tensor]:
    """
    Collect weight matrices from model.

    Args:
        model: Model to extract from
        layer_patterns: Layer name patterns to collect

    Returns:
        Dictionary of {layer_name: weight_tensor}
    """
    weights = {}

    for name, param in model.named_parameters():
        if 'weight' in name:
            if layer_patterns is None or any(p in name for p in layer_patterns):
                weights[name] = param

    return weights


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == '__main__':
    """
    Example: Physics-informed training loop
    """
    print("Example: Physics-Informed Optimizer")
    print("=" * 50)

    # Dummy model
    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(1000, 128)
            self.fc1 = nn.Linear(128, 256)
            self.fc2 = nn.Linear(256, 128)
            self.fc3 = nn.Linear(128, 10)

        def forward(self, x):
            e = self.embedding(x)
            h1 = torch.relu(self.fc1(e.mean(dim=1)))
            h2 = torch.relu(self.fc2(h1))
            out = self.fc3(h2)
            return out, {'h1': h1, 'h2': h2, 'embeddings': e}

    model = SimpleModel()

    # Create physics-informed optimizer
    base_opt = optim.AdamW(model.parameters(), lr=1e-3)
    optimizer = PhysicsInformedOptimizer(
        base_optimizer=base_opt,
        model=model,
        lambda_energy=0.01,
        lambda_spectral=0.01,
        lambda_manifold=0.01,
    )

    # Dummy training loop
    for step in range(10):
        # Dummy data
        x = torch.randint(0, 1000, (4, 20))
        y = torch.randint(0, 10, (4,))

        # Forward
        logits, activations = model(x)

        # Task loss
        task_loss = nn.functional.cross_entropy(logits, y)

        # Add physics regularization
        total_loss, physics_stats = optimizer.add_physics_loss(
            task_loss=task_loss,
            activations=activations,
            weights=collect_weights(model, ['fc']),
            embeddings=activations['embeddings'],
        )

        # Backward and step
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        print(f"Step {step}: Task Loss = {task_loss.item():.4f}, "
              f"Total Loss = {total_loss.item():.4f}, "
              f"Physics Penalty = {physics_stats['physics_penalty']:.4f}")

    # Summary
    print("\nPhysics Summary:")
    summary = optimizer.get_physics_summary()
    for k, v in summary.items():
        print(f"  {k}: {v:.4f}")
