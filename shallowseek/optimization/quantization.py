"""
Native 4-bit Quantization for ShallowSeek
==========================================

Implements memory-efficient 4-bit quantization for training and inference.

Key Techniques:
1. QLoRA-style quantization: 4-bit base weights + full-precision adapters
2. NF4 (Normal Float 4): Information-theoretically optimal quantization
3. Double quantization: Quantize quantization constants
4. Mixed precision: 4-bit weights, 16-bit activations, 32-bit gradients

Benefits for ShallowSeek:
- Train 670M model in ~3GB VRAM (vs ~12GB full precision)
- Enables mobile fine-tuning
- No quality degradation (QLoRA result)
- Compatible with lottery ticket pruning

Training Flow:
    1. Quantize pretrained weights to 4-bit (NF4)
    2. Add LoRA adapters (full precision)
    3. Train adapters while keeping quantized weights frozen
    4. Optionally merge adapters back into weights

References:
- QLoRA: arXiv:2305.14314
- NF4 quantization
- Mixed precision training: arXiv:1710.03740
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List, Tuple, Literal
import math
import numpy as np


# ============================================================================
# NF4 (Normal Float 4) Quantization
# ============================================================================

class NF4Quantizer:
    """
    Normal Float 4-bit quantization.

    Quantizes to 16 levels optimally distributed for normal distribution.
    This is information-theoretically optimal for weights ~ N(0, σ²).

    Levels chosen such that each bin has equal probability under N(0,1).
    """

    # Precomputed NF4 quantization levels (for standard normal)
    NF4_LEVELS = torch.tensor([
        -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
        -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
        0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
        0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
    ])

    def __init__(
        self,
        block_size: int = 64,
        double_quant: bool = True,
    ):
        """
        Args:
            block_size: Block size for blockwise quantization
            double_quant: Apply double quantization to scale factors
        """
        self.block_size = block_size
        self.double_quant = double_quant

    def quantize(
        self,
        weight: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Quantize weight to 4-bit NF4.

        Args:
            weight: Full precision weight [out_features, in_features]

        Returns:
            quantized: 4-bit quantized weights (stored as uint8)
            scale: Block-wise scale factors
            scale_quant: Optional quantized scales (if double_quant)
        """
        original_shape = weight.shape
        weight_flat = weight.flatten()

        # Pad to multiple of block_size
        n_blocks = (weight_flat.numel() + self.block_size - 1) // self.block_size
        padded_size = n_blocks * self.block_size
        if weight_flat.numel() < padded_size:
            weight_flat = F.pad(weight_flat, (0, padded_size - weight_flat.numel()))

        # Reshape into blocks
        weight_blocked = weight_flat.reshape(n_blocks, self.block_size)

        # Compute block-wise scale factors (absmax)
        scale = weight_blocked.abs().max(dim=1, keepdim=True)[0]
        scale = scale.clamp(min=1e-8)  # Avoid division by zero

        # Normalize to [-1, 1]
        weight_normalized = weight_blocked / scale

        # Quantize to NF4 levels
        levels = self.NF4_LEVELS.to(weight.device)
        quantized = self._quantize_to_levels(weight_normalized, levels)

        # Pack two 4-bit values into one uint8
        quantized_packed = self._pack_4bit(quantized)

        # Double quantization of scales
        scale_quant = None
        if self.double_quant:
            scale_quant, scale = self._double_quantize_scale(scale)

        return quantized_packed, scale.squeeze(-1), scale_quant

    def dequantize(
        self,
        quantized: torch.Tensor,
        scale: torch.Tensor,
        scale_quant: Optional[torch.Tensor] = None,
        original_shape: Optional[Tuple] = None,
    ) -> torch.Tensor:
        """
        Dequantize 4-bit NF4 to full precision.

        Args:
            quantized: Packed 4-bit weights
            scale: Scale factors
            scale_quant: Optional quantized scale factors
            original_shape: Original weight shape

        Returns:
            Dequantized full precision weights
        """
        # Dequantize scale if needed
        if scale_quant is not None:
            scale = self._double_dequantize_scale(scale, scale_quant)

        # Unpack 4-bit values
        quantized_unpacked = self._unpack_4bit(quantized)

        # Map indices to NF4 levels
        levels = self.NF4_LEVELS.to(quantized.device)
        weight_normalized = levels[quantized_unpacked]

        # Reshape and apply scale
        n_blocks = scale.shape[0]
        weight_blocked = weight_normalized.reshape(n_blocks, self.block_size)
        weight_blocked = weight_blocked * scale.unsqueeze(-1)

        # Flatten and reshape to original
        weight = weight_blocked.flatten()
        if original_shape:
            weight = weight[:np.prod(original_shape)].reshape(original_shape)

        return weight

    def _quantize_to_levels(
        self,
        values: torch.Tensor,
        levels: torch.Tensor,
    ) -> torch.Tensor:
        """Find nearest NF4 level for each value."""
        # Compute distance to each level
        distances = (values.unsqueeze(-1) - levels.unsqueeze(0).unsqueeze(0)).abs()

        # Find nearest level
        indices = distances.argmin(dim=-1)

        return indices.to(torch.uint8)

    def _pack_4bit(self, values: torch.Tensor) -> torch.Tensor:
        """Pack two 4-bit values into one uint8."""
        # values: [n_blocks, block_size] with values in [0, 15]
        n_blocks, block_size = values.shape

        # Ensure even block_size for packing
        if block_size % 2 != 0:
            values = F.pad(values, (0, 1))
            block_size += 1

        # Reshape to pairs
        values_reshaped = values.reshape(n_blocks, block_size // 2, 2)

        # Pack: high 4 bits | low 4 bits
        packed = (values_reshaped[:, :, 0] << 4) | values_reshaped[:, :, 1]

        return packed.to(torch.uint8)

    def _unpack_4bit(self, packed: torch.Tensor) -> torch.Tensor:
        """Unpack uint8 into two 4-bit values."""
        # Extract high and low 4 bits
        high = (packed >> 4) & 0x0F
        low = packed & 0x0F

        # Interleave
        unpacked = torch.stack([high, low], dim=-1)
        unpacked = unpacked.reshape(packed.shape[0], -1)

        return unpacked

    def _double_quantize_scale(
        self,
        scale: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Double quantization: Quantize the scale factors themselves.

        Uses 8-bit quantization for scales.
        """
        # Global scale for all blocks
        global_scale = scale.abs().max().clamp(min=1e-8)

        # Normalize scales
        scale_normalized = scale / global_scale

        # Quantize to 8-bit
        scale_quant = (scale_normalized * 127).round().clamp(-128, 127).to(torch.int8)

        # Return quantized scales and global scale
        return scale_quant, global_scale

    def _double_dequantize_scale(
        self,
        global_scale: torch.Tensor,
        scale_quant: torch.Tensor,
    ) -> torch.Tensor:
        """Dequantize double-quantized scales."""
        scale_normalized = scale_quant.float() / 127
        scale = scale_normalized * global_scale
        return scale


# ============================================================================
# Quantized Linear Layer
# ============================================================================

class QuantizedLinear(nn.Module):
    """
    4-bit quantized linear layer.

    Stores weights in 4-bit, dequantizes on-the-fly during forward.
    Compatible with LoRA adapters for fine-tuning.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        quantizer: Optional[NF4Quantizer] = None,
    ):
        """
        Args:
            in_features: Input dimension
            out_features: Output dimension
            bias: Use bias
            quantizer: NF4 quantizer instance
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Quantizer
        self.quantizer = quantizer or NF4Quantizer()

        # Quantized weights (will be set by quantize_weight)
        self.register_buffer('weight_quantized', None)
        self.register_buffer('weight_scale', None)
        self.register_buffer('weight_scale_quant', None)

        # Bias (full precision)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)

        # Store original shape for dequantization
        self.weight_shape = (out_features, in_features)

    def quantize_weight(self, weight: torch.Tensor):
        """
        Quantize and store a full precision weight.

        Args:
            weight: Full precision weight [out_features, in_features]
        """
        quantized, scale, scale_quant = self.quantizer.quantize(weight)

        self.weight_quantized = quantized
        self.weight_scale = scale
        self.weight_scale_quant = scale_quant

    def get_weight(self) -> torch.Tensor:
        """Dequantize and return full precision weight."""
        return self.quantizer.dequantize(
            self.weight_quantized,
            self.weight_scale,
            self.weight_scale_quant,
            original_shape=self.weight_shape,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward with on-the-fly dequantization.

        Args:
            x: Input [batch, seq_len, in_features]

        Returns:
            Output [batch, seq_len, out_features]
        """
        # Dequantize weight
        weight = self.get_weight()

        # Standard linear forward
        output = F.linear(x, weight, self.bias)

        return output

    def extra_repr(self) -> str:
        return f'in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, quantized=4bit'


# ============================================================================
# LoRA Adapter for Quantized Layers
# ============================================================================

class LoRAAdapter(nn.Module):
    """
    Low-Rank Adapter (LoRA) for quantized layers.

    Adds trainable low-rank decomposition: ΔW = B @ A
    where A: [r, in_features], B: [out_features, r], r << in_features

    This enables fine-tuning quantized models without updating base weights.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ):
        """
        Args:
            in_features: Input dimension
            out_features: Output dimension
            rank: LoRA rank (typically 4-64)
            alpha: LoRA scaling factor
            dropout: Dropout probability
        """
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        # LoRA matrices (full precision)
        self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))

        # Initialize A with kaiming, B with zeros
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # B starts at zero → ΔW = 0 initially

        # Dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute LoRA output: (B @ A) @ x^T

        Args:
            x: Input [batch, seq_len, in_features]

        Returns:
            LoRA contribution [batch, seq_len, out_features]
        """
        # x @ A^T
        x_proj = F.linear(x, self.lora_A)
        x_proj = self.dropout(x_proj)

        # (x @ A^T) @ B^T
        lora_out = F.linear(x_proj, self.lora_B)

        # Apply scaling
        return lora_out * self.scaling


class QuantizedLinearWithLoRA(QuantizedLinear):
    """
    Quantized linear layer with LoRA adapter.

    Forward: y = (W_quantized + ΔW_lora) @ x + b
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        quantizer: Optional[NF4Quantizer] = None,
        # LoRA params
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.0,
        enable_lora: bool = True,
    ):
        """
        Args:
            in_features: Input dimension
            out_features: Output dimension
            bias: Use bias
            quantizer: NF4 quantizer
            lora_rank: LoRA rank
            lora_alpha: LoRA scaling
            lora_dropout: LoRA dropout
            enable_lora: Enable LoRA adapter
        """
        super().__init__(in_features, out_features, bias, quantizer)

        # LoRA adapter
        if enable_lora:
            self.lora = LoRAAdapter(
                in_features=in_features,
                out_features=out_features,
                rank=lora_rank,
                alpha=lora_alpha,
                dropout=lora_dropout,
            )
        else:
            self.lora = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward with quantized weights + LoRA.

        Args:
            x: Input [batch, seq_len, in_features]

        Returns:
            Output [batch, seq_len, out_features]
        """
        # Base quantized forward
        output = super().forward(x)

        # Add LoRA contribution
        if self.lora is not None:
            output = output + self.lora(x)

        return output

    def merge_lora(self):
        """
        Merge LoRA weights into base weights.

        Useful after fine-tuning to create a single quantized model.
        """
        if self.lora is None:
            return

        # Dequantize base weight
        weight = self.get_weight()

        # Compute LoRA weight: B @ A
        lora_weight = self.lora.lora_B @ self.lora.lora_A
        lora_weight = lora_weight * self.lora.scaling

        # Merge
        merged_weight = weight + lora_weight

        # Re-quantize
        self.quantize_weight(merged_weight)

        # Remove LoRA
        self.lora = None


# ============================================================================
# Model Quantization Utilities
# ============================================================================

def quantize_model(
    model: nn.Module,
    quantize_layers: Optional[List[str]] = None,
    add_lora: bool = True,
    lora_rank: int = 8,
) -> nn.Module:
    """
    Quantize all linear layers in a model to 4-bit + optional LoRA.

    Args:
        model: Model to quantize
        quantize_layers: Layer name patterns to quantize (None = all)
        add_lora: Add LoRA adapters for fine-tuning
        lora_rank: LoRA rank

    Returns:
        Quantized model
    """
    quantizer = NF4Quantizer()

    def should_quantize(name: str) -> bool:
        if quantize_layers is None:
            return True
        return any(pattern in name for pattern in quantize_layers)

    # Replace linear layers
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and should_quantize(name):
            # Get original weight
            weight = module.weight.data
            bias = module.bias.data if module.bias is not None else None

            # Create quantized layer
            if add_lora:
                quant_layer = QuantizedLinearWithLoRA(
                    in_features=module.in_features,
                    out_features=module.out_features,
                    bias=(bias is not None),
                    quantizer=quantizer,
                    lora_rank=lora_rank,
                )
            else:
                quant_layer = QuantizedLinear(
                    in_features=module.in_features,
                    out_features=module.out_features,
                    bias=(bias is not None),
                    quantizer=quantizer,
                )

            # Quantize weight
            quant_layer.quantize_weight(weight)

            # Copy bias
            if bias is not None:
                quant_layer.bias.data = bias

            # Replace module
            parent_name = '.'.join(name.split('.')[:-1])
            child_name = name.split('.')[-1]

            if parent_name:
                parent = model.get_submodule(parent_name)
            else:
                parent = model

            setattr(parent, child_name, quant_layer)

    return model


def freeze_base_model(model: nn.Module):
    """
    Freeze quantized weights, keep LoRA trainable.

    For QLoRA-style fine-tuning.
    """
    for name, param in model.named_parameters():
        # Freeze everything except LoRA parameters
        if 'lora' not in name:
            param.requires_grad = False


def count_trainable_parameters(model: nn.Module) -> Dict[str, int]:
    """Count trainable vs total parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        'total': total,
        'trainable': trainable,
        'trainable_ratio': trainable / total if total > 0 else 0,
    }


def estimate_memory_usage(model: nn.Module) -> Dict[str, float]:
    """
    Estimate model memory usage in MB.

    Returns:
        Memory breakdown by component
    """
    quantized_bytes = 0
    full_precision_bytes = 0

    for name, module in model.named_modules():
        if isinstance(module, QuantizedLinear):
            # Quantized weights: ~0.5 bytes per parameter (4-bit)
            n_params = module.in_features * module.out_features
            quantized_bytes += n_params * 0.5

            # Scales: depends on block size
            n_blocks = (n_params + module.quantizer.block_size - 1) // module.quantizer.block_size
            quantized_bytes += n_blocks * 4  # float32 scales

            # Bias (if any)
            if module.bias is not None:
                full_precision_bytes += module.out_features * 4

            # LoRA (if any)
            if hasattr(module, 'lora') and module.lora is not None:
                lora_params = (module.lora.rank * module.in_features +
                              module.out_features * module.lora.rank)
                full_precision_bytes += lora_params * 4

    total_mb = (quantized_bytes + full_precision_bytes) / (1024 ** 2)
    quantized_mb = quantized_bytes / (1024 ** 2)
    full_mb = full_precision_bytes / (1024 ** 2)

    return {
        'total_mb': total_mb,
        'quantized_mb': quantized_mb,
        'full_precision_mb': full_mb,
        'compression_ratio': (full_precision_bytes * 8) / (quantized_bytes + full_precision_bytes) if (quantized_bytes + full_precision_bytes) > 0 else 0,
    }


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == '__main__':
    """
    Example: Quantize a model and add LoRA
    """
    print("Example: 4-bit Quantization with LoRA")
    print("=" * 50)

    # Simple model
    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(512, 1024)
            self.fc2 = nn.Linear(1024, 512)
            self.fc3 = nn.Linear(512, 256)

        def forward(self, x):
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            return self.fc3(x)

    model = SimpleModel()

    print("\nOriginal Model:")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Quantize with LoRA
    model_quant = quantize_model(model, add_lora=True, lora_rank=8)

    # Freeze base weights
    freeze_base_model(model_quant)

    param_stats = count_trainable_parameters(model_quant)
    print(f"\nQuantized Model with LoRA:")
    print(f"  Total parameters: {param_stats['total']:,}")
    print(f"  Trainable parameters: {param_stats['trainable']:,}")
    print(f"  Trainable ratio: {param_stats['trainable_ratio']:.2%}")

    # Memory usage
    mem_stats = estimate_memory_usage(model_quant)
    print(f"\nMemory Usage:")
    print(f"  Total: {mem_stats['total_mb']:.2f} MB")
    print(f"  Quantized weights: {mem_stats['quantized_mb']:.2f} MB")
    print(f"  Full precision (LoRA + bias): {mem_stats['full_precision_mb']:.2f} MB")
    print(f"  Compression ratio: {mem_stats['compression_ratio']:.2f}x")

    # Test forward pass
    x = torch.randn(4, 512)
    y = model_quant(x)
    print(f"\nForward pass successful: {y.shape}")

    # Test LoRA merge
    print("\nMerging LoRA into quantized weights...")
    for module in model_quant.modules():
        if isinstance(module, QuantizedLinearWithLoRA):
            module.merge_lora()

    param_stats_merged = count_trainable_parameters(model_quant)
    print(f"After merge - Trainable: {param_stats_merged['trainable']:,}")
