#!/usr/bin/env python3
"""
Convert ShallowSeek Checkpoints
================================

Converts between different checkpoint formats:
- PyTorch (.pt, .pth) ↔ SafeTensors (.safetensors)
- Full model ↔ State dict only
- Add/remove optimizer state
- Quantize to 4-bit/8-bit
- Export to ONNX

Usage:
    python scripts/convert_checkpoint.py \\
        --input checkpoint.pt \\
        --output checkpoint.safetensors \\
        --format safetensors

Examples:
    # Convert to SafeTensors
    python scripts/convert_checkpoint.py \\
        --input model.pt --output model.safetensors --format safetensors

    # Quantize to 4-bit
    python scripts/convert_checkpoint.py \\
        --input model.pt --output model_4bit.pt --quantize 4bit

    # Export to ONNX
    python scripts/convert_checkpoint.py \\
        --input model.pt --output model.onnx --format onnx
"""

import torch
import argparse
import logging
from pathlib import Path
from typing import Optional, Dict, Any
import json

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def load_checkpoint(path: str) -> Dict[str, Any]:
    """Load checkpoint from file."""
    logger.info(f"Loading checkpoint from {path}")

    path = Path(path)

    if path.suffix == '.safetensors':
        try:
            from safetensors.torch import load_file
            checkpoint = {'model_state_dict': load_file(str(path))}
            logger.info("Loaded SafeTensors checkpoint")
        except ImportError:
            logger.error("safetensors not installed. Install with: pip install safetensors")
            raise
    else:
        checkpoint = torch.load(path, map_location='cpu')
        logger.info(f"Loaded PyTorch checkpoint")

    # Print checkpoint structure
    logger.info("Checkpoint keys:")
    for key in checkpoint.keys():
        if isinstance(checkpoint[key], dict):
            logger.info(f"  {key}: dict with {len(checkpoint[key])} items")
        elif isinstance(checkpoint[key], torch.Tensor):
            logger.info(f"  {key}: tensor {checkpoint[key].shape}")
        else:
            logger.info(f"  {key}: {type(checkpoint[key])}")

    return checkpoint


def save_checkpoint(checkpoint: Dict[str, Any], path: str, format: str = 'pytorch'):
    """Save checkpoint to file."""
    logger.info(f"Saving checkpoint to {path} (format: {format})")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if format == 'safetensors':
        try:
            from safetensors.torch import save_file

            # SafeTensors only supports state dict
            state_dict = checkpoint.get('model_state_dict', checkpoint)
            save_file(state_dict, str(path))
            logger.info("Saved as SafeTensors")
        except ImportError:
            logger.error("safetensors not installed. Install with: pip install safetensors")
            raise

    elif format == 'pytorch':
        torch.save(checkpoint, path)
        logger.info("Saved as PyTorch checkpoint")

    elif format == 'onnx':
        logger.error("ONNX export requires model instantiation (not implemented in this script)")
        logger.info("Use: python experiments/export_onnx.py instead")
        raise NotImplementedError

    else:
        raise ValueError(f"Unknown format: {format}")


def strip_optimizer_state(checkpoint: Dict[str, Any]) -> Dict[str, Any]:
    """Remove optimizer state from checkpoint."""
    logger.info("Removing optimizer state")

    new_checkpoint = {}

    # Keep only model-related keys
    for key in ['model_state_dict', 'epoch', 'step', 'config']:
        if key in checkpoint:
            new_checkpoint[key] = checkpoint[key]

    # Show size reduction
    if 'optimizer_state_dict' in checkpoint:
        logger.info("Removed optimizer_state_dict")

    return new_checkpoint


def quantize_checkpoint(
    checkpoint: Dict[str, Any],
    quantization: str = '4bit',
) -> Dict[str, Any]:
    """Quantize checkpoint to 4-bit or 8-bit."""
    logger.info(f"Quantizing to {quantization}")

    state_dict = checkpoint.get('model_state_dict', checkpoint)

    if quantization == '4bit':
        # Use NF4 quantization
        try:
            from shallowseek.optimization.quantization import NF4Quantizer

            quantizer = NF4Quantizer()
            quantized_state = {}

            for name, param in state_dict.items():
                if param.dtype == torch.float32 or param.dtype == torch.float16:
                    # Quantize weights
                    if 'weight' in name and param.dim() >= 2:
                        quantized_state[name] = quantizer.quantize(param)
                        logger.debug(f"Quantized {name}: {param.shape}")
                    else:
                        quantized_state[name] = param
                else:
                    quantized_state[name] = param

            checkpoint['model_state_dict'] = quantized_state
            checkpoint['quantization'] = '4bit'
            logger.info("4-bit quantization complete")

        except ImportError:
            logger.error("ShallowSeek quantization module not available")
            logger.info("Falling back to naive int4 quantization")

            # Naive int4 quantization
            quantized_state = {}
            for name, param in state_dict.items():
                if 'weight' in name and param.dim() >= 2:
                    # Simple uniform quantization
                    min_val = param.min()
                    max_val = param.max()
                    scale = (max_val - min_val) / 15  # 4-bit = 16 levels
                    quantized = ((param - min_val) / scale).round().clamp(0, 15).to(torch.uint8)

                    quantized_state[name] = quantized
                    quantized_state[f"{name}.scale"] = scale
                    quantized_state[f"{name}.zero_point"] = min_val
                else:
                    quantized_state[name] = param

            checkpoint['model_state_dict'] = quantized_state
            checkpoint['quantization'] = '4bit_naive'

    elif quantization == '8bit':
        # Int8 quantization
        quantized_state = {}
        for name, param in state_dict.items():
            if 'weight' in name and param.dim() >= 2:
                # Symmetric quantization
                scale = param.abs().max() / 127
                quantized = (param / scale).round().clamp(-128, 127).to(torch.int8)

                quantized_state[name] = quantized
                quantized_state[f"{name}.scale"] = scale
            else:
                quantized_state[name] = param

        checkpoint['model_state_dict'] = quantized_state
        checkpoint['quantization'] = '8bit'
        logger.info("8-bit quantization complete")

    else:
        raise ValueError(f"Unknown quantization: {quantization}")

    return checkpoint


def add_metadata(checkpoint: Dict[str, Any], metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Add metadata to checkpoint."""
    logger.info("Adding metadata")

    checkpoint['metadata'] = metadata
    return checkpoint


def print_checkpoint_info(checkpoint: Dict[str, Any]):
    """Print detailed checkpoint information."""
    print("\n" + "=" * 60)
    print("Checkpoint Information")
    print("=" * 60)

    # Basic info
    if 'epoch' in checkpoint:
        print(f"Epoch: {checkpoint['epoch']}")
    if 'step' in checkpoint:
        print(f"Step: {checkpoint['step']}")
    if 'quantization' in checkpoint:
        print(f"Quantization: {checkpoint['quantization']}")

    # Model state
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    total_params = sum(p.numel() for p in state_dict.values() if isinstance(p, torch.Tensor))
    total_size_mb = sum(
        p.numel() * p.element_size() for p in state_dict.values() if isinstance(p, torch.Tensor)
    ) / (1024 ** 2)

    print(f"\nModel State:")
    print(f"  Parameters: {total_params:,}")
    print(f"  Size: {total_size_mb:.2f} MB")
    print(f"  Number of tensors: {len(state_dict)}")

    # Layer breakdown
    print(f"\nLayer types:")
    layer_types = {}
    for name in state_dict.keys():
        layer_type = name.split('.')[0] if '.' in name else name
        layer_types[layer_type] = layer_types.get(layer_type, 0) + 1

    for layer_type, count in sorted(layer_types.items()):
        print(f"  {layer_type:20s}: {count:3d} tensors")

    # Optimizer state
    if 'optimizer_state_dict' in checkpoint:
        opt_size_mb = sum(
            v.numel() * v.element_size()
            for state in checkpoint['optimizer_state_dict']['state'].values()
            for v in state.values() if isinstance(v, torch.Tensor)
        ) / (1024 ** 2)
        print(f"\nOptimizer State:")
        print(f"  Size: {opt_size_mb:.2f} MB")

    print("=" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Convert ShallowSeek checkpoints between formats"
    )
    parser.add_argument(
        '--input', '-i',
        required=True,
        help='Input checkpoint path'
    )
    parser.add_argument(
        '--output', '-o',
        required=True,
        help='Output checkpoint path'
    )
    parser.add_argument(
        '--format', '-f',
        choices=['pytorch', 'safetensors', 'onnx'],
        default='pytorch',
        help='Output format'
    )
    parser.add_argument(
        '--strip-optimizer',
        action='store_true',
        help='Remove optimizer state'
    )
    parser.add_argument(
        '--quantize',
        choices=['4bit', '8bit'],
        help='Quantize weights'
    )
    parser.add_argument(
        '--add-metadata',
        type=str,
        help='Add metadata (JSON string)'
    )
    parser.add_argument(
        '--info',
        action='store_true',
        help='Print checkpoint info and exit'
    )
    parser.add_argument(
        '--verify',
        action='store_true',
        help='Verify conversion by loading output'
    )

    args = parser.parse_args()

    # Load input checkpoint
    checkpoint = load_checkpoint(args.input)

    # Print info and exit if requested
    if args.info:
        print_checkpoint_info(checkpoint)
        return

    # Apply transformations
    if args.strip_optimizer:
        checkpoint = strip_optimizer_state(checkpoint)

    if args.quantize:
        checkpoint = quantize_checkpoint(checkpoint, args.quantize)

    if args.add_metadata:
        metadata = json.loads(args.add_metadata)
        checkpoint = add_metadata(checkpoint, metadata)

    # Save output checkpoint
    save_checkpoint(checkpoint, args.output, args.format)

    # Verify if requested
    if args.verify:
        logger.info("Verifying conversion...")
        output_checkpoint = load_checkpoint(args.output)
        logger.info("✓ Verification successful")

    # Print final info
    print_checkpoint_info(checkpoint)

    logger.info(f"✓ Conversion complete: {args.input} → {args.output}")


if __name__ == '__main__':
    main()
