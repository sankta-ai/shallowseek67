"""
ShallowSeek Utilities
=====================

Common utilities and helpers for ShallowSeek:
- Configuration management (YAML/JSON)
- Logging and experiment tracking
- Evaluation metrics
- Checkpointing and model I/O
- Profiling and debugging tools
- Distributed training helpers

Quick Start:
    >>> from shallowseek.utils import load_config, setup_logging
    >>>
    >>> # Load configuration
    >>> config = load_config('config.yaml')
    >>>
    >>> # Setup logging
    >>> logger = setup_logging('train.log')
    >>> logger.info('Training started')
    >>>
    >>> # Compute metrics
    >>> from shallowseek.utils import compute_perplexity
    >>> ppl = compute_perplexity(logits, labels)

Utility Categories:
    • Config:    YAML/JSON loading, validation, merging
    • Logging:   Structured logging, TensorBoard, W&B
    • Metrics:   Perplexity, accuracy, F1, custom metrics
    • Checkpointing: Save/load models, resume training
    • Profiling: Memory usage, FLOPs, latency
    • Distributed: Multi-GPU, gradient sync, sharding
"""

# ============================================================================
# Version Information
# ============================================================================

__version__ = '0.1.0'
__author__ = 'ShallowSeek Team'
__all__ = [
    # ========================================================================
    # Configuration
    # ========================================================================
    'load_config',
    'save_config',
    'merge_configs',
    'validate_config',
    'Config',

    # ========================================================================
    # Logging
    # ========================================================================
    'setup_logging',
    'get_logger',
    'log_metrics',
    'ExperimentLogger',
    'TensorBoardLogger',
    'WandbLogger',

    # ========================================================================
    # Metrics
    # ========================================================================
    'compute_perplexity',
    'compute_accuracy',
    'compute_f1',
    'compute_bleu',
    'compute_rouge',
    'MetricsTracker',
    'evaluate_generation',

    # ========================================================================
    # Checkpointing
    # ========================================================================
    'save_checkpoint',
    'load_checkpoint',
    'CheckpointManager',
    'resume_from_checkpoint',

    # ========================================================================
    # Profiling
    # ========================================================================
    'profile_memory',
    'profile_latency',
    'count_parameters',
    'estimate_flops',
    'LatencyProfiler',
    'MemoryProfiler',

    # ========================================================================
    # Distributed Training
    # ========================================================================
    'setup_distributed',
    'cleanup_distributed',
    'is_distributed',
    'get_rank',
    'get_world_size',
    'all_reduce',
    'all_gather',

    # ========================================================================
    # Helpers
    # ========================================================================
    'set_seed',
    'get_device',
    'move_to_device',
    'count_tokens',
    'format_time',
    'format_number',
    'print_summary',
]


# ============================================================================
# Imports
# ============================================================================

import torch
import torch.nn as nn
import torch.distributed as dist
from typing import Dict, List, Optional, Any, Union, Tuple
from pathlib import Path
import logging
import json
import yaml
import time
import numpy as np

# Import submodules
from .config import (
    load_config,
    save_config,
    merge_configs,
    validate_config,
    Config,
)

from .logging import (
    setup_logging,
    get_logger,
    log_metrics,
    ExperimentLogger,
    TensorBoardLogger,
    WandbLogger,
)

from .metrics import (
    compute_perplexity,
    compute_accuracy,
    compute_f1,
    compute_bleu,
    compute_rouge,
    MetricsTracker,
    evaluate_generation,
)


# ============================================================================
# Checkpointing
# ============================================================================

def save_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    epoch: int,
    step: int,
    path: str,
    **kwargs,
) -> None:
    """
    Save model checkpoint.

    Args:
        model: Model to save
        optimizer: Optimizer to save
        epoch: Current epoch
        step: Current step
        path: Save path
        **kwargs: Additional data to save

    Example:
        >>> save_checkpoint(
        ...     model=model,
        ...     optimizer=optimizer,
        ...     epoch=10,
        ...     step=5000,
        ...     path='checkpoint.pt',
        ...     best_loss=2.5,
        ... )
    """
    checkpoint = {
        'epoch': epoch,
        'step': step,
        'model_state_dict': model.state_dict(),
    }

    if optimizer is not None:
        checkpoint['optimizer_state_dict'] = optimizer.state_dict()

    # Add extra data
    checkpoint.update(kwargs)

    # Create directory if needed
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    # Save
    torch.save(checkpoint, path)


def load_checkpoint(
    path: str,
    model: Optional[nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    map_location: str = 'cpu',
) -> Dict:
    """
    Load model checkpoint.

    Args:
        path: Checkpoint path
        model: Model to load weights into
        optimizer: Optimizer to load state into
        map_location: Device to map tensors to

    Returns:
        Checkpoint dictionary

    Example:
        >>> checkpoint = load_checkpoint(
        ...     'checkpoint.pt',
        ...     model=model,
        ...     optimizer=optimizer,
        ... )
        >>> epoch = checkpoint['epoch']
    """
    checkpoint = torch.load(path, map_location=map_location)

    if model is not None and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    return checkpoint


class CheckpointManager:
    """
    Manage checkpoints with automatic cleanup.

    Features:
    - Keep only best N checkpoints
    - Save every K steps
    - Separate best model tracking
    """

    def __init__(
        self,
        save_dir: str,
        max_checkpoints: int = 5,
        save_best: bool = True,
        metric_name: str = 'loss',
        mode: str = 'min',
    ):
        """
        Args:
            save_dir: Directory to save checkpoints
            max_checkpoints: Maximum number to keep
            save_best: Save best checkpoint separately
            metric_name: Metric to track for best
            mode: 'min' or 'max' for best tracking
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.max_checkpoints = max_checkpoints
        self.save_best = save_best
        self.metric_name = metric_name
        self.mode = mode

        self.checkpoints = []
        self.best_metric = float('inf') if mode == 'min' else float('-inf')
        self.best_checkpoint_path = None

    def save(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        step: int,
        metrics: Dict[str, float],
    ) -> str:
        """Save checkpoint and manage cleanup."""
        # Save checkpoint
        path = self.save_dir / f'checkpoint_epoch{epoch}_step{step}.pt'
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            step=step,
            path=str(path),
            metrics=metrics,
        )

        self.checkpoints.append({
            'path': path,
            'epoch': epoch,
            'step': step,
            'metric': metrics.get(self.metric_name, 0),
        })

        # Check if best
        metric_value = metrics.get(self.metric_name, 0)
        is_best = False

        if self.mode == 'min':
            is_best = metric_value < self.best_metric
        else:
            is_best = metric_value > self.best_metric

        if is_best and self.save_best:
            self.best_metric = metric_value
            self.best_checkpoint_path = self.save_dir / 'best_model.pt'
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                step=step,
                path=str(self.best_checkpoint_path),
                metrics=metrics,
            )

        # Cleanup old checkpoints
        if len(self.checkpoints) > self.max_checkpoints:
            # Sort by metric
            self.checkpoints.sort(key=lambda x: x['metric'], reverse=(self.mode == 'max'))

            # Remove worst checkpoint
            to_remove = self.checkpoints.pop()
            if to_remove['path'].exists():
                to_remove['path'].unlink()

        return str(path)

    def load_best(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ) -> Dict:
        """Load best checkpoint."""
        if self.best_checkpoint_path and self.best_checkpoint_path.exists():
            return load_checkpoint(
                str(self.best_checkpoint_path),
                model=model,
                optimizer=optimizer,
            )
        return {}


def resume_from_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> Tuple[int, int]:
    """
    Resume training from checkpoint.

    Args:
        checkpoint_path: Path to checkpoint
        model: Model instance
        optimizer: Optimizer instance

    Returns:
        (epoch, step) to resume from

    Example:
        >>> epoch, step = resume_from_checkpoint(
        ...     'checkpoint.pt',
        ...     model=model,
        ...     optimizer=optimizer,
        ... )
        >>> print(f"Resuming from epoch {epoch}, step {step}")
    """
    checkpoint = load_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
    )

    epoch = checkpoint.get('epoch', 0)
    step = checkpoint.get('step', 0)

    return epoch, step


# ============================================================================
# Profiling
# ============================================================================

def profile_memory(model: nn.Module) -> Dict[str, float]:
    """
    Profile model memory usage.

    Args:
        model: Model to profile

    Returns:
        Memory statistics in MB

    Example:
        >>> stats = profile_memory(model)
        >>> print(f"Model size: {stats['total_mb']:.2f} MB")
    """
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())

    total_bytes = param_size + buffer_size
    total_mb = total_bytes / (1024 ** 2)

    return {
        'param_mb': param_size / (1024 ** 2),
        'buffer_mb': buffer_size / (1024 ** 2),
        'total_mb': total_mb,
        'num_params': sum(p.numel() for p in model.parameters()),
    }


def profile_latency(
    model: nn.Module,
    input_shape: Tuple,
    device: str = 'cpu',
    n_runs: int = 100,
    warmup: int = 10,
) -> Dict[str, float]:
    """
    Profile model latency.

    Args:
        model: Model to profile
        input_shape: Input tensor shape
        device: Device to run on
        n_runs: Number of runs
        warmup: Warmup runs

    Returns:
        Latency statistics in ms

    Example:
        >>> stats = profile_latency(
        ...     model,
        ...     input_shape=(1, 128),
        ...     device='cuda',
        ... )
        >>> print(f"Average latency: {stats['mean_ms']:.2f} ms")
    """
    model = model.to(device).eval()
    dummy_input = torch.randint(0, 1000, input_shape).to(device)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy_input)

    # Benchmark
    latencies = []
    with torch.no_grad():
        for _ in range(n_runs):
            if device == 'cuda':
                torch.cuda.synchronize()

            start = time.perf_counter()
            _ = model(dummy_input)

            if device == 'cuda':
                torch.cuda.synchronize()

            end = time.perf_counter()
            latencies.append((end - start) * 1000)  # Convert to ms

    latencies = np.array(latencies)

    return {
        'mean_ms': latencies.mean(),
        'std_ms': latencies.std(),
        'min_ms': latencies.min(),
        'max_ms': latencies.max(),
        'p50_ms': np.percentile(latencies, 50),
        'p95_ms': np.percentile(latencies, 95),
        'p99_ms': np.percentile(latencies, 99),
    }


def count_parameters(model: nn.Module, only_trainable: bool = False) -> int:
    """
    Count model parameters.

    Args:
        model: Model to count
        only_trainable: Count only trainable params

    Returns:
        Number of parameters

    Example:
        >>> total = count_parameters(model)
        >>> trainable = count_parameters(model, only_trainable=True)
        >>> print(f"{trainable:,} / {total:,} trainable")
    """
    if only_trainable:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def estimate_flops(
    model: nn.Module,
    input_shape: Tuple,
    include_backward: bool = False,
) -> Dict[str, float]:
    """
    Estimate FLOPs for model.

    Args:
        model: Model to analyze
        input_shape: Input tensor shape
        include_backward: Include backward pass

    Returns:
        FLOPs estimates

    Note:
        This is a rough estimate. For accurate profiling,
        use tools like pytorch-flops or thop.

    Example:
        >>> stats = estimate_flops(model, (1, 128))
        >>> print(f"Forward: {stats['forward_gflops']:.2f} GFLOPs")
    """
    # Rough estimation based on parameter count
    # More accurate would require layer-by-layer analysis

    total_params = count_parameters(model)
    seq_len = input_shape[1] if len(input_shape) > 1 else 1

    # Rough heuristic: 2 FLOPs per parameter per token
    forward_flops = 2 * total_params * seq_len

    if include_backward:
        # Backward is roughly 2x forward
        total_flops = forward_flops * 3
    else:
        total_flops = forward_flops

    return {
        'forward_flops': forward_flops,
        'forward_gflops': forward_flops / 1e9,
        'total_flops': total_flops,
        'total_gflops': total_flops / 1e9,
    }


class LatencyProfiler:
    """Context manager for profiling latency."""

    def __init__(self, name: str = 'operation'):
        self.name = name
        self.start_time = None
        self.end_time = None

    def __enter__(self):
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.end_time = time.perf_counter()
        elapsed_ms = (self.end_time - self.start_time) * 1000
        print(f"{self.name}: {elapsed_ms:.2f} ms")


class MemoryProfiler:
    """Context manager for profiling memory usage."""

    def __init__(self, device: str = 'cuda'):
        self.device = device
        self.start_mem = None
        self.peak_mem = None

    def __enter__(self):
        if self.device == 'cuda' and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            self.start_mem = torch.cuda.memory_allocated() / (1024 ** 2)
        return self

    def __exit__(self, *args):
        if self.device == 'cuda' and torch.cuda.is_available():
            torch.cuda.synchronize()
            self.peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)
            current_mem = torch.cuda.memory_allocated() / (1024 ** 2)
            print(f"Memory: {current_mem:.2f} MB (peak: {self.peak_mem:.2f} MB)")


# ============================================================================
# Distributed Training
# ============================================================================

def setup_distributed(
    backend: str = 'nccl',
    init_method: str = 'env://',
) -> None:
    """
    Setup distributed training.

    Args:
        backend: Backend ('nccl', 'gloo')
        init_method: Initialization method

    Example:
        >>> setup_distributed()
        >>> print(f"Rank {get_rank()} / {get_world_size()}")
    """
    if not dist.is_initialized():
        dist.init_process_group(backend=backend, init_method=init_method)


def cleanup_distributed() -> None:
    """Cleanup distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_distributed() -> bool:
    """Check if running in distributed mode."""
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    """Get current process rank."""
    if is_distributed():
        return dist.get_rank()
    return 0


def get_world_size() -> int:
    """Get total number of processes."""
    if is_distributed():
        return dist.get_world_size()
    return 1


def all_reduce(tensor: torch.Tensor, op=dist.ReduceOp.SUM) -> torch.Tensor:
    """
    All-reduce tensor across processes.

    Args:
        tensor: Tensor to reduce
        op: Reduction operation

    Returns:
        Reduced tensor
    """
    if is_distributed():
        dist.all_reduce(tensor, op=op)
    return tensor


def all_gather(tensor: torch.Tensor) -> List[torch.Tensor]:
    """
    Gather tensor from all processes.

    Args:
        tensor: Tensor to gather

    Returns:
        List of tensors from all processes
    """
    if not is_distributed():
        return [tensor]

    world_size = get_world_size()
    tensor_list = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(tensor_list, tensor)

    return tensor_list


# ============================================================================
# Helper Functions
# ============================================================================

def set_seed(seed: int) -> None:
    """
    Set random seed for reproducibility.

    Args:
        seed: Random seed

    Example:
        >>> set_seed(42)
    """
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(prefer_cuda: bool = True) -> str:
    """
    Get available device.

    Args:
        prefer_cuda: Prefer CUDA if available

    Returns:
        Device string ('cuda' or 'cpu')

    Example:
        >>> device = get_device()
        >>> model = model.to(device)
    """
    if prefer_cuda and torch.cuda.is_available():
        return 'cuda'
    return 'cpu'


def move_to_device(data: Union[torch.Tensor, Dict, List], device: str):
    """
    Move data to device (handles nested structures).

    Args:
        data: Tensor, dict, or list to move
        device: Target device

    Returns:
        Data on device

    Example:
        >>> batch = move_to_device(batch, 'cuda')
    """
    if isinstance(data, torch.Tensor):
        return data.to(device)
    elif isinstance(data, dict):
        return {k: move_to_device(v, device) for k, v in data.items()}
    elif isinstance(data, list):
        return [move_to_device(item, device) for item in data]
    return data


def count_tokens(text: str, tokenizer) -> int:
    """
    Count tokens in text.

    Args:
        text: Input text
        tokenizer: Tokenizer instance

    Returns:
        Number of tokens
    """
    return len(tokenizer.encode(text))


def format_time(seconds: float) -> str:
    """
    Format seconds as human-readable time.

    Args:
        seconds: Time in seconds

    Returns:
        Formatted string

    Example:
        >>> format_time(3725)
        '1h 2m 5s'
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        mins = seconds / 60
        return f"{mins:.1f}m"
    else:
        hours = seconds / 3600
        mins = (seconds % 3600) / 60
        return f"{int(hours)}h {int(mins)}m"


def format_number(num: Union[int, float]) -> str:
    """
    Format large numbers with K/M/B suffixes.

    Args:
        num: Number to format

    Returns:
        Formatted string

    Example:
        >>> format_number(1500000)
        '1.5M'
    """
    if num < 1000:
        return str(int(num))
    elif num < 1_000_000:
        return f"{num/1000:.1f}K"
    elif num < 1_000_000_000:
        return f"{num/1_000_000:.1f}M"
    else:
        return f"{num/1_000_000_000:.1f}B"


def print_summary():
    """Print utilities summary."""
    summary = """
    ╔══════════════════════════════════════════════════════════════╗
    ║           ShallowSeek Utilities Overview                    ║
    ╚══════════════════════════════════════════════════════════════╝

    Available Utilities:

    1. Configuration Management
       • load_config()       - Load YAML/JSON configs
       • merge_configs()     - Merge multiple configs
       • validate_config()   - Validate configuration

    2. Logging & Tracking
       • setup_logging()     - Configure logging
       • ExperimentLogger    - Track experiments
       • TensorBoardLogger   - TensorBoard integration
       • WandbLogger         - Weights & Biases integration

    3. Metrics & Evaluation
       • compute_perplexity() - Language modeling metrics
       • compute_accuracy()   - Classification metrics
       • MetricsTracker       - Track multiple metrics
       • evaluate_generation() - Generation quality

    4. Checkpointing
       • save_checkpoint()   - Save model state
       • load_checkpoint()   - Load model state
       • CheckpointManager   - Automatic management
       • resume_from_checkpoint() - Resume training

    5. Profiling & Analysis
       • profile_memory()    - Memory usage
       • profile_latency()   - Inference latency
       • count_parameters()  - Parameter count
       • estimate_flops()    - FLOPs estimation

    6. Distributed Training
       • setup_distributed() - Initialize DDP
       • all_reduce()        - Gradient synchronization
       • all_gather()        - Gather tensors

    7. Helpers
       • set_seed()          - Reproducibility
       • get_device()        - Device detection
       • move_to_device()    - Data movement
       • format_time()       - Human-readable time
       • format_number()     - Format large numbers

    Quick Examples:

      # Configuration
      >>> from shallowseek.utils import load_config
      >>> config = load_config('config.yaml')

      # Logging
      >>> from shallowseek.utils import setup_logging
      >>> logger = setup_logging('train.log')

      # Checkpointing
      >>> from shallowseek.utils import CheckpointManager
      >>> ckpt_mgr = CheckpointManager('checkpoints/', max_checkpoints=5)
      >>> ckpt_mgr.save(model, optimizer, epoch, step, metrics)

      # Profiling
      >>> from shallowseek.utils import profile_memory, profile_latency
      >>> mem_stats = profile_memory(model)
      >>> lat_stats = profile_latency(model, (1, 128))

      # Distributed
      >>> from shallowseek.utils import setup_distributed, get_rank
      >>> setup_distributed()
      >>> print(f"Rank: {get_rank()}")

    For detailed documentation: https://github.com/shallowseek/shallowseek
    """
    print(summary)


# Add to __all__
__all__ += ['print_summary']
