"""
Logging and Experiment Tracking
================================

Comprehensive logging utilities for ShallowSeek:
- Structured logging with multiple handlers
- Experiment tracking (TensorBoard, Weights & Biases)
- Metrics logging and visualization
- Progress tracking
- Model checkpointing integration

Features:
- Multi-destination logging (console, file, remote)
- Rich formatting with colors
- Automatic metric aggregation
- Experiment comparison
- Sacred/MLflow-like experiment management
"""

import logging
import sys
from pathlib import Path
from typing import Dict, Any, Optional, List, Union
import json
from datetime import datetime
import time


# ============================================================================
# Logger Setup
# ============================================================================

def setup_logging(
    log_file: Optional[str] = None,
    level: str = 'INFO',
    format_string: Optional[str] = None,
    use_colors: bool = True,
) -> logging.Logger:
    """
    Setup logging with file and console handlers.

    Args:
        log_file: Optional file path for logging
        level: Logging level ('DEBUG', 'INFO', 'WARNING', 'ERROR')
        format_string: Custom format string
        use_colors: Use colored output (console only)

    Returns:
        Configured logger

    Example:
        >>> logger = setup_logging('train.log', level='INFO')
        >>> logger.info('Training started')
    """
    # Create logger
    logger = logging.getLogger('shallowseek')
    logger.setLevel(getattr(logging, level.upper()))

    # Clear existing handlers
    logger.handlers = []

    # Default format
    if format_string is None:
        format_string = '[%(asctime)s] [%(levelname)s] %(message)s'

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, level.upper()))

    if use_colors and sys.stdout.isatty():
        console_handler.setFormatter(ColoredFormatter(format_string))
    else:
        console_handler.setFormatter(logging.Formatter(format_string))

    logger.addHandler(console_handler)

    # File handler
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)  # Always log everything to file
        file_handler.setFormatter(logging.Formatter(format_string))
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str = 'shallowseek') -> logging.Logger:
    """
    Get existing logger by name.

    Args:
        name: Logger name

    Returns:
        Logger instance

    Example:
        >>> logger = get_logger()
        >>> logger.info('Message')
    """
    return logging.getLogger(name)


class ColoredFormatter(logging.Formatter):
    """
    Colored log formatter for console output.

    Colors:
    - DEBUG: Gray
    - INFO: Blue
    - WARNING: Yellow
    - ERROR: Red
    - CRITICAL: Red + Bold
    """

    COLORS = {
        'DEBUG': '\033[0;37m',     # Gray
        'INFO': '\033[0;34m',      # Blue
        'WARNING': '\033[0;33m',   # Yellow
        'ERROR': '\033[0;31m',     # Red
        'CRITICAL': '\033[1;31m',  # Bold Red
    }

    RESET = '\033[0m'

    def format(self, record):
        # Add color
        levelname = record.levelname
        if levelname in self.COLORS:
            record.levelname = f"{self.COLORS[levelname]}{levelname}{self.RESET}"

        return super().format(record)


# ============================================================================
# Experiment Logger
# ============================================================================

class ExperimentLogger:
    """
    Track experiments with metrics, hyperparameters, and artifacts.

    Similar to MLflow/Sacred but lightweight and standalone.

    Features:
    - Metrics tracking over time
    - Hyperparameter logging
    - Artifact saving (models, plots, etc.)
    - Experiment comparison
    - JSON export
    """

    def __init__(
        self,
        experiment_name: str,
        log_dir: str = 'experiments',
        auto_save: bool = True,
    ):
        """
        Args:
            experiment_name: Name of experiment
            log_dir: Directory to save experiment logs
            auto_save: Automatically save after each metric log
        """
        self.experiment_name = experiment_name
        self.log_dir = Path(log_dir)
        self.auto_save = auto_save

        # Create experiment directory
        self.exp_dir = self.log_dir / experiment_name / datetime.now().strftime('%Y%m%d_%H%M%S')
        self.exp_dir.mkdir(parents=True, exist_ok=True)

        # Storage
        self.config = {}
        self.metrics = {}
        self.artifacts = []
        self.start_time = time.time()

        # Logging
        self.logger = get_logger()
        self.logger.info(f"Experiment '{experiment_name}' started in {self.exp_dir}")

    def log_config(self, config: Dict[str, Any]) -> None:
        """
        Log experiment configuration/hyperparameters.

        Args:
            config: Configuration dictionary

        Example:
            >>> exp.log_config({
            ...     'd_model': 512,
            ...     'batch_size': 32,
            ...     'learning_rate': 3e-4,
            ... })
        """
        self.config.update(config)

        # Save to file
        config_path = self.exp_dir / 'config.json'
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=2)

        self.logger.info(f"Configuration saved to {config_path}")

    def log_metric(
        self,
        name: str,
        value: Union[float, int],
        step: Optional[int] = None,
    ) -> None:
        """
        Log a metric value.

        Args:
            name: Metric name
            value: Metric value
            step: Optional step number

        Example:
            >>> exp.log_metric('loss', 2.5, step=1000)
            >>> exp.log_metric('accuracy', 0.85, step=1000)
        """
        if name not in self.metrics:
            self.metrics[name] = {'steps': [], 'values': []}

        self.metrics[name]['steps'].append(step if step is not None else len(self.metrics[name]['steps']))
        self.metrics[name]['values'].append(value)

        if self.auto_save:
            self._save_metrics()

    def log_metrics(self, metrics: Dict[str, Union[float, int]], step: Optional[int] = None) -> None:
        """
        Log multiple metrics at once.

        Args:
            metrics: Dictionary of metric names to values
            step: Optional step number

        Example:
            >>> exp.log_metrics({
            ...     'loss': 2.5,
            ...     'accuracy': 0.85,
            ...     'perplexity': 12.2,
            ... }, step=1000)
        """
        for name, value in metrics.items():
            self.log_metric(name, value, step)

    def log_artifact(self, artifact_path: str, artifact_type: str = 'file') -> None:
        """
        Log an artifact (model checkpoint, plot, etc.).

        Args:
            artifact_path: Path to artifact
            artifact_type: Type of artifact

        Example:
            >>> exp.log_artifact('model.pt', artifact_type='checkpoint')
            >>> exp.log_artifact('plot.png', artifact_type='visualization')
        """
        self.artifacts.append({
            'path': artifact_path,
            'type': artifact_type,
            'timestamp': datetime.now().isoformat(),
        })

        # Save artifact list
        artifacts_path = self.exp_dir / 'artifacts.json'
        with open(artifacts_path, 'w') as f:
            json.dump(self.artifacts, f, indent=2)

    def _save_metrics(self) -> None:
        """Save metrics to JSON file."""
        metrics_path = self.exp_dir / 'metrics.json'
        with open(metrics_path, 'w') as f:
            json.dump(self.metrics, f, indent=2)

    def finish(self) -> None:
        """Finish experiment and save all data."""
        # Save final metrics
        self._save_metrics()

        # Save summary
        duration = time.time() - self.start_time
        summary = {
            'experiment_name': self.experiment_name,
            'start_time': datetime.fromtimestamp(self.start_time).isoformat(),
            'duration_seconds': duration,
            'config': self.config,
            'final_metrics': {
                name: data['values'][-1] if data['values'] else None
                for name, data in self.metrics.items()
            },
            'num_artifacts': len(self.artifacts),
        }

        summary_path = self.exp_dir / 'summary.json'
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)

        self.logger.info(f"Experiment finished. Duration: {duration:.2f}s")
        self.logger.info(f"Results saved to {self.exp_dir}")


# ============================================================================
# TensorBoard Logger
# ============================================================================

class TensorBoardLogger:
    """
    TensorBoard integration for ShallowSeek.

    Logs metrics, histograms, and embeddings to TensorBoard.
    """

    def __init__(self, log_dir: str = 'runs'):
        """
        Args:
            log_dir: TensorBoard log directory

        Example:
            >>> tb_logger = TensorBoardLogger('runs/experiment1')
            >>> tb_logger.log_scalar('loss', 2.5, step=1000)
        """
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir)
            self.enabled = True
        except ImportError:
            print("Warning: TensorBoard not installed. Install with: pip install tensorboard")
            self.enabled = False

    def log_scalar(self, name: str, value: float, step: int) -> None:
        """Log scalar value."""
        if self.enabled:
            self.writer.add_scalar(name, value, step)

    def log_scalars(self, metrics: Dict[str, float], step: int) -> None:
        """Log multiple scalars."""
        if self.enabled:
            for name, value in metrics.items():
                self.writer.add_scalar(name, value, step)

    def log_histogram(self, name: str, values, step: int) -> None:
        """Log histogram."""
        if self.enabled:
            self.writer.add_histogram(name, values, step)

    def log_text(self, name: str, text: str, step: int) -> None:
        """Log text."""
        if self.enabled:
            self.writer.add_text(name, text, step)

    def log_image(self, name: str, image, step: int) -> None:
        """Log image."""
        if self.enabled:
            self.writer.add_image(name, image, step)

    def close(self) -> None:
        """Close TensorBoard writer."""
        if self.enabled:
            self.writer.close()


# ============================================================================
# Weights & Biases Logger
# ============================================================================

class WandbLogger:
    """
    Weights & Biases integration for ShallowSeek.

    Logs metrics, artifacts, and system info to W&B.
    """

    def __init__(
        self,
        project: str,
        name: Optional[str] = None,
        config: Optional[Dict] = None,
    ):
        """
        Args:
            project: W&B project name
            name: Run name
            config: Configuration dictionary

        Example:
            >>> wandb_logger = WandbLogger(
            ...     project='shallowseek',
            ...     name='experiment1',
            ...     config={'d_model': 512},
            ... )
            >>> wandb_logger.log({'loss': 2.5}, step=1000)
        """
        try:
            import wandb
            self.wandb = wandb
            self.run = wandb.init(project=project, name=name, config=config)
            self.enabled = True
        except ImportError:
            print("Warning: wandb not installed. Install with: pip install wandb")
            self.enabled = False

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        """Log metrics."""
        if self.enabled:
            if step is not None:
                metrics['_step'] = step
            self.wandb.log(metrics)

    def log_artifact(self, artifact_path: str, artifact_type: str = 'model') -> None:
        """Log artifact."""
        if self.enabled:
            artifact = self.wandb.Artifact(name=Path(artifact_path).stem, type=artifact_type)
            artifact.add_file(artifact_path)
            self.run.log_artifact(artifact)

    def watch(self, model, log: str = 'all') -> None:
        """Watch model gradients and parameters."""
        if self.enabled:
            self.wandb.watch(model, log=log)

    def finish(self) -> None:
        """Finish W&B run."""
        if self.enabled:
            self.run.finish()


# ============================================================================
# Metrics Logging
# ============================================================================

def log_metrics(
    metrics: Dict[str, Union[float, int]],
    step: int,
    logger: Optional[logging.Logger] = None,
    tb_logger: Optional[TensorBoardLogger] = None,
    wandb_logger: Optional[WandbLogger] = None,
) -> None:
    """
    Log metrics to all configured backends.

    Args:
        metrics: Dictionary of metrics
        step: Current step
        logger: Python logger
        tb_logger: TensorBoard logger
        wandb_logger: Weights & Biases logger

    Example:
        >>> log_metrics(
        ...     {'loss': 2.5, 'accuracy': 0.85},
        ...     step=1000,
        ...     logger=logger,
        ...     tb_logger=tb_logger,
        ... )
    """
    # Format for console
    metric_str = ', '.join([f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}'
                           for k, v in metrics.items()])

    # Log to console
    if logger:
        logger.info(f"Step {step}: {metric_str}")

    # Log to TensorBoard
    if tb_logger:
        tb_logger.log_scalars(metrics, step)

    # Log to W&B
    if wandb_logger:
        wandb_logger.log(metrics, step)


# ============================================================================
# Progress Tracking
# ============================================================================

class ProgressTracker:
    """
    Track training progress with ETA estimation.

    Features:
    - Steps per second
    - Time remaining estimation
    - Progress percentage
    - Smoothed metrics
    """

    def __init__(self, total_steps: int, log_interval: int = 100):
        """
        Args:
            total_steps: Total number of steps
            log_interval: Log every N steps
        """
        self.total_steps = total_steps
        self.log_interval = log_interval

        self.current_step = 0
        self.start_time = time.time()
        self.last_log_time = self.start_time
        self.last_log_step = 0

    def update(self, step: int, metrics: Optional[Dict] = None) -> Optional[str]:
        """
        Update progress and return status string.

        Args:
            step: Current step
            metrics: Optional metrics to display

        Returns:
            Status string if should log, None otherwise
        """
        self.current_step = step

        # Check if should log
        if step % self.log_interval != 0 and step != self.total_steps:
            return None

        # Calculate stats
        current_time = time.time()
        elapsed = current_time - self.start_time

        # Steps per second (since last log)
        steps_since_log = step - self.last_log_step
        time_since_log = current_time - self.last_log_time
        steps_per_sec = steps_since_log / time_since_log if time_since_log > 0 else 0

        # Progress
        progress = step / self.total_steps

        # ETA
        if steps_per_sec > 0:
            remaining_steps = self.total_steps - step
            eta_seconds = remaining_steps / steps_per_sec
            eta_str = self._format_time(eta_seconds)
        else:
            eta_str = "unknown"

        # Build status string
        status_parts = [
            f"Step {step}/{self.total_steps} ({progress*100:.1f}%)",
            f"{steps_per_sec:.2f} steps/s",
            f"ETA: {eta_str}",
        ]

        if metrics:
            metric_str = ', '.join([f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}'
                                   for k, v in metrics.items()])
            status_parts.append(metric_str)

        # Update tracking
        self.last_log_time = current_time
        self.last_log_step = step

        return ' | '.join(status_parts)

    def _format_time(self, seconds: float) -> str:
        """Format seconds as human-readable time."""
        if seconds < 60:
            return f"{seconds:.0f}s"
        elif seconds < 3600:
            return f"{seconds/60:.0f}m"
        else:
            hours = int(seconds / 3600)
            mins = int((seconds % 3600) / 60)
            return f"{hours}h {mins}m"


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == '__main__':
    """
    Example: Logging and experiment tracking
    """
    print("Example: Logging and Experiment Tracking")
    print("=" * 60)

    # 1. Setup logging
    print("\n1. Setting up logging...")
    logger = setup_logging('/tmp/test.log', level='INFO')
    logger.info("Logging configured")
    logger.debug("Debug message (won't show at INFO level)")
    logger.warning("Warning message")

    # 2. Experiment logger
    print("\n2. Creating experiment...")
    exp = ExperimentLogger('test_experiment', log_dir='/tmp/experiments')

    # Log config
    exp.log_config({
        'd_model': 512,
        'batch_size': 32,
        'learning_rate': 3e-4,
    })

    # Log metrics
    for step in range(1, 11):
        exp.log_metrics({
            'loss': 5.0 / step,
            'accuracy': 0.5 + (step * 0.03),
        }, step=step * 100)

    exp.finish()

    # 3. TensorBoard logger
    print("\n3. TensorBoard logging...")
    tb_logger = TensorBoardLogger('/tmp/runs/test')
    if tb_logger.enabled:
        for step in range(1, 11):
            tb_logger.log_scalar('loss', 5.0 / step, step)
        tb_logger.close()

    # 4. Progress tracker
    print("\n4. Progress tracking...")
    tracker = ProgressTracker(total_steps=1000, log_interval=250)
    for step in [250, 500, 750, 1000]:
        status = tracker.update(step, {'loss': 2.5 - (step * 0.001)})
        if status:
            print(f"   {status}")

    print("\n✓ Example complete!")
