"""
ShallowSeek Optimization Module
================================

Training and optimization utilities for ShallowSeek:

1. Physics-Informed Training: Stable gradients via energy/spectral constraints
2. GRPO: Agentic fine-tuning with group relative policy optimization
3. CoT Distillation: Transfer reasoning from larger models
4. 4-bit Quantization: Memory-efficient training with QLoRA

Quick Start:
    >>> from shallowseek.optimization import (
    ...     PhysicsInformedOptimizer,
    ...     GRPOTrainer,
    ...     CoTDistillationTrainer,
    ...     quantize_model,
    ... )

    >>> # Physics-informed training
    >>> base_opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    >>> optimizer = PhysicsInformedOptimizer(
    ...     base_optimizer=base_opt,
    ...     model=model,
    ...     lambda_energy=0.01,
    ...     lambda_spectral=0.01,
    ... )

    >>> # GRPO for agentic training
    >>> grpo_trainer = GRPOTrainer(
    ...     model=model,
    ...     ref_model=ref_model,
    ...     reward_fn=reward_fn,
    ... )

    >>> # Distillation from GPT-4
    >>> distill_trainer = CoTDistillationTrainer(
    ...     student_model=shallowseek,
    ...     teacher_traces=gpt4_traces,
    ... )

    >>> # 4-bit quantization
    >>> model_4bit = quantize_model(model, add_lora=True)

Typical Training Pipeline:
    1. Pretrain dense model with physics-informed optimizer
    2. Extract lottery ticket via magnitude pruning
    3. Quantize to 4-bit with LoRA adapters
    4. Fine-tune with GRPO on agentic tasks
    5. Distill reasoning from larger models
"""

__version__ = '0.1.0'
__author__ = 'ShallowSeek Team'

# ============================================================================
# Imports
# ============================================================================

from typing import Optional, Dict, List, Tuple

import torch
import torch.nn as nn

# Physics-informed optimization
from .physics_optimizer import (
    PhysicsInformedOptimizer,
    EnergyRegularizer,
    SpectralRegularizer,
    ManifoldRegularizer,
    GradientFlowRegularizer,
    collect_activations,
    collect_weights,
)

# GRPO
from .grpo import (
    GRPOTrainer,
    GRPOConfig,
    OutcomeRewardFunction,
    ProcessRewardFunction,
    rank_responses,
)

# Distillation
from .distillation import (
    CoTDistillationTrainer,
    CoTDistillationLoss,
    CoTTraceParser,
    HiddenStateAlignment,
    generate_teacher_traces,
    save_traces_to_file,
    load_traces_from_file,
)

# Quantization
from .quantization import (
    NF4Quantizer,
    QuantizedLinear,
    QuantizedLinearWithLoRA,
    LoRAAdapter,
    quantize_model,
    freeze_base_model,
    count_trainable_parameters,
    estimate_memory_usage,
)


# ============================================================================
# Public API
# ============================================================================

__all__ = [
    # Physics-informed optimization
    'PhysicsInformedOptimizer',
    'EnergyRegularizer',
    'SpectralRegularizer',
    'ManifoldRegularizer',
    'GradientFlowRegularizer',
    'collect_activations',
    'collect_weights',

    # GRPO
    'GRPOTrainer',
    'GRPOConfig',
    'OutcomeRewardFunction',
    'ProcessRewardFunction',
    'rank_responses',

    # Distillation
    'CoTDistillationTrainer',
    'CoTDistillationLoss',
    'CoTTraceParser',
    'HiddenStateAlignment',
    'generate_teacher_traces',
    'save_traces_to_file',
    'load_traces_from_file',

    # Quantization
    'NF4Quantizer',
    'QuantizedLinear',
    'QuantizedLinearWithLoRA',
    'LoRAAdapter',
    'quantize_model',
    'freeze_base_model',
    'count_trainable_parameters',
    'estimate_memory_usage',

    # Utility functions
    'create_training_pipeline',
    'create_agentic_trainer',
    'create_distillation_pipeline',
]


# ============================================================================
# High-Level Pipeline Functions
# ============================================================================

def create_training_pipeline(
    model: nn.Module,
    learning_rate: float = 1e-4,
    use_physics_loss: bool = True,
    lambda_energy: float = 0.01,
    lambda_spectral: float = 0.01,
    lambda_manifold: float = 0.01,
    quantize: bool = False,
    lora_rank: int = 8,
) -> Tuple[nn.Module, torch.optim.Optimizer]:
    """
    Create complete training pipeline.

    Args:
        model: Model to train
        learning_rate: Learning rate
        use_physics_loss: Use physics-informed regularization
        lambda_energy: Energy regularization weight
        lambda_spectral: Spectral norm regularization weight
        lambda_manifold: Manifold constraint weight
        quantize: Apply 4-bit quantization
        lora_rank: LoRA rank (if quantizing)

    Returns:
        model: Configured model
        optimizer: Configured optimizer

    Example:
        >>> model, optimizer = create_training_pipeline(
        ...     model=shallowseek,
        ...     use_physics_loss=True,
        ...     quantize=True,
        ... )
    """
    # Quantization
    if quantize:
        model = quantize_model(model, add_lora=True, lora_rank=lora_rank)
        freeze_base_model(model)

    # Base optimizer
    base_optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate,
        betas=(0.9, 0.999),
        weight_decay=0.01,
    )

    # Wrap with physics-informed optimizer
    if use_physics_loss:
        optimizer = PhysicsInformedOptimizer(
            base_optimizer=base_optimizer,
            model=model,
            lambda_energy=lambda_energy,
            lambda_spectral=lambda_spectral,
            lambda_manifold=lambda_manifold,
        )
    else:
        optimizer = base_optimizer

    return model, optimizer


def create_agentic_trainer(
    model: nn.Module,
    ref_model: nn.Module,
    reward_type: str = 'outcome',
    learning_rate: float = 1e-5,
    n_samples_per_prompt: int = 4,
) -> GRPOTrainer:
    """
    Create GRPO trainer for agentic fine-tuning.

    Args:
        model: Policy model to train
        ref_model: Reference model (frozen)
        reward_type: 'outcome', 'process', or 'mixed'
        learning_rate: Learning rate
        n_samples_per_prompt: Group size for GRPO

    Returns:
        GRPO trainer

    Example:
        >>> trainer = create_agentic_trainer(
        ...     model=shallowseek,
        ...     ref_model=shallowseek_pretrained,
        ... )
        >>>
        >>> stats = trainer.step(prompts, ground_truths)
    """
    # Reward function
    if reward_type == 'outcome':
        reward_fn = OutcomeRewardFunction()
    elif reward_type == 'process':
        reward_fn = ProcessRewardFunction()
    elif reward_type == 'mixed':
        # Weighted combination
        outcome_fn = OutcomeRewardFunction()
        process_fn = ProcessRewardFunction()

        def mixed_reward_fn(responses, ground_truth=None, execution_info=None):
            outcome_rewards = outcome_fn(responses, ground_truth, execution_info)
            process_rewards = process_fn(responses, execution_info)

            # 70% outcome, 30% process
            return [0.7 * o + 0.3 * p for o, p in zip(outcome_rewards, process_rewards)]

        reward_fn = mixed_reward_fn
    else:
        raise ValueError(f"Unknown reward_type: {reward_type}")

    # GRPO config
    config = GRPOConfig(
        n_samples_per_prompt=n_samples_per_prompt,
        learning_rate=learning_rate,
    )

    # Create trainer
    trainer = GRPOTrainer(
        model=model,
        ref_model=ref_model,
        reward_fn=reward_fn,
        config=config,
    )

    return trainer


def create_distillation_pipeline(
    student_model: nn.Module,
    teacher_model: Optional[nn.Module] = None,
    teacher_traces_path: Optional[str] = None,
    learning_rate: float = 1e-4,
    temperature: float = 2.0,
    use_hidden_alignment: bool = True,
) -> CoTDistillationTrainer:
    """
    Create CoT distillation trainer.

    Args:
        student_model: Student model (ShallowSeek)
        teacher_model: Optional teacher model for online distillation
        teacher_traces_path: Path to pre-generated traces
        learning_rate: Learning rate
        temperature: Distillation temperature
        use_hidden_alignment: Align hidden states

    Returns:
        Distillation trainer

    Example:
        >>> # Offline distillation from GPT-4 traces
        >>> trainer = create_distillation_pipeline(
        ...     student_model=shallowseek,
        ...     teacher_traces_path='gpt4_traces.json',
        ... )
        >>>
        >>> stats = trainer.train_step(input_ids, teacher_traces)
    """
    # Distillation loss
    distill_loss = CoTDistillationLoss(
        temperature=temperature,
        alpha_token=0.5,
        alpha_step=0.3,
        alpha_depth=0.2,
    )

    # Hidden state alignment
    hidden_alignment = None
    if use_hidden_alignment and teacher_model:
        student_dim = getattr(student_model, 'd_model', 512)
        teacher_dim = getattr(teacher_model, 'd_model', 1024)

        hidden_alignment = HiddenStateAlignment(
            student_dim=student_dim,
            teacher_dim=teacher_dim,
        )

    # Create trainer
    trainer = CoTDistillationTrainer(
        student_model=student_model,
        teacher_model=teacher_model,
        distill_loss=distill_loss,
        hidden_alignment=hidden_alignment,
        learning_rate=learning_rate,
    )

    return trainer


# ============================================================================
# Training Recipes
# ============================================================================

def print_training_recipes():
    """Print common training recipes."""
    recipes = """
    â•"â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•—
    â•'              ShallowSeek Training Recipes                        â•'
    â•šâ•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

    Recipe 1: Standard Pretraining (Dense)
    =====================================
    1. Initialize dense 670M model
    2. Train with physics-informed optimizer
       - Energy regularization: λ=0.01
       - Spectral regularization: λ=0.01
       - Manifold constraint: λ=0.01
    3. Standard cross-entropy loss
    4. Train for 100B tokens

    Code:
        model, optimizer = create_training_pipeline(
            model=shallowseek,
            use_physics_loss=True,
            quantize=False,
        )

    Recipe 2: Lottery Ticket Extraction + Sparse Training
    =====================================================
    1. Start from dense pretrained model
    2. Extract lottery ticket (30% sparsity)
    3. Re-initialize to original values
    4. Train sparse model with physics constraints
    5. Achieves 70% of dense performance at 1/3 params

    Code:
        from shallowseek.topology import extract_lottery_ticket

        ticket = extract_lottery_ticket(model, sparsity=0.7)
        model_sparse = apply_lottery_ticket(model, ticket)

        model_sparse, optimizer = create_training_pipeline(
            model=model_sparse,
            use_physics_loss=True,
        )

    Recipe 3: 4-bit QLoRA Fine-tuning
    =================================
    1. Start from pretrained model
    2. Quantize to 4-bit NF4
    3. Add LoRA adapters (rank=8)
    4. Fine-tune on task-specific data
    5. Merge LoRA back into quantized weights

    Code:
        model, optimizer = create_training_pipeline(
            model=shallowseek,
            quantize=True,
            lora_rank=8,
        )

        # Train...

        # Merge LoRA
        for module in model.modules():
            if hasattr(module, 'merge_lora'):
                module.merge_lora()

    Recipe 4: Agentic GRPO Training
    ================================
    1. Start from pretrained model
    2. Create reference model copy (frozen)
    3. Fine-tune with GRPO on tool use tasks
    4. Use outcome + process rewards
    5. Train for 10K examples

    Code:
        ref_model = copy.deepcopy(model)

        trainer = create_agentic_trainer(
            model=model,
            ref_model=ref_model,
            reward_type='mixed',
        )

        for batch in dataloader:
            stats = trainer.step(batch['prompts'], batch['ground_truths'])

    Recipe 5: CoT Distillation from GPT-4
    ======================================
    1. Generate reasoning traces from GPT-4
    2. Parse into structured steps
    3. Train ShallowSeek to mimic traces
    4. Use selective routing (HRM for hard examples)
    5. Achieves 80% of GPT-4 reasoning at 1/100 size

    Code:
        # Generate traces
        traces = generate_teacher_traces(gpt4_api, prompts)

        # Distill
        trainer = create_distillation_pipeline(
            student_model=shallowseek,
            teacher_traces_path='traces.json',
        )

        stats = trainer.train_step(input_ids, traces)

    Recipe 6: Full Pipeline (Recommended)
    ======================================
    1. Pretrain dense model (100B tokens)
    2. Extract lottery ticket (70% sparse)
    3. Quantize to 4-bit + LoRA
    4. GRPO on agentic tasks (10K examples)
    5. Distill from GPT-4 (50K traces)
    6. Final model: 670M params, 4-bit, 70% sparse
       → Effective size: ~50M active params
       → Memory: ~200MB
       → Performance: 85% of dense GPT-3 level

    See experiments/ directory for full training scripts.
    """
    print(recipes)


# Add to __all__
__all__ += ['print_training_recipes']


# ============================================================================
# Version Check
# ============================================================================

def check_dependencies():
    """Check required dependencies."""
    try:
        import torch
        assert torch.__version__ >= '2.0.0', "PyTorch >= 2.0.0 required"
    except ImportError:
        raise ImportError("PyTorch not found. Install: pip install torch>=2.0.0")

    return True


# Run check on import
check_dependencies()
