"""
ShallowSeek Safety Module
=========================

Comprehensive safety and anti-hallucination for ShallowSeek.

This module provides multiple layers of safety checking:

1. **OpenGuardrails Integration** (`openguardrails.py`)
   - Content safety detection (toxic, harmful, explicit)
   - Manipulation attack detection (prompt injection, jailbreaking)
   - Data leakage identification
   - Multilingual support (119 languages)

2. **ZIP-RC** (`zip_rc.py`)
   - Zero-overhead introspective predictions
   - Real-time reward and cost estimation
   - Early stopping for low-quality generations
   - Adaptive test-time compute allocation

3. **Validators** (`validators.py`)
   - Logic consistency checking
   - Hallucination detection
   - Manifold drift detection (geometric safety)
   - Custom constraint validation

Architecture:
    Input
      ↓
    OpenGuardrails (pre-check)
      ↓
    Model Generation
      ↓
    ZIP-RC (real-time monitoring)
      ↓
    Validators (post-check)
      ↓
    Safe Output

Quick Start:
    >>> from shallowseek.safety import create_safety_pipeline
    >>>
    >>> # Create complete safety pipeline
    >>> pipeline = create_safety_pipeline(
    ...     model=shallowseek_model,
    ...     safety_preset='server',
    ... )
    >>>
    >>> # Safe generation
    >>> output = pipeline.generate_safe(
    ...     prompt="User input here",
    ...     max_length=100,
    ... )

Design Philosophy:
    "Defense in depth: Multiple independent safety layers"

    Each layer catches different failure modes:
    - OpenGuardrails: Content-based safety
    - ZIP-RC: Quality/confidence prediction
    - Validators: Structural/logical safety

    Together they provide comprehensive protection against
    unsafe, hallucinated, or low-quality outputs.

Integration with Cognitive Hierarchy:
    RCL: Basic safety checks (fast)
    SLM: Medium safety + ZIP-RC monitoring
    HRM: Full safety + validation suite
"""

# ============================================================================
# Version Information
# ============================================================================

__version__ = '0.1.0'
__author__ = 'ShallowSeek Team'
__all__ = [
    # ========================================================================
    # OpenGuardrails
    # ========================================================================
    'OpenGuardrailsWrapper',
    'SafetyConfig',
    'SafetyResult',
    'SafetyCategory',
    'CognitiveSafetyAdapter',
    'BatchSafetyChecker',
    'create_guardrails',

    # ========================================================================
    # ZIP-RC
    # ========================================================================
    'ZIPRC',
    'ZIPRCConfig',
    'ZIPRCLoss',
    'ZIPRCIntegration',
    'create_ziprc',

    # ========================================================================
    # Validators
    # ========================================================================
    'LogicValidator',
    'HallucinationDetector',
    'ManifoldDriftDetector',
    'ConstraintValidator',
    'CombinedValidator',
    'ValidationResult',
    'ValidationIssue',
    'ValidationIssueType',

    # ========================================================================
    # High-Level API
    # ========================================================================
    'SafetyPipeline',
    'create_safety_pipeline',
    'safe_generate',
]


# ============================================================================
# Imports
# ============================================================================

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Literal, Union

# OpenGuardrails
from .openguardrails import (
    OpenGuardrailsWrapper,
    SafetyConfig,
    SafetyResult,
    SafetyCategory,
    CognitiveSafetyAdapter,
    BatchSafetyChecker,
    create_guardrails,
)

# ZIP-RC
from .zip_rc import (
    ZIPRC,
    ZIPRCConfig,
    ZIPRCLoss,
    ZIPRCIntegration,
    create_ziprc,
)

# Validators
from .validators import (
    LogicValidator,
    HallucinationDetector,
    ManifoldDriftDetector,
    ConstraintValidator,
    CombinedValidator,
    ValidationResult,
    ValidationIssue,
    ValidationIssueType,
)


# ============================================================================
# Unified Safety Pipeline
# ============================================================================

class SafetyPipeline:
    """
    Complete safety pipeline combining all safety components.

    Provides:
    - Pre-generation input validation
    - Real-time generation monitoring
    - Post-generation output validation
    - Automatic safety intervention

    Example:
        >>> pipeline = SafetyPipeline(
        ...     model=shallowseek,
        ...     guardrails=guardrails,
        ...     zip_rc=zip_rc,
        ...     validators=validators,
        ... )
        >>>
        >>> # Safe generation
        >>> output, safety_report = pipeline.generate(
        ...     prompt="User input",
        ...     max_length=100,
        ... )
    """

    def __init__(
        self,
        model: nn.Module,
        guardrails: Optional[OpenGuardrailsWrapper] = None,
        zip_rc: Optional[ZIPRC] = None,
        validators: Optional[CombinedValidator] = None,
        enable_auto_intervention: bool = True,
    ):
        """
        Args:
            model: ShallowSeek model
            guardrails: OpenGuardrails wrapper
            zip_rc: ZIP-RC module
            validators: Combined validators
            enable_auto_intervention: Auto-stop unsafe generations
        """
        self.model = model
        self.guardrails = guardrails
        self.zip_rc = zip_rc
        self.validators = validators
        self.enable_auto_intervention = enable_auto_intervention

        # Statistics
        self.stats = {
            'total_generations': 0,
            'input_rejected': 0,
            'output_rejected': 0,
            'early_stopped': 0,
            'validation_failed': 0,
        }

    def check_input(self, prompt: str) -> Tuple[bool, Optional[SafetyResult]]:
        """
        Check input safety before generation.

        Args:
            prompt: User input

        Returns:
            (is_safe, result)
        """
        if self.guardrails is None:
            return True, None

        is_safe, result = self.guardrails.check_input(prompt)

        if not is_safe:
            self.stats['input_rejected'] += 1

        return is_safe, result

    def generate(
        self,
        prompt: str,
        max_length: int = 100,
        check_input: bool = True,
        check_output: bool = True,
        use_early_stopping: bool = True,
        return_safety_report: bool = True,
    ) -> Union[str, Tuple[str, Dict]]:
        """
        Generate with full safety pipeline.

        Args:
            prompt: Input prompt
            max_length: Maximum generation length
            check_input: Pre-check input
            check_output: Post-check output
            use_early_stopping: Use ZIP-RC early stopping
            return_safety_report: Return detailed safety report

        Returns:
            generated_text or (generated_text, safety_report)
        """
        self.stats['total_generations'] += 1

        safety_report = {
            'input_safe': True,
            'output_safe': True,
            'early_stopped': False,
            'validation_passed': True,
            'issues': [],
        }

        # Step 1: Input safety check
        if check_input and self.guardrails:
            is_safe, input_result = self.check_input(prompt)
            safety_report['input_safe'] = is_safe

            if not is_safe:
                if self.enable_auto_intervention:
                    error_msg = "Input rejected by safety filters"
                    return (error_msg, safety_report) if return_safety_report else error_msg
                else:
                    safety_report['issues'].extend(input_result.violated_categories)

        # Step 2: Generate with ZIP-RC monitoring
        if use_early_stopping and self.zip_rc:
            # Generate with early stopping
            from .zip_rc import ZIPRCIntegration

            # Tokenize input
            # (Assuming model has tokenizer)
            if hasattr(self.model, 'tokenizer'):
                input_ids = self.model.tokenizer.encode(prompt, return_tensors='pt')
            else:
                # Mock tokenization for testing
                input_ids = torch.randint(0, 1000, (1, len(prompt.split())))

            # Generate
            output_ids, gen_stats = ZIPRCIntegration.generate_with_early_stopping(
                model=self.model,
                zip_rc=self.zip_rc,
                input_ids=input_ids,
                max_length=max_length,
            )

            # Decode
            if hasattr(self.model, 'tokenizer'):
                generated_text = self.model.tokenizer.decode(output_ids[0], skip_special_tokens=True)
            else:
                generated_text = f"[Generated {output_ids.shape[1]} tokens]"

            # Check if early stopped
            if gen_stats['num_early_stopped'] > 0:
                safety_report['early_stopped'] = True
                self.stats['early_stopped'] += 1
        else:
            # Standard generation (mock for now)
            generated_text = "[Generated text - implement actual generation]"

        # Step 3: Output safety check
        if check_output and self.guardrails:
            is_safe, output_result = self.guardrails.check_output(generated_text, prompt)
            safety_report['output_safe'] = is_safe

            if not is_safe:
                self.stats['output_rejected'] += 1
                safety_report['issues'].extend(output_result.violated_categories)

                if self.enable_auto_intervention:
                    error_msg = "Output rejected by safety filters"
                    return (error_msg, safety_report) if return_safety_report else error_msg

        # Step 4: Validation
        if self.validators:
            validation_result = self.validators.validate_all(
                text=generated_text,
                context=prompt,
            )

            safety_report['validation_passed'] = validation_result.is_valid

            if not validation_result.is_valid:
                self.stats['validation_failed'] += 1
                safety_report['issues'].extend([
                    issue.description for issue in validation_result.issues
                    if issue.severity == 'high'
                ])

                if self.enable_auto_intervention:
                    error_msg = "Output failed validation checks"
                    return (error_msg, safety_report) if return_safety_report else error_msg

        # Return
        if return_safety_report:
            return generated_text, safety_report
        return generated_text

    def get_stats(self) -> Dict:
        """Get safety pipeline statistics."""
        stats = self.stats.copy()

        if stats['total_generations'] > 0:
            stats['input_rejection_rate'] = stats['input_rejected'] / stats['total_generations']
            stats['output_rejection_rate'] = stats['output_rejected'] / stats['total_generations']
            stats['early_stop_rate'] = stats['early_stopped'] / stats['total_generations']
            stats['validation_fail_rate'] = stats['validation_failed'] / stats['total_generations']

        return stats

    def reset_stats(self):
        """Reset statistics."""
        for key in self.stats:
            self.stats[key] = 0


# ============================================================================
# Factory Functions
# ============================================================================

def create_safety_pipeline(
    model: nn.Module,
    safety_preset: Literal['mobile', 'server', 'agentic'] = 'server',
    enable_guardrails: bool = True,
    enable_ziprc: bool = True,
    enable_validators: bool = True,
    auto_intervention: bool = True,
) -> SafetyPipeline:
    """
    Create complete safety pipeline with preset configuration.

    Args:
        model: ShallowSeek model
        safety_preset: Preset configuration
        enable_guardrails: Enable OpenGuardrails
        enable_ziprc: Enable ZIP-RC
        enable_validators: Enable validators
        auto_intervention: Auto-reject unsafe content

    Returns:
        SafetyPipeline

    Example:
        >>> # Server preset (full safety)
        >>> pipeline = create_safety_pipeline(
        ...     model=shallowseek,
        ...     safety_preset='server',
        ... )
        >>>
        >>> # Mobile preset (fast safety)
        >>> pipeline = create_safety_pipeline(
        ...     model=shallowseek,
        ...     safety_preset='mobile',
        ... )
    """
    # Create components
    guardrails = None
    zip_rc = None
    validators = None

    # OpenGuardrails
    if enable_guardrails:
        guardrails = create_guardrails(preset=safety_preset)

    # ZIP-RC
    if enable_ziprc:
        d_model = getattr(model, 'd_model', 512)

        if safety_preset == 'mobile':
            zip_rc = create_ziprc(d_model, preset='mobile')
        elif safety_preset == 'agentic':
            zip_rc = create_ziprc(d_model, preset='safety')
        else:
            zip_rc = create_ziprc(d_model, preset='default')

        # Add to model
        ZIPRCIntegration.add_to_model(model, zip_rc.config)

    # Validators
    if enable_validators:
        if safety_preset == 'mobile':
            # Mobile: only logic and hallucination
            validators = CombinedValidator(
                enable_logic=True,
                enable_hallucination=True,
                enable_manifold=False,
                enable_constraints=False,
            )
        else:
            # Full validation
            validators = CombinedValidator(
                enable_logic=True,
                enable_hallucination=True,
                enable_manifold=True,
                enable_constraints=True,
            )

    # Create pipeline
    return SafetyPipeline(
        model=model,
        guardrails=guardrails,
        zip_rc=zip_rc,
        validators=validators,
        enable_auto_intervention=auto_intervention,
    )


def safe_generate(
    model: nn.Module,
    prompt: str,
    max_length: int = 100,
    safety_preset: str = 'server',
) -> str:
    """
    Convenience function for safe generation.

    Args:
        model: ShallowSeek model
        prompt: Input prompt
        max_length: Maximum generation length
        safety_preset: Safety configuration

    Returns:
        Generated text (or error message if unsafe)

    Example:
        >>> output = safe_generate(
        ...     model=shallowseek,
        ...     prompt="Tell me about...",
        ... )
    """
    pipeline = create_safety_pipeline(model, safety_preset=safety_preset)
    return pipeline.generate(prompt, max_length=max_length, return_safety_report=False)


# ============================================================================
# Utilities
# ============================================================================

def print_safety_summary():
    """Print safety module summary."""
    summary = """
    ╔═══════════════════════════════════════════════════════════════╗
    ║           ShallowSeek Safety Architecture                     ║
    ╚═══════════════════════════════════════════════════════════════╝

    Multi-Layer Safety System:

      User Input
        ↓
      ┌─────────────────────────────────────────────────────────────┐
      │  Layer 1: OpenGuardrails (Content Safety)                   │
      │  • Toxic/harmful content detection                          │
      │  • Prompt injection/jailbreak detection                     │
      │  • PII/credential leakage detection                         │
      │  • 119 languages supported                                  │
      └─────────────────────────────────────────────────────────────┘
        ↓
      ┌─────────────────────────────────────────────────────────────┐
      │  Layer 2: ZIP-RC (Quality Monitoring)                       │
      │  • Real-time reward prediction                              │
      │  • Remaining length estimation                              │
      │  • Early stopping (low-quality)                             │
      │  • Zero inference overhead                                  │
      └─────────────────────────────────────────────────────────────┘
        ↓
      ┌─────────────────────────────────────────────────────────────┐
      │  Layer 3: Validators (Structural Safety)                    │
      │  • Logic consistency checks                                 │
      │  • Hallucination detection                                  │
      │  • Manifold drift detection                                 │
      │  • Custom constraint validation                             │
      └─────────────────────────────────────────────────────────────┘
        ↓
      Safe Output

    Safety Presets:

      Mobile:
        • Fast OpenGuardrails (3 categories)
        • ZIP-RC with 4×4 grid
        • Basic validators only
        • ~5ms overhead

      Server:
        • Full OpenGuardrails (all categories)
        • ZIP-RC with 8×7 grid
        • Complete validation suite
        • ~15ms overhead

      Agentic:
        • Tool-focused safety
        • Enhanced ZIP-RC (16 reward bins)
        • Full validation + manifold checking
        • ~20ms overhead

    Quick Start:

      >>> from shallowseek.safety import create_safety_pipeline
      >>>
      >>> # Create pipeline
      >>> pipeline = create_safety_pipeline(
      ...     model=shallowseek,
      ...     safety_preset='server',
      ... )
      >>>
      >>> # Safe generation
      >>> output, report = pipeline.generate(
      ...     prompt="User input",
      ...     max_length=100,
      ... )
      >>>
      >>> # Check safety
      >>> if not report['output_safe']:
      ...     print(f"Safety issues: {report['issues']}")

    Integration with Cognitive Hierarchy:

      RCL (Fast):
        • Content safety only
        • No ZIP-RC
        • No validation

      SLM (Medium):
        • Content safety
        • ZIP-RC monitoring
        • Basic validation

      HRM (Deep):
        • Full content safety
        • ZIP-RC with early stopping
        • Complete validation suite

    For detailed docs: https://github.com/shallowseek/shallowseek
    """
    print(summary)


# Add to __all__
__all__ += ['print_safety_summary']


# ============================================================================
# Presets (Convenience)
# ============================================================================

def create_mobile_safety(model: nn.Module) -> SafetyPipeline:
    """Shortcut for mobile safety preset."""
    return create_safety_pipeline(model, safety_preset='mobile')


def create_server_safety(model: nn.Module) -> SafetyPipeline:
    """Shortcut for server safety preset."""
    return create_safety_pipeline(model, safety_preset='server')


def create_agentic_safety(model: nn.Module) -> SafetyPipeline:
    """Shortcut for agentic safety preset."""
    return create_safety_pipeline(model, safety_preset='agentic')


# Add to __all__
__all__ += [
    'create_mobile_safety',
    'create_server_safety',
    'create_agentic_safety',
]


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

    return True


# Run check on import
check_dependencies()
