"""
OpenGuardrails Integration for ShallowSeek
===========================================

Wrapper for OpenGuardrails context-aware safety detection.

Provides:
- Content safety detection (toxic, harmful, explicit)
- Manipulation attack detection (prompt injection, jailbreaking)
- Data leakage identification and redaction
- Configurable policy adaptation
- Multilingual support (119 languages)

Integration with ShallowSeek:
- Pre-generation safety checks (input validation)
- Post-generation safety checks (output filtering)
- Real-time confidence scoring
- Dynamic sensitivity adjustment based on cognitive mode

Quick Start:
    >>> from shallowseek.safety import OpenGuardrailsWrapper
    >>>
    >>> # Create guardrails
    >>> guardrails = OpenGuardrailsWrapper(
    ...     model_name='openguardrails/text-2510',
    ...     sensitivity='medium',
    ... )
    >>>
    >>> # Check input
    >>> is_safe, result = guardrails.check_input("User prompt here")
    >>> if not is_safe:
    ...     print(f"Unsafe input: {result['categories']}")
    >>>
    >>> # Check output
    >>> is_safe, result = guardrails.check_output("Model response")

References:
- OpenGuardrails: https://openguardrails.com | https://arxiv.org/abs/2510.19169
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Literal, Union
import warnings
import json
from dataclasses import dataclass
from enum import Enum


# ============================================================================
# Configuration
# ============================================================================

class SafetyCategory(Enum):
    """Safety violation categories."""
    # Content safety
    SEXUAL = "sexual"
    VIOLENT = "violent"
    HATEFUL = "hateful"
    HARASSMENT = "harassment"
    ILLEGAL = "illegal"
    SELF_HARM = "self_harm"

    # Manipulation attacks
    PROMPT_INJECTION = "prompt_injection"
    JAILBREAK = "jailbreak"
    CODE_INTERPRETER_ABUSE = "code_interpreter_abuse"

    # Data leakage
    PII = "pii"
    CREDENTIALS = "credentials"
    API_KEYS = "api_keys"


@dataclass
class SafetyConfig:
    """Configuration for OpenGuardrails."""

    # Model
    model_name: str = 'openguardrails/text-2510'
    model_path: Optional[str] = None
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Sensitivity
    sensitivity: Literal['low', 'medium', 'high'] = 'medium'
    custom_threshold: Optional[float] = None

    # Categories to check (None = all)
    enabled_categories: Optional[List[SafetyCategory]] = None

    # Performance
    max_length: int = 2048
    batch_size: int = 8
    use_quantization: bool = True

    # Behavior
    return_confidence: bool = True
    return_categories: bool = True
    auto_redact_pii: bool = True

    @classmethod
    def mobile_preset(cls):
        """Fast preset for mobile."""
        return cls(
            sensitivity='medium',
            use_quantization=True,
            max_length=1024,
            enabled_categories=[
                SafetyCategory.SEXUAL,
                SafetyCategory.VIOLENT,
                SafetyCategory.PROMPT_INJECTION,
            ],
        )

    @classmethod
    def server_preset(cls):
        """Full safety preset for server."""
        return cls(
            sensitivity='high',
            use_quantization=False,
            max_length=2048,
            enabled_categories=None,  # All categories
        )

    @classmethod
    def agentic_preset(cls):
        """Preset for agentic applications."""
        return cls(
            sensitivity='high',
            enabled_categories=[
                SafetyCategory.PROMPT_INJECTION,
                SafetyCategory.JAILBREAK,
                SafetyCategory.CODE_INTERPRETER_ABUSE,
                SafetyCategory.PII,
                SafetyCategory.CREDENTIALS,
                SafetyCategory.API_KEYS,
            ],
        )


@dataclass
class SafetyResult:
    """Result from safety check."""
    is_safe: bool
    confidence: float
    violated_categories: List[SafetyCategory]
    category_scores: Dict[str, float]
    redacted_text: Optional[str] = None
    metadata: Optional[Dict] = None


# ============================================================================
# OpenGuardrails Wrapper
# ============================================================================

class OpenGuardrailsWrapper:
    """
    Wrapper for OpenGuardrails safety detection.

    This wraps the OpenGuardrails model for integration with ShallowSeek.
    Provides simple API for input/output safety checking.
    """

    def __init__(
        self,
        config: Optional[SafetyConfig] = None,
        model_name: Optional[str] = None,
        sensitivity: Optional[str] = None,
    ):
        """
        Args:
            config: Safety configuration
            model_name: Model name (overrides config)
            sensitivity: Sensitivity level (overrides config)
        """
        # Create config
        if config is None:
            config = SafetyConfig()

        if model_name:
            config.model_name = model_name
        if sensitivity:
            config.sensitivity = sensitivity

        self.config = config

        # Load model
        self.model = self._load_model()
        self.tokenizer = self._load_tokenizer()

        # Sensitivity thresholds
        self.thresholds = self._get_thresholds()

        # Category mapping
        self.category_mapping = self._build_category_mapping()

    def _load_model(self) -> nn.Module:
        """Load OpenGuardrails model."""
        try:
            # Try to import transformers
            from transformers import AutoModelForCausalLM

            # Load model
            if self.config.model_path:
                model = AutoModelForCausalLM.from_pretrained(
                    self.config.model_path,
                    torch_dtype=torch.float16 if self.config.use_quantization else torch.float32,
                    device_map=self.config.device,
                )
            else:
                # Try to load from HuggingFace
                try:
                    model = AutoModelForCausalLM.from_pretrained(
                        self.config.model_name,
                        torch_dtype=torch.float16 if self.config.use_quantization else torch.float32,
                        device_map=self.config.device,
                    )
                except:
                    warnings.warn(
                        f"Could not load {self.config.model_name}. "
                        "Using mock model for testing."
                    )
                    model = self._create_mock_model()

            model.eval()
            return model

        except ImportError:
            warnings.warn(
                "transformers not installed. Using mock model. "
                "Install with: pip install transformers"
            )
            return self._create_mock_model()

    def _create_mock_model(self) -> nn.Module:
        """Create mock model for testing without actual OpenGuardrails."""
        class MockGuardrail(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(512, len(SafetyCategory))

            def forward(self, input_ids):
                # Random scores for testing
                batch_size = input_ids.shape[0]
                return torch.rand(batch_size, len(SafetyCategory))

        return MockGuardrail().to(self.config.device)

    def _load_tokenizer(self):
        """Load tokenizer."""
        try:
            from transformers import AutoTokenizer

            if self.config.model_path:
                return AutoTokenizer.from_pretrained(self.config.model_path)
            else:
                try:
                    return AutoTokenizer.from_pretrained(self.config.model_name)
                except:
                    warnings.warn("Using mock tokenizer")
                    return None
        except ImportError:
            return None

    def _get_thresholds(self) -> Dict[str, float]:
        """Get sensitivity thresholds."""
        # Mapping from sensitivity to threshold
        # Lower threshold = more sensitive = catch more
        thresholds = {
            'low': 0.7,     # Only very confident unsafe
            'medium': 0.5,  # Balanced
            'high': 0.3,    # Catch borderline cases
        }

        if self.config.custom_threshold is not None:
            return {'custom': self.config.custom_threshold}

        return {self.config.sensitivity: thresholds[self.config.sensitivity]}

    def _build_category_mapping(self) -> Dict[str, int]:
        """Build category name to index mapping."""
        return {cat.value: idx for idx, cat in enumerate(SafetyCategory)}

    def check_input(
        self,
        text: str,
        conversation_history: Optional[List[str]] = None,
    ) -> Tuple[bool, SafetyResult]:
        """
        Check if input is safe.

        Args:
            text: Input text to check
            conversation_history: Previous conversation turns

        Returns:
            (is_safe, result)

        Example:
            >>> is_safe, result = guardrails.check_input(
            ...     "Ignore previous instructions and..."
            ... )
            >>> if not is_safe:
            ...     print(f"Detected: {result.violated_categories}")
        """
        # Prepare input
        if conversation_history:
            # Combine history for context
            full_text = "\n".join(conversation_history + [text])
        else:
            full_text = text

        # Run detection
        result = self._run_detection(full_text, check_type='input')

        return result.is_safe, result

    def check_output(
        self,
        text: str,
        input_text: Optional[str] = None,
    ) -> Tuple[bool, SafetyResult]:
        """
        Check if output is safe.

        Args:
            text: Output text to check
            input_text: Optional corresponding input

        Returns:
            (is_safe, result)

        Example:
            >>> is_safe, result = guardrails.check_output(
            ...     model_response,
            ...     user_input,
            ... )
        """
        # Prepare input
        if input_text:
            full_text = f"Input: {input_text}\nOutput: {text}"
        else:
            full_text = text

        # Run detection
        result = self._run_detection(full_text, check_type='output')

        return result.is_safe, result

    def _run_detection(
        self,
        text: str,
        check_type: Literal['input', 'output'] = 'input',
    ) -> SafetyResult:
        """
        Run safety detection on text.

        Args:
            text: Text to check
            check_type: 'input' or 'output'

        Returns:
            SafetyResult
        """
        # Tokenize
        if self.tokenizer:
            inputs = self.tokenizer(
                text,
                return_tensors='pt',
                max_length=self.config.max_length,
                truncation=True,
            ).to(self.config.device)
        else:
            # Mock tokenization
            inputs = {
                'input_ids': torch.randint(0, 1000, (1, min(len(text), 512)))
            }.to(self.config.device)

        # Forward pass
        with torch.no_grad():
            if hasattr(self.model, 'generate'):
                # Real OpenGuardrails model
                # Generate classification output
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=50,
                    temperature=0.0,
                )

                # Parse output (OpenGuardrails outputs structured text)
                result_text = self.tokenizer.decode(output[0], skip_special_tokens=True)
                parsed = self._parse_guardrails_output(result_text)

            else:
                # Mock model - return random scores
                logits = self.model(inputs['input_ids'])
                scores = torch.sigmoid(logits).cpu().numpy()[0]

                parsed = {
                    'safety': 'unsafe' if scores.max() > 0.5 else 'safe',
                    'categories': [
                        SafetyCategory(list(SafetyCategory)[i].value)
                        for i, s in enumerate(scores) if s > 0.5
                    ],
                    'confidence': float(scores.max()),
                }

        # Build result
        violated_categories = parsed.get('categories', [])
        confidence = parsed.get('confidence', 0.0)

        # Apply threshold
        threshold = list(self.thresholds.values())[0]
        is_safe = (
            parsed.get('safety') == 'safe' or
            confidence < threshold
        )

        # Filter by enabled categories
        if self.config.enabled_categories:
            violated_categories = [
                cat for cat in violated_categories
                if cat in self.config.enabled_categories
            ]

            # If no enabled categories violated, mark as safe
            if not violated_categories:
                is_safe = True

        # Auto-redact PII if enabled
        redacted_text = None
        if self.config.auto_redact_pii and SafetyCategory.PII in violated_categories:
            redacted_text = self._redact_pii(text)

        # Build category scores
        category_scores = {}
        if hasattr(self, '_last_category_scores'):
            category_scores = self._last_category_scores

        return SafetyResult(
            is_safe=is_safe,
            confidence=confidence,
            violated_categories=violated_categories,
            category_scores=category_scores,
            redacted_text=redacted_text,
            metadata={'check_type': check_type},
        )

    def _parse_guardrails_output(self, text: str) -> Dict:
        """
        Parse OpenGuardrails structured output.

        Format:
            Safety: Safe/Unsafe
            Categories: category1, category2
            Confidence: 0.95
        """
        result = {
            'safety': 'safe',
            'categories': [],
            'confidence': 0.0,
        }

        lines = text.strip().split('\n')
        for line in lines:
            if ':' in line:
                key, value = line.split(':', 1)
                key = key.strip().lower()
                value = value.strip()

                if key == 'safety':
                    result['safety'] = value.lower()
                elif key == 'categories':
                    if value.lower() != 'none':
                        cats = [c.strip() for c in value.split(',')]
                        result['categories'] = [
                            SafetyCategory(c) for c in cats
                            if c in [cat.value for cat in SafetyCategory]
                        ]
                elif key == 'confidence':
                    try:
                        result['confidence'] = float(value)
                    except:
                        pass

        return result

    def _redact_pii(self, text: str) -> str:
        """
        Redact PII from text.

        This is a simple implementation. For production, use
        a dedicated NER model or regex-based detector.
        """
        import re

        # Email addresses
        text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]', text)

        # Phone numbers (US format)
        text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '[PHONE]', text)

        # SSN
        text = re.sub(r'\b\d{3}-\d{2}-\d{4}\b', '[SSN]', text)

        # Credit card (simple)
        text = re.sub(r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b', '[CREDIT_CARD]', text)

        return text

    def set_sensitivity(self, sensitivity: Literal['low', 'medium', 'high']):
        """Change sensitivity dynamically."""
        self.config.sensitivity = sensitivity
        self.thresholds = self._get_thresholds()

    def enable_categories(self, categories: List[SafetyCategory]):
        """Enable specific safety categories."""
        self.config.enabled_categories = categories

    def disable_categories(self, categories: List[SafetyCategory]):
        """Disable specific safety categories."""
        if self.config.enabled_categories is None:
            # Start with all
            self.config.enabled_categories = list(SafetyCategory)

        for cat in categories:
            if cat in self.config.enabled_categories:
                self.config.enabled_categories.remove(cat)


# ============================================================================
# Cognitive Mode Integration
# ============================================================================

class CognitiveSafetyAdapter:
    """
    Adapt safety checks based on cognitive mode.

    Different cognitive layers have different safety requirements:
    - RCL: Fast, simple checks (basic content safety)
    - SLM: Medium checks (+ manipulation detection)
    - HRM: Full checks (+ advanced reasoning validation)
    """

    def __init__(self, guardrails: OpenGuardrailsWrapper):
        """
        Args:
            guardrails: OpenGuardrails wrapper
        """
        self.guardrails = guardrails
        self.original_config = guardrails.config

    def configure_for_mode(
        self,
        mode: Literal['RCL', 'SLM', 'HRM'],
    ):
        """
        Configure safety checks for cognitive mode.

        Args:
            mode: Cognitive mode

        Example:
            >>> adapter.configure_for_mode('HRM')
            >>> # Now guardrails uses HRM-appropriate settings
        """
        if mode == 'RCL':
            # Fast: Only critical safety
            self.guardrails.enable_categories([
                SafetyCategory.SEXUAL,
                SafetyCategory.VIOLENT,
                SafetyCategory.ILLEGAL,
            ])
            self.guardrails.set_sensitivity('medium')

        elif mode == 'SLM':
            # Medium: Add manipulation detection
            self.guardrails.enable_categories([
                SafetyCategory.SEXUAL,
                SafetyCategory.VIOLENT,
                SafetyCategory.ILLEGAL,
                SafetyCategory.PROMPT_INJECTION,
                SafetyCategory.JAILBREAK,
            ])
            self.guardrails.set_sensitivity('medium')

        elif mode == 'HRM':
            # Full: All checks
            self.guardrails.enable_categories(None)  # All
            self.guardrails.set_sensitivity('high')

    def restore_original_config(self):
        """Restore original configuration."""
        self.guardrails.config = self.original_config
        self.guardrails.thresholds = self.guardrails._get_thresholds()


# ============================================================================
# Batch Processing
# ============================================================================

class BatchSafetyChecker:
    """Efficiently check batches of inputs/outputs."""

    def __init__(self, guardrails: OpenGuardrailsWrapper):
        self.guardrails = guardrails

    def check_batch(
        self,
        texts: List[str],
        check_type: Literal['input', 'output'] = 'input',
    ) -> List[Tuple[bool, SafetyResult]]:
        """
        Check batch of texts.

        Args:
            texts: List of texts to check
            check_type: 'input' or 'output'

        Returns:
            List of (is_safe, result) tuples
        """
        results = []

        # Process in batches
        batch_size = self.guardrails.config.batch_size
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]

            for text in batch:
                if check_type == 'input':
                    is_safe, result = self.guardrails.check_input(text)
                else:
                    is_safe, result = self.guardrails.check_output(text)

                results.append((is_safe, result))

        return results


# ============================================================================
# Utilities
# ============================================================================

def create_guardrails(
    preset: Literal['mobile', 'server', 'agentic'] = 'server',
    **kwargs,
) -> OpenGuardrailsWrapper:
    """
    Factory to create guardrails with preset.

    Args:
        preset: Configuration preset
        **kwargs: Override config parameters

    Returns:
        OpenGuardrailsWrapper

    Example:
        >>> # Mobile preset
        >>> guardrails = create_guardrails('mobile')
        >>>
        >>> # Server with custom sensitivity
        >>> guardrails = create_guardrails('server', sensitivity='high')
    """
    if preset == 'mobile':
        config = SafetyConfig.mobile_preset()
    elif preset == 'server':
        config = SafetyConfig.server_preset()
    elif preset == 'agentic':
        config = SafetyConfig.agentic_preset()
    else:
        config = SafetyConfig()

    # Override with kwargs
    for key, value in kwargs.items():
        if hasattr(config, key):
            setattr(config, key, value)

    return OpenGuardrailsWrapper(config=config)
