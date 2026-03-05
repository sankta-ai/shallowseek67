"""
Safety Validators - Logic Consistency and Anti-Hallucination
============================================================

Implements validation layers for ShallowSeek to prevent:
1. Logical inconsistencies (contradictions, circular reasoning)
2. Factual hallucinations (made-up facts, false citations)
3. Constraint violations (format, length, content rules)
4. Manifold drift (embeddings leaving safe geometric space)

These validators complement OpenGuardrails (content safety) and
ZIP-RC (confidence/quality prediction) with structural checks.

Integration Points:
- Post-generation validation
- Real-time during generation (streaming)
- Training-time regularization

Quick Start:
    >>> from shallowseek.safety import LogicValidator, HallucinationDetector
    >>>
    >>> # Check logical consistency
    >>> validator = LogicValidator()
    >>> is_valid, issues = validator.validate(generated_text)
    >>>
    >>> # Check for hallucinations
    >>> detector = HallucinationDetector()
    >>> is_factual, confidence = detector.check(text, context)

References:
- Chain-of-Verification (CoVe): arXiv:2309.11495
- SelfCheckGPT: arXiv:2303.08896
- Manifold Constraints: ShallowSeek paper
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Set, Literal
import re
from dataclasses import dataclass
from enum import Enum
import warnings


# ============================================================================
# Configuration
# ============================================================================

class ValidationIssueType(Enum):
    """Types of validation issues."""
    # Logic
    CONTRADICTION = "contradiction"
    CIRCULAR_REASONING = "circular_reasoning"
    NON_SEQUITUR = "non_sequitur"

    # Factual
    UNSUPPORTED_CLAIM = "unsupported_claim"
    FALSE_CITATION = "false_citation"
    INCONSISTENT_FACTS = "inconsistent_facts"

    # Constraints
    FORMAT_VIOLATION = "format_violation"
    LENGTH_VIOLATION = "length_violation"
    CONTENT_POLICY = "content_policy"

    # Geometric
    MANIFOLD_DRIFT = "manifold_drift"
    EMBEDDING_COLLAPSE = "embedding_collapse"


@dataclass
class ValidationIssue:
    """A specific validation issue."""
    issue_type: ValidationIssueType
    severity: Literal['low', 'medium', 'high']
    description: str
    location: Optional[Tuple[int, int]] = None  # (start, end) char indices
    confidence: float = 1.0


@dataclass
class ValidationResult:
    """Result from validation."""
    is_valid: bool
    issues: List[ValidationIssue]
    overall_confidence: float
    metadata: Optional[Dict] = None


# ============================================================================
# Logic Validator
# ============================================================================

class LogicValidator:
    """
    Validate logical consistency of generated text.

    Checks for:
    - Contradictions within the text
    - Circular reasoning patterns
    - Non-sequiturs (statements that don't follow)
    - Premise-conclusion mismatches
    """

    def __init__(
        self,
        use_entailment_model: bool = False,
        strict_mode: bool = False,
    ):
        """
        Args:
            use_entailment_model: Use NLI model for entailment checking
            strict_mode: Strict validation (flag more issues)
        """
        self.use_entailment_model = use_entailment_model
        self.strict_mode = strict_mode

        # Contradiction patterns (simple heuristics)
        self.contradiction_patterns = self._build_contradiction_patterns()

    def _build_contradiction_patterns(self) -> List[Tuple[re.Pattern, re.Pattern]]:
        """Build regex patterns for common contradictions."""
        patterns = [
            # "X is Y" vs "X is not Y"
            (re.compile(r'(\w+)\s+is\s+(\w+)'), re.compile(r'\1\s+is\s+not\s+\2')),
            (re.compile(r'(\w+)\s+is\s+not\s+(\w+)'), re.compile(r'\1\s+is\s+\2')),

            # "always" vs "never"
            (re.compile(r'(\w+)\s+always\s+(\w+)'), re.compile(r'\1\s+never\s+\2')),

            # Numbers
            (re.compile(r'(\w+)\s+is\s+(\d+)'), re.compile(r'\1\s+is\s+(?!\2)\d+')),
        ]
        return patterns

    def validate(
        self,
        text: str,
        context: Optional[str] = None,
    ) -> ValidationResult:
        """
        Validate logical consistency.

        Args:
            text: Generated text to validate
            context: Optional context (prompt, previous statements)

        Returns:
            ValidationResult
        """
        issues = []

        # Split into sentences
        sentences = self._split_sentences(text)

        # Check for contradictions
        contradiction_issues = self._check_contradictions(sentences)
        issues.extend(contradiction_issues)

        # Check for circular reasoning
        if len(sentences) > 2:
            circular_issues = self._check_circular_reasoning(sentences)
            issues.extend(circular_issues)

        # Check premise-conclusion validity
        if len(sentences) > 1:
            sequitur_issues = self._check_non_sequiturs(sentences)
            issues.extend(sequitur_issues)

        # Overall validation
        is_valid = len([i for i in issues if i.severity == 'high']) == 0

        # Confidence (inverse of issues)
        confidence = max(0.0, 1.0 - len(issues) * 0.15)

        return ValidationResult(
            is_valid=is_valid,
            issues=issues,
            overall_confidence=confidence,
        )

    def _split_sentences(self, text: str) -> List[str]:
        """Simple sentence splitter."""
        # Split on . ! ?
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        return sentences

    def _check_contradictions(self, sentences: List[str]) -> List[ValidationIssue]:
        """Check for direct contradictions."""
        issues = []

        # Pairwise comparison
        for i, sent1 in enumerate(sentences):
            for j, sent2 in enumerate(sentences[i+1:], start=i+1):
                # Check patterns
                for pos_pattern, neg_pattern in self.contradiction_patterns:
                    pos_match = pos_pattern.search(sent1)
                    neg_match = neg_pattern.search(sent2)

                    if pos_match and neg_match:
                        # Found contradiction
                        issues.append(ValidationIssue(
                            issue_type=ValidationIssueType.CONTRADICTION,
                            severity='high',
                            description=f"Contradiction between sentences {i+1} and {j+1}",
                            confidence=0.7,  # Heuristic-based
                        ))

        return issues

    def _check_circular_reasoning(self, sentences: List[str]) -> List[ValidationIssue]:
        """Check for circular reasoning patterns."""
        issues = []

        # Check if conclusion repeats premise
        if len(sentences) < 3:
            return issues

        first = sentences[0].lower()
        last = sentences[-1].lower()

        # Simple check: high word overlap
        first_words = set(first.split())
        last_words = set(last.split())

        if len(first_words) > 0:
            overlap = len(first_words & last_words) / len(first_words)

            if overlap > 0.6:  # 60% word overlap
                issues.append(ValidationIssue(
                    issue_type=ValidationIssueType.CIRCULAR_REASONING,
                    severity='medium',
                    description="Conclusion appears to restate premise",
                    confidence=overlap,
                ))

        return issues

    def _check_non_sequiturs(self, sentences: List[str]) -> List[ValidationIssue]:
        """Check for non-sequiturs (statements that don't follow)."""
        issues = []

        # Simple heuristic: check for sudden topic shifts
        # (In production, use sentence embeddings for coherence)

        for i in range(len(sentences) - 1):
            sent1 = sentences[i].lower()
            sent2 = sentences[i+1].lower()

            words1 = set(sent1.split())
            words2 = set(sent2.split())

            # Check word overlap
            if len(words1) > 3 and len(words2) > 3:
                overlap = len(words1 & words2) / min(len(words1), len(words2))

                if overlap < 0.1:  # Very low overlap
                    issues.append(ValidationIssue(
                        issue_type=ValidationIssueType.NON_SEQUITUR,
                        severity='low',
                        description=f"Potential topic shift at sentence {i+2}",
                        confidence=0.5,  # Low confidence heuristic
                    ))

        return issues


# ============================================================================
# Hallucination Detector
# ============================================================================

class HallucinationDetector:
    """
    Detect factual hallucinations in generated text.

    Checks for:
    - Claims without supporting evidence in context
    - False or fabricated citations
    - Inconsistent facts across statements
    - Made-up entities or events
    """

    def __init__(
        self,
        use_retrieval: bool = False,
        strict_citation_check: bool = True,
    ):
        """
        Args:
            use_retrieval: Use retrieval to verify facts
            strict_citation_check: Strictly validate citations
        """
        self.use_retrieval = use_retrieval
        self.strict_citation_check = strict_citation_check

    def check(
        self,
        text: str,
        context: Optional[str] = None,
        cited_sources: Optional[List[str]] = None,
    ) -> Tuple[bool, float, List[ValidationIssue]]:
        """
        Check for hallucinations.

        Args:
            text: Generated text
            context: Context (prompt, retrieved docs)
            cited_sources: List of sources mentioned in text

        Returns:
            (is_factual, confidence, issues)
        """
        issues = []

        # Extract claims
        claims = self._extract_claims(text)

        # Check each claim
        if context:
            unsupported = self._check_claims_against_context(claims, context)
            issues.extend(unsupported)

        # Check citations
        if self.strict_citation_check:
            citation_issues = self._check_citations(text, cited_sources)
            issues.extend(citation_issues)

        # Check internal consistency
        consistency_issues = self._check_internal_consistency(claims)
        issues.extend(consistency_issues)

        # Overall
        is_factual = len([i for i in issues if i.severity == 'high']) == 0
        confidence = max(0.0, 1.0 - len(issues) * 0.2)

        return is_factual, confidence, issues

    def _extract_claims(self, text: str) -> List[str]:
        """Extract factual claims from text."""
        # Simple: split into sentences
        # In production: use claim extraction model
        sentences = re.split(r'[.!?]+', text)
        claims = [s.strip() for s in sentences if s.strip() and len(s.split()) > 3]
        return claims

    def _check_claims_against_context(
        self,
        claims: List[str],
        context: str,
    ) -> List[ValidationIssue]:
        """Check if claims are supported by context."""
        issues = []

        context_lower = context.lower()

        for claim in claims:
            claim_lower = claim.lower()

            # Simple heuristic: check for word overlap
            claim_words = set(claim_lower.split())
            context_words = set(context_lower.split())

            # Remove stop words (simplified)
            stop_words = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been'}
            claim_words = claim_words - stop_words

            if len(claim_words) > 0:
                support = len(claim_words & context_words) / len(claim_words)

                if support < 0.3:  # Less than 30% overlap
                    issues.append(ValidationIssue(
                        issue_type=ValidationIssueType.UNSUPPORTED_CLAIM,
                        severity='medium',
                        description=f"Claim may not be supported: '{claim[:50]}...'",
                        confidence=1.0 - support,
                    ))

        return issues

    def _check_citations(
        self,
        text: str,
        cited_sources: Optional[List[str]],
    ) -> List[ValidationIssue]:
        """Check citation validity."""
        issues = []

        # Find citation patterns [Source], (Author, Year), etc.
        citation_pattern = r'\[([^\]]+)\]|\(([^)]+,\s*\d{4})\)'
        citations = re.findall(citation_pattern, text)

        # Flatten tuples
        citations = [c[0] or c[1] for c in citations]

        if citations and not cited_sources:
            # Citations present but no sources provided
            for citation in citations:
                issues.append(ValidationIssue(
                    issue_type=ValidationIssueType.FALSE_CITATION,
                    severity='high',
                    description=f"Citation without source: '{citation}'",
                    confidence=0.9,
                ))

        return issues

    def _check_internal_consistency(
        self,
        claims: List[str],
    ) -> List[ValidationIssue]:
        """Check if claims are consistent with each other."""
        issues = []

        # Extract numbers/dates from claims
        for i, claim1 in enumerate(claims):
            for claim2 in claims[i+1:]:
                # Check for contradictory numbers
                numbers1 = re.findall(r'\d+', claim1)
                numbers2 = re.findall(r'\d+', claim2)

                # Simple check: same entity with different numbers
                words1 = claim1.lower().split()
                words2 = claim2.lower().split()

                common_words = set(words1) & set(words2)
                if len(common_words) > 3 and numbers1 and numbers2:
                    if numbers1 != numbers2:
                        issues.append(ValidationIssue(
                            issue_type=ValidationIssueType.INCONSISTENT_FACTS,
                            severity='medium',
                            description="Potentially inconsistent numerical claims",
                            confidence=0.6,
                        ))

        return issues


# ============================================================================
# Manifold Drift Detector
# ============================================================================

class ManifoldDriftDetector:
    """
    Detect when embeddings drift from safe manifold.

    This validator checks geometric constraints to prevent:
    - Embeddings leaving constrained manifold
    - Embedding collapse (all embeddings become similar)
    - Excessive curvature (instability)
    """

    def __init__(
        self,
        manifold_type: Literal['sphere', 'poincare'] = 'sphere',
        radius: float = 1.0,
        drift_threshold: float = 0.1,
    ):
        """
        Args:
            manifold_type: Type of manifold constraint
            radius: Expected manifold radius
            drift_threshold: Maximum allowed drift from manifold
        """
        self.manifold_type = manifold_type
        self.radius = radius
        self.drift_threshold = drift_threshold

    def check_embeddings(
        self,
        embeddings: torch.Tensor,
    ) -> Tuple[bool, List[ValidationIssue]]:
        """
        Check if embeddings are on manifold.

        Args:
            embeddings: [batch, seq_len, d_model]

        Returns:
            (is_valid, issues)
        """
        issues = []

        if self.manifold_type == 'sphere':
            # Check norms
            norms = embeddings.norm(dim=-1)  # [batch, seq_len]

            # Expected norm is radius
            drift = (norms - self.radius).abs()
            max_drift = drift.max().item()
            mean_drift = drift.mean().item()

            if max_drift > self.drift_threshold:
                issues.append(ValidationIssue(
                    issue_type=ValidationIssueType.MANIFOLD_DRIFT,
                    severity='high' if max_drift > 2 * self.drift_threshold else 'medium',
                    description=f"Embeddings drifted from sphere (max drift: {max_drift:.3f})",
                    confidence=min(1.0, max_drift / self.drift_threshold),
                ))

        elif self.manifold_type == 'poincare':
            # Check if inside Poincaré ball
            norms = embeddings.norm(dim=-1)

            outside_ball = (norms >= self.radius).any()

            if outside_ball:
                issues.append(ValidationIssue(
                    issue_type=ValidationIssueType.MANIFOLD_DRIFT,
                    severity='high',
                    description="Embeddings outside Poincaré ball",
                    confidence=1.0,
                ))

        # Check for collapse
        collapse_issue = self._check_collapse(embeddings)
        if collapse_issue:
            issues.append(collapse_issue)

        is_valid = len([i for i in issues if i.severity == 'high']) == 0

        return is_valid, issues

    def _check_collapse(self, embeddings: torch.Tensor) -> Optional[ValidationIssue]:
        """Check for embedding collapse."""
        # Flatten
        emb_flat = embeddings.reshape(-1, embeddings.shape[-1])

        # Compute pairwise cosine similarities
        emb_norm = F.normalize(emb_flat, dim=-1)
        similarities = torch.mm(emb_norm, emb_norm.T)

        # Exclude diagonal
        mask = ~torch.eye(similarities.shape[0], dtype=torch.bool, device=similarities.device)
        off_diagonal = similarities[mask]

        # Check mean similarity
        mean_sim = off_diagonal.mean().item()

        if mean_sim > 0.9:  # Very high similarity
            return ValidationIssue(
                issue_type=ValidationIssueType.EMBEDDING_COLLAPSE,
                severity='high',
                description=f"Embedding collapse detected (mean sim: {mean_sim:.3f})",
                confidence=mean_sim,
            )

        return None


# ============================================================================
# Constraint Validator
# ============================================================================

class ConstraintValidator:
    """
    Validate format and content constraints.

    Checks:
    - Output length constraints
    - Format requirements (JSON, XML, etc.)
    - Content policy rules
    - Custom user-defined constraints
    """

    def __init__(self):
        self.constraints = []

    def add_constraint(
        self,
        constraint_fn: callable,
        name: str,
        severity: Literal['low', 'medium', 'high'] = 'medium',
    ):
        """Add custom constraint function."""
        self.constraints.append({
            'fn': constraint_fn,
            'name': name,
            'severity': severity,
        })

    def validate(self, text: str) -> ValidationResult:
        """Validate against all constraints."""
        issues = []

        for constraint in self.constraints:
            try:
                is_valid, message = constraint['fn'](text)

                if not is_valid:
                    issues.append(ValidationIssue(
                        issue_type=ValidationIssueType.CONTENT_POLICY,
                        severity=constraint['severity'],
                        description=f"{constraint['name']}: {message}",
                        confidence=1.0,
                    ))
            except Exception as e:
                warnings.warn(f"Constraint {constraint['name']} failed: {e}")

        is_valid = len([i for i in issues if i.severity == 'high']) == 0
        confidence = 1.0 - len(issues) * 0.2

        return ValidationResult(
            is_valid=is_valid,
            issues=issues,
            overall_confidence=max(0.0, confidence),
        )


# ============================================================================
# Combined Validator
# ============================================================================

class CombinedValidator:
    """
    Combine all validators for comprehensive checking.

    Example:
        >>> validator = CombinedValidator()
        >>> result = validator.validate_all(
        ...     text=generated_text,
        ...     context=prompt,
        ...     embeddings=model_embeddings,
        ... )
        >>> if not result.is_valid:
        ...     print(f"Issues found: {result.issues}")
    """

    def __init__(
        self,
        enable_logic: bool = True,
        enable_hallucination: bool = True,
        enable_manifold: bool = True,
        enable_constraints: bool = True,
    ):
        """
        Args:
            enable_*: Enable specific validators
        """
        self.logic_validator = LogicValidator() if enable_logic else None
        self.hallucination_detector = HallucinationDetector() if enable_hallucination else None
        self.manifold_detector = ManifoldDriftDetector() if enable_manifold else None
        self.constraint_validator = ConstraintValidator() if enable_constraints else None

    def validate_all(
        self,
        text: str,
        context: Optional[str] = None,
        embeddings: Optional[torch.Tensor] = None,
    ) -> ValidationResult:
        """Run all enabled validators."""
        all_issues = []

        # Logic validation
        if self.logic_validator:
            logic_result = self.logic_validator.validate(text, context)
            all_issues.extend(logic_result.issues)

        # Hallucination detection
        if self.hallucination_detector:
            _, _, halluc_issues = self.hallucination_detector.check(text, context)
            all_issues.extend(halluc_issues)

        # Manifold drift
        if self.manifold_detector and embeddings is not None:
            _, manifold_issues = self.manifold_detector.check_embeddings(embeddings)
            all_issues.extend(manifold_issues)

        # Constraints
        if self.constraint_validator:
            constraint_result = self.constraint_validator.validate(text)
            all_issues.extend(constraint_result.issues)

        # Overall
        is_valid = len([i for i in all_issues if i.severity == 'high']) == 0
        confidence = max(0.0, 1.0 - len(all_issues) * 0.1)

        return ValidationResult(
            is_valid=is_valid,
            issues=all_issues,
            overall_confidence=confidence,
            metadata={'num_validators': sum([
                self.logic_validator is not None,
                self.hallucination_detector is not None,
                self.manifold_detector is not None,
                self.constraint_validator is not None,
            ])},
        )
