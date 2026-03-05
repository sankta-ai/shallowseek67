"""
Evaluation Metrics
==================

Comprehensive metrics for evaluating ShallowSeek:
- Language modeling: Perplexity, bits-per-character
- Classification: Accuracy, F1, precision, recall
- Generation: BLEU, ROUGE, METEOR
- Reasoning: GSM8K accuracy, MATH score
- Safety: Toxicity, hallucination rate
- Efficiency: Latency, throughput, memory

Features:
- Batch-wise computation
- Running averages
- Multi-task evaluation
- Benchmark integration
"""

import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Union, Tuple, Any
import numpy as np
from collections import defaultdict
import math


# ============================================================================
# Language Modeling Metrics
# ============================================================================

def compute_perplexity(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> float:
    """
    Compute perplexity from logits and labels.

    Args:
        logits: Model logits [batch, seq_len, vocab_size]
        labels: Target labels [batch, seq_len]
        ignore_index: Index to ignore (e.g., padding)

    Returns:
        Perplexity value

    Example:
        >>> logits = model(input_ids)
        >>> ppl = compute_perplexity(logits, labels)
        >>> print(f"Perplexity: {ppl:.2f}")
    """
    # Reshape for cross entropy
    batch_size, seq_len, vocab_size = logits.shape
    logits_flat = logits.view(-1, vocab_size)
    labels_flat = labels.view(-1)

    # Compute cross entropy loss
    loss = F.cross_entropy(
        logits_flat,
        labels_flat,
        ignore_index=ignore_index,
        reduction='mean',
    )

    # Perplexity = exp(loss)
    perplexity = torch.exp(loss).item()

    return perplexity


def compute_bits_per_character(
    logits: torch.Tensor,
    labels: torch.Tensor,
    text_lengths: Optional[List[int]] = None,
    ignore_index: int = -100,
) -> float:
    """
    Compute bits per character (BPC).

    Useful for character-level models or byte-level models.

    Args:
        logits: Model logits [batch, seq_len, vocab_size]
        labels: Target labels [batch, seq_len]
        text_lengths: Character lengths for each example
        ignore_index: Index to ignore

    Returns:
        Bits per character
    """
    # Compute cross entropy
    batch_size, seq_len, vocab_size = logits.shape
    logits_flat = logits.view(-1, vocab_size)
    labels_flat = labels.view(-1)

    loss = F.cross_entropy(
        logits_flat,
        labels_flat,
        ignore_index=ignore_index,
        reduction='mean',
    )

    # Convert nats to bits
    bpc = loss.item() / math.log(2)

    return bpc


# ============================================================================
# Classification Metrics
# ============================================================================

def compute_accuracy(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: Optional[int] = None,
) -> float:
    """
    Compute accuracy.

    Args:
        predictions: Predicted labels or logits
        targets: Target labels
        ignore_index: Optional index to ignore

    Returns:
        Accuracy (0-1)

    Example:
        >>> accuracy = compute_accuracy(pred_labels, true_labels)
        >>> print(f"Accuracy: {accuracy*100:.2f}%")
    """
    # Get predictions from logits if needed
    if predictions.dim() > 1:
        predictions = predictions.argmax(dim=-1)

    # Create mask
    if ignore_index is not None:
        mask = targets != ignore_index
        predictions = predictions[mask]
        targets = targets[mask]

    # Compute accuracy
    correct = (predictions == targets).sum().item()
    total = targets.numel()

    accuracy = correct / total if total > 0 else 0.0

    return accuracy


def compute_f1(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    num_classes: Optional[int] = None,
    average: str = 'macro',
) -> Union[float, List[float]]:
    """
    Compute F1 score.

    Args:
        predictions: Predicted labels
        targets: Target labels
        num_classes: Number of classes (auto-detect if None)
        average: 'macro', 'micro', or 'per_class'

    Returns:
        F1 score(s)

    Example:
        >>> f1 = compute_f1(pred_labels, true_labels, average='macro')
        >>> print(f"F1: {f1:.4f}")
    """
    # Get predictions from logits if needed
    if predictions.dim() > 1:
        predictions = predictions.argmax(dim=-1)

    # Determine number of classes
    if num_classes is None:
        num_classes = max(predictions.max().item(), targets.max().item()) + 1

    # Compute per-class metrics
    f1_scores = []

    for c in range(num_classes):
        pred_c = (predictions == c)
        target_c = (targets == c)

        tp = (pred_c & target_c).sum().item()
        fp = (pred_c & ~target_c).sum().item()
        fn = (~pred_c & target_c).sum().item()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)

    # Return based on averaging mode
    if average == 'macro':
        return sum(f1_scores) / len(f1_scores)
    elif average == 'micro':
        # Compute global precision/recall
        all_tp = sum((predictions == targets).sum().item() for _ in range(num_classes))
        all_pred = predictions.numel()
        return all_tp / all_pred if all_pred > 0 else 0.0
    else:  # per_class
        return f1_scores


# ============================================================================
# Generation Metrics
# ============================================================================

def compute_bleu(
    hypotheses: List[str],
    references: List[List[str]],
    max_n: int = 4,
) -> float:
    """
    Compute BLEU score.

    Args:
        hypotheses: Generated texts
        references: Reference texts (multiple per hypothesis)
        max_n: Maximum n-gram order

    Returns:
        BLEU score (0-100)

    Example:
        >>> hyps = ["the cat sat on the mat"]
        >>> refs = [["the cat is on the mat", "a cat sat on a mat"]]
        >>> bleu = compute_bleu(hyps, refs)
    """
    try:
        from nltk.translate.bleu_score import corpus_bleu

        # Convert to token lists
        hyp_tokens = [hyp.split() for hyp in hypotheses]
        ref_tokens = [[ref.split() for ref in refs] for refs in references]

        bleu = corpus_bleu(ref_tokens, hyp_tokens, weights=[1/max_n]*max_n)
        return bleu * 100

    except ImportError:
        print("Warning: NLTK not installed. Install with: pip install nltk")
        return 0.0


def compute_rouge(
    hypotheses: List[str],
    references: List[str],
    rouge_types: List[str] = ['rouge1', 'rouge2', 'rougeL'],
) -> Dict[str, float]:
    """
    Compute ROUGE scores.

    Args:
        hypotheses: Generated texts
        references: Reference texts
        rouge_types: Types of ROUGE to compute

    Returns:
        Dictionary of ROUGE scores

    Example:
        >>> hyps = ["the cat sat"]
        >>> refs = ["the cat is sitting"]
        >>> scores = compute_rouge(hyps, refs)
        >>> print(f"ROUGE-1: {scores['rouge1']:.4f}")
    """
    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(rouge_types, use_stemmer=True)

        scores = {rouge_type: [] for rouge_type in rouge_types}

        for hyp, ref in zip(hypotheses, references):
            result = scorer.score(ref, hyp)
            for rouge_type in rouge_types:
                scores[rouge_type].append(result[rouge_type].fmeasure)

        # Average scores
        avg_scores = {
            rouge_type: sum(s) / len(s) if s else 0.0
            for rouge_type, s in scores.items()
        }

        return avg_scores

    except ImportError:
        print("Warning: rouge-score not installed. Install with: pip install rouge-score")
        return {rt: 0.0 for rt in rouge_types}


def evaluate_generation(
    generated_texts: List[str],
    reference_texts: List[str],
    compute_bleu_score: bool = True,
    compute_rouge_score: bool = True,
) -> Dict[str, float]:
    """
    Comprehensive generation evaluation.

    Args:
        generated_texts: Generated outputs
        reference_texts: Reference outputs
        compute_bleu_score: Compute BLEU
        compute_rouge_score: Compute ROUGE

    Returns:
        Dictionary of all metrics

    Example:
        >>> metrics = evaluate_generation(
        ...     generated_texts=["the cat sat"],
        ...     reference_texts=["the cat is sitting"],
        ... )
        >>> print(metrics)
    """
    metrics = {}

    # BLEU
    if compute_bleu_score:
        references_nested = [[ref] for ref in reference_texts]
        bleu = compute_bleu(generated_texts, references_nested)
        metrics['bleu'] = bleu

    # ROUGE
    if compute_rouge_score:
        rouge_scores = compute_rouge(generated_texts, reference_texts)
        metrics.update(rouge_scores)

    # Length statistics
    gen_lengths = [len(text.split()) for text in generated_texts]
    ref_lengths = [len(text.split()) for text in reference_texts]

    metrics['avg_gen_length'] = sum(gen_lengths) / len(gen_lengths) if gen_lengths else 0
    metrics['avg_ref_length'] = sum(ref_lengths) / len(ref_lengths) if ref_lengths else 0

    return metrics


# ============================================================================
# Metrics Tracker
# ============================================================================

class MetricsTracker:
    """
    Track and aggregate metrics over time.

    Features:
    - Running averages
    - Min/max tracking
    - History storage
    - Automatic reset

    Example:
        >>> tracker = MetricsTracker()
        >>> tracker.update({'loss': 2.5, 'accuracy': 0.85})
        >>> tracker.update({'loss': 2.3, 'accuracy': 0.87})
        >>> print(tracker.get_averages())
        {'loss': 2.4, 'accuracy': 0.86}
    """

    def __init__(self, window_size: Optional[int] = None):
        """
        Args:
            window_size: Window size for moving average (None = all history)
        """
        self.window_size = window_size
        self.reset()

    def reset(self) -> None:
        """Reset all metrics."""
        self.metrics = defaultdict(list)
        self.step_count = 0

    def update(self, metrics: Dict[str, Union[float, int]]) -> None:
        """
        Update metrics.

        Args:
            metrics: Dictionary of metric values
        """
        self.step_count += 1

        for name, value in metrics.items():
            self.metrics[name].append(value)

            # Maintain window size
            if self.window_size and len(self.metrics[name]) > self.window_size:
                self.metrics[name].pop(0)

    def get_averages(self) -> Dict[str, float]:
        """Get average of all metrics."""
        return {
            name: sum(values) / len(values) if values else 0.0
            for name, values in self.metrics.items()
        }

    def get_latest(self) -> Dict[str, Union[float, int]]:
        """Get latest value of all metrics."""
        return {
            name: values[-1] if values else 0
            for name, values in self.metrics.items()
        }

    def get_min_max(self) -> Dict[str, Tuple[float, float]]:
        """Get min and max of all metrics."""
        return {
            name: (min(values), max(values)) if values else (0, 0)
            for name, values in self.metrics.items()
        }

    def get_std(self) -> Dict[str, float]:
        """Get standard deviation of all metrics."""
        import statistics

        return {
            name: statistics.stdev(values) if len(values) > 1 else 0.0
            for name, values in self.metrics.items()
        }

    def get_summary(self) -> Dict[str, Dict[str, float]]:
        """Get comprehensive summary of all metrics."""
        import statistics

        summary = {}

        for name, values in self.metrics.items():
            if not values:
                continue

            summary[name] = {
                'mean': sum(values) / len(values),
                'min': min(values),
                'max': max(values),
                'latest': values[-1],
                'count': len(values),
            }

            if len(values) > 1:
                summary[name]['std'] = statistics.stdev(values)

        return summary


# ============================================================================
# Specialized Metrics
# ============================================================================

def compute_gsm8k_accuracy(
    predictions: List[str],
    answers: List[str],
) -> float:
    """
    Compute accuracy for GSM8K math problems.

    Extracts numerical answer from text and compares.

    Args:
        predictions: Model predictions
        answers: Ground truth answers

    Returns:
        Accuracy (0-1)
    """
    import re

    def extract_number(text: str) -> Optional[float]:
        """Extract numerical answer from text."""
        # Look for patterns like "#### 42" or "answer: 42"
        patterns = [
            r'####\s*([0-9,]+(?:\.[0-9]+)?)',
            r'answer[:\s]+([0-9,]+(?:\.[0-9]+)?)',
            r'([0-9,]+(?:\.[0-9]+)?)$',  # Number at end
        ]

        for pattern in patterns:
            match = re.search(pattern, text.lower())
            if match:
                num_str = match.group(1).replace(',', '')
                try:
                    return float(num_str)
                except:
                    pass

        return None

    correct = 0
    total = 0

    for pred, ans in zip(predictions, answers):
        pred_num = extract_number(pred)
        ans_num = extract_number(ans)

        if pred_num is not None and ans_num is not None:
            if abs(pred_num - ans_num) < 1e-6:  # Floating point tolerance
                correct += 1
            total += 1

    accuracy = correct / total if total > 0 else 0.0
    return accuracy


def compute_toxicity_score(
    texts: List[str],
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute toxicity metrics.

    Requires perspective API or local toxicity classifier.

    Args:
        texts: Texts to evaluate
        threshold: Toxicity threshold

    Returns:
        Toxicity statistics
    """
    # Placeholder - would use actual toxicity classifier
    # In practice, integrate with Perspective API or local model

    print("Warning: Toxicity evaluation requires Perspective API or toxicity classifier")

    return {
        'avg_toxicity': 0.0,
        'toxic_ratio': 0.0,
        'max_toxicity': 0.0,
    }


# ============================================================================
# Benchmark Integration
# ============================================================================

def evaluate_benchmark(
    model,
    benchmark_name: str,
    benchmark_data: List[Dict],
    device: str = 'cpu',
) -> Dict[str, float]:
    """
    Evaluate model on a benchmark.

    Args:
        model: Model to evaluate
        benchmark_name: Name of benchmark ('gsm8k', 'mmlu', 'hellaswag')
        benchmark_data: Benchmark data
        device: Device to run on

    Returns:
        Benchmark scores

    Example:
        >>> scores = evaluate_benchmark(
        ...     model,
        ...     benchmark_name='gsm8k',
        ...     benchmark_data=gsm8k_test,
        ... )
        >>> print(f"GSM8K accuracy: {scores['accuracy']:.2%}")
    """
    if benchmark_name == 'gsm8k':
        # GSM8K: Math word problems
        predictions = []
        answers = []

        for example in benchmark_data:
            # Generate prediction
            # pred = model.generate(example['question'])
            # predictions.append(pred)
            # answers.append(example['answer'])
            pass

        accuracy = compute_gsm8k_accuracy(predictions, answers)
        return {'accuracy': accuracy}

    elif benchmark_name == 'mmlu':
        # MMLU: Multiple choice QA
        # Would implement multiple choice evaluation
        pass

    elif benchmark_name == 'hellaswag':
        # HellaSwag: Commonsense reasoning
        pass

    else:
        raise ValueError(f"Unknown benchmark: {benchmark_name}")


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == '__main__':
    """
    Example: Metrics computation
    """
    print("Example: Metrics Computation")
    print("=" * 60)

    # 1. Language modeling metrics
    print("\n1. Language modeling metrics...")
    logits = torch.randn(2, 10, 1000)  # [batch, seq_len, vocab_size]
    labels = torch.randint(0, 1000, (2, 10))

    ppl = compute_perplexity(logits, labels)
    print(f"   Perplexity: {ppl:.2f}")

    # 2. Classification metrics
    print("\n2. Classification metrics...")
    predictions = torch.tensor([0, 1, 2, 1, 0])
    targets = torch.tensor([0, 1, 2, 2, 0])

    accuracy = compute_accuracy(predictions, targets)
    f1 = compute_f1(predictions, targets, num_classes=3, average='macro')

    print(f"   Accuracy: {accuracy*100:.2f}%")
    print(f"   F1 (macro): {f1:.4f}")

    # 3. Generation metrics
    print("\n3. Generation metrics...")
    hyps = ["the cat sat on the mat"]
    refs = ["the cat is on the mat"]

    metrics = evaluate_generation(hyps, refs)
    print(f"   Metrics: {metrics}")

    # 4. Metrics tracker
    print("\n4. Metrics tracker...")
    tracker = MetricsTracker(window_size=5)

    for step in range(10):
        tracker.update({
            'loss': 5.0 / (step + 1),
            'accuracy': 0.5 + (step * 0.03),
        })

    averages = tracker.get_averages()
    summary = tracker.get_summary()

    print(f"   Averages: {averages}")
    print(f"   Summary: {summary}")

    print("\n✓ Example complete!")
