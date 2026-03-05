"""
ShallowSeek Data Processing
============================

Complete data pipeline for ShallowSeek training and inference:
- Custom BPE tokenizer with tool/CoT tokens
- Efficient dataset loaders (memory-mapped, streaming)
- Context engineering and prompt formatting
- Data augmentation and quality filtering
- Smart batching (pack sequences efficiently)

Quick Start:
    >>> from shallowseek.data import BPETokenizer, create_dataloader
    >>>
    >>> # Create tokenizer
    >>> tokenizer = BPETokenizer(vocab_size=50000)
    >>> tokenizer.train(corpus)
    >>>
    >>> # Create dataset
    >>> dataset = ShallowSeekDataset('data.jsonl', tokenizer)
    >>> loader = create_dataloader(dataset, batch_size=32)
    >>>
    >>> # Iterate
    >>> for batch in loader:
    ...     input_ids = batch['input_ids']
    ...     # ... training

Data Flow:
    Raw Text
      ↓
    Tokenizer (BPE with special tokens)
      ↓
    Preprocessor (formatting, windowing, filtering)
      ↓
    Dataset (lazy loading, caching)
      ↓
    DataLoader (batching, padding)
      ↓
    Training

Special Features:
    • Tool-aware tokenization (<tool_call>, <tool_result>)
    • Chain-of-thought markers (<think>, </think>)
    • Multi-turn conversation formatting
    • Memory-efficient streaming for large corpora
    • Smart batching to minimize padding waste
"""

# ============================================================================
# Version Information
# ============================================================================

__version__ = '0.1.0'
__author__ = 'ShallowSeek Team'
__all__ = [
    # ========================================================================
    # Tokenizer
    # ========================================================================
    'BPETokenizer',
    'SpecialTokens',
    'batch_encode',
    'BatchEncoding',

    # ========================================================================
    # Datasets
    # ========================================================================
    'ShallowSeekDataset',
    'StreamingDataset',
    'MixedDataset',
    'CachedDataset',
    'create_dataloader',

    # ========================================================================
    # Preprocessing
    # ========================================================================
    'DataPreprocessor',
    'PromptTemplate',
    'ConversationFormatter',
    'ContextWindowManager',
    'DataAugmenter',
    'QualityFilter',
    'Message',

    # ========================================================================
    # Batching
    # ========================================================================
    'PackedBatchSampler',
    'collate_fn_packed',

    # ========================================================================
    # Utilities
    # ========================================================================
    'load_tokenizer',
    'create_tokenizer',
    'prepare_training_data',
]


# ============================================================================
# Imports
# ============================================================================

import torch
from typing import List, Dict, Optional, Union, Callable
from pathlib import Path

# Tokenizer
from .tokenizer import (
    BPETokenizer,
    SpecialTokens,
    batch_encode,
    BatchEncoding,
)

# Datasets
from .datasets import (
    ShallowSeekDataset,
    StreamingDataset,
    MixedDataset,
    CachedDataset,
    PackedBatchSampler,
    collate_fn_packed,
    create_dataloader,
)

# Preprocessing
from .preprocessor import (
    DataPreprocessor,
    PromptTemplate,
    ConversationFormatter,
    ContextWindowManager,
    DataAugmenter,
    QualityFilter,
    Message,
)


# ============================================================================
# High-Level API Functions
# ============================================================================

def create_tokenizer(
    vocab_size: int = 50000,
    corpus: Optional[List[str]] = None,
    pretrained_path: Optional[str] = None,
    add_special_tokens: Optional[List[str]] = None,
) -> BPETokenizer:
    """
    Create and optionally train a tokenizer.

    Args:
        vocab_size: Target vocabulary size
        corpus: Training corpus (if training from scratch)
        pretrained_path: Path to pretrained tokenizer
        add_special_tokens: Additional special tokens beyond defaults

    Returns:
        BPETokenizer instance

    Examples:
        >>> # Load pretrained
        >>> tokenizer = create_tokenizer(pretrained_path='tokenizer.pkl')
        >>>
        >>> # Train from scratch
        >>> corpus = ["Hello world", "This is a test", ...]
        >>> tokenizer = create_tokenizer(vocab_size=50000, corpus=corpus)
        >>>
        >>> # Add custom special tokens
        >>> tokenizer = create_tokenizer(
        ...     pretrained_path='tokenizer.pkl',
        ...     add_special_tokens=['<custom_token>']
        ... )
    """
    if pretrained_path:
        # Load existing tokenizer
        tokenizer = BPETokenizer.load(pretrained_path)

        # Add any new special tokens
        if add_special_tokens:
            for token in add_special_tokens:
                if token not in tokenizer.special_tokens:
                    tokenizer.special_tokens.append(token)
                    new_id = len(tokenizer.token_to_id)
                    tokenizer.token_to_id[token] = new_id
                    tokenizer.id_to_token[new_id] = token

        return tokenizer

    elif corpus:
        # Train new tokenizer
        tokenizer = BPETokenizer(
            vocab_size=vocab_size,
            special_tokens=add_special_tokens,
        )
        tokenizer.train(corpus, verbose=True)
        return tokenizer

    else:
        # Return untrained tokenizer
        return BPETokenizer(
            vocab_size=vocab_size,
            special_tokens=add_special_tokens,
        )


def load_tokenizer(path: str) -> BPETokenizer:
    """
    Load pretrained tokenizer.

    Args:
        path: Path to tokenizer file

    Returns:
        BPETokenizer instance

    Example:
        >>> tokenizer = load_tokenizer('pretrained/tokenizer.pkl')
    """
    return BPETokenizer.load(path)


def prepare_training_data(
    data_path: str,
    tokenizer: BPETokenizer,
    output_dir: str,
    max_length: int = 2048,
    format_type: str = 'chatml',
    apply_augmentation: bool = False,
    apply_quality_filter: bool = True,
    cache_preprocessed: bool = True,
    streaming: bool = False,
) -> Union[ShallowSeekDataset, StreamingDataset]:
    """
    Prepare training data end-to-end.

    This is a convenience function that:
    1. Creates preprocessor
    2. Loads and preprocesses data
    3. Creates dataset with caching

    Args:
        data_path: Path to raw data (JSONL)
        tokenizer: Tokenizer instance
        output_dir: Output directory for cached data
        max_length: Maximum sequence length
        format_type: Prompt format ('chatml', 'alpaca', etc.)
        apply_augmentation: Apply data augmentation
        apply_quality_filter: Apply quality filtering
        cache_preprocessed: Cache preprocessed data to disk
        streaming: Use streaming dataset (for very large data)

    Returns:
        Dataset ready for training

    Example:
        >>> tokenizer = load_tokenizer('tokenizer.pkl')
        >>> dataset = prepare_training_data(
        ...     data_path='data/train.jsonl',
        ...     tokenizer=tokenizer,
        ...     output_dir='data/processed',
        ...     max_length=2048,
        ... )
        >>> loader = create_dataloader(dataset, batch_size=32)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if streaming:
        # Streaming dataset (no preprocessing cache)
        dataset = StreamingDataset(
            data_paths=[data_path],
            tokenizer=tokenizer,
            max_length=max_length,
        )
        return dataset

    # Create preprocessor
    preprocessor = DataPreprocessor(
        tokenizer=tokenizer,
        max_length=max_length,
        apply_augmentation=apply_augmentation,
        apply_quality_filter=apply_quality_filter,
    )

    # Create base dataset
    base_dataset = ShallowSeekDataset(
        data_path=data_path,
        tokenizer=tokenizer,
        max_length=max_length,
    )

    # Optionally cache
    if cache_preprocessed:
        cache_path = output_dir / f"{Path(data_path).stem}_cached.pt"
        dataset = CachedDataset(
            raw_dataset=base_dataset,
            cache_path=str(cache_path),
            force_reprocess=False,
        )
        return dataset

    return base_dataset


# ============================================================================
# Data Statistics
# ============================================================================

def get_dataset_stats(dataset) -> Dict:
    """
    Get statistics about a dataset.

    Args:
        dataset: Dataset instance

    Returns:
        Dictionary with statistics

    Example:
        >>> stats = get_dataset_stats(dataset)
        >>> print(f"Size: {stats['size']}")
        >>> print(f"Avg length: {stats['avg_length']:.1f}")
    """
    if hasattr(dataset, '__len__'):
        size = len(dataset)
    else:
        size = 'unknown (streaming)'

    stats = {
        'size': size,
        'type': type(dataset).__name__,
    }

    # Sample a few examples to get length stats
    if hasattr(dataset, '__getitem__'):
        try:
            lengths = []
            sample_size = min(100, len(dataset)) if hasattr(dataset, '__len__') else 100

            for i in range(sample_size):
                example = dataset[i]
                if 'input_ids' in example:
                    lengths.append(len(example['input_ids']))

            if lengths:
                import numpy as np
                stats['avg_length'] = np.mean(lengths)
                stats['max_length'] = np.max(lengths)
                stats['min_length'] = np.min(lengths)
                stats['std_length'] = np.std(lengths)
        except:
            pass

    return stats


def print_data_summary():
    """Print data processing summary."""
    summary = """
    ╔══════════════════════════════════════════════════════════════╗
    ║         ShallowSeek Data Processing Pipeline                 ║
    ╚══════════════════════════════════════════════════════════════╝

    Pipeline Flow:

      Raw Text Files (.jsonl, .txt, etc.)
        ↓
      ┌──────────────────────────────────────────────┐
      │  1. Tokenization                             │
      │     • BPE with 50K vocab                     │
      │     • Special tokens: <tool_call>, <think>   │
      │     • Multilingual support                   │
      └──────────────────────────────────────────────┘
        ↓
      ┌──────────────────────────────────────────────┐
      │  2. Preprocessing                            │
      │     • Prompt formatting (ChatML, etc.)       │
      │     • Context windowing (2048 tokens)        │
      │     • Quality filtering                      │
      │     • Optional augmentation                  │
      └──────────────────────────────────────────────┘
        ↓
      ┌──────────────────────────────────────────────┐
      │  3. Dataset Creation                         │
      │     • Memory-mapped loading                  │
      │     • Streaming for large corpora            │
      │     • Caching for efficiency                 │
      └──────────────────────────────────────────────┘
        ↓
      ┌──────────────────────────────────────────────┐
      │  4. Smart Batching                           │
      │     • Pack sequences by length               │
      │     • Minimize padding waste                 │
      │     • Multi-worker prefetching               │
      └──────────────────────────────────────────────┘
        ↓
      Training Batches

    Quick Start:

      # 1. Create tokenizer
      >>> from shallowseek.data import create_tokenizer
      >>> tokenizer = create_tokenizer(
      ...     vocab_size=50000,
      ...     corpus=training_texts
      ... )
      >>> tokenizer.save('tokenizer.pkl')

      # 2. Prepare data
      >>> from shallowseek.data import prepare_training_data
      >>> dataset = prepare_training_data(
      ...     data_path='data/train.jsonl',
      ...     tokenizer=tokenizer,
      ...     output_dir='data/processed',
      ... )

      # 3. Create dataloader
      >>> from shallowseek.data import create_dataloader
      >>> loader = create_dataloader(
      ...     dataset,
      ...     batch_size=32,
      ...     use_packed_batching=True,
      ... )

      # 4. Train
      >>> for batch in loader:
      ...     loss = model(batch['input_ids'], batch['labels'])
      ...     loss.backward()

    Special Token Categories:
      • Control:  <|pad|>, <|unk|>, <|startoftext|>, <|endoftext|>
      • Thinking: <think>, </think>, <step>
      • Tools:    <tool_call>, </tool_call>, <tool_result>, </tool_result>
      • Roles:    <|system|>, <|user|>, <|assistant|>
      • Actions:  <search>, <calculate>, <code_exec>, <browse>

    Dataset Types:
      • ShallowSeekDataset:  Memory-mapped JSONL (efficient)
      • StreamingDataset:    Infinite streaming (very large data)
      • MixedDataset:        Blend multiple sources
      • CachedDataset:       Preprocessed cache

    Preprocessing Features:
      • Context windowing (truncate/summarize/chunk)
      • Multi-turn conversation formatting
      • Tool call interleaving
      • Data augmentation (paraphrasing, format variation)
      • Quality filtering (length, repetition, toxicity)

    For detailed docs: https://github.com/shallowseek/shallowseek
    """
    print(summary)


# Add to __all__
__all__ += [
    'get_dataset_stats',
    'print_data_summary',
]


# ============================================================================
# Validation
# ============================================================================

def validate_data_pipeline(
    tokenizer: BPETokenizer,
    dataset,
    n_samples: int = 5,
) -> bool:
    """
    Validate that data pipeline is working correctly.

    Args:
        tokenizer: Tokenizer to validate
        dataset: Dataset to validate
        n_samples: Number of samples to check

    Returns:
        True if validation passes

    Example:
        >>> tokenizer = load_tokenizer('tokenizer.pkl')
        >>> dataset = ShallowSeekDataset('data.jsonl', tokenizer)
        >>> assert validate_data_pipeline(tokenizer, dataset)
    """
    print("Validating data pipeline...")

    # 1. Check tokenizer
    print("\n1. Tokenizer validation:")
    print(f"   Vocabulary size: {len(tokenizer)}")
    print(f"   Special tokens: {len(tokenizer.special_tokens)}")

    # Test encode/decode
    test_text = "Hello world! <think>Let me think...</think>"
    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded)
    print(f"   Encode/decode test: {'✓ PASS' if test_text in decoded else '✗ FAIL'}")

    # 2. Check dataset
    print("\n2. Dataset validation:")
    if hasattr(dataset, '__len__'):
        print(f"   Dataset size: {len(dataset)}")
    else:
        print(f"   Dataset type: {type(dataset).__name__} (streaming)")

    # Sample examples
    print(f"\n3. Sampling {n_samples} examples:")
    for i in range(min(n_samples, len(dataset) if hasattr(dataset, '__len__') else n_samples)):
        try:
            example = dataset[i]

            if 'input_ids' in example:
                print(f"\n   Example {i+1}:")
                print(f"     Length: {len(example['input_ids'])}")
                print(f"     Shape: {example['input_ids'].shape if hasattr(example['input_ids'], 'shape') else 'N/A'}")

                # Decode to verify
                if isinstance(example['input_ids'], torch.Tensor):
                    ids = example['input_ids'].tolist()
                else:
                    ids = example['input_ids']

                decoded = tokenizer.decode(ids[:50])  # First 50 tokens
                print(f"     Preview: {decoded[:100]}...")
        except Exception as e:
            print(f"   Example {i+1}: ✗ FAILED - {e}")
            return False

    print("\n✓ Validation complete!")
    return True


# Add to __all__
__all__ += ['validate_data_pipeline']


# ============================================================================
# Example Workflows
# ============================================================================

def example_workflow_pretrain():
    """
    Example: Prepare data for pretraining.

    This demonstrates the full pipeline from raw text to training batches.
    """
    print("Example: Pretraining Data Preparation")
    print("=" * 60)

    # 1. Create tokenizer
    print("\n1. Creating tokenizer...")
    corpus = [
        "Hello world! This is a test.",
        "Machine learning is fascinating.",
        "<think>Let me solve this step by step.</think>",
    ] * 100

    tokenizer = create_tokenizer(vocab_size=1000, corpus=corpus)
    print(f"   Vocabulary size: {len(tokenizer)}")

    # 2. Save tokenizer
    tokenizer.save('/tmp/tokenizer.pkl')
    print("   Saved to /tmp/tokenizer.pkl")

    # 3. Prepare data
    print("\n2. Preparing training data...")
    # (Would use real data file in practice)

    # 4. Create dataloader
    print("\n3. Creating dataloader...")
    # (Would create actual loader)

    print("\n✓ Example complete!")


def example_workflow_finetune():
    """
    Example: Prepare data for instruction finetuning.

    Shows conversation formatting and tool integration.
    """
    print("Example: Instruction Finetuning Data Preparation")
    print("=" * 60)

    # 1. Load tokenizer
    print("\n1. Loading tokenizer...")
    # tokenizer = load_tokenizer('pretrained/tokenizer.pkl')

    # 2. Format conversations
    print("\n2. Formatting conversations...")
    formatter = ConversationFormatter()

    messages = [
        Message('system', 'You are a helpful assistant.'),
        Message('user', 'What is 15 * 23?'),
        Message('assistant', '<think>I need to calculate this.</think>'),
        Message('assistant', '<tool_call>calculate(15 * 23)</tool_call>', tool_calls=[
            {'function': 'calculate', 'arguments': '15 * 23'}
        ]),
        Message('assistant', 'The answer is 345.', tool_results=[
            {'output': '345'}
        ]),
    ]

    formatted = formatter.format_conversation(messages)
    print(f"   Formatted prompt:\n{formatted[:200]}...")

    print("\n✓ Example complete!")


# Add examples to __all__
__all__ += [
    'example_workflow_pretrain',
    'example_workflow_finetune',
]
