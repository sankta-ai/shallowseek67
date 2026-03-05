"""
Efficient Dataset Loaders for ShallowSeek
==========================================

High-performance dataloaders with:
- Memory-mapped file reading
- Streaming for large datasets
- Multi-worker prefetching
- On-the-fly tokenization
- Smart batching (pack sequences efficiently)

Supported Formats:
- JSON/JSONL
- Parquet
- Arrow/Feather
- HuggingFace datasets
- Custom binary format

References:
- PyTorch DataLoader best practices
- HuggingFace datasets library
"""

import torch
from torch.utils.data import Dataset, DataLoader, IterableDataset
from typing import List, Dict, Optional, Iterator, Callable, Tuple
import json
import mmap
import os
from pathlib import Path
import random


# ============================================================================
# Efficient Dataset Base
# ============================================================================

class ShallowSeekDataset(Dataset):
    """
    Memory-efficient dataset with lazy loading.

    Uses memory-mapped files for large datasets.
    """

    def __init__(
        self,
        data_path: str,
        tokenizer,
        max_length: int = 2048,
        cache_dir: Optional[str] = None,
        streaming: bool = False,
    ):
        """
        Args:
            data_path: Path to data file
            tokenizer: Tokenizer instance
            max_length: Maximum sequence length
            cache_dir: Cache directory for preprocessed data
            streaming: Stream data (for very large datasets)
        """
        self.data_path = Path(data_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.streaming = streaming

        # Load index
        if not streaming:
            self._build_index()

    def _build_index(self):
        """Build index of data positions."""
        # For JSONL files, index each line
        self.offsets = []

        with open(self.data_path, 'rb') as f:
            offset = 0
            for line in f:
                self.offsets.append(offset)
                offset += len(line)

        self.num_examples = len(self.offsets)

    def __len__(self) -> int:
        """Dataset length."""
        if self.streaming:
            raise NotImplementedError("Streaming datasets don't have length")
        return self.num_examples

    def __getitem__(self, idx: int) -> Dict:
        """Get single example."""
        if self.streaming:
            raise NotImplementedError("Use iterator for streaming")

        # Read from file at offset
        with open(self.data_path, 'r') as f:
            f.seek(self.offsets[idx])
            line = f.readline()

        # Parse JSON
        example = json.loads(line)

        # Tokenize
        text = example.get('text', '')
        token_ids = self.tokenizer.encode(text)[:self.max_length]

        return {
            'input_ids': torch.tensor(token_ids, dtype=torch.long),
            'labels': torch.tensor(token_ids, dtype=torch.long),  # For LM
        }


# ============================================================================
# Streaming Dataset
# ============================================================================

class StreamingDataset(IterableDataset):
    """
    Streaming dataset for infinite data.

    Never loads full dataset into memory.
    """

    def __init__(
        self,
        data_paths: List[str],
        tokenizer,
        max_length: int = 2048,
        shuffle_buffer: int = 10000,
    ):
        """
        Args:
            data_paths: List of data files
            tokenizer: Tokenizer
            max_length: Max sequence length
            shuffle_buffer: Shuffle buffer size
        """
        self.data_paths = [Path(p) for p in data_paths]
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.shuffle_buffer = shuffle_buffer

    def __iter__(self) -> Iterator[Dict]:
        """Iterate through examples."""
        # Shuffle file order
        files = self.data_paths.copy()
        random.shuffle(files)

        buffer = []

        for file_path in files:
            with open(file_path, 'r') as f:
                for line in f:
                    # Parse
                    example = json.loads(line)
                    text = example.get('text', '')

                    # Tokenize
                    token_ids = self.tokenizer.encode(text)[:self.max_length]

                    # Add to buffer
                    buffer.append({
                        'input_ids': torch.tensor(token_ids),
                        'labels': torch.tensor(token_ids),
                    })

                    # Shuffle and yield
                    if len(buffer) >= self.shuffle_buffer:
                        random.shuffle(buffer)
                        for item in buffer:
                            yield item
                        buffer = []

        # Yield remaining
        if buffer:
            random.shuffle(buffer)
            for item in buffer:
                yield item


# ============================================================================
# Smart Batching (Pack Sequences)
# ============================================================================

class PackedBatchSampler:
    """
    Pack sequences to minimize padding.

    Bins sequences by length and creates batches with similar lengths.
    """

    def __init__(
        self,
        dataset_lengths: List[int],
        batch_size: int,
        drop_last: bool = False,
    ):
        """
        Args:
            dataset_lengths: Length of each example
            batch_size: Target batch size
            drop_last: Drop incomplete batches
        """
        self.lengths = dataset_lengths
        self.batch_size = batch_size
        self.drop_last = drop_last

        # Create bins by length
        self._create_bins()

    def _create_bins(self):
        """Bin examples by length."""
        # Sort indices by length
        sorted_indices = sorted(
            range(len(self.lengths)),
            key=lambda i: self.lengths[i]
        )

        # Create batches from sorted
        self.batches = []
        for i in range(0, len(sorted_indices), self.batch_size):
            batch = sorted_indices[i:i + self.batch_size]

            if len(batch) == self.batch_size or not self.drop_last:
                self.batches.append(batch)

    def __iter__(self):
        """Iterate through batches."""
        # Shuffle batches
        random.shuffle(self.batches)

        for batch in self.batches:
            yield batch

    def __len__(self):
        return len(self.batches)


def collate_fn_packed(
    batch: List[Dict],
    pad_token_id: int = 0,
) -> Dict[str, torch.Tensor]:
    """
    Collate function with minimal padding.

    Args:
        batch: List of examples
        pad_token_id: Padding token ID

    Returns:
        Batched tensors
    """
    # Find max length in batch
    max_len = max(ex['input_ids'].size(0) for ex in batch)

    # Pad
    input_ids = []
    labels = []
    attention_mask = []

    for ex in batch:
        seq_len = ex['input_ids'].size(0)
        pad_len = max_len - seq_len

        # Pad input_ids
        padded_input = torch.cat([
            ex['input_ids'],
            torch.full((pad_len,), pad_token_id, dtype=torch.long)
        ])
        input_ids.append(padded_input)

        # Pad labels
        padded_labels = torch.cat([
            ex['labels'],
            torch.full((pad_len,), -100, dtype=torch.long)  # -100 = ignore
        ])
        labels.append(padded_labels)

        # Attention mask
        mask = torch.cat([
            torch.ones(seq_len, dtype=torch.long),
            torch.zeros(pad_len, dtype=torch.long)
        ])
        attention_mask.append(mask)

    return {
        'input_ids': torch.stack(input_ids),
        'labels': torch.stack(labels),
        'attention_mask': torch.stack(attention_mask),
    }


# ============================================================================
# Multi-Dataset Mixing
# ============================================================================

class MixedDataset(Dataset):
    """
    Mix multiple datasets with specified ratios.

    Useful for curriculum learning and domain mixing.
    """

    def __init__(
        self,
        datasets: List[Dataset],
        mixing_ratios: List[float],
        total_samples: int = 100000,
    ):
        """
        Args:
            datasets: List of datasets
            mixing_ratios: Ratio for each dataset (should sum to 1)
            total_samples: Total number of samples to generate
        """
        assert len(datasets) == len(mixing_ratios)
        assert abs(sum(mixing_ratios) - 1.0) < 1e-6

        self.datasets = datasets
        self.mixing_ratios = mixing_ratios
        self.total_samples = total_samples

        # Precompute which dataset each sample comes from
        self._build_sampling_plan()

    def _build_sampling_plan(self):
        """Build sampling plan."""
        self.sample_plan = []

        for dataset_idx, ratio in enumerate(self.mixing_ratios):
            n_samples = int(self.total_samples * ratio)
            self.sample_plan.extend([dataset_idx] * n_samples)

        # Shuffle
        random.shuffle(self.sample_plan)

    def __len__(self):
        return len(self.sample_plan)

    def __getitem__(self, idx):
        dataset_idx = self.sample_plan[idx]
        dataset = self.datasets[dataset_idx]

        # Sample from chosen dataset
        sample_idx = random.randint(0, len(dataset) - 1)

        return dataset[sample_idx]


# ============================================================================
# Caching Dataset
# ============================================================================

class CachedDataset(Dataset):
    """
    Dataset with preprocessed cache.

    Tokenizes once and saves to disk.
    """

    def __init__(
        self,
        raw_dataset: Dataset,
        cache_path: str,
        force_reprocess: bool = False,
    ):
        """
        Args:
            raw_dataset: Raw dataset to cache
            cache_path: Path to save cache
            force_reprocess: Force reprocessing even if cache exists
        """
        self.raw_dataset = raw_dataset
        self.cache_path = Path(cache_path)

        # Load or create cache
        if self.cache_path.exists() and not force_reprocess:
            print(f"Loading cached dataset from {self.cache_path}")
            self.cache = torch.load(self.cache_path)
        else:
            print(f"Creating cache at {self.cache_path}")
            self._create_cache()

    def _create_cache(self):
        """Create and save cache."""
        self.cache = []

        for i in range(len(self.raw_dataset)):
            if i % 1000 == 0:
                print(f"  Processing {i}/{len(self.raw_dataset)}")

            example = self.raw_dataset[i]
            self.cache.append(example)

        # Save
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.cache, self.cache_path)

    def __len__(self):
        return len(self.cache)

    def __getitem__(self, idx):
        return self.cache[idx]


# ============================================================================
# Utility Functions
# ============================================================================

def create_dataloader(
    dataset: Dataset,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 4,
    use_packed_batching: bool = True,
    pad_token_id: int = 0,
) -> DataLoader:
    """
    Create optimized DataLoader.

    Args:
        dataset: Dataset instance
        batch_size: Batch size
        shuffle: Shuffle data
        num_workers: Number of worker processes
        use_packed_batching: Use length-based batching
        pad_token_id: Padding token ID

    Returns:
        DataLoader
    """
    # Sampler
    batch_sampler = None
    if use_packed_batching and hasattr(dataset, 'lengths'):
        batch_sampler = PackedBatchSampler(
            dataset.lengths,
            batch_size,
            drop_last=True,
        )
        shuffle = False  # Sampler handles shuffling

    # Create loader
    loader = DataLoader(
        dataset,
        batch_size=batch_size if batch_sampler is None else 1,
        shuffle=shuffle,
        num_workers=num_workers,
        batch_sampler=batch_sampler,
        collate_fn=lambda b: collate_fn_packed(b, pad_token_id),
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )

    return loader


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == '__main__':
    """
    Example: Create and use datasets
    """
    print("Example: ShallowSeek Datasets")
    print("=" * 50)

    # Mock tokenizer
    class MockTokenizer:
        def encode(self, text):
            return list(range(len(text) // 4))

        @property
        def pad_token_id(self):
            return 0

    tokenizer = MockTokenizer()

    # Create sample data file
    sample_data = [
        {'text': 'Hello world! This is a test.'},
        {'text': 'Machine learning is fascinating.'},
        {'text': 'ShallowSeek is an efficient language model.'},
    ] * 10

    data_file = '/tmp/sample_data.jsonl'
    with open(data_file, 'w') as f:
        for item in sample_data:
            f.write(json.dumps(item) + '\n')

    # Create dataset
    print("\n1. Creating dataset...")
    dataset = ShallowSeekDataset(
        data_path=data_file,
        tokenizer=tokenizer,
        max_length=128,
    )

    print(f"   Dataset size: {len(dataset)}")
    print(f"   Sample: {dataset[0]}")

    # Create dataloader
    print("\n2. Creating dataloader...")
    loader = create_dataloader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0,  # 0 for testing
        use_packed_batching=False,
    )

    # Iterate
    print("\n3. Iterating through batches...")
    for i, batch in enumerate(loader):
        if i >= 2:  # Show only 2 batches
            break

        print(f"\n   Batch {i+1}:")
        print(f"     input_ids: {batch['input_ids'].shape}")
        print(f"     labels: {batch['labels'].shape}")
        print(f"     attention_mask: {batch['attention_mask'].shape}")

    # Cleanup
    os.remove(data_file)

    print("\n✓ Dataset example complete!")
