"""
ShallowSeek Tokenizer
=====================

Custom BPE tokenizer optimized for:
- Efficient vocabulary (50K tokens)
- Tool use tokens (<tool_call>, <tool_result>)
- Chain-of-thought markers (<think>, </think>)
- Multilingual support
- Code-aware tokenization

Design Principles:
1. Compact vocabulary → smaller embedding tables
2. Special tokens for structured generation
3. Efficient encoding for common patterns
4. Compatible with HuggingFace ecosystem

Special Token Groups:
- Control: <|endoftext|>, <|pad|>, <|unk|>
- Thinking: <think>, </think>, <step>
- Tools: <tool_call>, </tool_call>, <tool_result>, </tool_result>
- Actions: <search>, <calculate>, <code_exec>
- Meta: <|system|>, <|user|>, <|assistant|>

References:
- BPE: arXiv:1508.07909
- SentencePiece
- tiktoken (OpenAI)
"""

import torch
from typing import List, Dict, Optional, Tuple, Union
import json
import re
from pathlib import Path
from collections import Counter
import pickle


# ============================================================================
# Special Tokens
# ============================================================================

class SpecialTokens:
    """Special token definitions for ShallowSeek."""

    # Control tokens
    PAD = "<|pad|>"
    UNK = "<|unk|>"
    BOS = "<|startoftext|>"
    EOS = "<|endoftext|>"

    # Thinking tokens (for CoT)
    THINK_START = "<think>"
    THINK_END = "</think>"
    STEP = "<step>"

    # Tool tokens
    TOOL_CALL_START = "<tool_call>"
    TOOL_CALL_END = "</tool_call>"
    TOOL_RESULT_START = "<tool_result>"
    TOOL_RESULT_END = "</tool_result>"

    # Role tokens
    SYSTEM = "<|system|>"
    USER = "<|user|>"
    ASSISTANT = "<|assistant|>"

    # Common tools (expandable)
    TOOL_SEARCH = "<search>"
    TOOL_CALC = "<calculate>"
    TOOL_CODE = "<code_exec>"
    TOOL_BROWSE = "<browse>"

    @classmethod
    def get_all_special_tokens(cls) -> List[str]:
        """Get all special tokens."""
        return [
            # Control
            cls.PAD, cls.UNK, cls.BOS, cls.EOS,
            # Thinking
            cls.THINK_START, cls.THINK_END, cls.STEP,
            # Tools
            cls.TOOL_CALL_START, cls.TOOL_CALL_END,
            cls.TOOL_RESULT_START, cls.TOOL_RESULT_END,
            # Roles
            cls.SYSTEM, cls.USER, cls.ASSISTANT,
            # Common tools
            cls.TOOL_SEARCH, cls.TOOL_CALC, cls.TOOL_CODE, cls.TOOL_BROWSE,
        ]

    @classmethod
    def get_token_ids(cls) -> Dict[str, int]:
        """Get special token to ID mapping (0-indexed)."""
        return {token: i for i, token in enumerate(cls.get_all_special_tokens())}


# ============================================================================
# BPE Tokenizer
# ============================================================================

class BPETokenizer:
    """
    Byte Pair Encoding tokenizer.

    Similar to GPT-2/tiktoken but optimized for ShallowSeek.
    """

    def __init__(
        self,
        vocab_size: int = 50000,
        special_tokens: Optional[List[str]] = None,
        unk_token: str = "<|unk|>",
        pad_token: str = "<|pad|>",
    ):
        """
        Args:
            vocab_size: Target vocabulary size
            special_tokens: Additional special tokens
            unk_token: Unknown token
            pad_token: Padding token
        """
        self.vocab_size = vocab_size
        self.unk_token = unk_token
        self.pad_token = pad_token

        # Special tokens
        default_special = SpecialTokens.get_all_special_tokens()
        if special_tokens:
            default_special.extend(special_tokens)
        self.special_tokens = list(dict.fromkeys(default_special))  # Deduplicate

        # Vocabulary
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}

        # BPE merges
        self.merges: List[Tuple[str, str]] = []

        # Compiled regex patterns
        self._compile_patterns()

        # Initialize with special tokens
        self._init_special_tokens()

    def _compile_patterns(self):
        """Compile regex patterns for tokenization."""
        # Pattern for splitting text (GPT-2 style)
        # Matches: contractions, words, numbers, whitespace, etc.
        self.pattern = re.compile(
            r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
            re.UNICODE
        )

        # Alternative simpler pattern (fallback)
        self.simple_pattern = re.compile(
            r"""'(?:s|t|re|ve|m|ll|d)| ?\w+| ?\d+| ?[^\s\w]+|\s+""",
            re.UNICODE | re.IGNORECASE
        )

    def _init_special_tokens(self):
        """Initialize vocabulary with special tokens."""
        for i, token in enumerate(self.special_tokens):
            self.token_to_id[token] = i
            self.id_to_token[i] = token

        self.n_special_tokens = len(self.special_tokens)

    def train(
        self,
        texts: List[str],
        verbose: bool = False,
    ):
        """
        Train BPE on corpus.

        Args:
            texts: Training texts
            verbose: Print progress
        """
        if verbose:
            print(f"Training BPE tokenizer on {len(texts)} texts...")

        # Get base vocabulary (byte-level)
        base_vocab = self._get_base_vocab()

        # Add base vocab to token_to_id
        current_id = self.n_special_tokens
        for token in base_vocab:
            if token not in self.token_to_id:
                self.token_to_id[token] = current_id
                self.id_to_token[current_id] = token
                current_id += 1

        # Pre-tokenize texts
        word_counts = Counter()
        for text in texts:
            words = self._pre_tokenize(text)
            word_counts.update(words)

        # Learn merges
        target_merges = self.vocab_size - len(self.token_to_id)

        if verbose:
            print(f"Learning {target_merges} merges...")

        for i in range(target_merges):
            if i % 1000 == 0 and verbose:
                print(f"  Merge {i}/{target_merges}")

            # Find best pair to merge
            pair_counts = self._count_pairs(word_counts)

            if not pair_counts:
                break

            best_pair = max(pair_counts, key=pair_counts.get)

            # Apply merge
            word_counts = self._merge_pair(word_counts, best_pair)
            self.merges.append(best_pair)

            # Add merged token to vocab
            merged_token = ''.join(best_pair)
            if merged_token not in self.token_to_id:
                self.token_to_id[merged_token] = current_id
                self.id_to_token[current_id] = merged_token
                current_id += 1

        if verbose:
            print(f"Vocabulary size: {len(self.token_to_id)}")
            print(f"Number of merges: {len(self.merges)}")

    def _get_base_vocab(self) -> List[str]:
        """Get base vocabulary (byte-level)."""
        # All possible bytes as tokens
        base_vocab = [chr(i) for i in range(256)]
        return base_vocab

    def _pre_tokenize(self, text: str) -> List[str]:
        """Pre-tokenize text into words."""
        try:
            matches = self.pattern.findall(text)
        except:
            matches = self.simple_pattern.findall(text)

        return matches

    def _count_pairs(self, word_counts: Counter) -> Counter:
        """Count adjacent token pairs."""
        pair_counts = Counter()

        for word, count in word_counts.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                pair_counts[(symbols[i], symbols[i + 1])] += count

        return pair_counts

    def _merge_pair(
        self,
        word_counts: Counter,
        pair: Tuple[str, str],
    ) -> Counter:
        """Merge a pair in all words."""
        new_word_counts = Counter()

        bigram = ' '.join(pair)
        replacement = ''.join(pair)

        for word, count in word_counts.items():
            new_word = word.replace(bigram, replacement)
            new_word_counts[new_word] = count

        return new_word_counts

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
    ) -> List[int]:
        """
        Encode text to token IDs.

        Args:
            text: Input text
            add_special_tokens: Add BOS/EOS tokens

        Returns:
            List of token IDs
        """
        # Check for special tokens first
        for special_token in self.special_tokens:
            if special_token in text:
                # Split on special tokens and encode separately
                return self._encode_with_special_tokens(text, add_special_tokens)

        # Regular encoding
        tokens = []

        # Pre-tokenize
        words = self._pre_tokenize(text)

        for word in words:
            # Apply BPE merges
            word_tokens = self._bpe_encode(word)

            # Convert to IDs
            for token in word_tokens:
                token_id = self.token_to_id.get(
                    token,
                    self.token_to_id[self.unk_token]
                )
                tokens.append(token_id)

        # Add special tokens
        if add_special_tokens:
            bos_id = self.token_to_id[SpecialTokens.BOS]
            eos_id = self.token_to_id[SpecialTokens.EOS]
            tokens = [bos_id] + tokens + [eos_id]

        return tokens

    def _encode_with_special_tokens(
        self,
        text: str,
        add_special_tokens: bool,
    ) -> List[int]:
        """Encode text containing special tokens."""
        # Split on special tokens
        pattern = '(' + '|'.join(re.escape(t) for t in self.special_tokens) + ')'
        parts = re.split(pattern, text)

        tokens = []

        for part in parts:
            if not part:
                continue

            if part in self.special_tokens:
                # Special token
                tokens.append(self.token_to_id[part])
            else:
                # Regular text
                part_tokens = self.encode(part, add_special_tokens=False)
                tokens.extend(part_tokens)

        # Add BOS/EOS if requested
        if add_special_tokens:
            bos_id = self.token_to_id[SpecialTokens.BOS]
            eos_id = self.token_to_id[SpecialTokens.EOS]
            tokens = [bos_id] + tokens + [eos_id]

        return tokens

    def _bpe_encode(self, word: str) -> List[str]:
        """Apply BPE merges to a word."""
        if not word:
            return []

        # Split into characters
        word_tokens = list(word)

        # Apply merges
        for merge in self.merges:
            i = 0
            while i < len(word_tokens) - 1:
                if (word_tokens[i], word_tokens[i + 1]) == merge:
                    # Merge
                    word_tokens[i:i + 2] = [''.join(merge)]
                else:
                    i += 1

        return word_tokens

    def decode(
        self,
        token_ids: List[int],
        skip_special_tokens: bool = True,
    ) -> str:
        """
        Decode token IDs to text.

        Args:
            token_ids: List of token IDs
            skip_special_tokens: Skip special tokens in output

        Returns:
            Decoded text
        """
        tokens = []

        for token_id in token_ids:
            token = self.id_to_token.get(token_id, self.unk_token)

            if skip_special_tokens and token in self.special_tokens:
                continue

            tokens.append(token)

        # Join tokens
        text = ''.join(tokens)

        return text

    def save(self, path: str):
        """Save tokenizer to file."""
        state = {
            'vocab_size': self.vocab_size,
            'special_tokens': self.special_tokens,
            'token_to_id': self.token_to_id,
            'id_to_token': self.id_to_token,
            'merges': self.merges,
            'unk_token': self.unk_token,
            'pad_token': self.pad_token,
        }

        with open(path, 'wb') as f:
            pickle.dump(state, f)

    @classmethod
    def load(cls, path: str) -> 'BPETokenizer':
        """Load tokenizer from file."""
        with open(path, 'rb') as f:
            state = pickle.load(f)

        tokenizer = cls(
            vocab_size=state['vocab_size'],
            special_tokens=state['special_tokens'],
            unk_token=state['unk_token'],
            pad_token=state['pad_token'],
        )

        tokenizer.token_to_id = state['token_to_id']
        tokenizer.id_to_token = state['id_to_token']
        tokenizer.merges = state['merges']

        return tokenizer

    def __len__(self) -> int:
        """Vocabulary size."""
        return len(self.token_to_id)

    @property
    def pad_token_id(self) -> int:
        """Get padding token ID."""
        return self.token_to_id[self.pad_token]

    @property
    def unk_token_id(self) -> int:
        """Get unknown token ID."""
        return self.token_to_id[self.unk_token]


# ============================================================================
# Batch Encoding
# ============================================================================

class BatchEncoding:
    """
    Batch of encoded texts with padding.

    Compatible with PyTorch and HuggingFace.
    """

    def __init__(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            input_ids: Token IDs [batch, seq_len]
            attention_mask: Attention mask [batch, seq_len]
            token_type_ids: Optional token type IDs
        """
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.token_type_ids = token_type_ids

    def to(self, device: str):
        """Move to device."""
        self.input_ids = self.input_ids.to(device)
        self.attention_mask = self.attention_mask.to(device)
        if self.token_type_ids is not None:
            self.token_type_ids = self.token_type_ids.to(device)
        return self

    def __getitem__(self, key: str):
        """Dictionary-like access."""
        return getattr(self, key)

    def __repr__(self):
        return f"BatchEncoding(input_ids={self.input_ids.shape}, attention_mask={self.attention_mask.shape})"


def batch_encode(
    tokenizer: BPETokenizer,
    texts: List[str],
    max_length: Optional[int] = None,
    padding: bool = True,
    truncation: bool = True,
    return_tensors: str = 'pt',
) -> BatchEncoding:
    """
    Batch encode texts with padding/truncation.

    Args:
        tokenizer: Tokenizer instance
        texts: List of texts to encode
        max_length: Maximum sequence length
        padding: Apply padding
        truncation: Apply truncation
        return_tensors: 'pt' for PyTorch tensors

    Returns:
        BatchEncoding with padded tensors
    """
    # Encode all texts
    encoded = [tokenizer.encode(text) for text in texts]

    # Determine max length
    if max_length is None:
        max_length = max(len(e) for e in encoded)

    # Truncate
    if truncation:
        encoded = [e[:max_length] for e in encoded]

    # Pad
    pad_id = tokenizer.pad_token_id
    attention_masks = []

    if padding:
        for i in range(len(encoded)):
            seq_len = len(encoded[i])

            # Attention mask (1 for real tokens, 0 for padding)
            mask = [1] * seq_len + [0] * (max_length - seq_len)
            attention_masks.append(mask)

            # Pad sequence
            encoded[i] = encoded[i] + [pad_id] * (max_length - seq_len)
    else:
        attention_masks = [[1] * len(e) for e in encoded]

    # Convert to tensors
    if return_tensors == 'pt':
        input_ids = torch.tensor(encoded, dtype=torch.long)
        attention_mask = torch.tensor(attention_masks, dtype=torch.long)
    else:
        input_ids = encoded
        attention_mask = attention_masks

    return BatchEncoding(input_ids, attention_mask)


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == '__main__':
    """
    Example: Train and use tokenizer
    """
    print("Example: ShallowSeek Tokenizer")
    print("=" * 50)

    # Create tokenizer
    tokenizer = BPETokenizer(vocab_size=1000)  # Small for demo

    # Training corpus
    corpus = [
        "Hello world! This is a test.",
        "Let's think step by step.",
        "<think>First, I need to understand the problem.</think>",
        "<tool_call>search('machine learning')</tool_call>",
        "The answer is 42.",
    ]

    # Train
    print("\nTraining tokenizer...")
    tokenizer.train(corpus, verbose=True)

    # Encode examples
    print("\n" + "=" * 50)
    print("Encoding Examples")
    print("=" * 50)

    test_texts = [
        "Hello world!",
        "<think>Let me think...</think>",
        "<tool_call>calculate(15 * 23)</tool_call>",
    ]

    for text in test_texts:
        encoded = tokenizer.encode(text)
        decoded = tokenizer.decode(encoded, skip_special_tokens=False)

        print(f"\nText: {text}")
        print(f"Encoded: {encoded[:10]}... ({len(encoded)} tokens)")
        print(f"Decoded: {decoded}")

    # Batch encoding
    print("\n" + "=" * 50)
    print("Batch Encoding")
    print("=" * 50)

    batch = batch_encode(
        tokenizer,
        test_texts,
        max_length=20,
        padding=True,
    )

    print(f"\nBatch shape: {batch.input_ids.shape}")
    print(f"Attention mask: {batch.attention_mask.shape}")
    print(f"Sample input_ids: {batch.input_ids[0]}")
    print(f"Sample attention: {batch.attention_mask[0]}")

    # Special tokens
    print("\n" + "=" * 50)
    print("Special Tokens")
    print("=" * 50)

    print(f"\nPadding token: '{tokenizer.pad_token}' (ID: {tokenizer.pad_token_id})")
    print(f"Unknown token: '{tokenizer.unk_token}' (ID: {tokenizer.unk_token_id})")
    print(f"\nAll special tokens ({len(tokenizer.special_tokens)}):")
    for i, token in enumerate(tokenizer.special_tokens[:10]):
        print(f"  {token}: {tokenizer.token_to_id[token]}")
    print("  ...")
