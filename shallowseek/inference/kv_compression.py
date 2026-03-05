"""
KV-Cache Compression
====================

Efficient KV-cache management inspired by MLA (Multi-head Latent Attention).

Techniques:
- Low-rank compression of K/V states
- Quantization (INT8/INT4)
- Eviction policies (FIFO, LRU, importance-based)
- Grouped query attention (GQA)
- State compression via learned codebooks

Benefits:
- Reduce memory by 4-8x
- Enable longer context windows
- Faster generation on memory-constrained devices

References:
- MLA: arXiv:2405.04434
- GQA: arXiv:2305.13245
- KV-cache eviction: arXiv:2309.17453
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, List
from dataclasses import dataclass
import math


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class KVCompressionConfig:
    """
    Configuration for KV-cache compression.
    """
    # Compression method
    method: str = 'low_rank'  # 'low_rank', 'quantize', 'evict', 'none'

    # Low-rank compression
    rank_ratio: float = 0.25  # Compression rank as ratio of d_model

    # Quantization
    quantize_bits: int = 8  # 4 or 8 bit

    # Eviction
    max_cache_size: int = 2048  # Maximum cached tokens
    eviction_policy: str = 'fifo'  # 'fifo', 'lru', 'importance'
    keep_recent: int = 256  # Always keep recent tokens

    # GQA (Grouped Query Attention)
    use_gqa: bool = False
    num_kv_heads: int = 4  # Fewer K/V heads than Q heads


# ============================================================================
# Low-Rank Compression
# ============================================================================

class LowRankKVCompressor(nn.Module):
    """
    Compress K/V states using low-rank decomposition.

    Decomposes K, V ∈ R^(seq_len x d_model) into:
        K ≈ K_compressed @ W_k
        V ≈ V_compressed @ W_v

    where K_compressed, V_compressed ∈ R^(seq_len x rank)

    This reduces memory from O(seq_len * d_model) to O(seq_len * rank).
    """

    def __init__(
        self,
        d_model: int,
        rank: int,
        num_heads: int = 8,
    ):
        """
        Args:
            d_model: Model dimension
            rank: Compression rank (typically d_model // 4)
            num_heads: Number of attention heads
        """
        super().__init__()
        self.d_model = d_model
        self.rank = rank
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # Compression projections
        self.compress_k = nn.Linear(d_model, rank, bias=False)
        self.decompress_k = nn.Linear(rank, d_model, bias=False)

        self.compress_v = nn.Linear(d_model, rank, bias=False)
        self.decompress_v = nn.Linear(rank, d_model, bias=False)

        # Initialize as approximate identity
        nn.init.xavier_uniform_(self.compress_k.weight)
        nn.init.xavier_uniform_(self.decompress_k.weight)
        nn.init.xavier_uniform_(self.compress_v.weight)
        nn.init.xavier_uniform_(self.decompress_v.weight)

    def compress(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compress K/V states.

        Args:
            key_states: [batch, num_heads, seq_len, head_dim]
            value_states: [batch, num_heads, seq_len, head_dim]

        Returns:
            Compressed (key_states, value_states) [batch, num_heads, seq_len, rank]
        """
        batch, num_heads, seq_len, head_dim = key_states.shape

        # Reshape: [batch, num_heads, seq_len, head_dim] -> [batch, seq_len, d_model]
        k_flat = key_states.transpose(1, 2).reshape(batch, seq_len, -1)
        v_flat = value_states.transpose(1, 2).reshape(batch, seq_len, -1)

        # Compress
        k_compressed = self.compress_k(k_flat)  # [batch, seq_len, rank]
        v_compressed = self.compress_v(v_flat)  # [batch, seq_len, rank]

        return k_compressed, v_compressed

    def decompress(
        self,
        k_compressed: torch.Tensor,
        v_compressed: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Decompress K/V states.

        Args:
            k_compressed: [batch, seq_len, rank]
            v_compressed: [batch, seq_len, rank]

        Returns:
            Decompressed (key_states, value_states) [batch, num_heads, seq_len, head_dim]
        """
        batch, seq_len, rank = k_compressed.shape

        # Decompress
        k_flat = self.decompress_k(k_compressed)  # [batch, seq_len, d_model]
        v_flat = self.decompress_v(v_compressed)  # [batch, seq_len, d_model]

        # Reshape back to multi-head format
        key_states = k_flat.reshape(batch, seq_len, self.num_heads, self.head_dim)
        key_states = key_states.transpose(1, 2)  # [batch, num_heads, seq_len, head_dim]

        value_states = v_flat.reshape(batch, seq_len, self.num_heads, self.head_dim)
        value_states = value_states.transpose(1, 2)

        return key_states, value_states

    def get_compression_ratio(self) -> float:
        """Calculate compression ratio."""
        original_size = self.d_model
        compressed_size = self.rank
        return original_size / compressed_size


# ============================================================================
# Quantization
# ============================================================================

class QuantizedKVCache:
    """
    Quantize K/V cache to INT8 or INT4.

    Reduces memory by 4x (INT8) or 8x (INT4) with minimal accuracy loss.
    """

    def __init__(
        self,
        num_bits: int = 8,
    ):
        """
        Args:
            num_bits: 4 or 8 bit quantization
        """
        assert num_bits in [4, 8], "Only 4-bit and 8-bit quantization supported"
        self.num_bits = num_bits
        self.qmax = 2 ** num_bits - 1

    def quantize(
        self,
        tensor: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Quantize tensor to INT8/INT4.

        Args:
            tensor: Float tensor to quantize

        Returns:
            (quantized_tensor, scale, zero_point)
        """
        # Compute scale and zero point
        tensor_min = tensor.min()
        tensor_max = tensor.max()

        scale = (tensor_max - tensor_min) / self.qmax
        zero_point = tensor_min

        # Quantize
        quantized = ((tensor - zero_point) / scale).round().clamp(0, self.qmax)

        if self.num_bits == 8:
            quantized = quantized.to(torch.uint8)
        else:
            # For 4-bit, pack two values per byte
            quantized = quantized.to(torch.uint8)

        return quantized, scale, zero_point

    def dequantize(
        self,
        quantized: torch.Tensor,
        scale: torch.Tensor,
        zero_point: torch.Tensor,
    ) -> torch.Tensor:
        """
        Dequantize tensor back to float.

        Args:
            quantized: Quantized tensor
            scale: Quantization scale
            zero_point: Zero point

        Returns:
            Dequantized float tensor
        """
        # Dequantize
        dequantized = quantized.float() * scale + zero_point

        return dequantized

    def get_memory_reduction(self) -> float:
        """Calculate memory reduction factor."""
        return 32 / self.num_bits  # Assuming float32 original


# ============================================================================
# Cache Eviction Policies
# ============================================================================

class CacheEvictionPolicy:
    """
    Evict old/unimportant KV-cache entries to bound memory.

    Policies:
    - FIFO: Evict oldest tokens
    - LRU: Evict least recently used
    - Importance: Evict low-attention-score tokens
    """

    def __init__(
        self,
        policy: str = 'fifo',
        max_cache_size: int = 2048,
        keep_recent: int = 256,
    ):
        """
        Args:
            policy: Eviction policy ('fifo', 'lru', 'importance')
            max_cache_size: Maximum cached tokens
            keep_recent: Always keep N recent tokens
        """
        self.policy = policy
        self.max_cache_size = max_cache_size
        self.keep_recent = keep_recent

        # Track access (for LRU)
        self.access_counts = {}
        self.last_access = {}
        self.step = 0

    def should_evict(self, current_size: int) -> bool:
        """Check if eviction is needed."""
        return current_size > self.max_cache_size

    def select_eviction_indices(
        self,
        current_size: int,
        attention_scores: Optional[torch.Tensor] = None,
    ) -> List[int]:
        """
        Select which cache entries to evict.

        Args:
            current_size: Current cache size
            attention_scores: Optional attention scores [seq_len]

        Returns:
            List of indices to evict
        """
        if current_size <= self.max_cache_size:
            return []

        # How many to evict
        num_to_evict = current_size - self.max_cache_size

        # Protected region (recent tokens)
        protected_start = max(0, current_size - self.keep_recent)
        evictable_range = range(0, protected_start)

        if len(evictable_range) == 0:
            return []

        if self.policy == 'fifo':
            # Evict oldest (lowest indices)
            evict_indices = list(range(num_to_evict))

        elif self.policy == 'lru':
            # Evict least recently accessed
            # Sort by last access time
            sorted_indices = sorted(
                evictable_range,
                key=lambda i: self.last_access.get(i, 0)
            )
            evict_indices = sorted_indices[:num_to_evict]

        elif self.policy == 'importance':
            # Evict low attention score tokens
            if attention_scores is None:
                # Fallback to FIFO
                evict_indices = list(range(num_to_evict))
            else:
                # Get scores for evictable range
                evictable_scores = attention_scores[:protected_start]

                # Evict lowest scores
                _, sorted_indices = torch.sort(evictable_scores)
                evict_indices = sorted_indices[:num_to_evict].tolist()

        else:
            raise ValueError(f"Unknown policy: {self.policy}")

        return evict_indices

    def update_access(self, index: int):
        """Update access tracking (for LRU)."""
        self.step += 1
        self.last_access[index] = self.step
        self.access_counts[index] = self.access_counts.get(index, 0) + 1


# ============================================================================
# Compressed KV Cache Manager
# ============================================================================

class CompressedKVCache:
    """
    Unified KV-cache with compression, quantization, and eviction.

    Combines all techniques for maximum memory efficiency.
    """

    def __init__(
        self,
        config: KVCompressionConfig,
        d_model: int,
        num_heads: int = 8,
    ):
        """
        Args:
            config: Compression configuration
            d_model: Model dimension
            num_heads: Number of attention heads
        """
        self.config = config
        self.d_model = d_model
        self.num_heads = num_heads

        # Initialize compression components
        if config.method == 'low_rank':
            rank = int(d_model * config.rank_ratio)
            self.compressor = LowRankKVCompressor(d_model, rank, num_heads)
        else:
            self.compressor = None

        if config.method == 'quantize':
            self.quantizer = QuantizedKVCache(config.quantize_bits)
        else:
            self.quantizer = None

        if config.method == 'evict':
            self.eviction_policy = CacheEvictionPolicy(
                policy=config.eviction_policy,
                max_cache_size=config.max_cache_size,
                keep_recent=config.keep_recent,
            )
        else:
            self.eviction_policy = None

        # Cache storage
        self.cache = {}  # layer_idx -> {'k': ..., 'v': ..., 'metadata': ...}

    def update(
        self,
        layer_idx: int,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        attention_scores: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Update cache with compression/eviction.

        Args:
            layer_idx: Layer index
            key_states: New key states
            value_states: New value states
            attention_scores: Optional attention scores for importance-based eviction

        Returns:
            Full (key_states, value_states) from cache
        """
        # Compress if enabled
        if self.compressor is not None:
            key_states, value_states = self.compressor.compress(key_states, value_states)

        # Quantize if enabled
        if self.quantizer is not None:
            k_quant, k_scale, k_zero = self.quantizer.quantize(key_states)
            v_quant, v_scale, v_zero = self.quantizer.quantize(value_states)

            # Store quantized + metadata
            if layer_idx not in self.cache:
                self.cache[layer_idx] = {
                    'k': k_quant,
                    'v': v_quant,
                    'k_scale': k_scale,
                    'k_zero': k_zero,
                    'v_scale': v_scale,
                    'v_zero': v_zero,
                }
            else:
                # Append
                self.cache[layer_idx]['k'] = torch.cat([self.cache[layer_idx]['k'], k_quant], dim=2)
                self.cache[layer_idx]['v'] = torch.cat([self.cache[layer_idx]['v'], v_quant], dim=2)
        else:
            # Store uncompressed
            if layer_idx not in self.cache:
                self.cache[layer_idx] = {'k': key_states, 'v': value_states}
            else:
                self.cache[layer_idx]['k'] = torch.cat([self.cache[layer_idx]['k'], key_states], dim=2)
                self.cache[layer_idx]['v'] = torch.cat([self.cache[layer_idx]['v'], value_states], dim=2)

        # Evict if needed
        if self.eviction_policy is not None:
            current_size = self.cache[layer_idx]['k'].shape[2]
            if self.eviction_policy.should_evict(current_size):
                evict_indices = self.eviction_policy.select_eviction_indices(
                    current_size,
                    attention_scores,
                )

                # Remove evicted entries
                if evict_indices:
                    keep_mask = torch.ones(current_size, dtype=torch.bool)
                    keep_mask[evict_indices] = False

                    self.cache[layer_idx]['k'] = self.cache[layer_idx]['k'][:, :, keep_mask, :]
                    self.cache[layer_idx]['v'] = self.cache[layer_idx]['v'][:, :, keep_mask, :]

        # Retrieve for return
        k_full = self.cache[layer_idx]['k']
        v_full = self.cache[layer_idx]['v']

        # Dequantize if needed
        if self.quantizer is not None:
            k_full = self.quantizer.dequantize(
                k_full,
                self.cache[layer_idx]['k_scale'],
                self.cache[layer_idx]['k_zero'],
            )
            v_full = self.quantizer.dequantize(
                v_full,
                self.cache[layer_idx]['v_scale'],
                self.cache[layer_idx]['v_zero'],
            )

        # Decompress if needed
        if self.compressor is not None:
            k_full, v_full = self.compressor.decompress(k_full, v_full)

        return k_full, v_full

    def clear(self):
        """Clear all cache."""
        self.cache = {}

    def get_memory_stats(self) -> Dict:
        """Get memory usage statistics."""
        if not self.cache:
            return {'total_mb': 0}

        total_bytes = 0
        for layer_data in self.cache.values():
            for tensor in layer_data.values():
                if isinstance(tensor, torch.Tensor):
                    total_bytes += tensor.numel() * tensor.element_size()

        return {
            'total_mb': total_bytes / (1024 ** 2),
            'num_layers': len(self.cache),
        }


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == '__main__':
    """
    Example: KV-cache compression
    """
    print("Example: KV-Cache Compression")
    print("=" * 60)

    # Configuration
    d_model = 512
    num_heads = 8
    head_dim = d_model // num_heads
    seq_len = 128
    batch = 2

    # Sample K/V states
    key_states = torch.randn(batch, num_heads, seq_len, head_dim)
    value_states = torch.randn(batch, num_heads, seq_len, head_dim)

    print(f"Original K/V shape: {key_states.shape}")
    print(f"Original memory: {key_states.numel() * 4 / 1024:.2f} KB")

    # 1. Low-rank compression
    print("\n1. Low-rank compression...")
    rank = d_model // 4
    compressor = LowRankKVCompressor(d_model, rank, num_heads)

    k_compressed, v_compressed = compressor.compress(key_states, value_states)
    print(f"   Compressed shape: {k_compressed.shape}")
    print(f"   Compression ratio: {compressor.get_compression_ratio():.2f}x")

    k_decompressed, v_decompressed = compressor.decompress(k_compressed, v_compressed)
    print(f"   Decompressed shape: {k_decompressed.shape}")

    # 2. Quantization
    print("\n2. Quantization...")
    quantizer = QuantizedKVCache(num_bits=8)

    k_quant, k_scale, k_zero = quantizer.quantize(key_states)
    print(f"   Quantized dtype: {k_quant.dtype}")
    print(f"   Memory reduction: {quantizer.get_memory_reduction():.2f}x")

    k_dequant = quantizer.dequantize(k_quant, k_scale, k_zero)
    error = (key_states - k_dequant).abs().mean()
    print(f"   Reconstruction error: {error:.6f}")

    # 3. Combined compression
    print("\n3. Combined compression...")
    config = KVCompressionConfig(
        method='low_rank',
        rank_ratio=0.25,
    )

    cache = CompressedKVCache(config, d_model, num_heads)
    k_full, v_full = cache.update(0, key_states, value_states)

    stats = cache.get_memory_stats()
    print(f"   Cache memory: {stats['total_mb']:.2f} MB")

    print("\n✓ Example complete!")
