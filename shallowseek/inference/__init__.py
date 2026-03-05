"""
ShallowSeek Runtime Components
==============================

Runtime and inference utilities for ShallowSeek models.

Includes:
- Engine / execution logic
- Dynamic batching utilities
- KV-cache compression and management

Designed for fast autoregressive inference on
memory-constrained devices.
"""

# ============================================================================
# Version Info
# ============================================================================

__version__ = "0.1.0"
__author__ = "ShallowSeek Team"

# ============================================================================
# Public API
# ============================================================================

__all__ = [
    # ------------------------------------------------------------------------
    # Engine
    # ------------------------------------------------------------------------
    "InferenceEngine",
    "EngineConfig",

    # ------------------------------------------------------------------------
    # Batching
    # ------------------------------------------------------------------------
    "BatchManager",
    "BatchConfig",

    # ------------------------------------------------------------------------
    # KV Compression
    # ------------------------------------------------------------------------
    "KVCompressionConfig",
    "LowRankKVCompressor",
    "QuantizedKVCache",
    "CacheEvictionPolicy",
    "CompressedKVCache",
]

# ============================================================================
# Imports
# ============================================================================

# Engine
from .engine import (
    InferenceEngine,
    EngineConfig,
)

# Batching
from .batching import (
    BatchManager,
    BatchConfig,
)

# KV-cache compression
from .kv_compression import (
    KVCompressionConfig,
    LowRankKVCompressor,
    QuantizedKVCache,
    CacheEvictionPolicy,
    CompressedKVCache,
)

__all__ += [
    # Cognitive Integration
    "CognitiveInferenceEngine",
    "AdaptiveComputeManager",
]

# Cognitive Integration
from .cognitive_engine import (
    CognitiveInferenceEngine,
    AdaptiveComputeManager,
)
