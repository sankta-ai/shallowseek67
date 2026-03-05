"""
LMCache - Redis-backed Context Retention for SLM
=================================================

LMCache provides fast, persistent caching for Strategic Language Module (SLM)
layers to retain conversation context and tool execution state across requests.

Architecture:
    SLM Layer → LMCache (Redis) → Context Retrieval
                    ↓
              Persistent Storage (Redis)
                    ↓
              Automatic Eviction (LRU)

Key Features:
- Redis-backed persistence
- Automatic compression (gzip/lz4)
- LRU eviction policy
- Namespace isolation (per-conversation)
- Batch operations for efficiency
- Async support for parallel requests

Redis Key Structure:
    lmcache:{conversation_id}:{layer_id}:{token_position} → cached_state

Databases:
    DB 0: Conversation memory (default)
    DB 1: Tool execution cache
    DB 2: Long-term memory

Usage in SLM:
    >>> from shallowseek.agentic import LMCache
    >>>
    >>> cache = LMCache(redis_host='localhost')
    >>>
    >>> # Cache hidden states
    >>> cache.set(
    ...     conversation_id='conv_123',
    ...     layer_id=5,
    ...     position=100,
    ...     state=hidden_state_tensor,
    ... )
    >>>
    >>> # Retrieve
    >>> state = cache.get(
    ...     conversation_id='conv_123',
    ...     layer_id=5,
    ...     position=100,
    ... )
"""

import torch
import numpy as np
from typing import Optional, Dict, List, Any, Tuple, Union
import logging
import time
import hashlib
import pickle
from dataclasses import dataclass

logger = logging.getLogger(__name__)


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class LMCacheConfig:
    """Configuration for LMCache."""

    # Redis connection
    redis_host: str = 'localhost'
    redis_port: int = 6379
    redis_db: int = 0  # DB 0 for conversation memory
    redis_password: Optional[str] = None
    redis_socket_timeout: float = 5.0
    redis_socket_connect_timeout: float = 5.0

    # Cache settings
    default_ttl: int = 3600  # 1 hour
    max_cache_size_mb: int = 2048  # 2GB
    eviction_policy: str = 'allkeys-lru'

    # Compression
    enable_compression: bool = True
    compression_algorithm: str = 'gzip'  # 'gzip', 'lz4', 'none'
    compression_level: int = 6  # 1-9 for gzip

    # Performance
    enable_pipelining: bool = True
    pipeline_batch_size: int = 100
    connection_pool_size: int = 10

    # Monitoring
    enable_stats: bool = True
    log_cache_hits: bool = False

    def to_dict(self) -> Dict:
        return {
            'redis_host': self.redis_host,
            'redis_port': self.redis_port,
            'redis_db': self.redis_db,
            'default_ttl': self.default_ttl,
            'max_cache_size_mb': self.max_cache_size_mb,
            'eviction_policy': self.eviction_policy,
            'enable_compression': self.enable_compression,
            'compression_algorithm': self.compression_algorithm,
            'compression_level': self.compression_level,
            'enable_pipelining': self.enable_pipelining,
            'pipeline_batch_size': self.pipeline_batch_size,
            'connection_pool_size': self.connection_pool_size,
            'enable_stats': self.enable_stats,
        }


# ============================================================================
# LMCache Implementation
# ============================================================================

class LMCache:
    """
    Redis-backed cache for language model hidden states.

    Optimized for caching intermediate representations from
    SLM (Strategic Language Module) layers.
    """

    def __init__(self, config: Optional[LMCacheConfig] = None):
        """
        Initialize LMCache.

        Args:
            config: Cache configuration (uses defaults if None)

        Example:
            >>> cache = LMCache()
            >>> # or with custom config
            >>> config = LMCacheConfig(redis_host='10.0.0.1', redis_port=6380)
            >>> cache = LMCache(config)
        """
        self.config = config or LMCacheConfig()

        # Initialize Redis connection
        self.client = self._connect_redis()

        # Statistics
        self.stats = {
            'hits': 0,
            'misses': 0,
            'sets': 0,
            'deletes': 0,
            'errors': 0,
            'total_bytes_written': 0,
            'total_bytes_read': 0,
        }

        logger.info(f"LMCache initialized: {self.config.redis_host}:{self.config.redis_port}")

    def _connect_redis(self):
        """Establish Redis connection."""
        try:
            import redis

            # Create connection pool
            pool = redis.ConnectionPool(
                host=self.config.redis_host,
                port=self.config.redis_port,
                db=self.config.redis_db,
                password=self.config.redis_password,
                socket_timeout=self.config.redis_socket_timeout,
                socket_connect_timeout=self.config.redis_socket_connect_timeout,
                max_connections=self.config.connection_pool_size,
                decode_responses=False,  # We handle encoding ourselves
            )

            client = redis.Redis(connection_pool=pool)

            # Test connection
            client.ping()
            logger.info("Redis connection successful")

            # Set eviction policy if possible
            try:
                client.config_set('maxmemory-policy', self.config.eviction_policy)
            except:
                logger.warning("Could not set eviction policy (may require admin privileges)")

            return client

        except ImportError:
            logger.error("redis-py not installed. Install with: pip install redis")
            raise
        except Exception as e:
            logger.error(f"Failed to connect to Redis: {e}")
            logger.info("Make sure Redis is running: ./scripts/setup_redis.sh --start")
            raise

    # ========================================================================
    # Core Operations
    # ========================================================================

    def set(
        self,
        conversation_id: str,
        layer_id: int,
        position: int,
        state: Union[torch.Tensor, np.ndarray, Dict],
        ttl: Optional[int] = None,
    ) -> bool:
        """
        Cache a hidden state.

        Args:
            conversation_id: Conversation identifier
            layer_id: Layer index (0-11 for 12-layer model)
            position: Token position in sequence
            state: Hidden state (tensor, array, or dict)
            ttl: Time-to-live in seconds (None = use default)

        Returns:
            True if successful

        Example:
            >>> hidden_state = torch.randn(1, 512)  # [batch, d_model]
            >>> cache.set('conv_123', layer_id=5, position=100, state=hidden_state)
        """
        try:
            # Generate cache key
            key = self._make_key(conversation_id, layer_id, position)

            # Serialize state
            serialized = self._serialize(state)

            # Set with TTL
            ttl = ttl or self.config.default_ttl
            self.client.setex(key, ttl, serialized)

            # Update stats
            if self.config.enable_stats:
                self.stats['sets'] += 1
                self.stats['total_bytes_written'] += len(serialized)

            return True

        except Exception as e:
            logger.error(f"LMCache set failed: {e}")
            if self.config.enable_stats:
                self.stats['errors'] += 1
            return False

    def get(
        self,
        conversation_id: str,
        layer_id: int,
        position: int,
        default: Any = None,
    ) -> Any:
        """
        Retrieve cached state.

        Args:
            conversation_id: Conversation identifier
            layer_id: Layer index
            position: Token position
            default: Default value if not found

        Returns:
            Cached state or default

        Example:
            >>> state = cache.get('conv_123', layer_id=5, position=100)
            >>> if state is not None:
            ...     # Use cached state
            ...     output = model.layer(state)
        """
        try:
            # Generate cache key
            key = self._make_key(conversation_id, layer_id, position)

            # Get from Redis
            data = self.client.get(key)

            if data is None:
                # Cache miss
                if self.config.enable_stats:
                    self.stats['misses'] += 1
                return default

            # Cache hit
            if self.config.enable_stats:
                self.stats['hits'] += 1
                self.stats['total_bytes_read'] += len(data)

            if self.config.log_cache_hits:
                logger.debug(f"Cache HIT: {key}")

            # Deserialize
            return self._deserialize(data)

        except Exception as e:
            logger.error(f"LMCache get failed: {e}")
            if self.config.enable_stats:
                self.stats['errors'] += 1
            return default

    def delete(
        self,
        conversation_id: str,
        layer_id: Optional[int] = None,
        position: Optional[int] = None,
    ) -> int:
        """
        Delete cached states.

        Args:
            conversation_id: Conversation ID
            layer_id: Specific layer (None = all layers)
            position: Specific position (None = all positions)

        Returns:
            Number of keys deleted

        Example:
            >>> # Delete specific state
            >>> cache.delete('conv_123', layer_id=5, position=100)
            >>>
            >>> # Delete all states for a layer
            >>> cache.delete('conv_123', layer_id=5)
            >>>
            >>> # Delete entire conversation
            >>> cache.delete('conv_123')
        """
        try:
            if layer_id is None:
                # Delete entire conversation
                pattern = f"lmcache:{conversation_id}:*"
            elif position is None:
                # Delete entire layer
                pattern = f"lmcache:{conversation_id}:{layer_id}:*"
            else:
                # Delete specific position
                key = self._make_key(conversation_id, layer_id, position)
                deleted = self.client.delete(key)
                if self.config.enable_stats:
                    self.stats['deletes'] += deleted
                return deleted

            # Scan and delete matching keys
            deleted = 0
            for key in self.client.scan_iter(match=pattern, count=100):
                self.client.delete(key)
                deleted += 1

            if self.config.enable_stats:
                self.stats['deletes'] += deleted

            return deleted

        except Exception as e:
            logger.error(f"LMCache delete failed: {e}")
            if self.config.enable_stats:
                self.stats['errors'] += 1
            return 0

    def exists(
        self,
        conversation_id: str,
        layer_id: int,
        position: int,
    ) -> bool:
        """Check if state is cached."""
        try:
            key = self._make_key(conversation_id, layer_id, position)
            return self.client.exists(key) > 0
        except Exception as e:
            logger.error(f"LMCache exists failed: {e}")
            return False

    # ========================================================================
    # Batch Operations
    # ========================================================================

    def set_batch(
        self,
        conversation_id: str,
        layer_id: int,
        states: Dict[int, Any],  # position -> state
        ttl: Optional[int] = None,
    ) -> int:
        """
        Cache multiple states efficiently using pipelining.

        Args:
            conversation_id: Conversation ID
            layer_id: Layer index
            states: Dict mapping position to state
            ttl: Time-to-live

        Returns:
            Number of states successfully cached

        Example:
            >>> states = {
            ...     100: hidden_state_100,
            ...     101: hidden_state_101,
            ...     102: hidden_state_102,
            ... }
            >>> cache.set_batch('conv_123', layer_id=5, states=states)
        """
        if not self.config.enable_pipelining:
            # Fallback to individual sets
            count = 0
            for pos, state in states.items():
                if self.set(conversation_id, layer_id, pos, state, ttl):
                    count += 1
            return count

        try:
            ttl = ttl or self.config.default_ttl
            pipe = self.client.pipeline()

            for position, state in states.items():
                key = self._make_key(conversation_id, layer_id, position)
                serialized = self._serialize(state)
                pipe.setex(key, ttl, serialized)

            # Execute pipeline
            results = pipe.execute()

            # Count successes
            count = sum(1 for r in results if r)

            if self.config.enable_stats:
                self.stats['sets'] += count

            return count

        except Exception as e:
            logger.error(f"LMCache set_batch failed: {e}")
            if self.config.enable_stats:
                self.stats['errors'] += 1
            return 0

    def get_batch(
        self,
        conversation_id: str,
        layer_id: int,
        positions: List[int],
    ) -> Dict[int, Any]:
        """
        Retrieve multiple states efficiently using pipelining.

        Args:
            conversation_id: Conversation ID
            layer_id: Layer index
            positions: List of positions to retrieve

        Returns:
            Dict mapping position to state (only cached positions)

        Example:
            >>> positions = [100, 101, 102, 103, 104]
            >>> states = cache.get_batch('conv_123', layer_id=5, positions=positions)
            >>> # states = {100: state_100, 102: state_102, ...}  # may be partial
        """
        if not self.config.enable_pipelining:
            # Fallback to individual gets
            return {
                pos: state
                for pos in positions
                if (state := self.get(conversation_id, layer_id, pos)) is not None
            }

        try:
            pipe = self.client.pipeline()
            keys = []

            for position in positions:
                key = self._make_key(conversation_id, layer_id, position)
                keys.append((position, key))
                pipe.get(key)

            # Execute pipeline
            results = pipe.execute()

            # Build result dict
            states = {}
            for (position, key), data in zip(keys, results):
                if data is not None:
                    states[position] = self._deserialize(data)
                    if self.config.enable_stats:
                        self.stats['hits'] += 1
                else:
                    if self.config.enable_stats:
                        self.stats['misses'] += 1

            return states

        except Exception as e:
            logger.error(f"LMCache get_batch failed: {e}")
            if self.config.enable_stats:
                self.stats['errors'] += 1
            return {}

    # ========================================================================
    # Utilities
    # ========================================================================

    def _make_key(
        self,
        conversation_id: str,
        layer_id: int,
        position: int,
    ) -> str:
        """Generate cache key."""
        return f"lmcache:{conversation_id}:{layer_id}:{position}"

    def _serialize(self, state: Any) -> bytes:
        """
        Serialize state to bytes.

        Supports: torch.Tensor, np.ndarray, dict, list, primitives
        """
        # Convert torch tensors to numpy for pickling
        if isinstance(state, torch.Tensor):
            state = state.cpu().numpy()

        # Pickle
        data = pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)

        # Compress
        if self.config.enable_compression:
            data = self._compress(data)

        return data

    def _deserialize(self, data: bytes) -> Any:
        """Deserialize bytes to state."""
        # Decompress
        if self.config.enable_compression:
            data = self._decompress(data)

        # Unpickle
        state = pickle.loads(data)

        # Convert numpy back to torch if needed
        if isinstance(state, np.ndarray):
            state = torch.from_numpy(state)

        return state

    def _compress(self, data: bytes) -> bytes:
        """Compress data."""
        if self.config.compression_algorithm == 'gzip':
            import gzip
            return gzip.compress(data, compresslevel=self.config.compression_level)

        elif self.config.compression_algorithm == 'lz4':
            try:
                import lz4.frame
                return lz4.frame.compress(data)
            except ImportError:
                logger.warning("lz4 not available, falling back to gzip")
                import gzip
                return gzip.compress(data, compresslevel=self.config.compression_level)

        else:  # 'none'
            return data

    def _decompress(self, data: bytes) -> bytes:
        """Decompress data."""
        if self.config.compression_algorithm == 'gzip':
            import gzip
            return gzip.decompress(data)

        elif self.config.compression_algorithm == 'lz4':
            try:
                import lz4.frame
                return lz4.frame.decompress(data)
            except ImportError:
                import gzip
                return gzip.decompress(data)

        else:  # 'none'
            return data

    # ========================================================================
    # Statistics & Monitoring
    # ========================================================================

    def get_stats(self) -> Dict:
        """Get cache statistics."""
        total_requests = self.stats['hits'] + self.stats['misses']
        hit_rate = self.stats['hits'] / total_requests if total_requests > 0 else 0

        return {
            **self.stats,
            'total_requests': total_requests,
            'hit_rate': hit_rate,
            'miss_rate': 1 - hit_rate,
        }

    def reset_stats(self):
        """Reset statistics."""
        self.stats = {
            'hits': 0,
            'misses': 0,
            'sets': 0,
            'deletes': 0,
            'errors': 0,
            'total_bytes_written': 0,
            'total_bytes_read': 0,
        }

    def get_redis_info(self) -> Dict:
        """Get Redis server info."""
        try:
            info = self.client.info()
            return {
                'redis_version': info.get('redis_version'),
                'used_memory_human': info.get('used_memory_human'),
                'total_commands_processed': info.get('total_commands_processed'),
                'keyspace_hits': info.get('keyspace_hits'),
                'keyspace_misses': info.get('keyspace_misses'),
                'evicted_keys': info.get('evicted_keys'),
            }
        except Exception as e:
            logger.error(f"Failed to get Redis info: {e}")
            return {}

    def get_conversation_size(self, conversation_id: str) -> Dict:
        """Get size info for a conversation."""
        try:
            pattern = f"lmcache:{conversation_id}:*"
            keys = list(self.client.scan_iter(match=pattern, count=1000))

            total_size = 0
            for key in keys:
                size = self.client.memory_usage(key)
                if size:
                    total_size += size

            return {
                'num_keys': len(keys),
                'total_bytes': total_size,
                'total_mb': total_size / (1024 ** 2),
            }
        except Exception as e:
            logger.error(f"Failed to get conversation size: {e}")
            return {'num_keys': 0, 'total_bytes': 0, 'total_mb': 0}

    # ========================================================================
    # Cleanup
    # ========================================================================

    def flush_all(self):
        """Flush all cache data (use with caution!)."""
        try:
            self.client.flushdb()
            logger.warning("LMCache flushed all data")
        except Exception as e:
            logger.error(f"Failed to flush cache: {e}")

    def close(self):
        """Close Redis connection."""
        try:
            self.client.close()
            logger.info("LMCache connection closed")
        except Exception as e:
            logger.error(f"Failed to close connection: {e}")

    def __del__(self):
        """Cleanup on deletion."""
        try:
            self.close()
        except:
            pass


# ============================================================================
# Convenience Functions
# ============================================================================

def create_lmcache(
    redis_host: str = 'localhost',
    redis_port: int = 6379,
    **kwargs,
) -> LMCache:
    """
    Create LMCache with simple parameters.

    Example:
        >>> cache = create_lmcache(redis_host='10.0.0.1', redis_port=6380)
    """
    config = LMCacheConfig(redis_host=redis_host, redis_port=redis_port, **kwargs)
    return LMCache(config)


def test_lmcache(cache: Optional[LMCache] = None) -> bool:
    """
    Test LMCache functionality.

    Returns:
        True if all tests pass
    """
    if cache is None:
        cache = create_lmcache()

    print("Testing LMCache...")

    try:
        # Test 1: Basic set/get
        print("  Test 1: Basic set/get")
        test_state = torch.randn(1, 512)
        cache.set('test_conv', 0, 0, test_state)
        retrieved = cache.get('test_conv', 0, 0)
        assert retrieved is not None
        assert torch.allclose(test_state, retrieved)
        print("    ✓ Passed")

        # Test 2: Batch operations
        print("  Test 2: Batch operations")
        states = {i: torch.randn(1, 512) for i in range(10)}
        cache.set_batch('test_conv', 1, states)
        retrieved_batch = cache.get_batch('test_conv', 1, list(range(10)))
        assert len(retrieved_batch) == 10
        print("    ✓ Passed")

        # Test 3: Delete
        print("  Test 3: Delete operations")
        cache.delete('test_conv', 0, 0)
        assert cache.get('test_conv', 0, 0) is None
        print("    ✓ Passed")

        # Test 4: Statistics
        print("  Test 4: Statistics")
        stats = cache.get_stats()
        assert stats['hits'] > 0
        print(f"    ✓ Passed (hit rate: {stats['hit_rate']:.2%})")

        # Cleanup
        cache.delete('test_conv')

        print("✓ All tests passed!")
        return True

    except Exception as e:
        print(f"✗ Test failed: {e}")
        return False
