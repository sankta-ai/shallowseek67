"""
Memory Systems for Agentic Orchestration
========================================= 

Provides multiple memory layers for tool-augmented generation:

1. ConversationMemory: Short-term context (current conversation)
2. ToolExecutionMemory: Tool call history and results
3. LongTermMemory: Persistent storage across sessions (Redis)

Memory Hierarchy:
    Working Memory (current turn)
      ↓
    ConversationMemory (last N turns)
      ↓
    ToolExecutionMemory (tool history)
      ↓
    LongTermMemory (Redis/disk)

Integration with LMCache:
    SLM layers use LMCache (Redis) for context retention during
    strategic reasoning. This module provides the interface.
"""

import torch
from typing import Optional, Dict, List, Any, Tuple
from dataclasses import dataclass, field
from collections import deque
import json
import time
import hashlib
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


# ============================================================================
# Data Structures
# ============================================================================

@dataclass
class Message:
    """A single message in conversation."""
    role: str  # 'system', 'user', 'assistant', 'tool'
    content: str
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            'role': self.role,
            'content': self.content,
            'timestamp': self.timestamp,
            'metadata': self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: Dict):
        return cls(**data)


@dataclass
class ToolCall:
    """Record of a tool execution."""
    tool_name: str
    arguments: Dict[str, Any]
    result: Any
    success: bool
    timestamp: float = field(default_factory=time.time)
    execution_time_seconds: float = 0.0
    cost_usd: float = 0.0
    error: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return {
            'tool_name': self.tool_name,
            'arguments': self.arguments,
            'result': str(self.result) if self.result else None,
            'success': self.success,
            'timestamp': self.timestamp,
            'execution_time_seconds': self.execution_time_seconds,
            'cost_usd': self.cost_usd,
            'error': self.error,
        }
    
    @classmethod
    def from_dict(cls, data: Dict):
        return cls(**data)


@dataclass
class ConversationTurn:
    """A complete turn (user message + assistant response)."""
    turn_id: int
    user_message: Message
    assistant_message: Message
    tool_calls: List[ToolCall] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    
    def to_dict(self) -> Dict:
        return {
            'turn_id': self.turn_id,
            'user_message': self.user_message.to_dict(),
            'assistant_message': self.assistant_message.to_dict(),
            'tool_calls': [tc.to_dict() for tc in self.tool_calls],
            'timestamp': self.timestamp,
        }
    
    @classmethod
    def from_dict(cls, data: Dict):
        return cls(
            turn_id=data['turn_id'],
            user_message=Message.from_dict(data['user_message']),
            assistant_message=Message.from_dict(data['assistant_message']),
            tool_calls=[ToolCall.from_dict(tc) for tc in data.get('tool_calls', [])],
            timestamp=data.get('timestamp', time.time()),
        )


# ============================================================================
# Memory Configuration
# ============================================================================

@dataclass
class MemoryConfig:
    """Configuration for memory systems."""
    
    # Conversation memory
    max_conversation_turns: int = 10
    max_context_tokens: int = 2048
    compress_old_turns: bool = True
    
    # Tool execution memory
    max_tool_history: int = 50
    track_tool_statistics: bool = True
    
    # Long-term memory
    enable_long_term: bool = True
    backend: str = 'redis'  # 'redis', 'disk', 'memory'
    redis_host: str = 'localhost'
    redis_port: int = 6379
    redis_db: int = 0
    redis_ttl_seconds: int = 86400  # 24 hours
    disk_cache_dir: str = '.cache/memory'
    
    # Performance
    enable_compression: bool = True
    compression_algorithm: str = 'gzip'  # 'gzip', 'lz4'
    
    def to_dict(self) -> Dict:
        return {
            'max_conversation_turns': self.max_conversation_turns,
            'max_context_tokens': self.max_context_tokens,
            'compress_old_turns': self.compress_old_turns,
            'max_tool_history': self.max_tool_history,
            'track_tool_statistics': self.track_tool_statistics,
            'enable_long_term': self.enable_long_term,
            'backend': self.backend,
            'redis_host': self.redis_host,
            'redis_port': self.redis_port,
            'redis_db': self.redis_db,
            'redis_ttl_seconds': self.redis_ttl_seconds,
            'disk_cache_dir': self.disk_cache_dir,
            'enable_compression': self.enable_compression,
            'compression_algorithm': self.compression_algorithm,
        }


# ============================================================================
# ConversationMemory - Short-term context
# ============================================================================

class ConversationMemory:
    """
    Short-term conversation memory.
    
    Maintains recent conversation history with automatic truncation
    and optional compression of old turns.
    """
    
    def __init__(
        self,
        max_turns: int = 10,
        max_tokens: int = 2048,
        compress_old: bool = True,
        tokenizer = None,
    ):
        """
        Args:
            max_turns: Maximum conversation turns to keep
            max_tokens: Maximum context tokens
            compress_old: Compress old turns to summaries
            tokenizer: Tokenizer for token counting
        """
        self.max_turns = max_turns
        self.max_tokens = max_tokens
        self.compress_old = compress_old
        self.tokenizer = tokenizer
        
        # Storage
        self.turns: deque[ConversationTurn] = deque(maxlen=max_turns)
        self.current_turn_id = 0
        
        # System message (always included)
        self.system_message: Optional[Message] = None
    
    def set_system_message(self, content: str):
        """Set system message (preserved across turns)."""
        self.system_message = Message(
            role='system',
            content=content,
        )
    
    def add_turn(
        self,
        user_message: str,
        assistant_message: str,
        tool_calls: Optional[List[Dict]] = None,
    ):
        """
        Add a conversation turn.
        
        Args:
            user_message: User's message
            assistant_message: Assistant's response
            tool_calls: Optional tool execution records
        
        Example:
            >>> memory.add_turn(
            ...     user_message="What is 15 * 23?",
            ...     assistant_message="The answer is 345.",
            ...     tool_calls=[{'tool_name': 'calculator', 'result': '345'}],
            ... )
        """
        # Create turn
        turn = ConversationTurn(
            turn_id=self.current_turn_id,
            user_message=Message(role='user', content=user_message),
            assistant_message=Message(role='assistant', content=assistant_message),
            tool_calls=[ToolCall(**tc) if isinstance(tc, dict) else tc for tc in (tool_calls or [])],
        )
        
        self.turns.append(turn)
        self.current_turn_id += 1
        
        # Check if we need to compress
        if self.compress_old and len(self.turns) == self.max_turns:
            self._compress_oldest_turn()
    
    def get_context(
        self,
        include_system: bool = True,
        format: str = 'text',
    ) -> str:
        """
        Get conversation context as text.
        
        Args:
            include_system: Include system message
            format: 'text' or 'chatml'
        
        Returns:
            Formatted conversation context
        
        Example:
            >>> context = memory.get_context(format='chatml')
            >>> print(context)
        """
        messages = []
        
        # Add system message
        if include_system and self.system_message:
            messages.append(self.system_message)
        
        # Add turns
        for turn in self.turns:
            messages.append(turn.user_message)
            
            # Add tool calls if any
            for tool_call in turn.tool_calls:
                messages.append(Message(
                    role='tool',
                    content=f"Tool: {tool_call.tool_name}\nResult: {tool_call.result}",
                    metadata={'tool_call': tool_call.to_dict()},
                ))
            
            messages.append(turn.assistant_message)
        
        # Format
        if format == 'text':
            return self._format_text(messages)
        elif format == 'chatml':
            return self._format_chatml(messages)
        else:
            raise ValueError(f"Unknown format: {format}")
    
    def _format_text(self, messages: List[Message]) -> str:
        """Format as plain text."""
        lines = []
        for msg in messages:
            if msg.role == 'system':
                lines.append(f"System: {msg.content}")
            elif msg.role == 'user':
                lines.append(f"\nUser: {msg.content}")
            elif msg.role == 'assistant':
                lines.append(f"Assistant: {msg.content}")
            elif msg.role == 'tool':
                lines.append(f"[{msg.content}]")
        return '\n'.join(lines)
    
    def _format_chatml(self, messages: List[Message]) -> str:
        """Format as ChatML."""
        lines = []
        for msg in messages:
            lines.append(f"<|{msg.role}|>")
            lines.append(msg.content)
            lines.append(f"<|end|>")
        return '\n'.join(lines)
    
    def get_recent_turns(self, n: int = 3) -> List[ConversationTurn]:
        """Get N most recent turns."""
        return list(self.turns)[-n:]
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        if self.tokenizer:
            return len(self.tokenizer.encode(text))
        else:
            # Rough estimate: ~4 chars per token
            return len(text) // 4
    
    def _compress_oldest_turn(self):
        """Compress oldest turn to summary."""
        if not self.turns:
            return
        
        # Get oldest turn
        oldest = self.turns[0]
        
        # Create summary
        summary = f"[Summarized] User asked about {oldest.user_message.content[:50]}... "
        summary += f"Assistant responded with {oldest.assistant_message.content[:50]}..."
        
        # Replace content
        oldest.user_message.content = summary
        oldest.assistant_message.content = "[Compressed]"
        oldest.tool_calls = []  # Remove tool calls
    
    def clear(self):
        """Clear all turns."""
        self.turns.clear()
        self.current_turn_id = 0
    
    def to_dict(self) -> Dict:
        """Export to dictionary."""
        return {
            'max_turns': self.max_turns,
            'max_tokens': self.max_tokens,
            'compress_old': self.compress_old,
            'current_turn_id': self.current_turn_id,
            'system_message': self.system_message.to_dict() if self.system_message else None,
            'turns': [turn.to_dict() for turn in self.turns],
        }
    
    def from_dict(self, data: Dict):
        """Load from dictionary."""
        self.max_turns = data.get('max_turns', 10)
        self.max_tokens = data.get('max_tokens', 2048)
        self.compress_old = data.get('compress_old', True)
        self.current_turn_id = data.get('current_turn_id', 0)
        
        if data.get('system_message'):
            self.system_message = Message.from_dict(data['system_message'])
        
        self.turns = deque(
            [ConversationTurn.from_dict(t) for t in data.get('turns', [])],
            maxlen=self.max_turns,
        )


# ============================================================================
# ToolExecutionMemory - Tool call history
# ============================================================================

class ToolExecutionMemory:
    """
    Memory for tool execution history.
    
    Tracks all tool calls with results, timing, and cost information.
    """
    
    def __init__(
        self,
        max_history: int = 50,
        track_statistics: bool = True,
    ):
        """
        Args:
            max_history: Maximum tool calls to remember
            track_statistics: Track per-tool statistics
        """
        self.max_history = max_history
        self.track_statistics = track_statistics
        
        # Storage
        self.history: deque[ToolCall] = deque(maxlen=max_history)
        
        # Statistics
        self.tool_stats: Dict[str, Dict] = {}  # tool_name -> stats
    
    def add_call(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        result: Any,
        success: bool,
        execution_time: float = 0.0,
        cost: float = 0.0,
        error: Optional[str] = None,
    ):
        """
        Record a tool call.
        
        Args:
            tool_name: Name of tool
            arguments: Tool arguments
            result: Tool result
            success: Whether execution succeeded
            execution_time: Execution time in seconds
            cost: Cost in USD
            error: Error message if failed
        """
        # Create record
        call = ToolCall(
            tool_name=tool_name,
            arguments=arguments,
            result=result,
            success=success,
            execution_time_seconds=execution_time,
            cost_usd=cost,
            error=error,
        )
        
        self.history.append(call)
        
        # Update statistics
        if self.track_statistics:
            self._update_statistics(call)
    
    def _update_statistics(self, call: ToolCall):
        """Update per-tool statistics."""
        tool_name = call.tool_name
        
        if tool_name not in self.tool_stats:
            self.tool_stats[tool_name] = {
                'total_calls': 0,
                'successful_calls': 0,
                'total_time': 0.0,
                'total_cost': 0.0,
            }
        
        stats = self.tool_stats[tool_name]
        stats['total_calls'] += 1
        if call.success:
            stats['successful_calls'] += 1
        stats['total_time'] += call.execution_time_seconds
        stats['total_cost'] += call.cost_usd
    
    def get_recent_calls(
        self,
        tool_name: Optional[str] = None,
        limit: int = 10,
    ) -> List[ToolCall]:
        """
        Get recent tool calls.
        
        Args:
            tool_name: Filter by tool name
            limit: Maximum number to return
        
        Returns:
            List of recent tool calls
        """
        calls = list(self.history)
        
        if tool_name:
            calls = [c for c in calls if c.tool_name == tool_name]
        
        return calls[-limit:]
    
    def get_statistics(self, tool_name: Optional[str] = None) -> Dict:
        """
        Get statistics.
        
        Args:
            tool_name: Specific tool or all tools
        
        Returns:
            Statistics dictionary
        """
        if tool_name:
            return self.tool_stats.get(tool_name, {})
        return self.tool_stats
    
    def clear(self):
        """Clear history and statistics."""
        self.history.clear()
        self.tool_stats.clear()
    
    def to_dict(self) -> Dict:
        """Export to dictionary."""
        return {
            'max_history': self.max_history,
            'track_statistics': self.track_statistics,
            'history': [call.to_dict() for call in self.history],
            'tool_stats': self.tool_stats,
        }


# ============================================================================
# LongTermMemory - Persistent storage (Redis/Disk)
# ============================================================================

class LongTermMemory:
    """
    Long-term persistent memory.
    
    Stores conversation summaries, learned preferences, and important
    context across sessions. Backends: Redis (preferred), disk, or in-memory.
    """
    
    def __init__(self, config: Optional[MemoryConfig] = None):
        """
        Args:
            config: Memory configuration
        """
        self.config = config or MemoryConfig()
        
        # Initialize backend
        self.backend = self._init_backend()
        
        logger.info(f"LongTermMemory initialized with backend: {self.config.backend}")
    
    def _init_backend(self):
        """Initialize storage backend."""
        if self.config.backend == 'redis':
            return self._init_redis()
        elif self.config.backend == 'disk':
            return self._init_disk()
        else:  # memory
            return self._init_memory()
    
    def _init_redis(self):
        """Initialize Redis backend."""
        try:
            import redis
            client = redis.Redis(
                host=self.config.redis_host,
                port=self.config.redis_port,
                db=self.config.redis_db,
                decode_responses=False,  # We'll handle encoding
            )
            client.ping()
            logger.info("Redis connection successful")
            return {'type': 'redis', 'client': client}
        except Exception as e:
            logger.warning(f"Redis connection failed: {e}, falling back to disk")
            return self._init_disk()
    
    def _init_disk(self):
        """Initialize disk backend."""
        cache_dir = Path(self.config.disk_cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Disk cache initialized at {cache_dir}")
        return {'type': 'disk', 'cache_dir': cache_dir}
    
    def _init_memory(self):
        """Initialize in-memory backend (no persistence)."""
        logger.info("In-memory backend initialized (no persistence)")
        return {'type': 'memory', 'store': {}}
    
    # ========================================================================
    # Core Operations
    # ========================================================================
    
    def store(
        self,
        key: str,
        value: Any,
        ttl: Optional[int] = None,
        namespace: str = 'default',
    ):
        """
        Store value in long-term memory.
        
        Args:
            key: Storage key
            value: Value to store (will be JSON serialized)
            ttl: Time-to-live in seconds (None = use default)
            namespace: Namespace for key organization
        
        Example:
            >>> memory.store(
            ...     key='user_preferences',
            ...     value={'theme': 'dark', 'lang': 'en'},
            ...     namespace='user_123',
            ... )
        """
        full_key = f"{namespace}:{key}"
        ttl = ttl or self.config.redis_ttl_seconds
        
        # Serialize value
        serialized = self._serialize(value)
        
        # Store based on backend
        if self.backend['type'] == 'redis':
            self.backend['client'].setex(full_key, ttl, serialized)
        
        elif self.backend['type'] == 'disk':
            cache_file = self.backend['cache_dir'] / f"{self._hash_key(full_key)}.json"
            with open(cache_file, 'wb') as f:
                f.write(serialized)
        
        else:  # memory
            self.backend['store'][full_key] = serialized
    
    def retrieve(
        self,
        key: str,
        namespace: str = 'default',
        default: Any = None,
    ) -> Any:
        """
        Retrieve value from long-term memory.
        
        Args:
            key: Storage key
            namespace: Namespace
            default: Default value if not found
        
        Returns:
            Stored value or default
        """
        full_key = f"{namespace}:{key}"
        
        # Retrieve based on backend
        if self.backend['type'] == 'redis':
            data = self.backend['client'].get(full_key)
        
        elif self.backend['type'] == 'disk':
            cache_file = self.backend['cache_dir'] / f"{self._hash_key(full_key)}.json"
            if cache_file.exists():
                with open(cache_file, 'rb') as f:
                    data = f.read()
            else:
                data = None
        
        else:  # memory
            data = self.backend['store'].get(full_key)
        
        # Deserialize
        if data:
            return self._deserialize(data)
        return default
    
    def delete(self, key: str, namespace: str = 'default'):
        """Delete key from memory."""
        full_key = f"{namespace}:{key}"
        
        if self.backend['type'] == 'redis':
            self.backend['client'].delete(full_key)
        
        elif self.backend['type'] == 'disk':
            cache_file = self.backend['cache_dir'] / f"{self._hash_key(full_key)}.json"
            if cache_file.exists():
                cache_file.unlink()
        
        else:  # memory
            self.backend['store'].pop(full_key, None)
    
    def exists(self, key: str, namespace: str = 'default') -> bool:
        """Check if key exists."""
        full_key = f"{namespace}:{key}"
        
        if self.backend['type'] == 'redis':
            return self.backend['client'].exists(full_key) > 0
        
        elif self.backend['type'] == 'disk':
            cache_file = self.backend['cache_dir'] / f"{self._hash_key(full_key)}.json"
            return cache_file.exists()
        
        else:  # memory
            return full_key in self.backend['store']
    
    def clear_namespace(self, namespace: str):
        """Clear all keys in namespace."""
        if self.backend['type'] == 'redis':
            pattern = f"{namespace}:*"
            keys = self.backend['client'].keys(pattern)
            if keys:
                self.backend['client'].delete(*keys)
        
        elif self.backend['type'] == 'disk':
            # Scan directory for matching files
            for cache_file in self.backend['cache_dir'].glob("*.json"):
                # Would need to store metadata to check namespace
                # For now, just pass
                pass
        
        else:  # memory
            keys_to_delete = [k for k in self.backend['store'].keys() if k.startswith(f"{namespace}:")]
            for key in keys_to_delete:
                del self.backend['store'][key]
    
    # ========================================================================
    # Conversation-Specific Methods
    # ========================================================================
    
    def save_conversation(
        self,
        conversation_id: str,
        conversation_memory: ConversationMemory,
    ):
        """
        Save conversation to long-term storage.
        
        Args:
            conversation_id: Conversation identifier
            conversation_memory: ConversationMemory to save
        """
        self.store(
            key=f"conversation:{conversation_id}",
            value=conversation_memory.to_dict(),
            namespace='conversations',
        )
    
    def load_conversation(
        self,
        conversation_id: str,
    ) -> Optional[Dict]:
        """
        Load conversation from long-term storage.
        
        Args:
            conversation_id: Conversation identifier
        
        Returns:
            Conversation data or None
        """
        return self.retrieve(
            key=f"conversation:{conversation_id}",
            namespace='conversations',
        )
    
    # ========================================================================
    # Utilities
    # ========================================================================
    
    def _serialize(self, value: Any) -> bytes:
        """Serialize value to bytes."""
        json_str = json.dumps(value, default=str)
        data = json_str.encode('utf-8')
        
        # Optional compression
        if self.config.enable_compression:
            if self.config.compression_algorithm == 'gzip':
                import gzip
                data = gzip.compress(data)
            elif self.config.compression_algorithm == 'lz4':
                try:
                    import lz4.frame
                    data = lz4.frame.compress(data)
                except ImportError:
                    logger.warning("lz4 not available, using gzip")
                    import gzip
                    data = gzip.compress(data)
        
        return data
    
    def _deserialize(self, data: bytes) -> Any:
        """Deserialize bytes to value."""
        # Decompress if needed
        if self.config.enable_compression:
            if self.config.compression_algorithm == 'gzip':
                import gzip
                data = gzip.decompress(data)
            elif self.config.compression_algorithm == 'lz4':
                try:
                    import lz4.frame
                    data = lz4.frame.decompress(data)
                except ImportError:
                    import gzip
                    data = gzip.decompress(data)
        
        json_str = data.decode('utf-8')
        return json.loads(json_str)
    
    def _hash_key(self, key: str) -> str:
        """Hash key for filename."""
        return hashlib.md5(key.encode()).hexdigest()
