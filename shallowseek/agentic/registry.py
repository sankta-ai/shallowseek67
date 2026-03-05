"""
Tool Registry - Central Management for All Tools
=================================================

Provides registration, discovery, and lifecycle management for tools.

Features:
- Dynamic tool registration
- Category-based organization
- Tool versioning and dependencies
- Automatic schema validation
- Tool discovery and introspection
"""

import torch
from typing import Optional, Dict, List, Any, Type, Callable
from dataclasses import dataclass
from abc import ABC, abstractmethod
from enum import Enum
import logging
import inspect

logger = logging.getLogger(__name__)


# ============================================================================
# Base Classes
# ============================================================================

class ToolCategory(Enum):
    """Tool categories."""
    COMPUTATION = "computation"
    INFORMATION = "information"
    DATA = "data"
    MEDIA = "media"
    DEVELOPMENT = "development"
    PRODUCTIVITY = "productivity"
    ANALYSIS = "analysis"
    SPECIALIZED = "specialized"


@dataclass
class ToolResult:
    """Result from tool execution."""
    success: bool
    output: Any
    error: Optional[str] = None
    tool_name: str = ""
    execution_time_seconds: float = 0.0
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class ToolError(Exception):
    """Base exception for tool errors."""
    pass


class BaseTool(ABC):
    """
    Base class for all tools.
    
    All tools must inherit from this and implement execute().
    """
    
    def __init__(self):
        self.name: str = self.__class__.__name__.lower()
        self.description: str = self.__doc__ or "No description"
        self.category: ToolCategory = ToolCategory.SPECIALIZED
        self.version: str = "1.0.0"
        self.required_args: List[str] = []
        self.optional_args: List[str] = []
        self.return_type: Type = Any
        
        # Statistics
        self.call_count = 0
        self.success_count = 0
        self.total_time = 0.0
    
    @abstractmethod
    def execute(self, **kwargs) -> ToolResult:
        """
        Execute the tool.
        
        Args:
            **kwargs: Tool-specific arguments
        
        Returns:
            ToolResult with output or error
        """
        raise NotImplementedError
    
    def get_required_arguments(self) -> List[str]:
        """Get list of required argument names."""
        return self.required_args
    
    def get_optional_arguments(self) -> List[str]:
        """Get list of optional argument names."""
        return self.optional_args
    
    def get_argument_schema(self) -> Dict[str, Type]:
        """
        Get argument schema for validation.
        
        Returns:
            Dict mapping argument names to types
        """
        # Extract from execute() signature
        sig = inspect.signature(self.execute)
        schema = {}
        
        for param_name, param in sig.parameters.items():
            if param_name == 'kwargs':
                continue
            
            if param.annotation != inspect.Parameter.empty:
                schema[param_name] = param.annotation
            else:
                schema[param_name] = Any
        
        return schema
    
    def validate_arguments(self, **kwargs) -> Tuple[bool, Optional[str]]:
        """
        Validate arguments before execution.
        
        Args:
            **kwargs: Arguments to validate
        
        Returns:
            (is_valid, error_message)
        """
        # Check required arguments
        for arg in self.required_args:
            if arg not in kwargs:
                return False, f"Missing required argument: {arg}"
        
        # Type validation
        schema = self.get_argument_schema()
        for arg, value in kwargs.items():
            if arg in schema:
                expected_type = schema[arg]
                if expected_type != Any and not isinstance(value, expected_type):
                    return False, f"Argument '{arg}' must be {expected_type.__name__}, got {type(value).__name__}"
        
        return True, None
    
    def to_dict(self) -> Dict:
        """Export tool info as dictionary."""
        return {
            'name': self.name,
            'description': self.description,
            'category': self.category.value if isinstance(self.category, ToolCategory) else str(self.category),
            'version': self.version,
            'required_args': self.required_args,
            'optional_args': self.optional_args,
            'call_count': self.call_count,
            'success_count': self.success_count,
            'success_rate': self.success_count / self.call_count if self.call_count > 0 else 0,
            'avg_time_seconds': self.total_time / self.call_count if self.call_count > 0 else 0,
        }


# ============================================================================
# Tool Registry
# ============================================================================

class ToolRegistry:
    """
    Central registry for all available tools.
    
    Singleton pattern - use get_instance() to access.
    """
    
    _instance = None
    
    def __init__(self):
        """Initialize empty registry."""
        self._tools: Dict[str, BaseTool] = {}
        self._categories: Dict[ToolCategory, List[str]] = {
            cat: [] for cat in ToolCategory
        }
        self._aliases: Dict[str, str] = {}  # alias -> tool_name
        
        logger.info("ToolRegistry initialized")
    
    @classmethod
    def get_instance(cls) -> 'ToolRegistry':
        """Get global registry instance (singleton)."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    @classmethod
    def reset_instance(cls):
        """Reset global instance (for testing)."""
        cls._instance = None
    
    # ========================================================================
    # Registration
    # ========================================================================
    
    def register(
        self,
        tool: BaseTool,
        name: Optional[str] = None,
        aliases: Optional[List[str]] = None,
        override: bool = False,
    ):
        """
        Register a tool.
        
        Args:
            tool: Tool instance
            name: Custom name (default: tool.name)
            aliases: Alternative names
            override: Allow overriding existing tool
        
        Example:
            >>> registry = ToolRegistry.get_instance()
            >>> registry.register(
            ...     Calculator(),
            ...     aliases=['calc', 'math']
            ... )
        """
        tool_name = name or tool.name
        
        # Check for conflicts
        if tool_name in self._tools and not override:
            raise ValueError(f"Tool '{tool_name}' already registered. Use override=True to replace.")
        
        # Register tool
        self._tools[tool_name] = tool
        
        # Update category index
        if tool.category in self._categories:
            if tool_name not in self._categories[tool.category]:
                self._categories[tool.category].append(tool_name)
        
        # Register aliases
        if aliases:
            for alias in aliases:
                if alias in self._aliases and not override:
                    logger.warning(f"Alias '{alias}' already exists, skipping")
                else:
                    self._aliases[alias] = tool_name
        
        logger.info(f"Registered tool: {tool_name} (category: {tool.category.value if isinstance(tool.category, ToolCategory) else tool.category})")
    
    def unregister(self, name: str):
        """
        Unregister a tool.
        
        Args:
            name: Tool name
        """
        if name not in self._tools:
            raise ValueError(f"Tool '{name}' not registered")
        
        tool = self._tools[name]
        
        # Remove from category index
        if tool.category in self._categories:
            self._categories[tool.category] = [
                t for t in self._categories[tool.category] if t != name
            ]
        
        # Remove aliases
        self._aliases = {
            k: v for k, v in self._aliases.items() if v != name
        }
        
        # Remove tool
        del self._tools[name]
        
        logger.info(f"Unregistered tool: {name}")
    
    # ========================================================================
    # Discovery
    # ========================================================================
    
    def get_tool(self, name: str) -> Optional[BaseTool]:
        """
        Get tool by name or alias.
        
        Args:
            name: Tool name or alias
        
        Returns:
            Tool instance or None
        """
        # Check direct name
        if name in self._tools:
            return self._tools[name]
        
        # Check aliases
        if name in self._aliases:
            return self._tools[self._aliases[name]]
        
        return None
    
    def has_tool(self, name: str) -> bool:
        """Check if tool exists."""
        return name in self._tools or name in self._aliases
    
    def list_tools(
        self,
        category: Optional[ToolCategory] = None,
        pattern: Optional[str] = None,
    ) -> List[str]:
        """
        List available tools.
        
        Args:
            category: Filter by category
            pattern: Filter by name pattern (substring match)
        
        Returns:
            List of tool names
        
        Example:
            >>> registry.list_tools(category=ToolCategory.COMPUTATION)
            ['calculator', 'code_exec', 'symbolic_math']
        """
        if category:
            tools = self._categories.get(category, [])
        else:
            tools = list(self._tools.keys())
        
        if pattern:
            tools = [t for t in tools if pattern.lower() in t.lower()]
        
        return sorted(tools)
    
    def get_categories(self) -> Dict[ToolCategory, int]:
        """
        Get tool count per category.
        
        Returns:
            Dict mapping category to count
        """
        return {
            cat: len(tools)
            for cat, tools in self._categories.items()
        }
    
    def search_tools(
        self,
        query: str,
        search_in: List[str] = ['name', 'description'],
    ) -> List[str]:
        """
        Search tools by query.
        
        Args:
            query: Search query
            search_in: Fields to search ('name', 'description', 'category')
        
        Returns:
            List of matching tool names
        
        Example:
            >>> registry.search_tools("calculate")
            ['calculator', 'symbolic_math']
        """
        query_lower = query.lower()
        matches = []
        
        for name, tool in self._tools.items():
            # Search name
            if 'name' in search_in and query_lower in name.lower():
                matches.append(name)
                continue
            
            # Search description
            if 'description' in search_in and query_lower in tool.description.lower():
                matches.append(name)
                continue
            
            # Search category
            if 'category' in search_in:
                cat_name = tool.category.value if isinstance(tool.category, ToolCategory) else str(tool.category)
                if query_lower in cat_name.lower():
                    matches.append(name)
        
        return sorted(matches)
    
    # ========================================================================
    # Introspection
    # ========================================================================
    
    def get_tool_info(self, name: str) -> Optional[Dict]:
        """
        Get detailed info about a tool.
        
        Args:
            name: Tool name
        
        Returns:
            Tool info dict or None
        """
        tool = self.get_tool(name)
        if not tool:
            return None
        
        return tool.to_dict()
    
    def get_all_tools_info(self) -> Dict[str, Dict]:
        """Get info for all registered tools."""
        return {
            name: tool.to_dict()
            for name, tool in self._tools.items()
        }
    
    def print_registry_summary(self):
        """Print human-readable registry summary."""
        print("=" * 60)
        print("Tool Registry Summary")
        print("=" * 60)
        
        print(f"\nTotal Tools: {len(self._tools)}")
        print(f"Total Aliases: {len(self._aliases)}")
        
        print("\nTools by Category:")
        for category, count in self.get_categories().items():
            print(f"  {category.value:15s} : {count:2d} tools")
        
        print("\nRegistered Tools:")
        for category in ToolCategory:
            tools = self.list_tools(category=category)
            if tools:
                print(f"\n  [{category.value}]")
                for tool_name in tools:
                    tool = self.get_tool(tool_name)
                    desc = tool.description.split('\n')[0][:60]
                    print(f"    • {tool_name:20s} - {desc}")
        
        if self._aliases:
            print("\nAliases:")
            for alias, tool_name in self._aliases.items():
                print(f"  {alias:15s} -> {tool_name}")
        
        print("=" * 60)
    
    # ========================================================================
    # Statistics
    # ========================================================================
    
    def get_statistics(self) -> Dict:
        """Get usage statistics across all tools."""
        total_calls = sum(tool.call_count for tool in self._tools.values())
        total_successes = sum(tool.success_count for tool in self._tools.values())
        
        return {
            'total_tools': len(self._tools),
            'total_calls': total_calls,
            'total_successes': total_successes,
            'overall_success_rate': total_successes / total_calls if total_calls > 0 else 0,
            'tools_by_category': self.get_categories(),
            'most_used_tools': self._get_top_tools(by='call_count', limit=5),
            'highest_success_rate': self._get_top_tools(by='success_rate', limit=5),
        }
    
    def _get_top_tools(self, by: str, limit: int = 5) -> List[Dict]:
        """Get top tools by metric."""
        tools_with_metric = []
        
        for name, tool in self._tools.items():
            if by == 'call_count':
                metric = tool.call_count
            elif by == 'success_rate':
                metric = tool.success_count / tool.call_count if tool.call_count > 0 else 0
            else:
                metric = 0
            
            tools_with_metric.append({
                'name': name,
                'metric': metric,
            })
        
        # Sort and limit
        tools_with_metric.sort(key=lambda x: x['metric'], reverse=True)
        return tools_with_metric[:limit]
    
    def reset_statistics(self):
        """Reset statistics for all tools."""
        for tool in self._tools.values():
            tool.call_count = 0
            tool.success_count = 0
            tool.total_time = 0.0
    
    # ========================================================================
    # Bulk Operations
    # ========================================================================
    
    def register_module(self, module):
        """
        Register all tools from a module.
        
        Args:
            module: Python module containing tool classes
        
        Example:
            >>> from shallowseek.agentic import tools
            >>> registry.register_module(tools)
        """
        import inspect
        
        # Find all BaseTool subclasses in module
        for name, obj in inspect.getmembers(module):
            if inspect.isclass(obj) and issubclass(obj, BaseTool) and obj != BaseTool:
                try:
                    instance = obj()
                    self.register(instance)
                except Exception as e:
                    logger.warning(f"Failed to register {name}: {e}")
    
    def export_schema(self, format: str = 'json') -> str:
        """
        Export tool schemas for LLM consumption.
        
        Args:
            format: Export format ('json', 'openapi', 'markdown')
        
        Returns:
            Formatted schema string
        """
        if format == 'json':
            import json
            schema = {
                'tools': {}
            }
            
            for name, tool in self._tools.items():
                schema['tools'][name] = {
                    'description': tool.description,
                    'category': tool.category.value if isinstance(tool.category, ToolCategory) else str(tool.category),
                    'required_args': tool.required_args,
                    'optional_args': tool.optional_args,
                    'arg_schema': {
                        k: v.__name__ if hasattr(v, '__name__') else str(v)
                        for k, v in tool.get_argument_schema().items()
                    },
                }
            
            return json.dumps(schema, indent=2)
        
        elif format == 'markdown':
            lines = ["# Tool Reference\n"]
            
            for category in ToolCategory:
                tools = self.list_tools(category=category)
                if tools:
                    lines.append(f"## {category.value.title()}\n")
                    
                    for tool_name in tools:
                        tool = self.get_tool(tool_name)
                        lines.append(f"### `{tool_name}`\n")
                        lines.append(f"{tool.description}\n")
                        
                        if tool.required_args:
                            lines.append(f"**Required Arguments:**")
                            for arg in tool.required_args:
                                lines.append(f"- `{arg}`")
                        
                        if tool.optional_args:
                            lines.append(f"\n**Optional Arguments:**")
                            for arg in tool.optional_args:
                                lines.append(f"- `{arg}`")
                        
                        lines.append("")
            
            return "\n".join(lines)
        
        else:
            raise ValueError(f"Unsupported format: {format}")


# ============================================================================
# Convenience Functions
# ============================================================================

def register_tool(
    name: Optional[str] = None,
    category: ToolCategory = ToolCategory.SPECIALIZED,
    aliases: Optional[List[str]] = None,
):
    """
    Decorator for registering tools.
    
    Example:
        >>> @register_tool(
        ...     name="my_calc",
        ...     category=ToolCategory.COMPUTATION,
        ...     aliases=['calc'],
        ... )
        >>> class MyCalculator(BaseTool):
        ...     def execute(self, expr: str) -> ToolResult:
        ...         result = eval(expr)
        ...         return ToolResult(success=True, output=str(result))
    """
    def decorator(cls):
        # Instantiate and register
        instance = cls()
        if name:
            instance.name = name
        instance.category = category
        
        registry = ToolRegistry.get_instance()
        registry.register(instance, aliases=aliases)
        
        return cls
    
    return decorator


def get_tool(name: str) -> Optional[BaseTool]:
    """
    Get tool from global registry.
    
    Args:
        name: Tool name or alias
    
    Returns:
        Tool instance or None
    
    Example:
        >>> calc = get_tool('calculator')
        >>> result = calc.execute(expr='15 * 23')
    """
    registry = ToolRegistry.get_instance()
    return registry.get_tool(name)
