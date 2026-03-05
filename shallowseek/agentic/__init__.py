"""
ShallowSeek Agentic Orchestration
==================================

ToolOrchestra - Intelligent tool selection and execution coordination.

This module implements the agentic layer that sits on top of ShallowSeek's
cognitive hierarchy, enabling the model to:

1. **Tool Selection**: Choose appropriate tools based on task analysis
2. **Execution Planning**: Plan multi-step tool executions
3. **State Management**: Maintain conversation and tool execution context
4. **Error Recovery**: Handle tool failures gracefully
5. **Memory Integration**: Long-term storage via LMCache

Key Components:
- ToolOrchestra: Main orchestration controller
- Tool Registry: Available tool interfaces (36 tools)
- Memory Systems: Short-term (LMCache) and long-term storage
- Planning Module: Multi-step task decomposition
- Safety Validators: Tool use verification

Quick Start:
    >>> from shallowseek.agentic import ToolOrchestra
    >>>
    >>> # Create orchestra
    >>> orchestra = ToolOrchestra(
    ...     model=shallowseek_model,
    ...     available_tools=['calculator', 'search', 'code_exec'],
    ... )
    >>>
    >>> # Execute task
    >>> result = orchestra.execute(
    ...     prompt="What is 15 * 23 and what's the weather in Jakarta?",
    ...     max_steps=10,
    ... )
    >>> print(result['final_answer'])

Architecture:
    User Query
      ↓
    Task Analysis (HRM)
      ↓
    Tool Selection (SLM)
      ↓
    ┌─────────────────────────────────┐
    │  ToolOrchestra                  │
    │  ┌───────┬────────┬──────────┐  │
    │  │Search │Calc    │Code Exec │  │
    │  └───────┴────────┴──────────┘  │
    └─────────────────────────────────┘
      ↓
    Result Synthesis (SLM)
      ↓
    Final Answer

Tool Categories (36 total):
    • Computation: calculator, code_exec, symbolic_math
    • Information: search, browse, wikipedia, arxiv
    • Data: csv_analyzer, json_parser, sql_query
    • Media: image_gen, audio_transcribe, video_analyze
    • Development: git_ops, docker_run, api_request
    • Productivity: email, calendar, file_ops, clipboard
    • Analysis: sentiment, summarize, translate, ocr
    • Specialized: weather, stock_quote, currency_convert
    • (+ 12 more custom tools)

Design Philosophy:
    "Tools are extensions of cognition, not replacements"

    ShallowSeek's agentic layer uses the cognitive hierarchy:
    - RCL: Tool routing decisions (fast)
    - SLM: Tool orchestration (strategic)
    - HRM: Complex multi-tool planning (deep reasoning)
"""

# ============================================================================
# Version Information
# ============================================================================

__version__ = '0.1.0'
__author__ = 'ShallowSeek Team'
__all__ = [
    # ========================================================================
    # Main Orchestration
    # ========================================================================
    'ToolOrchestra',
    'OrchestraConfig',
    'ExecutionResult',
    'TaskPlan',

    # ========================================================================
    # Tool Management
    # ========================================================================
    'ToolRegistry',
    'BaseTool',
    'ToolResult',
    'ToolError',
    'register_tool',
    'get_tool',

    # ========================================================================
    # Memory Systems
    # ========================================================================
    'ConversationMemory',
    'ToolExecutionMemory',
    'LongTermMemory',
    'MemoryConfig',

    # ========================================================================
    # Planning
    # ========================================================================
    'TaskPlanner',
    'PlanningStrategy',
    'PlanStep',
    'validate_plan',

    # ========================================================================
    # Safety & Validation
    # ========================================================================
    'ToolValidator',
    'ExecutionSandbox',
    'RateLimiter',
    'CostEstimator',

    # ========================================================================
    # Core Tools (High Priority)
    # ========================================================================
    'Calculator',
    'WebSearch',
    'CodeExecutor',
    'FileOperations',
    'DataAnalyzer',

    # ========================================================================
    # Utilities
    # ========================================================================
    'parse_tool_call',
    'format_tool_result',
    'estimate_tool_cost',
    'get_available_tools',
]


# ============================================================================
# Imports
# ============================================================================

import torch
import torch.nn as nn
from typing import Optional, Dict, List, Any, Tuple, Callable, Literal
from dataclasses import dataclass
from enum import Enum
import json
import time
from pathlib import Path

# Main orchestration
from .tool_orchestra import (
    ToolOrchestra,
    OrchestraConfig,
    ExecutionResult,
    TaskPlan,
)

# Tool registry
from .registry import (
    ToolRegistry,
    BaseTool,
    ToolResult,
    ToolError,
    register_tool,
    get_tool,
)

# Memory systems
from .memory import (
    ConversationMemory,
    ToolExecutionMemory,
    LongTermMemory,
    MemoryConfig,
)

# Planning
from .planning import (
    TaskPlanner,
    PlanningStrategy,
    PlanStep,
    validate_plan,
)

# Safety
from .safety import (
    ToolValidator,
    ExecutionSandbox,
    RateLimiter,
    CostEstimator,
)

# Core tools
from .tools.calculator import Calculator
from .tools.search import WebSearch
from .tools.code_exec import CodeExecutor
from .tools.file_ops import FileOperations
from .tools.data_analyzer import DataAnalyzer


# ============================================================================
# Enums and Data Classes
# ============================================================================

class ToolCategory(Enum):
    """Tool categories for organization."""
    COMPUTATION = "computation"
    INFORMATION = "information"
    DATA = "data"
    MEDIA = "media"
    DEVELOPMENT = "development"
    PRODUCTIVITY = "productivity"
    ANALYSIS = "analysis"
    SPECIALIZED = "specialized"


@dataclass
class ToolCallInfo:
    """Information about a tool call."""
    tool_name: str
    arguments: Dict[str, Any]
    timestamp: float
    caller_id: Optional[str] = None

    def to_dict(self) -> Dict:
        return {
            'tool_name': self.tool_name,
            'arguments': self.arguments,
            'timestamp': self.timestamp,
            'caller_id': self.caller_id,
        }


@dataclass
class ToolExecutionStats:
    """Statistics about tool execution."""
    total_calls: int = 0
    successful_calls: int = 0
    failed_calls: int = 0
    total_time_ms: float = 0.0
    avg_time_ms: float = 0.0
    total_cost_usd: float = 0.0

    def update(self, success: bool, time_ms: float, cost_usd: float = 0.0):
        """Update statistics with new execution."""
        self.total_calls += 1
        if success:
            self.successful_calls += 1
        else:
            self.failed_calls += 1

        self.total_time_ms += time_ms
        self.avg_time_ms = self.total_time_ms / self.total_calls
        self.total_cost_usd += cost_usd

    def to_dict(self) -> Dict:
        return {
            'total_calls': self.total_calls,
            'successful_calls': self.successful_calls,
            'failed_calls': self.failed_calls,
            'success_rate': self.successful_calls / self.total_calls if self.total_calls > 0 else 0,
            'avg_time_ms': self.avg_time_ms,
            'total_cost_usd': self.total_cost_usd,
        }


# ============================================================================
# High-Level API Functions
# ============================================================================

def create_default_orchestra(
    model: nn.Module,
    cognitive_mode: Literal['mobile', 'balanced', 'server'] = 'balanced',
    enable_memory: bool = True,
    enable_safety: bool = True,
    max_concurrent_tools: int = 3,
) -> ToolOrchestra:
    """
    Create ToolOrchestra with sensible defaults.

    Args:
        model: ShallowSeek model instance
        cognitive_mode: Cognitive hierarchy preset
        enable_memory: Enable conversation memory
        enable_safety: Enable safety validators
        max_concurrent_tools: Maximum parallel tool executions

    Returns:
        Configured ToolOrchestra

    Example:
        >>> orchestra = create_default_orchestra(
        ...     model=shallowseek,
        ...     cognitive_mode='balanced',
        ... )
        >>> result = orchestra.execute("Calculate 15 * 23")
    """
    # Create config based on mode
    if cognitive_mode == 'mobile':
        config = OrchestraConfig.mobile_preset()
    elif cognitive_mode == 'balanced':
        config = OrchestraConfig.balanced_preset()
    else:  # server
        config = OrchestraConfig.server_preset()

    config.enable_memory = enable_memory
    config.enable_safety = enable_safety
    config.max_concurrent_tools = max_concurrent_tools

    # Create orchestra
    orchestra = ToolOrchestra(
        model=model,
        config=config,
    )

    # Register default tools
    orchestra.register_default_tools()

    return orchestra


def parse_tool_call(text: str) -> Optional[ToolCallInfo]:
    """
    Parse tool call from text.

    Format: <tool_call>tool_name(arg1=value1, arg2=value2)</tool_call>

    Args:
        text: Text containing tool call

    Returns:
        ToolCallInfo if found, None otherwise

    Example:
        >>> text = "<tool_call>calculator(expr='15 * 23')</tool_call>"
        >>> info = parse_tool_call(text)
        >>> print(info.tool_name, info.arguments)
    """
    import re

    # Pattern: <tool_call>name(args)</tool_call>
    pattern = r'<tool_call>\s*(\w+)\s*\((.*?)\)\s*</tool_call>'
    match = re.search(pattern, text)

    if not match:
        return None

    tool_name = match.group(1)
    args_str = match.group(2)

    # Parse arguments (simple key=value parsing)
    arguments = {}
    if args_str.strip():
        for arg in args_str.split(','):
            if '=' in arg:
                key, value = arg.split('=', 1)
                key = key.strip()
                value = value.strip().strip('"\'')
                arguments[key] = value

    return ToolCallInfo(
        tool_name=tool_name,
        arguments=arguments,
        timestamp=time.time(),
    )


def format_tool_result(result: ToolResult) -> str:
    """
    Format tool result for insertion into conversation.

    Args:
        result: Tool execution result

    Returns:
        Formatted string

    Example:
        >>> result = ToolResult(success=True, output="345", tool_name="calculator")
        >>> formatted = format_tool_result(result)
        >>> print(formatted)
        <tool_result tool="calculator" status="success">
        345
        </tool_result>
    """
    status = "success" if result.success else "error"
    output = result.output if result.success else result.error

    return f"""<tool_result tool="{result.tool_name}" status="{status}">
{output}
</tool_result>"""


def estimate_tool_cost(
    tool_name: str,
    arguments: Dict[str, Any],
) -> float:
    """
    Estimate cost of tool execution in USD.

    Args:
        tool_name: Name of tool
        arguments: Tool arguments

    Returns:
        Estimated cost in USD

    Example:
        >>> cost = estimate_tool_cost('search', {'query': 'test'})
        >>> print(f"Estimated cost: ${cost:.4f}")
    """
    # Cost estimates (rough approximations)
    costs = {
        'calculator': 0.0,  # Free
        'search': 0.001,  # $0.001 per query
        'code_exec': 0.002,  # $0.002 per execution
        'image_gen': 0.02,  # $0.02 per image
        'gpt4_call': 0.03,  # $0.03 per API call
        'browse': 0.005,  # $0.005 per page
    }

    return costs.get(tool_name, 0.001)  # Default: $0.001


def get_available_tools(
    category: Optional[ToolCategory] = None,
    include_experimental: bool = False,
) -> List[str]:
    """
    Get list of available tools.

    Args:
        category: Filter by category
        include_experimental: Include experimental tools

    Returns:
        List of tool names

    Example:
        >>> computation_tools = get_available_tools(ToolCategory.COMPUTATION)
        >>> print(computation_tools)
        ['calculator', 'code_exec', 'symbolic_math']
    """
    registry = ToolRegistry.get_instance()
    tools = registry.list_tools(category=category)

    if not include_experimental:
        tools = [t for t in tools if not t.startswith('experimental_')]

    return tools


# ============================================================================
# Utility Functions
# ============================================================================

def validate_tool_arguments(
    tool_name: str,
    arguments: Dict[str, Any],
) -> Tuple[bool, Optional[str]]:
    """
    Validate tool arguments before execution.

    Args:
        tool_name: Tool to validate for
        arguments: Arguments to validate

    Returns:
        (is_valid, error_message)

    Example:
        >>> valid, error = validate_tool_arguments(
        ...     'calculator',
        ...     {'expr': '15 * 23'}
        ... )
        >>> if not valid:
        ...     print(f"Invalid: {error}")
    """
    registry = ToolRegistry.get_instance()
    tool = registry.get_tool(tool_name)

    if not tool:
        return False, f"Tool '{tool_name}' not found"

    # Check required arguments
    required = tool.get_required_arguments()
    for arg in required:
        if arg not in arguments:
            return False, f"Missing required argument: {arg}"

    # Type validation
    schema = tool.get_argument_schema()
    for arg, value in arguments.items():
        if arg in schema:
            expected_type = schema[arg]
            if not isinstance(value, expected_type):
                return False, f"Argument '{arg}' must be {expected_type.__name__}"

    return True, None


def print_agentic_summary():
    """Print agentic module summary."""
    summary = """
    ╔═══════════════════════════════════════════════════════════════╗
    ║         ShallowSeek Agentic Orchestration                     ║
    ╚═══════════════════════════════════════════════════════════════╝

    ToolOrchestra Architecture:

      User Query → Task Analysis (HRM) → Tool Selection (SLM) → Execution
                                              ↓
                            ┌─────────────────────────────────┐
                            │  ToolOrchestra Controller       │
                            │  ┌──────────────────────────┐  │
                            │  │ 36 Registered Tools       │  │
                            │  ├──────────────────────────┤  │
                            │  │ • Computation (3)         │  │
                            │  │ • Information (7)         │  │
                            │  │ • Data (5)                │  │
                            │  │ • Media (4)               │  │
                            │  │ • Development (5)         │  │
                            │  │ • Productivity (4)        │  │
                            │  │ • Analysis (5)            │  │
                            │  │ • Specialized (3)         │  │
                            │  └──────────────────────────┘  │
                            └─────────────────────────────────┘
                                              ↓
                            Result Synthesis (SLM) → Final Answer

    Core Tools (Priority 1):
      • calculator       - Arithmetic and algebraic computation
      • search          - Web search (DuckDuckGo/Google)
      • code_exec       - Python code execution (sandboxed)
      • file_ops        - File operations (read/write/list)
      • data_analyzer   - CSV/JSON/Excel analysis

    Memory Systems:
      • ConversationMemory    - Short-term context (LMCache)
      • ToolExecutionMemory   - Tool call history
      • LongTermMemory        - Persistent storage (Redis)

    Safety Features:
      • ToolValidator         - Pre-execution validation
      • ExecutionSandbox      - Isolated execution environment
      • RateLimiter          - Prevent abuse
      • CostEstimator        - Track API costs

    Planning Strategies:
      • Sequential    - One tool at a time
      • Parallel      - Multiple tools concurrently
      • Hierarchical  - Nested tool decomposition
      • Adaptive      - Dynamic based on results

    Quick Start:
      >>> from shallowseek.agentic import create_default_orchestra
      >>>
      >>> # Create orchestra
      >>> orchestra = create_default_orchestra(
      ...     model=shallowseek,
      ...     cognitive_mode='balanced',
      ... )
      >>>
      >>> # Execute multi-step task
      >>> result = orchestra.execute(
      ...     prompt="What is 15 * 23 and what's the weather in Jakarta?",
      ...     max_steps=10,
      ...     return_plan=True,
      ... )
      >>>
      >>> print("Answer:", result['final_answer'])
      >>> print("Steps:", len(result['execution_trace']))
      >>> print("Tools used:", result['tools_used'])

    Cognitive Integration:
      RCL: Tool routing (which tool to use)         - 1× compute
      SLM: Tool orchestration (how to combine)      - 2× compute
      HRM: Complex planning (multi-step reasoning)  - 10× compute

    Example Multi-Step Task:
      Query: "Find recent papers on sparse neural networks and summarize key findings"

      Plan:
        1. [SLM] search(query="sparse neural networks papers 2024")
        2. [SLM] browse(urls=top_3_results)
        3. [HRM] summarize(text=combined_content, style="technical")
        4. [SLM] format_response(summary=output)

      Tools Used: search, browse, summarize, format_response
      Total Steps: 4
      Cognitive Load: 2 × SLM + 1 × HRM = ~12× base compute

    For detailed docs: https://github.com/shallowseek/shallowseek
    """
    print(summary)


# Add to __all__
__all__ += [
    'ToolCategory',
    'ToolCallInfo',
    'ToolExecutionStats',
    'create_default_orchestra',
    'validate_tool_arguments',
    'print_agentic_summary',
]


# ============================================================================
# Global Registry Instance
# ============================================================================

_global_registry = None

def get_global_registry() -> ToolRegistry:
    """Get global tool registry singleton."""
    global _global_registry
    if _global_registry is None:
        _global_registry = ToolRegistry()
    return _global_registry


# ============================================================================
# Decorator for Tool Registration
# ============================================================================

def tool(
    name: str,
    category: ToolCategory,
    description: str,
    required_args: Optional[List[str]] = None,
):
    """
    Decorator for registering tools.

    Example:
        >>> @tool(
        ...     name="my_calculator",
        ...     category=ToolCategory.COMPUTATION,
        ...     description="Calculate mathematical expressions",
        ...     required_args=['expr'],
        ... )
        >>> class MyCalculator(BaseTool):
        ...     def execute(self, expr: str) -> ToolResult:
        ...         result = eval(expr)
        ...         return ToolResult(
        ...             success=True,
        ...             output=str(result),
        ...             tool_name="my_calculator",
        ...         )
    """
    def decorator(cls):
        # Register tool class
        registry = get_global_registry()
        tool_instance = cls()
        tool_instance.name = name
        tool_instance.category = category
        tool_instance.description = description
        tool_instance.required_args = required_args or []

        registry.register(tool_instance)
        return cls

    return decorator


# Add to __all__
__all__ += ['tool', 'get_global_registry']


# ============================================================================
# Version Check
# ============================================================================

def check_dependencies():
    """Check required dependencies for agentic module."""
    try:
        import torch
        assert torch.__version__ >= '2.0.0'
    except ImportError:
        raise ImportError("PyTorch >= 2.0.0 required")

    # Optional dependencies
    optional = {
        'redis': 'Redis (for LongTermMemory)',
        'requests': 'Requests (for WebSearch)',
        'beautifulsoup4': 'BeautifulSoup4 (for web scraping)',
    }

    missing = []
    for package, description in optional.items():
        try:
            __import__(package)
        except ImportError:
            missing.append(f"{package} ({description})")

    if missing:
        print("Warning: Optional dependencies not found:")
        for m in missing:
            print(f"  - {m}")
        print("\nSome tools may not work without these dependencies.")

    return True


# Run check on import
check_dependencies()
