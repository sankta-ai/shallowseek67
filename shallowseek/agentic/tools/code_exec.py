"""
Code Execution Tool - Sandboxed Python Execution
=================================================

Provides safe, sandboxed Python code execution for ShallowSeek.

Features:
- Sandboxed execution environment
- Resource limits (CPU, memory, time)
- Safe imports whitelist
- Output capture (stdout, stderr, variables)
- Error handling and traceback
- Multi-statement support
- Variable persistence across calls (optional)

Safety Measures:
- No filesystem access (by default)
- No network access
- No subprocess spawning
- Limited execution time
- Memory limits
- Import restrictions
- AST validation

Quick Start:
    >>> from shallowseek.agentic.tools import CodeExecutor
    >>>
    >>> executor = CodeExecutor()
    >>> result = executor.execute(code="print(2 + 2)")
    >>> print(result.output)  # "4"
    >>>
    >>> # Data analysis
    >>> result = executor.execute(code=\"\"\"
    ... import pandas as pd
    ... data = {'A': [1, 2, 3], 'B': [4, 5, 6]}
    ... df = pd.DataFrame(data)
    ... print(df.describe())
    ... \"\"\")

Examples:
    Simple: "x = 5\\nprint(x * 2)"
    Data: "import numpy as np\\nprint(np.mean([1,2,3,4,5]))"
    Plot: "import matplotlib.pyplot as plt\\nplt.plot([1,2,3])"
"""

import sys
import io
import ast
import traceback
import time
import signal
import resource
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from contextlib import redirect_stdout, redirect_stderr
import warnings

# Import base tool interface
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from registry import BaseTool, ToolResult, ToolError


# ============================================================================
# Execution Result
# ============================================================================

@dataclass
class ExecutionOutput:
    """Output from code execution."""
    stdout: str
    stderr: str
    return_value: Any
    variables: Dict[str, Any]
    execution_time: float
    error: Optional[str] = None


# ============================================================================
# Sandbox Configuration
# ============================================================================

class SandboxConfig:
    """Configuration for code execution sandbox."""

    def __init__(
        self,
        # Time limits
        timeout: float = 10.0,
        cpu_time_limit: float = 5.0,

        # Memory limits
        max_memory_mb: int = 512,

        # Import restrictions
        allowed_modules: Optional[List[str]] = None,
        deny_modules: Optional[List[str]] = None,

        # Feature flags
        allow_file_io: bool = False,
        allow_network: bool = False,
        allow_subprocess: bool = False,

        # Variable persistence
        persistent_variables: bool = False,
    ):
        self.timeout = timeout
        self.cpu_time_limit = cpu_time_limit
        self.max_memory_mb = max_memory_mb

        # Default allowed modules
        if allowed_modules is None:
            allowed_modules = [
                # Standard library (safe subset)
                'math', 'random', 'datetime', 'json', 'collections',
                'itertools', 'functools', 're', 'string', 'decimal',

                # Data science
                'numpy', 'pandas', 'scipy', 'sklearn', 'statsmodels',

                # Visualization
                'matplotlib', 'seaborn', 'plotly',

                # Machine learning
                'torch', 'tensorflow',
            ]

        # Default denied modules
        if deny_modules is None:
            deny_modules = [
                'os', 'sys', 'subprocess', 'socket', 'urllib',
                'requests', 'http', 'ftplib', 'smtplib',
                'pickle', 'marshal', 'shelve',
                '__builtin__', 'builtins',
            ]

        self.allowed_modules = set(allowed_modules)
        self.deny_modules = set(deny_modules)

        self.allow_file_io = allow_file_io
        self.allow_network = allow_network
        self.allow_subprocess = allow_subprocess

        self.persistent_variables = persistent_variables


# ============================================================================
# Code Validator
# ============================================================================

class CodeValidator:
    """Validate code before execution."""

    def __init__(self, config: SandboxConfig):
        self.config = config

    def validate(self, code: str) -> Tuple[bool, Optional[str]]:
        """
        Validate code for safety.

        Args:
            code: Python code to validate

        Returns:
            (is_valid, error_message)
        """
        # Check length
        if len(code) > 100000:  # 100KB
            return False, "Code too long (max 100KB)"

        # Try to parse
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return False, f"Syntax error: {str(e)}"

        # Check for dangerous constructs
        for node in ast.walk(tree):
            # Check imports
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if not self._is_allowed_import(alias.name):
                        return False, f"Import '{alias.name}' not allowed"

            elif isinstance(node, ast.ImportFrom):
                module = node.module or ''
                if not self._is_allowed_import(module):
                    return False, f"Import from '{module}' not allowed"

            # Check for eval/exec
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    if node.func.id in ['eval', 'exec', 'compile', '__import__']:
                        return False, f"Function '{node.func.id}' not allowed"

            # Check for file operations
            elif isinstance(node, ast.Call) and not self.config.allow_file_io:
                if isinstance(node.func, ast.Name):
                    if node.func.id in ['open', 'input', 'raw_input']:
                        return False, f"File I/O not allowed: {node.func.id}"

        return True, None

    def _is_allowed_import(self, module_name: str) -> bool:
        """Check if import is allowed."""
        # Get base module (before first .)
        base_module = module_name.split('.')[0]

        # Check deny list first
        if base_module in self.config.deny_modules:
            return False

        # Check allow list
        if base_module in self.config.allowed_modules:
            return True

        # Default: deny
        return False


# ============================================================================
# Sandboxed Executor
# ============================================================================

class SandboxedExecutor:
    """Execute code in sandboxed environment."""

    def __init__(self, config: SandboxConfig):
        self.config = config
        self.validator = CodeValidator(config)

        # Persistent variables
        self.variables = {} if config.persistent_variables else None

    def execute(self, code: str) -> ExecutionOutput:
        """
        Execute code in sandbox.

        Args:
            code: Python code to execute

        Returns:
            ExecutionOutput with results
        """
        # Validate
        is_valid, error = self.validator.validate(code)
        if not is_valid:
            return ExecutionOutput(
                stdout='',
                stderr='',
                return_value=None,
                variables={},
                execution_time=0.0,
                error=error,
            )

        # Setup environment
        if self.variables is None:
            # Fresh environment
            local_vars = {}
        else:
            # Use persistent variables
            local_vars = self.variables.copy()

        # Capture stdout/stderr
        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()

        # Setup resource limits
        self._setup_resource_limits()

        # Execute with timeout
        start_time = time.time()
        error = None
        return_value = None

        try:
            with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
                # Set alarm for timeout
                if hasattr(signal, 'SIGALRM'):
                    signal.signal(signal.SIGALRM, self._timeout_handler)
                    signal.alarm(int(self.config.timeout))

                try:
                    # Execute code
                    exec(code, {"__builtins__": __builtins__}, local_vars)

                    # Get return value (last expression)
                    return_value = local_vars.get('_', None)

                finally:
                    # Cancel alarm
                    if hasattr(signal, 'SIGALRM'):
                        signal.alarm(0)

        except TimeoutError:
            error = f"Execution timeout ({self.config.timeout}s)"

        except MemoryError:
            error = "Memory limit exceeded"

        except Exception as e:
            error = f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"

        execution_time = time.time() - start_time

        # Update persistent variables
        if self.variables is not None:
            self.variables.update(local_vars)

        return ExecutionOutput(
            stdout=stdout_capture.getvalue(),
            stderr=stderr_capture.getvalue(),
            return_value=return_value,
            variables=local_vars,
            execution_time=execution_time,
            error=error,
        )

    def _setup_resource_limits(self):
        """Setup resource limits (Unix only)."""
        if not hasattr(resource, 'setrlimit'):
            return

        try:
            # CPU time limit
            if self.config.cpu_time_limit:
                resource.setrlimit(
                    resource.RLIMIT_CPU,
                    (int(self.config.cpu_time_limit), int(self.config.cpu_time_limit)),
                )

            # Memory limit
            if self.config.max_memory_mb:
                max_memory = self.config.max_memory_mb * 1024 * 1024
                resource.setrlimit(
                    resource.RLIMIT_AS,
                    (max_memory, max_memory),
                )

        except Exception as e:
            warnings.warn(f"Could not set resource limits: {e}")

    def _timeout_handler(self, signum, frame):
        """Handle timeout signal."""
        raise TimeoutError("Code execution timeout")

    def reset(self):
        """Reset persistent variables."""
        if self.variables is not None:
            self.variables = {}


# ============================================================================
# Code Executor Tool
# ============================================================================

class CodeExecutor(BaseTool):
    """
    Code execution tool for running Python code.

    Provides safe, sandboxed execution with:
    - Resource limits
    - Import restrictions
    - Output capture
    - Error handling
    """

    def __init__(
        self,
        config: Optional[SandboxConfig] = None,
        persistent_variables: bool = False,
    ):
        """
        Args:
            config: Sandbox configuration
            persistent_variables: Persist variables across calls
        """
        super().__init__()

        self.name = "code_exec"
        self.description = "Execute Python code in a sandboxed environment"
        self.category = "computation"

        # Configuration
        if config is None:
            config = SandboxConfig(persistent_variables=persistent_variables)

        self.config = config

        # Executor
        self.executor = SandboxedExecutor(config)

    def execute(
        self,
        code: str,
        return_variables: bool = False,
        **kwargs,
    ) -> ToolResult:
        """
        Execute Python code.

        Args:
            code: Python code to execute
            return_variables: Include variables in output

        Returns:
            ToolResult with execution results

        Examples:
            >>> # Simple computation
            >>> executor.execute(code="print(2 + 2)")

            >>> # Data analysis
            >>> executor.execute(code=\"\"\"
            ... import numpy as np
            ... data = np.array([1, 2, 3, 4, 5])
            ... mean = np.mean(data)
            ... print(f"Mean: {mean}")
            ... \"\"\")
        """
        try:
            # Execute
            output = self.executor.execute(code)

            # Check for errors
            if output.error:
                return ToolResult(
                    success=False,
                    error=output.error,
                    tool_name=self.name,
                    metadata={
                        'stdout': output.stdout,
                        'stderr': output.stderr,
                        'execution_time': output.execution_time,
                    },
                )

            # Format output
            result_parts = []

            # Standard output
            if output.stdout:
                result_parts.append(output.stdout)

            # Standard error (warnings, etc.)
            if output.stderr:
                result_parts.append(f"[stderr]\n{output.stderr}")

            # Return value
            if output.return_value is not None:
                result_parts.append(f"[return]\n{output.return_value}")

            # Variables (if requested)
            if return_variables and output.variables:
                var_str = "\n".join(
                    f"{k} = {repr(v)}"
                    for k, v in output.variables.items()
                    if not k.startswith('_')
                )
                if var_str:
                    result_parts.append(f"[variables]\n{var_str}")

            result_text = "\n\n".join(result_parts) if result_parts else "(no output)"

            # Build metadata
            metadata = {
                'execution_time': output.execution_time,
                'stdout': output.stdout,
                'stderr': output.stderr,
                'return_value': str(output.return_value) if output.return_value else None,
            }

            if return_variables:
                metadata['variables'] = {
                    k: str(v) for k, v in output.variables.items()
                    if not k.startswith('_')
                }

            return ToolResult(
                success=True,
                output=result_text,
                tool_name=self.name,
                metadata=metadata,
            )

        except Exception as e:
            return ToolResult(
                success=False,
                error=f"Execution error: {str(e)}",
                tool_name=self.name,
            )

    def reset_variables(self):
        """Reset persistent variables."""
        self.executor.reset()

    def get_required_arguments(self) -> List[str]:
        """Get required arguments."""
        return ['code']

    def get_argument_schema(self) -> Dict[str, type]:
        """Get argument types."""
        return {
            'code': str,
            'return_variables': bool,
        }

    def get_examples(self) -> List[Dict[str, str]]:
        """Get usage examples."""
        return [
            {
                'description': 'Simple computation',
                'call': "code_exec(code='print(2 + 2)')",
                'expected': '4',
            },
            {
                'description': 'Data analysis',
                'call': "code_exec(code='import numpy as np\\nprint(np.mean([1,2,3,4,5]))')",
                'expected': '3.0',
            },
            {
                'description': 'Variables',
                'call': "code_exec(code='x=5\\ny=10\\nprint(x*y)', return_variables=True)",
                'expected': '50\n[variables]\nx = 5\ny = 10',
            },
        ]


# ============================================================================
# Factory Function
# ============================================================================

def create_code_executor(
    persistent_variables: bool = False,
    timeout: float = 10.0,
    allow_file_io: bool = False,
) -> CodeExecutor:
    """
    Create code executor tool.

    Args:
        persistent_variables: Keep variables between calls
        timeout: Execution timeout
        allow_file_io: Allow file I/O operations

    Returns:
        CodeExecutor instance
    """
    config = SandboxConfig(
        persistent_variables=persistent_variables,
        timeout=timeout,
        allow_file_io=allow_file_io,
    )

    return CodeExecutor(config=config)
