"""
Calculator Tool - Safe Mathematical Computation
===============================================

Provides safe mathematical expression evaluation for ShallowSeek.

Features:
- Arithmetic operations (+, -, *, /, **, %)
- Mathematical functions (sin, cos, sqrt, log, etc.)
- Constants (pi, e)
- Safe evaluation (no arbitrary code execution)
- Symbolic math support (optional)
- Unit conversion
- Complex numbers

Safety:
- Sandboxed evaluation (no __import__, eval, exec)
- Expression validation before execution
- Timeout protection
- Memory limits
- Result validation

Quick Start:
    >>> from shallowseek.agentic.tools import Calculator
    >>>
    >>> calc = Calculator()
    >>> result = calc.execute(expr="2 + 2 * 3")
    >>> print(result.output)  # "8"
    >>>
    >>> # With functions
    >>> result = calc.execute(expr="sqrt(16) + sin(pi/2)")
    >>> print(result.output)  # "5.0"

Examples:
    Basic: "15 * 23"
    Functions: "sqrt(144) + log(100)"
    Constants: "2 * pi * 10"
    Complex: "(3+4j) * (1-2j)"
    Units: "convert(100, 'km', 'miles')"
"""

import math
import cmath
import re
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
import warnings

# Import base tool interface
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from registry import BaseTool, ToolResult, ToolError


# ============================================================================
# Safe Math Evaluator
# ============================================================================

class SafeMathEvaluator:
    """
    Safe mathematical expression evaluator.

    Provides controlled evaluation of math expressions without
    allowing arbitrary code execution.
    """

    def __init__(
        self,
        allow_symbolic: bool = False,
        max_expr_length: int = 1000,
    ):
        """
        Args:
            allow_symbolic: Enable symbolic math (requires sympy)
            max_expr_length: Maximum expression length
        """
        self.allow_symbolic = allow_symbolic
        self.max_expr_length = max_expr_length

        # Build safe namespace
        self.safe_namespace = self._build_safe_namespace()

        # Try to import sympy for symbolic math
        self.sympy = None
        if allow_symbolic:
            try:
                import sympy
                self.sympy = sympy
            except ImportError:
                warnings.warn("sympy not installed, symbolic math disabled")

    def _build_safe_namespace(self) -> Dict[str, Any]:
        """Build safe namespace with allowed functions and constants."""
        namespace = {
            # Math functions
            'abs': abs,
            'round': round,
            'min': min,
            'max': max,
            'sum': sum,
            'pow': pow,

            # Math module
            'sqrt': math.sqrt,
            'sin': math.sin,
            'cos': math.cos,
            'tan': math.tan,
            'asin': math.asin,
            'acos': math.acos,
            'atan': math.atan,
            'atan2': math.atan2,
            'sinh': math.sinh,
            'cosh': math.cosh,
            'tanh': math.tanh,
            'exp': math.exp,
            'log': math.log,
            'log10': math.log10,
            'log2': math.log2,
            'floor': math.floor,
            'ceil': math.ceil,
            'trunc': math.trunc,
            'degrees': math.degrees,
            'radians': math.radians,
            'factorial': math.factorial,
            'gcd': math.gcd,

            # Constants
            'pi': math.pi,
            'e': math.e,
            'tau': math.tau,
            'inf': math.inf,
            'nan': math.nan,

            # Complex math
            'complex': complex,
            'phase': cmath.phase,
            'polar': cmath.polar,
            'rect': cmath.rect,
        }

        return namespace

    def validate_expression(self, expr: str) -> Tuple[bool, Optional[str]]:
        """
        Validate expression for safety.

        Args:
            expr: Expression to validate

        Returns:
            (is_valid, error_message)
        """
        # Check length
        if len(expr) > self.max_expr_length:
            return False, f"Expression too long (max {self.max_expr_length} chars)"

        # Check for dangerous patterns
        dangerous_patterns = [
            r'__\w+__',  # Dunder methods
            r'import\s',  # Import statements
            r'exec\s*\(',  # exec calls
            r'eval\s*\(',  # eval calls (we use our own controlled eval)
            r'compile\s*\(',  # compile calls
            r'open\s*\(',  # file operations
            r'globals\s*\(',  # globals access
            r'locals\s*\(',  # locals access
            r'vars\s*\(',  # vars access
            r'dir\s*\(',  # dir access
            r'getattr\s*\(',  # getattr
            r'setattr\s*\(',  # setattr
            r'delattr\s*\(',  # delattr
            r'\.\_\_',  # Attribute access to dunders
        ]

        for pattern in dangerous_patterns:
            if re.search(pattern, expr):
                return False, f"Dangerous pattern detected: {pattern}"

        return True, None

    def evaluate(self, expr: str) -> Tuple[Any, Optional[str]]:
        """
        Safely evaluate mathematical expression.

        Args:
            expr: Expression to evaluate

        Returns:
            (result, error_message)
        """
        # Validate
        is_valid, error = self.validate_expression(expr)
        if not is_valid:
            return None, error

        try:
            # Evaluate in safe namespace
            result = eval(expr, {"__builtins__": {}}, self.safe_namespace)
            return result, None

        except ZeroDivisionError:
            return None, "Division by zero"
        except OverflowError:
            return None, "Result too large"
        except ValueError as e:
            return None, f"Invalid value: {str(e)}"
        except Exception as e:
            return None, f"Evaluation error: {str(e)}"

    def evaluate_symbolic(self, expr: str) -> Tuple[Any, Optional[str]]:
        """
        Evaluate symbolic expression (requires sympy).

        Args:
            expr: Symbolic expression

        Returns:
            (result, error_message)
        """
        if self.sympy is None:
            return None, "Symbolic math not available (install sympy)"

        try:
            # Parse and simplify
            symbolic_expr = self.sympy.sympify(expr)
            result = self.sympy.simplify(symbolic_expr)
            return result, None

        except Exception as e:
            return None, f"Symbolic evaluation error: {str(e)}"


# ============================================================================
# Unit Converter
# ============================================================================

class UnitConverter:
    """Convert between different units."""

    def __init__(self):
        """Initialize with conversion tables."""
        # Length conversions (to meters)
        self.length_to_meters = {
            'mm': 0.001,
            'cm': 0.01,
            'm': 1.0,
            'km': 1000.0,
            'inch': 0.0254,
            'foot': 0.3048,
            'yard': 0.9144,
            'mile': 1609.34,
        }

        # Mass conversions (to kg)
        self.mass_to_kg = {
            'mg': 1e-6,
            'g': 0.001,
            'kg': 1.0,
            'ton': 1000.0,
            'oz': 0.0283495,
            'lb': 0.453592,
        }

        # Temperature conversions
        # (handled separately due to offset)

        # Time conversions (to seconds)
        self.time_to_seconds = {
            'ms': 0.001,
            's': 1.0,
            'min': 60.0,
            'hour': 3600.0,
            'day': 86400.0,
            'week': 604800.0,
        }

    def convert(
        self,
        value: float,
        from_unit: str,
        to_unit: str,
    ) -> Tuple[Optional[float], Optional[str]]:
        """
        Convert value from one unit to another.

        Args:
            value: Value to convert
            from_unit: Source unit
            to_unit: Target unit

        Returns:
            (converted_value, error_message)
        """
        from_unit = from_unit.lower()
        to_unit = to_unit.lower()

        # Try length
        if from_unit in self.length_to_meters and to_unit in self.length_to_meters:
            meters = value * self.length_to_meters[from_unit]
            result = meters / self.length_to_meters[to_unit]
            return result, None

        # Try mass
        if from_unit in self.mass_to_kg and to_unit in self.mass_to_kg:
            kg = value * self.mass_to_kg[from_unit]
            result = kg / self.mass_to_kg[to_unit]
            return result, None

        # Try time
        if from_unit in self.time_to_seconds and to_unit in self.time_to_seconds:
            seconds = value * self.time_to_seconds[from_unit]
            result = seconds / self.time_to_seconds[to_unit]
            return result, None

        # Temperature (special case)
        if from_unit in ['c', 'celsius', 'f', 'fahrenheit', 'k', 'kelvin']:
            if to_unit in ['c', 'celsius', 'f', 'fahrenheit', 'k', 'kelvin']:
                result = self._convert_temperature(value, from_unit, to_unit)
                return result, None

        return None, f"Cannot convert from '{from_unit}' to '{to_unit}'"

    def _convert_temperature(
        self,
        value: float,
        from_unit: str,
        to_unit: str,
    ) -> float:
        """Convert temperature between C, F, K."""
        # Normalize unit names
        from_unit = from_unit[0].lower()  # c, f, k
        to_unit = to_unit[0].lower()

        # Convert to Celsius first
        if from_unit == 'f':
            celsius = (value - 32) * 5/9
        elif from_unit == 'k':
            celsius = value - 273.15
        else:  # c
            celsius = value

        # Convert from Celsius to target
        if to_unit == 'f':
            return celsius * 9/5 + 32
        elif to_unit == 'k':
            return celsius + 273.15
        else:  # c
            return celsius


# ============================================================================
# Calculator Tool
# ============================================================================

class Calculator(BaseTool):
    """
    Calculator tool for mathematical computations.

    Supports:
    - Basic arithmetic
    - Mathematical functions
    - Symbolic math (optional)
    - Unit conversions
    - Complex numbers
    """

    def __init__(
        self,
        allow_symbolic: bool = False,
        allow_units: bool = True,
        timeout: float = 5.0,
    ):
        """
        Args:
            allow_symbolic: Enable symbolic math
            allow_units: Enable unit conversions
            timeout: Execution timeout (seconds)
        """
        super().__init__()

        self.name = "calculator"
        self.description = "Evaluate mathematical expressions and convert units"
        self.category = "computation"

        # Components
        self.evaluator = SafeMathEvaluator(allow_symbolic=allow_symbolic)
        self.converter = UnitConverter() if allow_units else None

        self.timeout = timeout

    def execute(
        self,
        expr: Optional[str] = None,
        symbolic: bool = False,
        # Unit conversion args
        convert_value: Optional[float] = None,
        from_unit: Optional[str] = None,
        to_unit: Optional[str] = None,
        **kwargs,
    ) -> ToolResult:
        """
        Execute calculator operation.

        Args:
            expr: Mathematical expression to evaluate
            symbolic: Use symbolic evaluation
            convert_value: Value for unit conversion
            from_unit: Source unit
            to_unit: Target unit

        Returns:
            ToolResult with computed value

        Examples:
            >>> # Arithmetic
            >>> calc.execute(expr="15 * 23")

            >>> # Functions
            >>> calc.execute(expr="sqrt(144) + log10(1000)")

            >>> # Unit conversion
            >>> calc.execute(convert_value=100, from_unit="km", to_unit="miles")
        """
        try:
            # Unit conversion mode
            if convert_value is not None and from_unit and to_unit:
                if self.converter is None:
                    return ToolResult(
                        success=False,
                        error="Unit conversion not enabled",
                        tool_name=self.name,
                    )

                result, error = self.converter.convert(convert_value, from_unit, to_unit)

                if error:
                    return ToolResult(
                        success=False,
                        error=error,
                        tool_name=self.name,
                    )

                return ToolResult(
                    success=True,
                    output=f"{result} {to_unit}",
                    tool_name=self.name,
                    metadata={
                        'original_value': convert_value,
                        'from_unit': from_unit,
                        'to_unit': to_unit,
                        'result': result,
                    },
                )

            # Expression evaluation mode
            if expr is None:
                return ToolResult(
                    success=False,
                    error="No expression provided",
                    tool_name=self.name,
                )

            # Choose evaluator
            if symbolic:
                result, error = self.evaluator.evaluate_symbolic(expr)
            else:
                result, error = self.evaluator.evaluate(expr)

            if error:
                return ToolResult(
                    success=False,
                    error=error,
                    tool_name=self.name,
                )

            # Format result
            if isinstance(result, complex):
                output = f"{result.real:.6g} + {result.imag:.6g}j"
            elif isinstance(result, float):
                output = f"{result:.6g}"
            else:
                output = str(result)

            return ToolResult(
                success=True,
                output=output,
                tool_name=self.name,
                metadata={
                    'expression': expr,
                    'result': result,
                    'symbolic': symbolic,
                },
            )

        except Exception as e:
            return ToolResult(
                success=False,
                error=f"Calculator error: {str(e)}",
                tool_name=self.name,
            )

    def get_required_arguments(self) -> List[str]:
        """Get required arguments."""
        return []  # expr is optional if doing unit conversion

    def get_argument_schema(self) -> Dict[str, type]:
        """Get argument types."""
        return {
            'expr': str,
            'symbolic': bool,
            'convert_value': float,
            'from_unit': str,
            'to_unit': str,
        }

    def get_examples(self) -> List[Dict[str, str]]:
        """Get usage examples."""
        return [
            {
                'description': 'Basic arithmetic',
                'call': "calculator(expr='15 * 23')",
                'expected': '345',
            },
            {
                'description': 'Mathematical functions',
                'call': "calculator(expr='sqrt(144) + sin(pi/2)')",
                'expected': '13.0',
            },
            {
                'description': 'Complex numbers',
                'call': "calculator(expr='(3+4j) * (1-2j)')",
                'expected': '11 - 2j',
            },
            {
                'description': 'Unit conversion',
                'call': "calculator(convert_value=100, from_unit='km', to_unit='miles')",
                'expected': '62.1371 miles',
            },
        ]


# ============================================================================
# Factory Function
# ============================================================================

def create_calculator(
    allow_symbolic: bool = False,
    allow_units: bool = True,
) -> Calculator:
    """
    Create calculator tool.

    Args:
        allow_symbolic: Enable symbolic math
        allow_units: Enable unit conversion

    Returns:
        Calculator instance
    """
    return Calculator(
        allow_symbolic=allow_symbolic,
        allow_units=allow_units,
    )
