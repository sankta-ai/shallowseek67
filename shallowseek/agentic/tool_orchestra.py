"""
ToolOrchestra - Intelligent Tool Selection and Execution Coordination
======================================================================

The main controller for ShallowSeek's agentic capabilities. Coordinates:
- Task analysis and decomposition
- Tool selection via cognitive routing (RCL/SLM/HRM)
- Execution planning and orchestration
- Result synthesis and error recovery

Key Features:
- Adaptive compute allocation (route simple tasks to RCL, complex to HRM)
- Multi-step planning with backtracking
- Parallel tool execution where safe
- Conversation memory integration (LMCache)
- Cost tracking and budget management

Architecture:
    Query → TaskAnalyzer (HRM) → Planner (SLM) → Executor → Synthesizer (SLM)
                ↓                      ↓              ↓            ↓
            Complexity           Tool Selection   Tool Calls   Final Answer
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, List, Any, Tuple, Literal
from dataclasses import dataclass, field
import time
import json
import asyncio
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class OrchestraConfig:
    """Configuration for ToolOrchestra."""
    
    # Cognitive routing
    use_cognitive_routing: bool = True
    default_cognitive_mode: Literal['RCL', 'SLM', 'HRM'] = 'SLM'
    
    # Planning
    max_planning_steps: int = 10
    enable_parallel_execution: bool = True
    max_concurrent_tools: int = 3
    planning_strategy: Literal['sequential', 'parallel', 'adaptive'] = 'adaptive'
    
    # Memory
    enable_memory: bool = True
    conversation_memory_size: int = 10  # Number of turns to remember
    tool_execution_history_size: int = 50
    
    # Safety
    enable_safety: bool = True
    enable_cost_tracking: bool = True
    max_cost_per_query: float = 1.0  # USD
    enable_sandboxing: bool = True
    
    # Execution
    tool_timeout_seconds: float = 30.0
    max_retries: int = 2
    enable_caching: bool = True
    
    # Model integration
    temperature: float = 0.7
    max_tokens: int = 2048
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            'use_cognitive_routing': self.use_cognitive_routing,
            'default_cognitive_mode': self.default_cognitive_mode,
            'max_planning_steps': self.max_planning_steps,
            'enable_parallel_execution': self.enable_parallel_execution,
            'max_concurrent_tools': self.max_concurrent_tools,
            'planning_strategy': self.planning_strategy,
            'enable_memory': self.enable_memory,
            'conversation_memory_size': self.conversation_memory_size,
            'tool_execution_history_size': self.tool_execution_history_size,
            'enable_safety': self.enable_safety,
            'enable_cost_tracking': self.enable_cost_tracking,
            'max_cost_per_query': self.max_cost_per_query,
            'enable_sandboxing': self.enable_sandboxing,
            'tool_timeout_seconds': self.tool_timeout_seconds,
            'max_retries': self.max_retries,
            'enable_caching': self.enable_caching,
            'temperature': self.temperature,
            'max_tokens': self.max_tokens,
        }
    
    @classmethod
    def mobile_preset(cls):
        """Mobile: minimal compute, essential tools only."""
        return cls(
            use_cognitive_routing=True,
            default_cognitive_mode='RCL',
            max_planning_steps=5,
            enable_parallel_execution=False,
            max_concurrent_tools=1,
            planning_strategy='sequential',
            enable_memory=False,  # Save memory
            enable_safety=True,
            enable_cost_tracking=True,
            max_cost_per_query=0.1,  # Lower budget
            tool_timeout_seconds=10.0,
            enable_caching=True,
        )
    
    @classmethod
    def balanced_preset(cls):
        """Balanced: good mix of speed and capability."""
        return cls(
            use_cognitive_routing=True,
            default_cognitive_mode='SLM',
            max_planning_steps=10,
            enable_parallel_execution=True,
            max_concurrent_tools=3,
            planning_strategy='adaptive',
            enable_memory=True,
            enable_safety=True,
            enable_cost_tracking=True,
            max_cost_per_query=1.0,
            tool_timeout_seconds=30.0,
        )
    
    @classmethod
    def server_preset(cls):
        """Server: maximum capability, deep reasoning."""
        return cls(
            use_cognitive_routing=True,
            default_cognitive_mode='HRM',
            max_planning_steps=20,
            enable_parallel_execution=True,
            max_concurrent_tools=5,
            planning_strategy='adaptive',
            enable_memory=True,
            conversation_memory_size=50,
            tool_execution_history_size=200,
            enable_safety=True,
            enable_cost_tracking=True,
            max_cost_per_query=10.0,
            tool_timeout_seconds=60.0,
        )


# ============================================================================
# Data Structures
# ============================================================================

@dataclass
class TaskPlan:
    """A plan for executing a task."""
    steps: List['PlanStep'] = field(default_factory=list)
    estimated_cost: float = 0.0
    estimated_time_seconds: float = 0.0
    cognitive_mode: str = 'SLM'
    parallel_groups: List[List[int]] = field(default_factory=list)  # Indices that can run in parallel
    
    def to_dict(self) -> Dict:
        return {
            'steps': [step.to_dict() for step in self.steps],
            'estimated_cost': self.estimated_cost,
            'estimated_time_seconds': self.estimated_time_seconds,
            'cognitive_mode': self.cognitive_mode,
            'parallel_groups': self.parallel_groups,
        }


@dataclass
class PlanStep:
    """A single step in execution plan."""
    step_id: int
    tool_name: str
    arguments: Dict[str, Any]
    description: str
    depends_on: List[int] = field(default_factory=list)  # Step IDs this depends on
    estimated_cost: float = 0.0
    estimated_time_seconds: float = 0.0
    
    def to_dict(self) -> Dict:
        return {
            'step_id': self.step_id,
            'tool_name': self.tool_name,
            'arguments': self.arguments,
            'description': self.description,
            'depends_on': self.depends_on,
            'estimated_cost': self.estimated_cost,
            'estimated_time_seconds': self.estimated_time_seconds,
        }


@dataclass
class ExecutionResult:
    """Result of executing a query."""
    success: bool
    final_answer: str
    execution_trace: List[Dict] = field(default_factory=list)
    tools_used: List[str] = field(default_factory=list)
    total_cost: float = 0.0
    total_time_seconds: float = 0.0
    cognitive_modes_used: Dict[str, int] = field(default_factory=dict)
    error: Optional[str] = None
    plan: Optional[TaskPlan] = None
    
    def to_dict(self) -> Dict:
        return {
            'success': self.success,
            'final_answer': self.final_answer,
            'execution_trace': self.execution_trace,
            'tools_used': self.tools_used,
            'total_cost': self.total_cost,
            'total_time_seconds': self.total_time_seconds,
            'cognitive_modes_used': self.cognitive_modes_used,
            'error': self.error,
            'plan': self.plan.to_dict() if self.plan else None,
        }


# ============================================================================
# ToolOrchestra
# ============================================================================

class ToolOrchestra:
    """
    Main orchestration controller for tool-augmented generation.
    
    Integrates with ShallowSeek's cognitive hierarchy to provide
    intelligent tool selection and execution.
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: Optional[OrchestraConfig] = None,
        tokenizer = None,
    ):
        """
        Args:
            model: ShallowSeek model with cognitive routing
            config: Orchestra configuration
            tokenizer: Tokenizer for text processing
        """
        self.model = model
        self.config = config or OrchestraConfig.balanced_preset()
        self.tokenizer = tokenizer
        
        # Initialize components (lazy loading)
        self._registry = None
        self._planner = None
        self._memory = None
        self._validator = None
        self._sandbox = None
        self._rate_limiter = None
        self._cost_estimator = None
        
        # Statistics
        self.total_queries = 0
        self.total_tool_calls = 0
        self.total_cost = 0.0
        self.tool_stats = {}  # tool_name -> ExecutionStats
        
        # Conversation state
        self.conversation_id = None
        self.current_turn = 0
        
        logger.info(f"ToolOrchestra initialized with config: {self.config.to_dict()}")
    
    # ========================================================================
    # Lazy Component Loading
    # ========================================================================
    
    @property
    def registry(self):
        """Lazy load tool registry."""
        if self._registry is None:
            from .registry import ToolRegistry
            self._registry = ToolRegistry.get_instance()
        return self._registry
    
    @property
    def planner(self):
        """Lazy load task planner."""
        if self._planner is None:
            from .planning import TaskPlanner
            self._planner = TaskPlanner(
                model=self.model,
                strategy=self.config.planning_strategy,
            )
        return self._planner
    
    @property
    def memory(self):
        """Lazy load conversation memory."""
        if self._memory is None and self.config.enable_memory:
            from .memory import ConversationMemory
            self._memory = ConversationMemory(
                max_turns=self.config.conversation_memory_size,
            )
        return self._memory
    
    @property
    def validator(self):
        """Lazy load tool validator."""
        if self._validator is None and self.config.enable_safety:
            from .safety import ToolValidator
            self._validator = ToolValidator()
        return self._validator
    
    @property
    def sandbox(self):
        """Lazy load execution sandbox."""
        if self._sandbox is None and self.config.enable_sandboxing:
            from .safety import ExecutionSandbox
            self._sandbox = ExecutionSandbox()
        return self._sandbox
    
    @property
    def rate_limiter(self):
        """Lazy load rate limiter."""
        if self._rate_limiter is None:
            from .safety import RateLimiter
            self._rate_limiter = RateLimiter()
        return self._rate_limiter
    
    @property
    def cost_estimator(self):
        """Lazy load cost estimator."""
        if self._cost_estimator is None and self.config.enable_cost_tracking:
            from .safety import CostEstimator
            self._cost_estimator = CostEstimator()
        return self._cost_estimator
    
    # ========================================================================
    # Main Execution Interface
    # ========================================================================
    
    def execute(
        self,
        prompt: str,
        conversation_id: Optional[str] = None,
        max_steps: Optional[int] = None,
        return_plan: bool = False,
        force_cognitive_mode: Optional[str] = None,
        available_tools: Optional[List[str]] = None,
        **kwargs,
    ) -> ExecutionResult:
        """
        Execute a query with tool orchestration.
        
        Args:
            prompt: User query
            conversation_id: Optional conversation ID for memory
            max_steps: Maximum execution steps (overrides config)
            return_plan: Include execution plan in result
            force_cognitive_mode: Force specific mode ('RCL', 'SLM', 'HRM')
            available_tools: Limit to specific tools
            **kwargs: Additional generation kwargs
        
        Returns:
            ExecutionResult with answer and trace
        
        Example:
            >>> result = orchestra.execute(
            ...     prompt="What is 15 * 23 and what's the weather in Jakarta?",
            ...     max_steps=10,
            ...     return_plan=True,
            ... )
            >>> print(result.final_answer)
            >>> print(f"Used tools: {result.tools_used}")
        """
        start_time = time.time()
        
        # Update conversation state
        if conversation_id:
            self.conversation_id = conversation_id
        self.current_turn += 1
        self.total_queries += 1
        
        try:
            # Step 1: Analyze task complexity (determine cognitive mode)
            cognitive_mode = self._analyze_task_complexity(
                prompt, force_cognitive_mode
            )
            
            # Step 2: Create execution plan
            plan = self._create_plan(
                prompt=prompt,
                cognitive_mode=cognitive_mode,
                max_steps=max_steps or self.config.max_planning_steps,
                available_tools=available_tools,
            )
            
            # Step 3: Validate plan (safety checks)
            if self.config.enable_safety:
                validation_result = self._validate_plan(plan)
                if not validation_result['valid']:
                    return ExecutionResult(
                        success=False,
                        final_answer="",
                        error=f"Plan validation failed: {validation_result['reason']}",
                        plan=plan if return_plan else None,
                    )
            
            # Step 4: Execute plan
            execution_trace = self._execute_plan(plan)
            
            # Step 5: Synthesize final answer
            final_answer = self._synthesize_answer(
                prompt=prompt,
                execution_trace=execution_trace,
                cognitive_mode=cognitive_mode,
            )
            
            # Collect statistics
            total_time = time.time() - start_time
            tools_used = list(set(step['tool_name'] for step in execution_trace))
            total_cost = sum(step.get('cost', 0.0) for step in execution_trace)
            
            # Update memory
            if self.memory:
                self.memory.add_turn(
                    user_message=prompt,
                    assistant_message=final_answer,
                    tool_calls=execution_trace,
                )
            
            # Track statistics
            self.total_tool_calls += len(execution_trace)
            self.total_cost += total_cost
            
            # Count cognitive modes used
            cognitive_modes_used = {}
            for step in execution_trace:
                mode = step.get('cognitive_mode', 'unknown')
                cognitive_modes_used[mode] = cognitive_modes_used.get(mode, 0) + 1
            
            return ExecutionResult(
                success=True,
                final_answer=final_answer,
                execution_trace=execution_trace,
                tools_used=tools_used,
                total_cost=total_cost,
                total_time_seconds=total_time,
                cognitive_modes_used=cognitive_modes_used,
                plan=plan if return_plan else None,
            )
        
        except Exception as e:
            logger.error(f"Execution failed: {e}", exc_info=True)
            return ExecutionResult(
                success=False,
                final_answer="",
                error=str(e),
                total_time_seconds=time.time() - start_time,
            )
    
    # ========================================================================
    # Internal Methods
    # ========================================================================
    
    def _analyze_task_complexity(
        self,
        prompt: str,
        force_mode: Optional[str] = None,
    ) -> str:
        """
        Analyze task complexity to determine cognitive mode.
        
        Uses HRM to deeply analyze the task if cognitive routing is enabled.
        Otherwise uses heuristics or forced mode.
        
        Args:
            prompt: User query
            force_mode: Force specific mode
        
        Returns:
            Cognitive mode ('RCL', 'SLM', 'HRM')
        """
        if force_mode:
            return force_mode
        
        if not self.config.use_cognitive_routing:
            return self.config.default_cognitive_mode
        
        # Use model to analyze complexity
        analysis_prompt = f"""Analyze the complexity of this task and classify it:

Task: {prompt}

Complexity levels:
- RCL (Reactive): Simple, single-step tasks (e.g., "what is 2+2?")
- SLM (Strategic): Medium complexity, 2-3 steps (e.g., "find and summarize")
- HRM (High Reasoning): Complex, multi-step reasoning (e.g., research + analysis + synthesis)

Classification:"""
        
        # Generate with model (use HRM for analysis)
        with torch.no_grad():
            # Encode prompt
            if self.tokenizer:
                input_ids = self.tokenizer.encode(analysis_prompt)
                input_ids = torch.tensor([input_ids]).to(self.model.device)
            else:
                # Fallback: simple heuristic
                return self._heuristic_complexity(prompt)
            
            # Force HRM mode for analysis
            if hasattr(self.model, 'set_mode'):
                self.model.set_mode('HRM')
            
            # Generate
            output = self.model.generate(
                input_ids,
                max_new_tokens=10,
                temperature=0.3,  # Low temperature for classification
            )
            
            # Decode
            if self.tokenizer:
                response = self.tokenizer.decode(output[0])
            else:
                response = ""
            
            # Reset model mode
            if hasattr(self.model, 'set_mode'):
                self.model.set_mode(None)
        
        # Parse response
        response = response.upper()
        if 'HRM' in response:
            return 'HRM'
        elif 'SLM' in response:
            return 'SLM'
        elif 'RCL' in response:
            return 'RCL'
        else:
            return self.config.default_cognitive_mode
    
    def _heuristic_complexity(self, prompt: str) -> str:
        """Fallback heuristic for complexity estimation."""
        # Simple heuristics
        prompt_lower = prompt.lower()
        
        # Keywords indicating complexity
        complex_keywords = [
            'analyze', 'compare', 'research', 'explain why',
            'multiple', 'several', 'all', 'comprehensive'
        ]
        simple_keywords = [
            'what is', 'calculate', 'convert', 'find'
        ]
        
        # Check for complex keywords
        if any(kw in prompt_lower for kw in complex_keywords):
            return 'HRM'
        
        # Check for simple keywords
        if any(kw in prompt_lower for kw in simple_keywords):
            return 'RCL'
        
        # Default to SLM
        return 'SLM'
    
    def _create_plan(
        self,
        prompt: str,
        cognitive_mode: str,
        max_steps: int,
        available_tools: Optional[List[str]] = None,
    ) -> TaskPlan:
        """
        Create execution plan using task planner.
        
        Args:
            prompt: User query
            cognitive_mode: Determined cognitive mode
            max_steps: Maximum steps allowed
            available_tools: Tool whitelist
        
        Returns:
            TaskPlan
        """
        return self.planner.create_plan(
            prompt=prompt,
            cognitive_mode=cognitive_mode,
            max_steps=max_steps,
            available_tools=available_tools or self.registry.list_tools(),
            conversation_context=self.memory.get_context() if self.memory else None,
        )
    
    def _validate_plan(self, plan: TaskPlan) -> Dict[str, Any]:
        """
        Validate execution plan for safety.
        
        Args:
            plan: Plan to validate
        
        Returns:
            {'valid': bool, 'reason': str}
        """
        # Check cost budget
        if self.config.enable_cost_tracking:
            if plan.estimated_cost > self.config.max_cost_per_query:
                return {
                    'valid': False,
                    'reason': f"Estimated cost ${plan.estimated_cost:.2f} exceeds budget ${self.config.max_cost_per_query:.2f}"
                }
        
        # Validate each step
        for step in plan.steps:
            # Check tool exists
            if not self.registry.has_tool(step.tool_name):
                return {
                    'valid': False,
                    'reason': f"Unknown tool: {step.tool_name}"
                }
            
            # Validate arguments
            if self.validator:
                validation = self.validator.validate_tool_call(
                    step.tool_name,
                    step.arguments,
                )
                if not validation['valid']:
                    return {
                        'valid': False,
                        'reason': f"Step {step.step_id}: {validation['reason']}"
                    }
        
        return {'valid': True, 'reason': ''}
    
    def _execute_plan(self, plan: TaskPlan) -> List[Dict]:
        """
        Execute plan and return trace.
        
        Args:
            plan: Execution plan
        
        Returns:
            List of execution steps with results
        """
        execution_trace = []
        step_results = {}  # step_id -> result
        
        # Determine execution order
        if self.config.enable_parallel_execution and plan.parallel_groups:
            # Execute in parallel groups
            for group_indices in plan.parallel_groups:
                group_steps = [plan.steps[i] for i in group_indices]
                group_results = self._execute_parallel_steps(group_steps, step_results)
                
                for step, result in zip(group_steps, group_results):
                    step_results[step.step_id] = result
                    execution_trace.append(result)
        else:
            # Sequential execution
            for step in plan.steps:
                result = self._execute_single_step(step, step_results)
                step_results[step.step_id] = result
                execution_trace.append(result)
        
        return execution_trace
    
    def _execute_single_step(
        self,
        step: PlanStep,
        previous_results: Dict[int, Dict],
    ) -> Dict:
        """
        Execute a single step.
        
        Args:
            step: Step to execute
            previous_results: Results from previous steps
        
        Returns:
            Execution result dict
        """
        start_time = time.time()
        
        try:
            # Get tool
            tool = self.registry.get_tool(step.tool_name)
            if not tool:
                raise ValueError(f"Tool not found: {step.tool_name}")
            
            # Resolve dependencies (substitute results from previous steps)
            arguments = self._resolve_arguments(step.arguments, previous_results)
            
            # Execute tool (with timeout and sandboxing)
            if self.sandbox and self.config.enable_sandboxing:
                result = self.sandbox.execute_safe(
                    tool,
                    arguments,
                    timeout=self.config.tool_timeout_seconds,
                )
            else:
                result = tool.execute(**arguments)
            
            # Track cost
            cost = 0.0
            if self.cost_estimator:
                cost = self.cost_estimator.estimate(step.tool_name, arguments)
            
            return {
                'step_id': step.step_id,
                'tool_name': step.tool_name,
                'arguments': arguments,
                'result': result.output if result.success else None,
                'success': result.success,
                'error': result.error if not result.success else None,
                'time_seconds': time.time() - start_time,
                'cost': cost,
                'cognitive_mode': 'auto',  # Could track which mode executed this
            }
        
        except Exception as e:
            logger.error(f"Step {step.step_id} failed: {e}", exc_info=True)
            return {
                'step_id': step.step_id,
                'tool_name': step.tool_name,
                'arguments': step.arguments,
                'result': None,
                'success': False,
                'error': str(e),
                'time_seconds': time.time() - start_time,
                'cost': 0.0,
                'cognitive_mode': 'auto',
            }
    
    def _execute_parallel_steps(
        self,
        steps: List[PlanStep],
        previous_results: Dict[int, Dict],
    ) -> List[Dict]:
        """
        Execute multiple steps in parallel.
        
        Args:
            steps: Steps to execute
            previous_results: Previous step results
        
        Returns:
            List of results (same order as steps)
        """
        # Simple sequential fallback for now
        # TODO: Implement true parallel execution with asyncio
        return [self._execute_single_step(step, previous_results) for step in steps]
    
    def _resolve_arguments(
        self,
        arguments: Dict[str, Any],
        previous_results: Dict[int, Dict],
    ) -> Dict[str, Any]:
        """
        Resolve argument references to previous step results.
        
        Format: {"arg": "$step_2.result"} -> {"arg": <result from step 2>}
        
        Args:
            arguments: Raw arguments with possible references
            previous_results: Previous step results
        
        Returns:
            Resolved arguments
        """
        resolved = {}
        
        for key, value in arguments.items():
            if isinstance(value, str) and value.startswith('$step_'):
                # Parse reference: $step_2.result
                parts = value[1:].split('.')
                if len(parts) >= 2:
                    step_id = int(parts[0].replace('step_', ''))
                    field = parts[1]
                    
                    if step_id in previous_results:
                        resolved[key] = previous_results[step_id].get(field)
                    else:
                        resolved[key] = value  # Keep original if not found
                else:
                    resolved[key] = value
            else:
                resolved[key] = value
        
        return resolved
    
    def _synthesize_answer(
        self,
        prompt: str,
        execution_trace: List[Dict],
        cognitive_mode: str,
    ) -> str:
        """
        Synthesize final answer from execution trace.
        
        Uses SLM or HRM to generate natural language response.
        
        Args:
            prompt: Original query
            execution_trace: Tool execution results
            cognitive_mode: Mode for synthesis
        
        Returns:
            Final answer string
        """
        # Build synthesis prompt
        tool_results_text = ""
        for step in execution_trace:
            if step['success']:
                tool_results_text += f"\n{step['tool_name']}: {step['result']}"
            else:
                tool_results_text += f"\n{step['tool_name']}: [ERROR] {step['error']}"
        
        synthesis_prompt = f"""Given the user query and tool execution results, provide a natural, helpful answer.

User Query: {prompt}

Tool Results:{tool_results_text}

Answer:"""
        
        # Generate with model
        with torch.no_grad():
            if self.tokenizer:
                input_ids = self.tokenizer.encode(synthesis_prompt)
                input_ids = torch.tensor([input_ids]).to(self.model.device)
            else:
                # Fallback: return tool results directly
                return tool_results_text.strip()
            
            # Use SLM for synthesis (balanced speed/quality)
            if hasattr(self.model, 'set_mode'):
                self.model.set_mode('SLM')
            
            # Generate
            output = self.model.generate(
                input_ids,
                max_new_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
            )
            
            # Decode
            if self.tokenizer:
                answer = self.tokenizer.decode(output[0])
            else:
                answer = ""
            
            # Reset mode
            if hasattr(self.model, 'set_mode'):
                self.model.set_mode(None)
        
        return answer.strip()
    
    # ========================================================================
    # Tool Registration
    # ========================================================================
    
    def register_tool(self, tool, tool_name: Optional[str] = None):
        """
        Register a tool with the orchestra.
        
        Args:
            tool: Tool instance or class
            tool_name: Optional custom name
        
        Example:
            >>> from shallowseek.agentic.tools import Calculator
            >>> orchestra.register_tool(Calculator())
        """
        self.registry.register(tool, tool_name)
    
    def register_default_tools(self):
        """Register default core tools."""
        from .tools.calculator import Calculator
        from .tools.search import WebSearch
        from .tools.code_exec import CodeExecutor
        from .tools.file_ops import FileOperations
        from .tools.data_analyzer import DataAnalyzer
        
        self.register_tool(Calculator())
        self.register_tool(WebSearch())
        self.register_tool(CodeExecutor())
        self.register_tool(FileOperations())
        self.register_tool(DataAnalyzer())
        
        logger.info("Registered 5 core tools")
    
    # ========================================================================
    # Statistics & Monitoring
    # ========================================================================
    
    def get_statistics(self) -> Dict:
        """Get orchestra statistics."""
        return {
            'total_queries': self.total_queries,
            'total_tool_calls': self.total_tool_calls,
            'total_cost': self.total_cost,
            'avg_cost_per_query': self.total_cost / self.total_queries if self.total_queries > 0 else 0,
            'current_turn': self.current_turn,
            'tool_stats': {name: stats.to_dict() for name, stats in self.tool_stats.items()},
        }
    
    def reset_statistics(self):
        """Reset statistics counters."""
        self.total_queries = 0
        self.total_tool_calls = 0
        self.total_cost = 0.0
        self.tool_stats.clear()
    
    # ========================================================================
    # Context Management
    # ========================================================================
    
    def start_conversation(self, conversation_id: str):
        """Start new conversation."""
        self.conversation_id = conversation_id
        self.current_turn = 0
        if self.memory:
            self.memory.clear()
    
    def end_conversation(self):
        """End current conversation and save to long-term memory."""
        if self.memory and self.conversation_id:
            # Save conversation to long-term storage
            self.memory.save_conversation(self.conversation_id)
        
        self.conversation_id = None
        self.current_turn = 0
    
    def get_conversation_context(self) -> Optional[str]:
        """Get current conversation context."""
        if self.memory:
            return self.memory.get_context()
        return None
    
    # ========================================================================
    # Async Interface (for parallel execution)
    # ========================================================================
    
    async def execute_async(
        self,
        prompt: str,
        **kwargs,
    ) -> ExecutionResult:
        """
        Async version of execute() for parallel requests.
        
        Args:
            prompt: User query
            **kwargs: Same as execute()
        
        Returns:
            ExecutionResult
        
        Example:
            >>> import asyncio
            >>> 
            >>> async def main():
            ...     results = await asyncio.gather(
            ...         orchestra.execute_async("Calculate 15 * 23"),
            ...         orchestra.execute_async("What's the weather?"),
            ...     )
            ...     for result in results:
            ...         print(result.final_answer)
            >>> 
            >>> asyncio.run(main())
        """
        # For now, wrap sync execute in async
        # TODO: Implement true async execution
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            self.execute,
            prompt,
            **kwargs,
        )
    
    # ========================================================================
    # Debugging & Visualization
    # ========================================================================
    
    def visualize_plan(self, plan: TaskPlan) -> str:
        """
        Create ASCII visualization of execution plan.
        
        Args:
            plan: Plan to visualize
        
        Returns:
            ASCII diagram
        
        Example:
            >>> plan = orchestra._create_plan("Complex task", "HRM", 10)
            >>> print(orchestra.visualize_plan(plan))
        """
        lines = []
        lines.append("=" * 60)
        lines.append(f"Execution Plan ({len(plan.steps)} steps)")
        lines.append(f"Estimated: ${plan.estimated_cost:.3f}, {plan.estimated_time_seconds:.1f}s")
        lines.append("=" * 60)
        
        for step in plan.steps:
            deps = f" (depends on: {step.depends_on})" if step.depends_on else ""
            lines.append(f"\nStep {step.step_id}: {step.tool_name}{deps}")
            lines.append(f"  Description: {step.description}")
            lines.append(f"  Arguments: {step.arguments}")
            lines.append(f"  Est. cost: ${step.estimated_cost:.3f}, time: {step.estimated_time_seconds:.1f}s")
        
        # Show parallel groups
        if plan.parallel_groups:
            lines.append("\nParallel Execution Groups:")
            for i, group in enumerate(plan.parallel_groups):
                lines.append(f"  Group {i+1}: Steps {group} (can run concurrently)")
        
        lines.append("=" * 60)
        return "\n".join(lines)
    
    def visualize_trace(self, trace: List[Dict]) -> str:
        """
        Create ASCII visualization of execution trace.
        
        Args:
            trace: Execution trace
        
        Returns:
            ASCII diagram
        """
        lines = []
        lines.append("=" * 60)
        lines.append(f"Execution Trace ({len(trace)} steps)")
        lines.append("=" * 60)
        
        for step in trace:
            status = "✓" if step['success'] else "✗"
            lines.append(f"\n{status} Step {step['step_id']}: {step['tool_name']}")
            lines.append(f"  Time: {step['time_seconds']:.2f}s, Cost: ${step['cost']:.3f}")
            
            if step['success']:
                result_preview = str(step['result'])[:100]
                lines.append(f"  Result: {result_preview}...")
            else:
                lines.append(f"  Error: {step['error']}")
        
        lines.append("=" * 60)
        return "\n".join(lines)
    
    def debug_execution(
        self,
        prompt: str,
        verbose: bool = True,
        **kwargs,
    ) -> ExecutionResult:
        """
        Execute with detailed debugging output.
        
        Args:
            prompt: Query to execute
            verbose: Print detailed logs
            **kwargs: Additional execute() arguments
        
        Returns:
            ExecutionResult
        
        Example:
            >>> result = orchestra.debug_execution(
            ...     "Calculate 15 * 23 and search for 'pytorch'",
            ...     verbose=True,
            ... )
        """
        if verbose:
            print("\n" + "=" * 60)
            print("DEBUG EXECUTION")
            print("=" * 60)
            print(f"Query: {prompt}")
        
        # Enable detailed logging
        original_level = logger.level
        logger.setLevel(logging.DEBUG)
        
        try:
            # Execute
            result = self.execute(prompt, return_plan=True, **kwargs)
            
            if verbose:
                print("\n--- TASK ANALYSIS ---")
                if result.plan:
                    print(f"Cognitive Mode: {result.plan.cognitive_mode}")
                    print(self.visualize_plan(result.plan))
                
                print("\n--- EXECUTION ---")
                if result.execution_trace:
                    print(self.visualize_trace(result.execution_trace))
                
                print("\n--- RESULT ---")
                print(f"Success: {result.success}")
                print(f"Answer: {result.final_answer}")
                print(f"Tools Used: {result.tools_used}")
                print(f"Total Time: {result.total_time_seconds:.2f}s")
                print(f"Total Cost: ${result.total_cost:.3f}")
                print(f"Cognitive Modes: {result.cognitive_modes_used}")
                
                if result.error:
                    print(f"Error: {result.error}")
                
                print("=" * 60)
            
            return result
        
        finally:
            # Restore logging level
            logger.setLevel(original_level)
    
    # ========================================================================
    # Export & Serialization
    # ========================================================================
    
    def export_execution(
        self,
        result: ExecutionResult,
        path: str,
        format: Literal['json', 'yaml', 'markdown'] = 'json',
    ):
        """
        Export execution result to file.
        
        Args:
            result: Execution result
            path: Output path
            format: Export format
        
        Example:
            >>> result = orchestra.execute("Complex task")
            >>> orchestra.export_execution(result, 'result.json')
        """
        import json
        from pathlib import Path
        
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == 'json':
            with open(output_path, 'w') as f:
                json.dump(result.to_dict(), f, indent=2)
        
        elif format == 'yaml':
            import yaml
            with open(output_path, 'w') as f:
                yaml.dump(result.to_dict(), f)
        
        elif format == 'markdown':
            md_lines = [
                f"# Execution Report",
                f"\n## Query",
                f"(Original query would be stored in result)",
                f"\n## Result",
                f"**Success:** {result.success}",
                f"**Answer:** {result.final_answer}",
                f"\n## Execution Details",
                f"- **Tools Used:** {', '.join(result.tools_used)}",
                f"- **Total Time:** {result.total_time_seconds:.2f}s",
                f"- **Total Cost:** ${result.total_cost:.3f}",
                f"- **Cognitive Modes:** {result.cognitive_modes_used}",
                f"\n## Execution Trace",
            ]
            
            for i, step in enumerate(result.execution_trace):
                status = "✓" if step['success'] else "✗"
                md_lines.append(f"\n### {status} Step {i+1}: {step['tool_name']}")
                md_lines.append(f"- **Time:** {step['time_seconds']:.2f}s")
                md_lines.append(f"- **Cost:** ${step['cost']:.3f}")
                if step['success']:
                    md_lines.append(f"- **Result:** {step['result']}")
                else:
                    md_lines.append(f"- **Error:** {step['error']}")
            
            with open(output_path, 'w') as f:
                f.write('\n'.join(md_lines))
        
        logger.info(f"Exported execution to {output_path}")
    
    def save_state(self, path: str):
        """
        Save orchestra state (memory, statistics).
        
        Args:
            path: Save path
        
        Example:
            >>> orchestra.save_state('orchestra_state.json')
        """
        import json
        
        state = {
            'config': self.config.to_dict(),
            'statistics': self.get_statistics(),
            'conversation_id': self.conversation_id,
            'current_turn': self.current_turn,
        }
        
        if self.memory:
            state['memory'] = self.memory.to_dict()
        
        with open(path, 'w') as f:
            json.dump(state, f, indent=2)
        
        logger.info(f"Saved state to {path}")
    
    def load_state(self, path: str):
        """
        Load orchestra state.
        
        Args:
            path: Load path
        
        Example:
            >>> orchestra.load_state('orchestra_state.json')
        """
        import json
        
        with open(path, 'r') as f:
            state = json.load(f)
        
        # Restore statistics
        self.total_queries = state['statistics'].get('total_queries', 0)
        self.total_tool_calls = state['statistics'].get('total_tool_calls', 0)
        self.total_cost = state['statistics'].get('total_cost', 0.0)
        
        # Restore conversation state
        self.conversation_id = state.get('conversation_id')
        self.current_turn = state.get('current_turn', 0)
        
        # Restore memory
        if self.memory and 'memory' in state:
            self.memory.from_dict(state['memory'])
        
        logger.info(f"Loaded state from {path}")
    
    # ========================================================================
    # Advanced Features
    # ========================================================================
    
    def batch_execute(
        self,
        prompts: List[str],
        max_parallel: int = 3,
        **kwargs,
    ) -> List[ExecutionResult]:
        """
        Execute multiple prompts in batch.
        
        Args:
            prompts: List of queries
            max_parallel: Maximum concurrent executions
            **kwargs: Additional execute() arguments
        
        Returns:
            List of results
        
        Example:
            >>> results = orchestra.batch_execute([
            ...     "Calculate 15 * 23",
            ...     "What's the weather in Jakarta?",
            ...     "Search for 'pytorch'",
            ... ])
        """
        results = []
        
        # Simple sequential execution for now
        # TODO: Implement true parallel batching
        for prompt in prompts:
            result = self.execute(prompt, **kwargs)
            results.append(result)
        
        return results
    
    def stream_execute(
        self,
        prompt: str,
        callback: Callable[[Dict], None],
        **kwargs,
    ) -> ExecutionResult:
        """
        Execute with streaming callbacks for progress updates.
        
        Args:
            prompt: Query
            callback: Function called with progress updates
            **kwargs: Additional execute() arguments
        
        Returns:
            ExecutionResult
        
        Example:
            >>> def on_progress(event):
            ...     print(f"Event: {event['type']}, Data: {event['data']}")
            >>> 
            >>> result = orchestra.stream_execute(
            ...     "Complex task",
            ...     callback=on_progress,
            ... )
        """
        # Send start event
        callback({'type': 'start', 'data': {'prompt': prompt}})
        
        # Execute with manual step tracking
        # (Would need to modify _execute_plan to support callbacks)
        result = self.execute(prompt, **kwargs)
        
        # Send complete event
        callback({'type': 'complete', 'data': result.to_dict()})
        
        return result
    
    def explain_reasoning(self, result: ExecutionResult) -> str:
        """
        Generate explanation of reasoning process.
        
        Args:
            result: Execution result
        
        Returns:
            Human-readable explanation
        
        Example:
            >>> result = orchestra.execute("Complex query")
            >>> explanation = orchestra.explain_reasoning(result)
            >>> print(explanation)
        """
        lines = []
        lines.append("# Reasoning Process\n")
        
        if result.plan:
            lines.append(f"## Task Analysis")
            lines.append(f"The task was classified as **{result.plan.cognitive_mode}** complexity.")
            lines.append(f"I planned {len(result.plan.steps)} steps to solve it.\n")
        
        lines.append("## Execution Steps\n")
        
        for i, step in enumerate(result.execution_trace):
            lines.append(f"### Step {i+1}: {step['tool_name']}")
            lines.append(f"I used the `{step['tool_name']}` tool because:")
            lines.append(f"- It was needed to {step.get('description', 'process this part of the task')}")
            
            if step['success']:
                lines.append(f"- The tool returned: {step['result'][:100]}...")
            else:
                lines.append(f"- However, it failed with error: {step['error']}")
            
            lines.append("")
        
        lines.append("## Final Answer")
        lines.append(f"Based on the {len(result.tools_used)} tools I used, ")
        lines.append(f"I synthesized the final answer: {result.final_answer}")
        
        return "\n".join(lines)


# ============================================================================
# Helper Functions
# ============================================================================

def create_orchestra_from_config(
    model: nn.Module,
    config_path: str,
    tokenizer = None,
) -> ToolOrchestra:
    """
    Create ToolOrchestra from configuration file.
    
    Args:
        model: ShallowSeek model
        config_path: Path to YAML/JSON config
        tokenizer: Optional tokenizer
    
    Returns:
        Configured ToolOrchestra
    
    Example:
        >>> orchestra = create_orchestra_from_config(
        ...     model=shallowseek,
        ...     config_path='orchestra_config.yaml',
        ... )
    """
    import yaml
    import json
    from pathlib import Path
    
    config_file = Path(config_path)
    
    if config_file.suffix == '.yaml' or config_file.suffix == '.yml':
        with open(config_file) as f:
            config_dict = yaml.safe_load(f)
    else:  # JSON
        with open(config_file) as f:
            config_dict = json.load(f)
    
    # Create config object
    config = OrchestraConfig(**config_dict)
    
    return ToolOrchestra(
        model=model,
        config=config,
        tokenizer=tokenizer,
    )


def benchmark_orchestra(
    orchestra: ToolOrchestra,
    test_queries: List[str],
    runs_per_query: int = 3,
) -> Dict:
    """
    Benchmark orchestra performance.
    
    Args:
        orchestra: Orchestra to benchmark
        test_queries: Test queries
        runs_per_query: Runs per query for averaging
    
    Returns:
        Benchmark statistics
    
    Example:
        >>> stats = benchmark_orchestra(
        ...     orchestra,
        ...     test_queries=["Calculate 15 * 23", "Search for 'AI'"],
        ... )
        >>> print(f"Avg latency: {stats['avg_latency_ms']:.1f}ms")
    """
    import numpy as np
    
    results = {
        'total_queries': len(test_queries) * runs_per_query,
        'latencies': [],
        'costs': [],
        'success_rate': 0.0,
        'tool_usage': {},
    }
    
    successful = 0
    
    for query in test_queries:
        for _ in range(runs_per_query):
            result = orchestra.execute(query)
            
            results['latencies'].append(result.total_time_seconds * 1000)  # ms
            results['costs'].append(result.total_cost)
            
            if result.success:
                successful += 1
            
            # Track tool usage
            for tool in result.tools_used:
                results['tool_usage'][tool] = results['tool_usage'].get(tool, 0) + 1
    
    results['success_rate'] = successful / results['total_queries']
    results['avg_latency_ms'] = np.mean(results['latencies'])
    results['p50_latency_ms'] = np.percentile(results['latencies'], 50)
    results['p95_latency_ms'] = np.percentile(results['latencies'], 95)
    results['avg_cost'] = np.mean(results['costs'])
    results['total_cost'] = np.sum(results['costs'])
    
    return results
