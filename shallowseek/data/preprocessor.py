"""
Data Preprocessor - Context Engineering
========================================

Handles prompt formatting, context construction, and data augmentation.

Key Features:
1. Prompt Templates: System/User/Assistant formatting
2. Context Windowing: Efficient long-context handling
3. Tool Integration: Format tool calls/results
4. Data Augmentation: Paraphrasing, backtranslation
5. Quality Filtering: Remove low-quality examples

Templates:
- ChatML style: <|system|> ... <|user|> ... <|assistant|> ...
- Tool-augmented: Interleaved tool calls
- Chain-of-thought: <think> ... </think> reasoning
- Multi-turn: Conversation history management

References:
- Prompt Engineering Guide
- ChatML format
- LangChain prompt templates
"""

import torch
from typing import List, Dict, Optional, Tuple, Union, Callable
import re
import random
from dataclasses import dataclass
from enum import Enum


# ============================================================================
# Prompt Templates
# ============================================================================

class PromptTemplate:
    """
    Template for formatting prompts.

    Supports various formats (ChatML, Alpaca, etc.)
    """

    def __init__(
        self,
        template: str,
        input_variables: List[str],
        template_format: str = 'f-string',
    ):
        """
        Args:
            template: Template string
            input_variables: Variable names in template
            template_format: 'f-string' or 'jinja2'
        """
        self.template = template
        self.input_variables = input_variables
        self.template_format = template_format

    def format(self, **kwargs) -> str:
        """
        Format template with variables.

        Args:
            **kwargs: Variable values

        Returns:
            Formatted prompt
        """
        # Check all variables provided
        missing = set(self.input_variables) - set(kwargs.keys())
        if missing:
            raise ValueError(f"Missing variables: {missing}")

        if self.template_format == 'f-string':
            return self.template.format(**kwargs)
        else:
            raise NotImplementedError(f"Format {self.template_format} not supported")

    @classmethod
    def chatml(cls) -> 'PromptTemplate':
        """ChatML style template."""
        template = (
            "<|system|>{system}\n"
            "<|user|>{user}\n"
            "<|assistant|>{assistant}"
        )
        return cls(template, ['system', 'user', 'assistant'])

    @classmethod
    def alpaca(cls) -> 'PromptTemplate':
        """Alpaca style template."""
        template = (
            "### Instruction:\n{instruction}\n\n"
            "### Input:\n{input}\n\n"
            "### Response:\n{response}"
        )
        return cls(template, ['instruction', 'input', 'response'])

    @classmethod
    def tool_augmented(cls) -> 'PromptTemplate':
        """Template with tool calls."""
        template = (
            "<|user|>{user}\n"
            "<think>{reasoning}</think>\n"
            "<tool_call>{tool_call}</tool_call>\n"
            "<tool_result>{tool_result}</tool_result>\n"
            "<|assistant|>{assistant}"
        )
        return cls(template, ['user', 'reasoning', 'tool_call', 'tool_result', 'assistant'])


# ============================================================================
# Context Window Manager
# ============================================================================

class ContextWindowManager:
    """
    Manage long contexts with sliding windows.

    Strategies:
    - Truncation: Keep most recent tokens
    - Summarization: Compress old context
    - Chunking: Split into overlapping chunks
    """

    def __init__(
        self,
        max_length: int = 2048,
        strategy: str = 'truncate',  # 'truncate', 'summarize', 'chunk'
        overlap: int = 128,
    ):
        """
        Args:
            max_length: Maximum context length
            strategy: Windowing strategy
            overlap: Overlap between chunks (for chunking strategy)
        """
        self.max_length = max_length
        self.strategy = strategy
        self.overlap = overlap

    def apply(
        self,
        token_ids: List[int],
        prioritize_recent: bool = True,
    ) -> Union[List[int], List[List[int]]]:
        """
        Apply context windowing.

        Args:
            token_ids: Input token IDs
            prioritize_recent: Keep recent tokens (vs oldest)

        Returns:
            Processed token IDs (single list or list of chunks)
        """
        if len(token_ids) <= self.max_length:
            return token_ids

        if self.strategy == 'truncate':
            if prioritize_recent:
                # Keep most recent
                return token_ids[-self.max_length:]
            else:
                # Keep oldest
                return token_ids[:self.max_length]

        elif self.strategy == 'summarize':
            # Would call summarization model
            # For now, simple truncation
            return token_ids[-self.max_length:]

        elif self.strategy == 'chunk':
            # Create overlapping chunks
            chunks = []
            start = 0

            while start < len(token_ids):
                end = min(start + self.max_length, len(token_ids))
                chunks.append(token_ids[start:end])

                if end == len(token_ids):
                    break

                start += self.max_length - self.overlap

            return chunks

        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")


# ============================================================================
# Conversation Formatter
# ============================================================================

@dataclass
class Message:
    """Single message in conversation."""
    role: str  # 'system', 'user', 'assistant'
    content: str
    tool_calls: Optional[List[Dict]] = None
    tool_results: Optional[List[Dict]] = None


class ConversationFormatter:
    """
    Format multi-turn conversations.

    Handles:
    - Role tokens
    - Tool interleaving
    - Context management
    """

    def __init__(
        self,
        template: Optional[PromptTemplate] = None,
        add_generation_prompt: bool = True,
    ):
        """
        Args:
            template: Prompt template
            add_generation_prompt: Add assistant prompt at end
        """
        self.template = template or PromptTemplate.chatml()
        self.add_generation_prompt = add_generation_prompt

    def format_conversation(
        self,
        messages: List[Message],
    ) -> str:
        """
        Format conversation into prompt.

        Args:
            messages: List of messages

        Returns:
            Formatted prompt string
        """
        formatted_parts = []

        for msg in messages:
            # Role prefix
            formatted_parts.append(f"<|{msg.role}|>")

            # Message content
            if msg.role == 'assistant' and msg.tool_calls:
                # Assistant with tool calls
                formatted_parts.append(msg.content)

                for tool_call in msg.tool_calls:
                    formatted_parts.append(
                        f"<tool_call>{tool_call['function']}({tool_call['arguments']})</tool_call>"
                    )

            elif msg.tool_results:
                # Tool results
                for result in msg.tool_results:
                    formatted_parts.append(
                        f"<tool_result>{result['output']}</tool_result>"
                    )

            else:
                # Regular message
                formatted_parts.append(msg.content)

            formatted_parts.append("\n")

        # Add generation prompt
        if self.add_generation_prompt:
            formatted_parts.append("<|assistant|>")

        return ''.join(formatted_parts)

    def parse_conversation(
        self,
        text: str,
    ) -> List[Message]:
        """
        Parse formatted conversation back into messages.

        Args:
            text: Formatted conversation

        Returns:
            List of Message objects
        """
        # Split by role markers
        pattern = r'<\|(\w+)\|>'
        parts = re.split(pattern, text)

        messages = []
        current_role = None

        for i, part in enumerate(parts):
            if i % 2 == 1:  # Role
                current_role = part
            elif current_role and part.strip():  # Content
                # Parse tool calls/results
                tool_calls = self._extract_tool_calls(part)
                tool_results = self._extract_tool_results(part)

                # Remove tool markers from content
                content = re.sub(r'<tool_call>.*?</tool_call>', '', part)
                content = re.sub(r'<tool_result>.*?</tool_result>', '', content)
                content = content.strip()

                messages.append(Message(
                    role=current_role,
                    content=content,
                    tool_calls=tool_calls if tool_calls else None,
                    tool_results=tool_results if tool_results else None,
                ))

        return messages

    def _extract_tool_calls(self, text: str) -> List[Dict]:
        """Extract tool calls from text."""
        pattern = r'<tool_call>(.*?)</tool_call>'
        matches = re.findall(pattern, text)

        tool_calls = []
        for match in matches:
            # Parse function(args)
            func_match = re.match(r'(\w+)\((.*?)\)', match)
            if func_match:
                tool_calls.append({
                    'function': func_match.group(1),
                    'arguments': func_match.group(2),
                })

        return tool_calls

    def _extract_tool_results(self, text: str) -> List[Dict]:
        """Extract tool results from text."""
        pattern = r'<tool_result>(.*?)</tool_result>'
        matches = re.findall(pattern, text)

        return [{'output': m} for m in matches]


# ============================================================================
# Data Augmentation
# ============================================================================

class DataAugmenter:
    """
    Augment training data for better generalization.

    Methods:
    - Paraphrasing: Rephrase instructions
    - Format variation: Different prompt formats
    - Negative sampling: Add hard negatives
    """

    def __init__(
        self,
        augmentation_prob: float = 0.5,
    ):
        """
        Args:
            augmentation_prob: Probability of applying augmentation
        """
        self.augmentation_prob = augmentation_prob

    def augment(
        self,
        example: Dict,
        methods: Optional[List[str]] = None,
    ) -> List[Dict]:
        """
        Augment a single example.

        Args:
            example: {'input': str, 'output': str}
            methods: Augmentation methods to apply

        Returns:
            List of augmented examples (including original)
        """
        if methods is None:
            methods = ['paraphrase', 'format']

        augmented = [example]  # Include original

        for method in methods:
            if random.random() < self.augmentation_prob:
                if method == 'paraphrase':
                    aug = self._paraphrase(example)
                elif method == 'format':
                    aug = self._vary_format(example)
                elif method == 'negative':
                    aug = self._add_negative(example)
                else:
                    continue

                if aug:
                    augmented.append(aug)

        return augmented

    def _paraphrase(self, example: Dict) -> Optional[Dict]:
        """Paraphrase the input."""
        # Simple paraphrasing (would use model in practice)
        paraphrases = {
            'what is': 'tell me',
            'how do': 'how can I',
            'calculate': 'compute',
            'find': 'determine',
        }

        input_text = example['input']
        for original, replacement in paraphrases.items():
            if original in input_text.lower():
                input_text = input_text.lower().replace(original, replacement)
                break

        if input_text != example['input']:
            return {
                'input': input_text,
                'output': example['output'],
            }

        return None

    def _vary_format(self, example: Dict) -> Optional[Dict]:
        """Vary prompt format."""
        # Add/remove politeness markers
        input_text = example['input']

        if random.random() < 0.5:
            # Add politeness
            input_text = "Please " + input_text.lower()
        else:
            # Remove politeness
            input_text = input_text.replace("Please ", "")
            input_text = input_text.replace("Could you ", "")

        return {
            'input': input_text,
            'output': example['output'],
        }

    def _add_negative(self, example: Dict) -> Optional[Dict]:
        """Add hard negative example."""
        # Create wrong answer example
        # (Would use more sophisticated methods in practice)
        return None


# ============================================================================
# Quality Filter
# ============================================================================

class QualityFilter:
    """
    Filter low-quality training examples.

    Checks:
    - Length (too short/long)
    - Toxicity
    - Repetition
    - Format validity
    """

    def __init__(
        self,
        min_length: int = 10,
        max_length: int = 2048,
        max_repetition_ratio: float = 0.5,
    ):
        """
        Args:
            min_length: Minimum input length
            max_length: Maximum total length
            max_repetition_ratio: Max ratio of repeated tokens
        """
        self.min_length = min_length
        self.max_length = max_length
        self.max_repetition_ratio = max_repetition_ratio

    def is_valid(
        self,
        example: Dict,
    ) -> Tuple[bool, Optional[str]]:
        """
        Check if example is valid.

        Args:
            example: {'input': str, 'output': str}

        Returns:
            (is_valid, rejection_reason)
        """
        input_text = example['input']
        output_text = example['output']

        # Length check
        if len(input_text) < self.min_length:
            return False, "input_too_short"

        total_len = len(input_text) + len(output_text)
        if total_len > self.max_length:
            return False, "total_too_long"

        # Repetition check
        if self._check_repetition(output_text):
            return False, "excessive_repetition"

        # Empty check
        if not output_text.strip():
            return False, "empty_output"

        return True, None

    def _check_repetition(self, text: str) -> bool:
        """Check for excessive repetition."""
        words = text.split()
        if len(words) < 10:
            return False

        # Count unique words
        unique_ratio = len(set(words)) / len(words)

        return unique_ratio < (1 - self.max_repetition_ratio)


# ============================================================================
# Main Preprocessor
# ============================================================================

class DataPreprocessor:
    """
    Main preprocessor combining all components.

    Pipeline:
    1. Quality filtering
    2. Context windowing
    3. Prompt formatting
    4. Optional augmentation
    """

    def __init__(
        self,
        tokenizer,
        max_length: int = 2048,
        apply_augmentation: bool = False,
        apply_quality_filter: bool = True,
    ):
        """
        Args:
            tokenizer: Tokenizer instance
            max_length: Maximum sequence length
            apply_augmentation: Apply data augmentation
            apply_quality_filter: Apply quality filtering
        """
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Components
        self.context_manager = ContextWindowManager(max_length)
        self.conversation_formatter = ConversationFormatter()
        self.augmenter = DataAugmenter() if apply_augmentation else None
        self.quality_filter = QualityFilter() if apply_quality_filter else None

    def process_example(
        self,
        example: Dict,
        format_type: str = 'chatml',
    ) -> Optional[Dict]:
        """
        Process single example.

        Args:
            example: Raw example
            format_type: Prompt format

        Returns:
            Processed example or None if filtered
        """
        # Quality filter
        if self.quality_filter:
            is_valid, reason = self.quality_filter.is_valid(example)
            if not is_valid:
                return None

        # Format prompt
        if format_type == 'chatml':
            messages = [
                Message('user', example['input']),
                Message('assistant', example['output']),
            ]
            formatted = self.conversation_formatter.format_conversation(messages)
        else:
            # Simple format
            formatted = f"{example['input']}\n{example['output']}"

        # Tokenize
        token_ids = self.tokenizer.encode(formatted)

        # Apply context windowing
        token_ids = self.context_manager.apply(token_ids)

        # If chunked, take first chunk
        if isinstance(token_ids[0], list):
            token_ids = token_ids[0]

        return {
            'input_ids': token_ids,
            'text': formatted,
            'metadata': {
                'original_length': len(example['input']) + len(example['output']),
                'token_length': len(token_ids),
            }
        }

    def process_batch(
        self,
        examples: List[Dict],
    ) -> List[Dict]:
        """Process batch of examples."""
        processed = []

        for example in examples:
            # Augment if enabled
            if self.augmenter:
                augmented = self.augmenter.augment(example)
            else:
                augmented = [example]

            # Process each
            for aug_example in augmented:
                result = self.process_example(aug_example)
                if result:
                    processed.append(result)

        return processed


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == '__main__':
    """
    Example: Preprocess training data
    """
    print("Example: Data Preprocessing")
    print("=" * 50)

    # Mock tokenizer
    class MockTokenizer:
        def encode(self, text):
            return list(range(len(text) // 4))  # Rough estimate

    tokenizer = MockTokenizer()

    # Create preprocessor
    preprocessor = DataPreprocessor(
        tokenizer=tokenizer,
        max_length=512,
        apply_augmentation=True,
        apply_quality_filter=True,
    )

    # Example data
    examples = [
        {'input': 'What is 15 * 23?', 'output': '345'},
        {'input': 'How do I train a neural network?', 'output': 'First, prepare your data...'},
        {'input': 'x' * 3000, 'output': 'Too long'},  # Will be filtered
    ]

    # Process
    print("\nProcessing examples...")
    processed = preprocessor.process_batch(examples)

    print(f"\nOriginal: {len(examples)} examples")
    print(f"Processed: {len(processed)} examples (after filtering & augmentation)")

    for i, p in enumerate(processed[:3]):
        print(f"\nExample {i+1}:")
        print(f"  Token length: {p['metadata']['token_length']}")
        print(f"  Text preview: {p['text'][:100]}...")
