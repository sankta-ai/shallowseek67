"""
Efficient Batching for Inference
=================================

Advanced batching strategies for high-throughput inference:
- Dynamic batching: Group requests by arrival time
- Continuous batching: Add/remove requests mid-generation
- Length bucketing: Group by similar lengths
- Priority scheduling: Handle urgent requests first

Features:
- Minimal padding waste
- High GPU utilization
- Low latency for interactive use
- Fair scheduling

References:
- vLLM: arXiv:2309.06180
- Orca: Continuous batching
"""

import torch
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import deque
import time
import threading
from queue import Queue, PriorityQueue


# ============================================================================
# Request Management
# ============================================================================

@dataclass
class InferenceRequest:
    """
    Single inference request.

    Tracks request state, timing, and results.
    """
    request_id: str
    prompt: str
    max_new_tokens: int

    # Generation config
    temperature: float = 1.0
    top_k: int = 50
    top_p: float = 0.9

    # Scheduling
    priority: int = 0  # Higher = more urgent
    arrival_time: float = field(default_factory=time.time)

    # State
    generated_tokens: List[int] = field(default_factory=list)
    is_finished: bool = False

    # Results
    generated_text: Optional[str] = None
    completion_time: Optional[float] = None

    def get_latency(self) -> Optional[float]:
        """Get request latency in seconds."""
        if self.completion_time:
            return self.completion_time - self.arrival_time
        return None

    def __lt__(self, other):
        """For priority queue (higher priority first)."""
        return self.priority > other.priority


# ============================================================================
# Dynamic Batcher
# ============================================================================

class DynamicBatcher:
    """
    Dynamically batch requests based on arrival time.

    Waits for requests up to max_wait_time, then forms
    a batch and processes it.

    Features:
    - Automatic batch size adjustment
    - Timeout-based batching
    - Length-based bucketing
    """

    def __init__(
        self,
        max_batch_size: int = 32,
        max_wait_ms: float = 10.0,
        enable_length_bucketing: bool = True,
        bucket_size: int = 128,
    ):
        """
        Args:
            max_batch_size: Maximum batch size
            max_wait_ms: Maximum wait time in milliseconds
            enable_length_bucketing: Group by similar lengths
            bucket_size: Bucket granularity for length grouping
        """
        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms / 1000  # Convert to seconds
        self.enable_length_bucketing = enable_length_bucketing
        self.bucket_size = bucket_size

        # Request queues (one per length bucket if enabled)
        if enable_length_bucketing:
            self.queues = {}  # bucket_id -> Queue
        else:
            self.queues = {'default': deque()}

        self.lock = threading.Lock()

    def add_request(self, request: InferenceRequest, prompt_length: int):
        """
        Add request to appropriate queue.

        Args:
            request: Inference request
            prompt_length: Length of tokenized prompt
        """
        with self.lock:
            if self.enable_length_bucketing:
                # Determine bucket
                bucket_id = (prompt_length // self.bucket_size) * self.bucket_size

                if bucket_id not in self.queues:
                    self.queues[bucket_id] = deque()

                self.queues[bucket_id].append(request)
            else:
                self.queues['default'].append(request)

    def get_batch(self) -> Optional[List[InferenceRequest]]:
        """
        Get next batch of requests.

        Returns:
            List of requests to process, or None if no batch ready
        """
        with self.lock:
            # Find queue with requests
            for bucket_id, queue in self.queues.items():
                if not queue:
                    continue

                # Check if should wait for more requests
                first_request = queue[0]
                wait_time = time.time() - first_request.arrival_time

                if len(queue) < self.max_batch_size and wait_time < self.max_wait_ms:
                    # Wait for more
                    continue

                # Form batch
                batch_size = min(self.max_batch_size, len(queue))
                batch = [queue.popleft() for _ in range(batch_size)]

                return batch

        return None

    def get_queue_stats(self) -> Dict:
        """Get queue statistics."""
        with self.lock:
            stats = {}
            total_waiting = 0

            for bucket_id, queue in self.queues.items():
                num_waiting = len(queue)
                total_waiting += num_waiting

                if num_waiting > 0:
                    stats[f'bucket_{bucket_id}'] = {
                        'waiting': num_waiting,
                        'oldest_wait_time': time.time() - queue[0].arrival_time,
                    }

            stats['total_waiting'] = total_waiting

            return stats


# ============================================================================
# Continuous Batcher
# ============================================================================

class ContinuousBatcher:
    """
    Continuous batching: Add/remove requests during generation.

    Unlike dynamic batching which waits to form a batch,
    continuous batching processes requests as they arrive
    and finish.

    Key idea: At each generation step, we can:
    - Add new requests to the batch
    - Remove finished requests from the batch

    This maximizes GPU utilization.
    """

    def __init__(
        self,
        max_batch_size: int = 32,
    ):
        """
        Args:
            max_batch_size: Maximum concurrent requests
        """
        self.max_batch_size = max_batch_size

        # Active batch
        self.active_requests: List[InferenceRequest] = []

        # Waiting queue
        self.waiting_queue = deque()

        self.lock = threading.Lock()

    def add_request(self, request: InferenceRequest) -> bool:
        """
        Add request to batch or queue.

        Args:
            request: Inference request

        Returns:
            True if added to active batch, False if queued
        """
        with self.lock:
            if len(self.active_requests) < self.max_batch_size:
                # Add directly to active batch
                self.active_requests.append(request)
                return True
            else:
                # Queue for later
                self.waiting_queue.append(request)
                return False

    def remove_finished(self) -> List[InferenceRequest]:
        """
        Remove finished requests and backfill from queue.

        Returns:
            List of finished requests
        """
        with self.lock:
            # Find finished
            finished = [r for r in self.active_requests if r.is_finished]

            # Remove from active
            self.active_requests = [r for r in self.active_requests if not r.is_finished]

            # Backfill from queue
            while len(self.active_requests) < self.max_batch_size and self.waiting_queue:
                new_request = self.waiting_queue.popleft()
                self.active_requests.append(new_request)

            return finished

    def get_active_batch(self) -> List[InferenceRequest]:
        """Get current active batch."""
        with self.lock:
            return self.active_requests.copy()

    def get_stats(self) -> Dict:
        """Get batcher statistics."""
        with self.lock:
            return {
                'active': len(self.active_requests),
                'waiting': len(self.waiting_queue),
                'capacity': self.max_batch_size,
                'utilization': len(self.active_requests) / self.max_batch_size,
            }


# ============================================================================
# Priority Scheduler
# ============================================================================

class PriorityScheduler:
    """
    Schedule requests based on priority.

    Use cases:
    - Interactive vs batch workloads
    - Paid vs free tiers
    - Urgent vs background jobs

    Features:
    - Multiple priority levels
    - Starvation prevention (aging)
    - Fair scheduling within priority levels
    """

    def __init__(
        self,
        max_batch_size: int = 32,
        enable_aging: bool = True,
        aging_factor: float = 0.1,  # Priority boost per second
    ):
        """
        Args:
            max_batch_size: Maximum batch size
            enable_aging: Boost priority of old requests
            aging_factor: How much to boost priority per second
        """
        self.max_batch_size = max_batch_size
        self.enable_aging = enable_aging
        self.aging_factor = aging_factor

        # Priority queue
        self.queue = PriorityQueue()

        self.lock = threading.Lock()

    def add_request(self, request: InferenceRequest):
        """Add request to priority queue."""
        self.queue.put(request)

    def get_batch(self) -> List[InferenceRequest]:
        """
        Get next batch based on priority.

        Returns:
            Batch of highest priority requests
        """
        batch = []

        # Apply aging if enabled
        if self.enable_aging:
            self._apply_aging()

        # Extract top priority requests
        while len(batch) < self.max_batch_size and not self.queue.empty():
            request = self.queue.get()
            batch.append(request)

        return batch

    def _apply_aging(self):
        """Boost priority of old requests (prevent starvation)."""
        # This is a simplified implementation
        # In practice, would need to re-sort queue with updated priorities
        pass

    def get_stats(self) -> Dict:
        """Get scheduler statistics."""
        return {
            'queue_size': self.queue.qsize(),
        }


# ============================================================================
# Batch Processor
# ============================================================================

class BatchProcessor:
    """
    Process batched requests efficiently.

    Handles:
    - Padding to same length
    - Attention masks
    - Per-request generation configs
    - Result distribution
    """

    def __init__(
        self,
        model,
        tokenizer,
        device: str = 'cpu',
    ):
        """
        Args:
            model: Language model
            tokenizer: Tokenizer
            device: Device to run on
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    def prepare_batch(
        self,
        requests: List[InferenceRequest],
    ) -> Dict[str, torch.Tensor]:
        """
        Prepare batch tensors from requests.

        Args:
            requests: List of requests

        Returns:
            Dictionary with input_ids, attention_mask, etc.
        """
        # Tokenize all prompts
        all_input_ids = []

        for request in requests:
            input_ids = self.tokenizer.encode(request.prompt)
            all_input_ids.append(input_ids)

        # Find max length
        max_len = max(len(ids) for ids in all_input_ids)

        # Pad
        padded_input_ids = []
        attention_masks = []

        for input_ids in all_input_ids:
            # Pad
            pad_len = max_len - len(input_ids)
            padded = input_ids + [self.tokenizer.pad_token_id] * pad_len

            # Attention mask
            mask = [1] * len(input_ids) + [0] * pad_len

            padded_input_ids.append(padded)
            attention_masks.append(mask)

        # Convert to tensors
        batch = {
            'input_ids': torch.tensor(padded_input_ids, device=self.device),
            'attention_mask': torch.tensor(attention_masks, device=self.device),
        }

        return batch

    @torch.no_grad()
    def process_batch(
        self,
        requests: List[InferenceRequest],
    ) -> List[InferenceRequest]:
        """
        Process batch of requests.

        Args:
            requests: List of requests

        Returns:
            Updated requests with generated text
        """
        # Prepare batch
        batch = self.prepare_batch(requests)

        # Forward (simplified - would use generation loop in practice)
        outputs = self.model(**batch)

        # Distribute results
        # (In practice, would do full generation with per-request configs)
        for i, request in enumerate(requests):
            # Simplified - just mark as finished
            request.is_finished = True
            request.completion_time = time.time()
            request.generated_text = "Generated text"  # Placeholder

        return requests


# ============================================================================
# Complete Batching Engine
# ============================================================================

class BatchingEngine:
    """
    Complete batching engine combining all strategies.

    Supports:
    - Dynamic batching
    - Continuous batching
    - Priority scheduling
    """

    def __init__(
        self,
        model,
        tokenizer,
        device: str = 'cpu',
        batching_strategy: str = 'dynamic',
        max_batch_size: int = 32,
        **kwargs,
    ):
        """
        Args:
            model: Language model
            tokenizer: Tokenizer
            device: Device
            batching_strategy: 'dynamic', 'continuous', or 'priority'
            max_batch_size: Maximum batch size
            **kwargs: Strategy-specific arguments
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

        # Batch processor
        self.processor = BatchProcessor(model, tokenizer, device)

        # Choose batching strategy
        if batching_strategy == 'dynamic':
            self.batcher = DynamicBatcher(max_batch_size, **kwargs)
        elif batching_strategy == 'continuous':
            self.batcher = ContinuousBatcher(max_batch_size)
        elif batching_strategy == 'priority':
            self.batcher = PriorityScheduler(max_batch_size, **kwargs)
        else:
            raise ValueError(f"Unknown strategy: {batching_strategy}")

        self.batching_strategy = batching_strategy

    def submit_request(self, request: InferenceRequest):
        """Submit request for processing."""
        if self.batching_strategy == 'dynamic':
            # Need prompt length for bucketing
            prompt_length = len(self.tokenizer.encode(request.prompt))
            self.batcher.add_request(request, prompt_length)
        else:
            self.batcher.add_request(request)

    def process_step(self) -> List[InferenceRequest]:
        """
        Process one batch step.

        Returns:
            List of completed requests
        """
        # Get batch
        if self.batching_strategy == 'continuous':
            batch = self.batcher.get_active_batch()
            if not batch:
                return []
        else:
            batch = self.batcher.get_batch()
            if not batch:
                return []

        # Process
        completed = self.processor.process_batch(batch)

        # For continuous batching, remove finished
        if self.batching_strategy == 'continuous':
            finished = self.batcher.remove_finished()
            return finished

        return completed

    def get_stats(self) -> Dict:
        """Get engine statistics."""
        stats = {
            'strategy': self.batching_strategy,
        }

        if hasattr(self.batcher, 'get_stats'):
            stats.update(self.batcher.get_stats())
        elif hasattr(self.batcher, 'get_queue_stats'):
            stats.update(self.batcher.get_queue_stats())

        return stats


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == '__main__':
    """
    Example: Batching strategies
    """
    print("Example: Efficient Batching")
    print("=" * 60)

    # 1. Dynamic batching
    print("\n1. Dynamic batching...")
    batcher = DynamicBatcher(max_batch_size=4, max_wait_ms=100)

    # Add requests
    for i in range(5):
        request = InferenceRequest(
            request_id=f"req_{i}",
            prompt=f"Prompt {i}",
            max_new_tokens=50,
        )
        batcher.add_request(request, prompt_length=10 + i * 5)

    # Get batch
    batch = batcher.get_batch()
    if batch:
        print(f"   Batch size: {len(batch)}")
        print(f"   Request IDs: {[r.request_id for r in batch]}")

    stats = batcher.get_queue_stats()
    print(f"   Queue stats: {stats}")

    # 2. Continuous batching
    print("\n2. Continuous batching...")
    cont_batcher = ContinuousBatcher(max_batch_size=3)

    # Add requests
    for i in range(5):
        request = InferenceRequest(
            request_id=f"req_{i}",
            prompt=f"Prompt {i}",
            max_new_tokens=50,
        )
        added = cont_batcher.add_request(request)
        print(f"   Request {i}: {'active' if added else 'queued'}")

    stats = cont_batcher.get_stats()
    print(f"   Stats: {stats}")

    # Simulate finishing
    active = cont_batcher.get_active_batch()
    if active:
        active[0].is_finished = True

    finished = cont_batcher.remove_finished()
    print(f"   Finished: {len(finished)}")
    print(f"   New active: {cont_batcher.get_stats()['active']}")

    # 3. Priority scheduling
    print("\n3. Priority scheduling...")
    scheduler = PriorityScheduler(max_batch_size=3)

    # Add with different priorities
    for i, priority in enumerate([0, 2, 1, 3, 0]):
        request = InferenceRequest(
            request_id=f"req_{i}",
            prompt=f"Prompt {i}",
            max_new_tokens=50,
            priority=priority,
        )
        scheduler.add_request(request)

    batch = scheduler.get_batch()
    print(f"   Batch (by priority): {[(r.request_id, r.priority) for r in batch]}")

    print("\n✓ Example complete!")
