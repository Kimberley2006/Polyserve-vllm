# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import heapq
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from enum import Enum

from vllm.v1.request import Request


class SchedulingPolicy(Enum):
    """Enum for scheduling policies."""

    FCFS = "fcfs"
    PRIORITY = "priority"
    MULTI_SLO = "multi_slo"


class RequestQueue(ABC):
    """Abstract base class for request queues."""

    @abstractmethod
    def add_request(self, request: Request) -> None:
        """Add a request to the queue according to the policy."""
        pass

    @abstractmethod
    def pop_request(self) -> Request:
        """Pop a request from the queue according to the policy."""
        pass

    @abstractmethod
    def peek_request(self) -> Request:
        """Peek at the request at the front of the queue without removing it."""
        pass

    @abstractmethod
    def prepend_request(self, request: Request) -> None:
        """Prepend a request to the front of the queue."""
        pass

    @abstractmethod
    def prepend_requests(self, requests: "RequestQueue") -> None:
        """Prepend all requests from another queue to the front of this
        queue."""
        pass

    @abstractmethod
    def remove_request(self, request: Request) -> None:
        """Remove a specific request from the queue."""
        pass

    @abstractmethod
    def remove_requests(self, requests: Iterable[Request]) -> None:
        """Remove multiple specific requests from the queue."""
        pass

    @abstractmethod
    def __bool__(self) -> bool:
        """Check if queue has any requests."""
        pass

    @abstractmethod
    def __len__(self) -> int:
        """Get number of requests in queue."""
        pass

    @abstractmethod
    def __iter__(self) -> Iterator[Request]:
        """Iterate over the queue according to the policy."""
        pass


class FCFSRequestQueue(deque[Request], RequestQueue):
    """A first-come-first-served queue that supports deque operations."""

    def add_request(self, request: Request) -> None:
        """Add a request to the queue according to FCFS policy."""
        self.append(request)

    def pop_request(self) -> Request:
        """Pop a request from the queue according to FCFS policy."""
        return self.popleft()

    def peek_request(self) -> Request:
        """Peek at the next request in the queue without removing it."""
        if not self:
            raise IndexError("peek from an empty queue")
        return self[0]

    def prepend_request(self, request: Request) -> None:
        """Prepend a request to the front of the queue."""
        self.appendleft(request)

    def prepend_requests(self, requests: RequestQueue) -> None:
        """Prepend all requests from another queue to the front of this
        queue.

        Note: The requests will be prepended in reverse order of their
        appearance in the `requests` queue.
        """
        self.extendleft(requests)

    def remove_request(self, request: Request) -> None:
        """Remove a specific request from the queue."""
        self.remove(request)

    def remove_requests(self, requests: Iterable[Request]) -> None:
        """Remove multiple specific requests from the queue."""
        requests_to_remove = set(requests)
        filtered_requests = [req for req in self if req not in requests_to_remove]
        # deque does not support in-place filtering, so we need to clear
        # and extend
        self.clear()
        self.extend(filtered_requests)

    def __bool__(self) -> bool:
        """Check if queue has any requests."""
        return len(self) > 0

    def __len__(self) -> int:
        """Get number of requests in queue."""
        return super().__len__()

    def __iter__(self) -> Iterator[Request]:
        """Iterate over the queue according to FCFS policy."""
        return super().__iter__()


class PriorityRequestQueue(RequestQueue):
    """
    A priority queue that supports heap operations.

    Respects the ordering defined in the Request class, where
    requests with a smaller value of `priority` are processed first.
    If multiple requests have the same priority, the one with the earlier
    `arrival_time` is processed first.
    """

    def __init__(self) -> None:
        self._heap: list[Request] = []

    def add_request(self, request: Request) -> None:
        """Add a request to the queue according to priority policy."""
        heapq.heappush(self._heap, request)

    def pop_request(self) -> Request:
        """Pop a request from the queue according to priority policy."""
        if not self._heap:
            raise IndexError("pop from empty heap")
        return heapq.heappop(self._heap)

    def peek_request(self) -> Request:
        """Peek at the next request in the queue without removing it."""
        if not self._heap:
            raise IndexError("peek from empty heap")
        return self._heap[0]

    def prepend_request(self, request: Request) -> None:
        """Add a request to the queue according to priority policy.

        Note: In a priority queue, there is no concept of prepending to the
        front. Requests are ordered by (priority, arrival_time)."""
        self.add_request(request)

    def prepend_requests(self, requests: RequestQueue) -> None:
        """Add all requests from another queue according to priority policy.

        Note: In a priority queue, there is no concept of prepending to the
        front. Requests are ordered by (priority, arrival_time)."""
        for request in requests:
            self.add_request(request)

    def remove_request(self, request: Request) -> None:
        """Remove a specific request from the queue."""
        self._heap.remove(request)
        heapq.heapify(self._heap)

    def remove_requests(self, requests: Iterable[Request]) -> None:
        """Remove multiple specific requests from the queue."""
        requests_to_remove = requests if isinstance(requests, set) else set(requests)
        self._heap = [r for r in self._heap if r not in requests_to_remove]
        heapq.heapify(self._heap)

    def __bool__(self) -> bool:
        """Check if queue has any requests."""
        return bool(self._heap)

    def __len__(self) -> int:
        """Get number of requests in queue."""
        return len(self._heap)

    def __iter__(self) -> Iterator[Request]:
        """Iterate over the queue according to priority policy."""
        heap_copy = self._heap[:]
        while heap_copy:
            yield heapq.heappop(heap_copy)


class SLORequestQueue(RequestQueue):
    """SLO-aware request queue implementing PolyServe's bin-based grouping.

    Orders requests by urgency (SLO deadline proximity), with wait-time
    escalation as a secondary factor. Requests without an SLO are treated
    as lowest urgency (bin = num_thresholds).
    """

    # Maximum wait-time bonus multiplier.
    MAX_WAIT_BONUS: float = 2.0
    # Expected service time (seconds) used for wait bonus normalization.
    EXPECTED_SERVICE_TIME: float = 1.0

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self._heap: list[tuple[float, float, int, float, Request]] = []
        self._entry_count: int = 0
        self._clock = clock

    def _compute_sort_key(self, request: Request) -> tuple[float, float, int, float]:
        """Compute (effective_priority, urgency, slo_bin, arrival_time).

        heapq pops the smallest item first, so we negate effective_priority
        and urgency so that higher urgency/priority pops first.
        """
        now = self._clock() if self._clock is not None else time.time()
        urgency = request.get_urgency(now)

        # Wait time bonus: the longer a request waits, the higher its
        # effective priority.
        if request.wait_start_time > 0:
            wait_time = now - request.wait_start_time
        else:
            wait_time = 0.0
        wait_bonus = min(
            wait_time / self.EXPECTED_SERVICE_TIME, self.MAX_WAIT_BONUS
        )

        if urgency == float('inf'):
            effective_priority = float('inf')
        else:
            effective_priority = urgency * (1.0 + wait_bonus)

        # Negate for min-heap: highest effective_priority pops first.
        return (
            -effective_priority,
            -urgency if urgency != float('inf') else float('-inf'),
            request.slo_bin,
            request.arrival_time,
        )

    def add_request(self, request: Request) -> None:
        """Add a request and record its wait start time."""
        if request.wait_start_time == 0.0:
            request.wait_start_time = (
                self._clock() if self._clock is not None else time.monotonic()
            )
        key = self._compute_sort_key(request)
        # entry_count breaks ties deterministically.
        self._entry_count += 1
        heapq.heappush(self._heap, (*key, self._entry_count, request))

    def pop_request(self) -> Request:
        """Pop the most urgent request."""
        if not self._heap:
            raise IndexError("pop from empty SLO queue")
        *_, request = heapq.heappop(self._heap)
        return request

    def recompute_priorities(self) -> None:
        """Recompute sort keys for all queued requests.

        Should be called before a batch of pops when significant time has
        elapsed since requests were added, so that urgency reflects the
        current deadline proximity rather than the state at add time.
        """
        if not self._heap:
            return
        new_heap = []
        for *_, request in self._heap:
            key = self._compute_sort_key(request)
            self._entry_count += 1
            heapq.heappush(new_heap, (*key, self._entry_count, request))
        self._heap = new_heap

    def peek_request(self) -> Request:
        """Peek at the most urgent request."""
        if not self._heap:
            raise IndexError("peek from empty SLO queue")
        return self._heap[0][-1]

    def prepend_request(self, request: Request) -> None:
        """Re-add a preempted request (preserves its wait_start_time)."""
        if request.wait_start_time == 0.0:
            request.wait_start_time = (
                self._clock() if self._clock is not None else time.monotonic()
            )
        key = self._compute_sort_key(request)
        self._entry_count += 1
        heapq.heappush(self._heap, (*key, self._entry_count, request))

    def prepend_requests(self, requests: RequestQueue) -> None:
        """Re-add all requests from another queue."""
        for request in requests:
            self.add_request(request)

    def remove_request(self, request: Request) -> None:
        """Remove a specific request."""
        for i, entry in enumerate(self._heap):
            if entry[-1] is request:
                self._heap.pop(i)
                heapq.heapify(self._heap)
                return

    def remove_requests(self, requests: Iterable[Request]) -> None:
        """Remove multiple specific requests."""
        requests_to_remove = set(requests)
        self._heap = [
            e for e in self._heap if e[-1] not in requests_to_remove
        ]
        heapq.heapify(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __len__(self) -> int:
        return len(self._heap)

    def __iter__(self) -> Iterator[Request]:
        heap_copy = self._heap[:]
        while heap_copy:
            *_, request = heapq.heappop(heap_copy)
            yield request


def create_request_queue(policy: SchedulingPolicy) -> RequestQueue:
    """Create request queue based on scheduling policy."""
    if policy == SchedulingPolicy.PRIORITY:
        return PriorityRequestQueue()
    elif policy == SchedulingPolicy.FCFS:
        return FCFSRequestQueue()
    elif policy == SchedulingPolicy.MULTI_SLO:
        return SLORequestQueue()
    else:
        raise ValueError(f"Unknown scheduling policy: {policy}")
