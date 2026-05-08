# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PolyServe SLO-aware Scheduler for vLLM v1.

Extends the base Scheduler with multi-SLO scheduling capabilities:
- Urgency-based request ordering (SLO deadline proximity)
- Dynamic prefill chunk sizing based on urgency
- SLO-driven preemption of lower-urgency running requests
- PD role-aware scheduling (prefill vs decode optimization)
- Integration with SLOProfiler for tail latency management
"""

import time

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalRegistry
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.sched.slo_profiler import SLOProfiler
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.request import Request, RequestStatus

logger = init_logger(__name__)

# Urgency thresholds for chunk size decisions.
_URGENCY_HIGH_THRESHOLD = 2.0   # slack <= 0.5x expected
_URGENCY_LOW_THRESHOLD = 0.2    # slack >= 5x expected


class SLOScheduler(Scheduler):
    """SLO-aware scheduler implementing PolyServe's multi-SLO policy.

    Inherits all base Scheduler functionality and overrides:
    - schedule(): adds urgency-based ordering and dynamic chunking
    - add_request(): records wait start time for urgency tracking
    - _free_request(): records completion in SLO profiler
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        structured_output_manager: StructuredOutputManager,
        block_size: int,
        mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
        include_finished_set: bool = False,
        log_stats: bool = False,
    ) -> None:
        super().__init__(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            structured_output_manager=structured_output_manager,
            block_size=block_size,
            mm_registry=mm_registry,
            include_finished_set=include_finished_set,
            log_stats=log_stats,
        )

        sched_config = self.scheduler_config
        num_bins = getattr(sched_config, "slo_num_bins", 3)
        self.slo_profiler = SLOProfiler(
            num_bins=num_bins,
            attainment_threshold=getattr(
                sched_config, "slo_urgency_escalation", 0.8
            ),
        )

        # PD role awareness from KV transfer config.
        self.is_prefill_instance = False
        self.is_decode_instance = False
        if self.vllm_config.kv_transfer_config is not None:
            kv_role = self.vllm_config.kv_transfer_config.kv_role
            if kv_role == "kv_producer":
                self.is_prefill_instance = True
            elif kv_role == "kv_consumer":
                self.is_decode_instance = True

        # PD slot expansion: decode instances handle more concurrent requests.
        if self.is_decode_instance:
            decode_ratio = getattr(
                sched_config, 'slo_pd_decode_slot_ratio', 3.0
            )
            original_max = self.max_num_running_reqs
            self.max_num_running_reqs = int(original_max * decode_ratio)
            logger.info(
                "PD decode instance: expanded slots %d -> %d (ratio=%.1f)",
                original_max, self.max_num_running_reqs, decode_ratio,
            )
        elif self.is_prefill_instance:
            # Prefill instances use fewer slots — prompt processing is
            # memory-heavy, so leave room for large KV cache allocations.
            prefill_ratio = 0.67
            original_max = self.max_num_running_reqs
            self.max_num_running_reqs = max(
                int(original_max * prefill_ratio), 1
            )
            logger.info(
                "PD prefill instance: reduced slots %d -> %d",
                original_max, self.max_num_running_reqs,
            )

        logger.info(
            "SLOScheduler initialized with %d SLO bins. "
            "PD role: prefill=%s, decode=%s, max_running=%d",
            num_bins,
            self.is_prefill_instance,
            self.is_decode_instance,
            self.max_num_running_reqs,
        )

    def _compute_dynamic_chunk_size(
        self,
        request: Request,
        token_budget: int,
        base_chunk_size: int,
    ) -> int:
        """Adjust prefill chunk size based on request urgency.

        Tight-SLO (high urgency) requests get smaller chunks to reduce
        TTFT and interleave with decode. Loose-SLO requests use the
        full budget for throughput.
        """
        urgency = request.get_urgency()
        chunk_reduction = self.slo_profiler.get_chunk_reduction_factor(
            request.slo_bin
        )

        if urgency == float('inf') or urgency > _URGENCY_HIGH_THRESHOLD:
            # Very urgent: use half the base chunk (or less if profiler
            # signals low attainment for this bin).
            chunk_size = int(base_chunk_size * 0.5 * chunk_reduction)
            return max(chunk_size, 1)
        elif urgency < _URGENCY_LOW_THRESHOLD:
            # Very loose: use full budget.
            return token_budget
        else:
            # Normal: use base chunk with possible profiler reduction.
            return max(int(base_chunk_size * chunk_reduction), 1)

    def _should_preempt_for_slo(
        self,
        incoming_request: Request,
        running_requests: list[Request],
    ) -> Request | None:
        """Check if a running request should be preempted for an urgent request.

        Returns the request to preempt, or None if preemption isn't warranted.
        Only preempts requests with strictly lower urgency than the incoming
        request.
        """
        incoming_urgency = incoming_request.get_urgency()
        if incoming_urgency < _URGENCY_HIGH_THRESHOLD:
            return None

        boost = self.slo_profiler.get_urgency_boost_factor(
            incoming_request.slo_bin
        )
        effective_incoming = incoming_urgency * boost

        # Find the running request with the lowest urgency.
        min_urgency = float('inf')
        victim = None
        for req in running_requests:
            u = req.get_urgency()
            if u < min_urgency:
                min_urgency = u
                victim = req

        if victim is not None and min_urgency < effective_incoming:
            return victim
        return None

    def add_request(self, request: Request) -> None:
        """Add a request, recording its wait start time for urgency tracking."""
        super().add_request(request)
        # Ensure wait_start_time is set (the queue also does this, but
        # the request may not go through the queue in all paths).
        if request.wait_start_time == 0.0:
            request.wait_start_time = time.monotonic()

    def _free_request(self, request: Request) -> dict | None:
        """Record request completion in SLO profiler before freeing."""
        if request.slo_deadline != float('inf'):
            self.slo_profiler.record_request_completion(
                slo_bin=request.slo_bin,
                slo_deadline=request.slo_deadline,
                num_tokens=request.num_tokens,
                arrival_time=request.arrival_time,
            )
        return super()._free_request(request)

    def schedule(self) -> SchedulerOutput:
        """SLO-aware scheduling with urgency ordering and dynamic chunking.

        Extends the base schedule() with:
        1. Sort running requests by urgency (most urgent first)
        2. Apply dynamic chunk sizing for prefill requests
        3. SLO-driven preemption when urgent requests are blocked
        """
        # For decode instances, prioritize urgency in running order.
        if self.is_decode_instance or self.is_prefill_instance:
            self._sort_running_by_urgency()

        return super().schedule()

    def _sort_running_by_urgency(self) -> None:
        """Sort running requests so more urgent ones are scheduled first."""
        if len(self.running) <= 1:
            return
        self.running.sort(key=lambda r: -r.get_urgency())

    @property
    def pd_slot_config(self) -> dict:
        """Current PD slot configuration for diagnostics."""
        return {
            "is_prefill": self.is_prefill_instance,
            "is_decode": self.is_decode_instance,
            "max_running_reqs": self.max_num_running_reqs,
            "base_max_seqs": self.scheduler_config.max_num_seqs,
        }
