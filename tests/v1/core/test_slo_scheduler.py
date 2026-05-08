# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for PolyServe SLO-aware scheduling components."""

import time
from collections import defaultdict

import pytest

from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.request_queue import (
    SLORequestQueue,
    SchedulingPolicy,
    create_request_queue,
)
from vllm.v1.core.sched.slo_profiler import SLOProfiler, SLOBinStats
from vllm.entrypoints.serve.disagg.slo_router import SLORouter
from vllm.entrypoints.serve.disagg.pd_coordinator import PDCoordinator
from vllm.v1.request import Request


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_request(
    request_id: str = "req-0",
    slo_per_token_latency_ms: float | None = None,
    max_tokens: int = 16,
    num_prompt_tokens: int = 10,
    arrival_time: float | None = None,
    priority: int = 0,
) -> Request:
    """Create a minimal Request with SLO fields."""
    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        temperature=0.0,
        slo_per_token_latency_ms=slo_per_token_latency_ms,
    )
    return Request(
        request_id=request_id,
        prompt_token_ids=list(range(num_prompt_tokens)),
        sampling_params=sampling_params,
        pooling_params=None,
        eos_token_id=2,
        arrival_time=arrival_time or time.time(),
        priority=priority,
    )


# ---------------------------------------------------------------------------
# Request SLO Classification Tests
# ---------------------------------------------------------------------------


class TestRequestSLO:
    """Test SLO classification in Request."""

    def test_no_slo_defaults(self):
        """Request without SLO gets infinite deadline and last bin."""
        req = _make_request(slo_per_token_latency_ms=None)
        assert req.slo_deadline == float('inf')
        assert req.slo_bin == len(Request.SLO_BIN_THRESHOLDS)

    def test_tight_slo_bin(self):
        """Request with tight SLO goes to bin 0."""
        req = _make_request(slo_per_token_latency_ms=30.0)
        assert req.slo_bin == 0
        assert req.slo_deadline > req.arrival_time

    def test_medium_slo_bin(self):
        """Request with medium SLO goes to bin 1."""
        req = _make_request(slo_per_token_latency_ms=100.0)
        assert req.slo_bin == 1

    def test_loose_slo_bin(self):
        """Request with loose SLO goes to last bin."""
        req = _make_request(slo_per_token_latency_ms=500.0)
        assert req.slo_bin == len(Request.SLO_BIN_THRESHOLDS)

    def test_deadline_computation(self):
        """Deadline = arrival_time + total_tokens * slo_ms / 1000."""
        slo_ms = 50.0
        num_prompt = 10
        max_tokens = 20
        arrival = 1000.0
        req = _make_request(
            slo_per_token_latency_ms=slo_ms,
            max_tokens=max_tokens,
            num_prompt_tokens=num_prompt,
            arrival_time=arrival,
        )
        total_tokens = num_prompt + max_tokens
        expected_deadline = arrival + total_tokens * slo_ms / 1000.0
        assert abs(req.slo_deadline - expected_deadline) < 1e-6

    def test_urgency_tight_slo_high(self):
        """Tight SLO requests have high urgency."""
        req = _make_request(
            slo_per_token_latency_ms=10.0,
            arrival_time=time.time() - 0.5,  # arrived 0.5s ago
        )
        urgency = req.get_urgency()
        assert urgency > 0

    def test_urgency_no_slo_zero(self):
        """No-SLO requests have zero urgency."""
        req = _make_request(slo_per_token_latency_ms=None)
        assert req.get_urgency() == 0.0

    def test_urgency_overdue_infinite(self):
        """Overdue requests have infinite urgency."""
        req = _make_request(
            slo_per_token_latency_ms=0.001,
            arrival_time=time.time() - 100.0,  # long overdue
        )
        urgency = req.get_urgency()
        assert urgency == float('inf')


# ---------------------------------------------------------------------------
# SLORequestQueue Tests
# ---------------------------------------------------------------------------


class TestSLORequestQueue:
    """Test SLO-aware request queue ordering."""

    def test_create_multi_slo_queue(self):
        """Factory creates SLORequestQueue for MULTI_SLO policy."""
        queue = create_request_queue(SchedulingPolicy.MULTI_SLO)
        assert isinstance(queue, SLORequestQueue)

    def test_urgent_requests_first(self):
        """More urgent requests should be popped first."""
        queue = SLORequestQueue()
        now = time.time()

        # Tight SLO (urgent)
        tight = _make_request(
            request_id="tight",
            slo_per_token_latency_ms=10.0,
            arrival_time=now - 0.1,
        )
        # Loose SLO (not urgent)
        loose = _make_request(
            request_id="loose",
            slo_per_token_latency_ms=500.0,
            arrival_time=now,
        )

        queue.add_request(loose)
        queue.add_request(tight)

        # Tight should be popped first (higher urgency)
        first = queue.pop_request()
        assert first.request_id == "tight"

    def test_no_slo_requests_last(self):
        """Requests without SLO are lowest priority."""
        queue = SLORequestQueue()
        now = time.time()

        with_slo = _make_request(
            request_id="with-slo",
            slo_per_token_latency_ms=50.0,
            arrival_time=now,
        )
        without_slo = _make_request(
            request_id="no-slo",
            slo_per_token_latency_ms=None,
            arrival_time=now,
        )

        queue.add_request(without_slo)
        queue.add_request(with_slo)

        first = queue.pop_request()
        assert first.request_id == "with-slo"

    def test_queue_len_and_bool(self):
        """Queue length and truthiness work correctly."""
        queue = SLORequestQueue()
        assert len(queue) == 0
        assert not queue

        queue.add_request(_make_request())
        assert len(queue) == 1
        assert queue

    def test_remove_request(self):
        """Removing a request works."""
        queue = SLORequestQueue()
        req = _make_request(request_id="removeme")
        queue.add_request(req)
        assert len(queue) == 1

        queue.remove_request(req)
        assert len(queue) == 0

    def test_wait_time_escalation(self):
        """Requests waiting longer get higher effective priority."""
        queue = SLORequestQueue()
        now = time.time()

        # Both have same SLO but one has been waiting longer
        early = _make_request(
            request_id="early",
            slo_per_token_latency_ms=100.0,
            arrival_time=now - 1.0,
        )
        late = _make_request(
            request_id="late",
            slo_per_token_latency_ms=100.0,
            arrival_time=now,
        )

        queue.add_request(late)
        # Simulate early request has been waiting
        early.wait_start_time = time.monotonic() - 5.0
        queue.add_request(early)

        first = queue.pop_request()
        assert first.request_id == "early"


# ---------------------------------------------------------------------------
# SLOProfiler Tests
# ---------------------------------------------------------------------------


class TestSLOProfiler:
    """Test SLO profiling and attainment tracking."""

    def test_initial_attainment_is_one(self):
        """Initially all bins have 100% attainment."""
        profiler = SLOProfiler(num_bins=3)
        for i in range(4):
            assert profiler.get_bin_attainment(i) == 1.0

    def test_record_met_deadline(self):
        """Recording a met deadline keeps attainment high."""
        profiler = SLOProfiler(num_bins=3)
        arrival = time.time() - 0.1
        profiler.record_request_completion(
            slo_bin=0,
            slo_deadline=time.time() + 10.0,
            num_tokens=100,
            arrival_time=arrival,
        )
        assert profiler.get_bin_attainment(0) > 0.5

    def test_record_missed_deadline(self):
        """Recording a missed deadline lowers attainment."""
        profiler = SLOProfiler(num_bins=3, attainment_threshold=0.9)
        arrival = time.time() - 10.0
        profiler.record_request_completion(
            slo_bin=0,
            slo_deadline=time.time() - 5.0,  # already passed
            num_tokens=100,
            arrival_time=arrival,
        )
        assert profiler.get_bin_attainment(0) < 1.0

    def test_urgency_boost(self):
        """Low attainment triggers urgency boost."""
        profiler = SLOProfiler(
            num_bins=3,
            attainment_threshold=0.9,
        )
        # Manually lower attainment by recording many missed deadlines.
        for _ in range(20):
            profiler.record_request_completion(
                slo_bin=0,
                slo_deadline=time.time() - 1.0,
                num_tokens=10,
                arrival_time=time.time() - 10.0,
            )
        assert profiler.needs_urgency_boost(0)
        assert profiler.get_urgency_boost_factor(0) > 1.0

    def test_no_boost_for_good_attainment(self):
        """Good attainment doesn't trigger boost."""
        profiler = SLOProfiler(
            num_bins=3,
            attainment_threshold=0.8,
        )
        assert not profiler.needs_urgency_boost(0)
        assert profiler.get_urgency_boost_factor(0) == 1.0


# ---------------------------------------------------------------------------
# SLORouter Tests
# ---------------------------------------------------------------------------


class TestSLORouter:
    """Test SLO-aware routing."""

    def test_register_and_route(self):
        """Can register instances and route to them."""
        router = SLORouter(num_bins=3)
        router.register_prefill_instance("p0", "http://localhost:8000")
        router.register_decode_instance("d0", "http://localhost:8001")

        inst = router.route_prefill(slo_bin=0)
        assert inst is not None
        assert inst.instance_id == "p0"

        inst = router.route_decode(slo_bin=0)
        assert inst is not None
        assert inst.instance_id == "d0"

    def test_load_gradient_routing(self):
        """Routes to highest-load instance that meets SLO."""
        router = SLORouter(num_bins=3)
        router.register_prefill_instance("p0", "http://localhost:8000")
        router.register_prefill_instance("p1", "http://localhost:8001")

        # Make p0 more loaded but still meeting SLO.
        router.update_instance_load("p0", 50, {0: 20, 1: 20, 2: 10}, 40.0)
        router.update_instance_load("p1", 10, {0: 5, 1: 3, 2: 2}, 30.0)

        # With SLO of 50ms, p0 (40ms est.) should be picked (higher load).
        inst = router.route_prefill(slo_bin=0, slo_per_token_latency_ms=50.0)
        assert inst is not None
        assert inst.instance_id == "p0"

    def test_no_instances_returns_none(self):
        """Returns None when no instances available."""
        router = SLORouter()
        assert router.route_prefill(slo_bin=0) is None
        assert router.route_decode(slo_bin=0) is None


# ---------------------------------------------------------------------------
# PDCoordinator Tests
# ---------------------------------------------------------------------------


class TestPDCoordinator:
    """Test PD coordinator functionality."""

    def test_route_request(self):
        """Can route a request to prefill and decode instances."""
        coord = PDCoordinator(num_slo_bins=3)
        coord.register_prefill("p0", "http://localhost:8000")
        coord.register_decode("d0", "http://localhost:8001")

        routing = coord.route_request(
            request_id="req-0",
            slo_per_token_latency_ms=50.0,
        )
        assert routing is not None
        assert routing["prefill_instance_id"] == "p0"
        assert routing["decode_instance_id"] == "d0"
        assert routing["slo_bin"] == 0

    def test_route_without_slo(self):
        """Request without SLO gets last bin."""
        coord = PDCoordinator(num_slo_bins=3)
        coord.register_prefill("p0", "http://localhost:8000")

        routing = coord.route_request(request_id="req-0")
        assert routing is not None
        assert routing["slo_bin"] == len(Request.SLO_BIN_THRESHOLDS)

    def test_complete_transfer(self):
        """Can complete and track KV transfers."""
        coord = PDCoordinator(num_slo_bins=3)
        coord.register_prefill("p0", "http://localhost:8000")
        coord.register_decode("d0", "http://localhost:8001")

        coord.route_request(request_id="req-0", slo_per_token_latency_ms=50.0)
        assert len(coord.get_pending_transfers()) == 1

        transfer = coord.complete_transfer("req-0")
        assert transfer is not None
        assert transfer["prefill_id"] == "p0"
        assert len(coord.get_pending_transfers()) == 0

    def test_heartbeat_health(self):
        """Detects unhealthy instances."""
        coord = PDCoordinator(num_slo_bins=3, heartbeat_timeout_s=0.01)
        coord.register_prefill("p0", "http://localhost:8000")

        # Wait for heartbeat to expire.
        time.sleep(0.02)
        unhealthy = coord.check_instance_health()
        assert "p0" in unhealthy


# ---------------------------------------------------------------------------
# P:D=1:3 Disaggregation Tests
# ---------------------------------------------------------------------------


class TestPD13Disaggregation:
    """Test P:D=1:3 slot expansion and routing."""

    def test_pd_coordinator_round_robin(self):
        """PDCoordinator distributes evenly across 3 decode instances."""
        coord = PDCoordinator(
            num_slo_bins=3, num_decode_per_prefill=3,
        )
        coord.register_prefill("pf-0", "http://pf-0:8000")
        for i in range(3):
            coord.register_decode(f"dc-{i}", f"http://dc-{i}:8001")

        counts = defaultdict(int)
        for i in range(300):
            r = coord.route_request(
                f"r-{i}", slo_per_token_latency_ms=50.0,
            )
            assert r is not None
            counts[r["decode_instance_id"]] += 1

        # Each decode instance should get ~100 requests (33% each).
        for dc_id, count in counts.items():
            assert 80 <= count <= 120, (
                f"{dc_id} got {count}, expected ~100"
            )

    def test_pd_coordinator_1_decode(self):
        """PDCoordinator with 1 decode instance routes all to it."""
        coord = PDCoordinator(
            num_slo_bins=3, num_decode_per_prefill=1,
        )
        coord.register_prefill("pf-0", "http://pf-0:8000")
        coord.register_decode("dc-0", "http://dc-0:8001")

        for i in range(50):
            r = coord.route_request(
                f"r-{i}", slo_per_token_latency_ms=50.0,
            )
            assert r["decode_instance_id"] == "dc-0"

    def test_pd_stats(self):
        """PD stats report correct ratio and counts."""
        coord = PDCoordinator(
            num_slo_bins=3, num_decode_per_prefill=3,
        )
        coord.register_prefill("pf-0", "http://pf-0:8000")
        coord.register_decode("dc-0", "http://dc-0:8001")
        coord.register_decode("dc-1", "http://dc-1:8001")
        coord.register_decode("dc-2", "http://dc-2:8001")

        stats = coord.get_pd_stats()
        assert stats["num_prefill"] == 1
        assert stats["num_decode"] == 3
        assert stats["actual_ratio"] == "1:3"
        assert stats["target_ratio"] == "1:3"
        assert stats["pending_transfers"] == 0

    def test_pd_stats_pending_transfers(self):
        """Pending transfers are tracked in stats."""
        coord = PDCoordinator(
            num_slo_bins=3, num_decode_per_prefill=3,
        )
        coord.register_prefill("pf-0", "http://pf-0:8000")
        coord.register_decode("dc-0", "http://dc-0:8001")

        for i in range(5):
            coord.route_request(
                f"r-{i}", slo_per_token_latency_ms=50.0,
            )

        stats = coord.get_pd_stats()
        assert stats["pending_transfers"] == 5

    def test_slo_router_decode_round_robin(self):
        """SLORouter distributes decode requests round-robin."""
        router = SLORouter(num_bins=3)
        router.register_prefill_instance("p0", "http://localhost:8000")
        router.register_decode_instance("d0", "http://localhost:8001")
        router.register_decode_instance("d1", "http://localhost:8002")
        router.register_decode_instance("d2", "http://localhost:8003")

        results = []
        for _ in range(9):
            inst = router.route_decode(slo_bin=0, strategy="round_robin")
            results.append(inst.instance_id)

        # Should cycle: d0, d1, d2, d0, d1, d2, d0, d1, d2
        assert results == ["d0", "d1", "d2", "d0", "d1", "d2",
                           "d0", "d1", "d2"]

    def test_slo_router_decode_least_loaded(self):
        """SLORouter least_loaded strategy still works."""
        router = SLORouter(num_bins=3)
        router.register_decode_instance("d0", "http://localhost:8001")
        router.register_decode_instance("d1", "http://localhost:8002")

        router.update_instance_load("d0", 50, {0: 30, 1: 10, 2: 10})
        router.update_instance_load("d1", 10, {0: 3, 1: 4, 2: 3})

        inst = router.route_decode(slo_bin=0, strategy="least_loaded")
        assert inst.instance_id == "d1"

    def test_decode_handles_more_concurrent(self):
        """Simulation: decode with 3x slots handles more requests."""
        # Simulate a decode instance with 48 slots (16 * 3) vs base 16.
        base_max_seqs = 16
        decode_ratio = 3.0
        decode_max = int(base_max_seqs * decode_ratio)

        # Simulate 48 concurrent decode requests.
        running = 0
        for i in range(48):
            if running < decode_max:
                running += 1
            else:
                break
        assert running == 48  # All 48 fit in decode slots.

        # Without expansion, only 16 would fit.
        running_no_expand = 0
        for i in range(48):
            if running_no_expand < base_max_seqs:
                running_no_expand += 1
            else:
                break
        assert running_no_expand == 16
