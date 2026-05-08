# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Performance benchmarks for PolyServe multi-SLO scheduling.

Tests five dimensions:
1. Throughput improvement   — multi_slo vs fcfs vs priority
2. Optimal throughput ratio  — how close to theoretical optimal
3. Burst load handling       — spike recovery and SLO attainment
4. Cost efficiency           — GPU utilization vs SLO attainment trade-off
5. Scheduler efficiency      — per-step scheduling overhead

Uses a self-contained discrete-event simulator that does NOT require
a running vLLM server or GPU.
"""

import math
import random
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass, field

from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.request_queue import (
    FCFSRequestQueue,
    PriorityRequestQueue,
    SLORequestQueue,
)
from vllm.v1.core.sched.slo_profiler import SLOProfiler
from vllm.v1.request import Request
from vllm.entrypoints.serve.disagg.slo_router import SLORouter
from vllm.entrypoints.serve.disagg.pd_coordinator import PDCoordinator


# ---------------------------------------------------------------------------
# Simulation Framework
# ---------------------------------------------------------------------------

BASE_TIME = 1000000.0

STEP_DURATION_MS = 10.0       # Each scheduling step = 10ms
TOKEN_BUDGET = 512            # Max prefill tokens per step
MAX_SEQS = 16                 # Max concurrent sequences (creates contention)


@dataclass
class SimRequest:
    """Lightweight simulated request."""
    req_id: str
    prompt_tokens: int
    max_output_tokens: int
    arrival_time: float
    slo_per_token_ms: float
    priority: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.max_output_tokens

    @property
    def slo_deadline(self) -> float:
        return self.arrival_time + self.total_tokens * self.slo_per_token_ms / 1000.0


@dataclass
class SimResult:
    """Result of a scheduling simulation."""
    policy_name: str
    total_requests: int = 0
    completed_requests: int = 0
    bin_slo_met: dict[int, int] = field(default_factory=dict)
    bin_total: dict[int, int] = field(default_factory=dict)
    bin_tokens: dict[int, int] = field(default_factory=dict)
    total_sim_time_ms: float = 0.0
    scheduling_steps: int = 0
    per_step_wall_us: list[float] = field(default_factory=list)
    total_tokens_generated: int = 0
    wait_times_ms: list[float] = field(default_factory=list)
    completion_latencies_ms: list[float] = field(default_factory=list)

    @property
    def overall_slo_attainment(self) -> float:
        total_met = sum(self.bin_slo_met.values())
        total_all = sum(self.bin_total.values())
        return total_met / total_all if total_all > 0 else 1.0

    @property
    def per_bin_attainment(self) -> dict[int, float]:
        return {
            b: self.bin_slo_met.get(b, 0) / t if t > 0 else 1.0
            for b, t in self.bin_total.items()
        }

    @property
    def goodput_tokens_per_sec(self) -> float:
        if self.total_sim_time_ms <= 0:
            return 0.0
        return (self.total_tokens_generated * self.overall_slo_attainment
                / (self.total_sim_time_ms / 1000.0))

    @property
    def throughput_tokens_per_sec(self) -> float:
        if self.total_sim_time_ms <= 0:
            return 0.0
        return self.total_tokens_generated / (self.total_sim_time_ms / 1000.0)

    @property
    def avg_wait_ms(self) -> float:
        return statistics.mean(self.wait_times_ms) if self.wait_times_ms else 0.0

    @property
    def p99_wait_ms(self) -> float:
        if not self.wait_times_ms:
            return 0.0
        s = sorted(self.wait_times_ms)
        return s[int(len(s) * 0.99)]

    @property
    def avg_latency_ms(self) -> float:
        return statistics.mean(self.completion_latencies_ms) if self.completion_latencies_ms else 0.0

    @property
    def avg_step_wall_us(self) -> float:
        return statistics.mean(self.per_step_wall_us) if self.per_step_wall_us else 0.0

    @property
    def p99_step_wall_us(self) -> float:
        if not self.per_step_wall_us:
            return 0.0
        s = sorted(self.per_step_wall_us)
        return s[int(len(s) * 0.99)]


def _make_real_request(sim_req: SimRequest) -> Request:
    sp = SamplingParams(
        max_tokens=sim_req.max_output_tokens,
        temperature=0.0,
        slo_per_token_latency_ms=sim_req.slo_per_token_ms,
    )
    return Request(
        request_id=sim_req.req_id,
        prompt_token_ids=list(range(sim_req.prompt_tokens)),
        sampling_params=sp,
        pooling_params=None,
        eos_token_id=2,
        arrival_time=sim_req.arrival_time,
        priority=sim_req.priority,
    )


def _generate_workload(
    num_requests: int = 500,
    slo_distribution: dict[int, float] | None = None,
    arrival_pattern: str = "uniform",
    arrival_rate: float = 50.0,
    seed: int = 42,
    tight_slo_ms: float = 30.0,
    medium_slo_ms: float = 100.0,
    loose_slo_ms: float = 500.0,
    prompt_range: tuple[int, int] = (10, 110),
    output_range: tuple[int, int] = (16, 96),
) -> list[SimRequest]:
    rng = random.Random(seed)
    if slo_distribution is None:
        slo_distribution = {0: 0.2, 1: 0.3, 2: 0.5}

    slo_values = {0: tight_slo_ms, 1: medium_slo_ms, 2: loose_slo_ms}

    bin_assignments = []
    for b, frac in sorted(slo_distribution.items()):
        count = int(num_requests * frac)
        bin_assignments.extend([b] * count)
    while len(bin_assignments) < num_requests:
        bin_assignments.append(max(slo_distribution.keys()))
    rng.shuffle(bin_assignments)

    requests = []
    t = 0.0
    for i in range(num_requests):
        slo_bin = bin_assignments[i]

        if arrival_pattern == "uniform":
            t = i / arrival_rate
        elif arrival_pattern == "burst":
            total_window = num_requests / arrival_rate
            if i < int(num_requests * 0.8):
                t = i * (total_window * 0.2) / (num_requests * 0.8)
            else:
                t = total_window * 0.2 + (i - int(num_requests * 0.8)) / arrival_rate
        elif arrival_pattern == "poisson":
            t += rng.expovariate(arrival_rate)
        else:
            t = i / arrival_rate

        prompt_len = rng.randint(*prompt_range)
        max_tokens = rng.randint(*output_range)

        requests.append(SimRequest(
            req_id=f"req-{i:06d}",
            prompt_tokens=prompt_len,
            max_output_tokens=max_tokens,
            arrival_time=BASE_TIME + t,
            slo_per_token_ms=slo_values[slo_bin],
        ))

    return requests


class QueueWrapper:
    """Wraps a request queue to work with SimRequests."""

    def __init__(self, queue):
        self.queue = queue
        self._real_to_sim: dict[str, SimRequest] = {}
        self._sim_time: float = BASE_TIME

    def set_time(self, t: float):
        self._sim_time = t

    def add(self, sim_req: SimRequest, now: float):
        self._sim_time = now
        real = _make_real_request(sim_req)
        real.arrival_time = sim_req.arrival_time
        real._compute_slo()
        real.wait_start_time = now
        self._real_to_sim[real.request_id] = sim_req
        self.queue.add_request(real)

    def pop(self) -> tuple[Request, SimRequest] | None:
        if not self.queue:
            return None
        real = self.queue.pop_request()
        return real, self._real_to_sim[real.request_id]

    def __len__(self):
        return len(self.queue)


def _make_queue_wrapper(queue_cls, sim_time: float = BASE_TIME) -> QueueWrapper:
    if queue_cls is SLORequestQueue:
        wrapper = QueueWrapper(SLORequestQueue(clock=None))
        wrapper._sim_time = sim_time
        wrapper.queue = SLORequestQueue(clock=lambda: wrapper._sim_time)
        return wrapper
    return QueueWrapper(queue_cls())


def _simulate(
    queue: QueueWrapper,
    requests: list[SimRequest],
    label: str = "",
    max_seqs: int = MAX_SEQS,
    token_budget: int = TOKEN_BUDGET,
) -> SimResult:
    result = SimResult(policy_name=label)
    result.total_requests = len(requests)

    sim_time = BASE_TIME
    step_ms = STEP_DURATION_MS
    req_idx = 0
    running: dict[str, tuple[Request, SimRequest, int]] = {}
    queue_enter_time: dict[str, float] = {}
    max_steps = len(requests) * 50

    for step in range(max_steps):
        wall_start = time.perf_counter()
        sim_time += step_ms / 1000.0
        queue.set_time(sim_time)

        while req_idx < len(requests) and requests[req_idx].arrival_time <= sim_time:
            queue.add(requests[req_idx], sim_time)
            queue_enter_time[requests[req_idx].req_id] = sim_time
            req_idx += 1

        if hasattr(queue.queue, 'recompute_priorities'):
            queue.queue.recompute_priorities()

        budget = token_budget
        while len(queue) > 0 and len(running) < max_seqs and budget > 0:
            popped = queue.pop()
            if popped is None:
                break
            real, sim_req = popped

            prefill_tokens = min(sim_req.prompt_tokens, budget)
            budget -= prefill_tokens
            result.total_tokens_generated += prefill_tokens

            enter_t = queue_enter_time.get(sim_req.req_id, sim_time)
            wait_ms = (sim_time - enter_t) * 1000.0
            result.wait_times_ms.append(max(wait_ms, 0.0))

            remaining = sim_req.total_tokens - prefill_tokens
            if remaining <= 0:
                _record_completion(result, sim_req, sim_time)
            else:
                running[real.request_id] = (real, sim_req, remaining)

        completed_ids = []
        tokens_this_step = 0
        for req_id, (real, sim_req, remaining) in list(running.items()):
            gen = min(remaining, 1)
            tokens_this_step += gen
            new_remaining = remaining - gen
            if new_remaining <= 0:
                completed_ids.append(req_id)
            else:
                running[req_id] = (real, sim_req, new_remaining)

        result.total_tokens_generated += tokens_this_step

        for req_id in completed_ids:
            real, sim_req, _ = running.pop(req_id)
            _record_completion(result, sim_req, sim_time)

        wall_end = time.perf_counter()
        result.per_step_wall_us.append((wall_end - wall_start) * 1e6)
        result.scheduling_steps = step + 1

        if req_idx >= len(requests) and len(running) == 0 and len(queue) == 0:
            break

    result.total_sim_time_ms = (sim_time - BASE_TIME) * 1000.0
    return result


def _record_completion(result: SimResult, sim_req: SimRequest, completion_time: float):
    b = _classify_bin(sim_req.slo_per_token_ms)
    result.bin_total[b] = result.bin_total.get(b, 0) + 1
    result.bin_tokens[b] = result.bin_tokens.get(b, 0) + sim_req.total_tokens
    result.completed_requests += 1

    met = completion_time <= sim_req.slo_deadline
    if met:
        result.bin_slo_met[b] = result.bin_slo_met.get(b, 0) + 1
    else:
        result.bin_slo_met.setdefault(b, 0)

    latency_ms = (completion_time - sim_req.arrival_time) * 1000.0
    result.completion_latencies_ms.append(latency_ms)


def _classify_bin(slo_ms: float) -> int:
    thresholds = Request.SLO_BIN_THRESHOLDS
    for i, t in enumerate(thresholds):
        if slo_ms <= t:
            return i
    return len(thresholds)


# ---------------------------------------------------------------------------
# Test Functions
# ---------------------------------------------------------------------------

SLO_CONFIG = dict(
    tight_slo_ms=15.0,
    medium_slo_ms=80.0,
    loose_slo_ms=400.0,
    prompt_range=(30, 80),
    output_range=(20, 80),
)


def test_throughput_improvement():
    print("\n" + "=" * 72)
    print("  1. THROUGHPUT IMPROVEMENT TEST")
    print("=" * 72)

    results = {}
    for name, queue_cls in [
        ("FCFS", FCFSRequestQueue),
        ("Priority", PriorityRequestQueue),
        ("MultiSLO", SLORequestQueue),
    ]:
        workload = _generate_workload(
            num_requests=500, arrival_rate=100.0, seed=42, **SLO_CONFIG,
        )
        wrapper = _make_queue_wrapper(queue_cls)
        results[name] = _simulate(wrapper, workload, label=name)

    print(f"\n  {'Policy':>10} | {'Throughput':>12} | {'Goodput':>12} | "
          f"{'SLO Att':>8} | {'Bin0 Att':>8} | {'Bin1 Att':>8} | {'Bin2 Att':>8} | "
          f"{'Completed':>9}")
    print("  " + "-" * 90)
    for name, r in results.items():
        print(f"  {name:>10} | {r.throughput_tokens_per_sec:>10.0f} t/s | "
              f"{r.goodput_tokens_per_sec:>10.0f} t/s | "
              f"{r.overall_slo_attainment:>7.1%} | "
              f"{r.per_bin_attainment.get(0, 0):>7.1%} | "
              f"{r.per_bin_attainment.get(1, 0):>7.1%} | "
              f"{r.per_bin_attainment.get(2, 0):>7.1%} | "
              f"{r.completed_requests:>4}/{r.total_requests}")

    fcfs_b0 = results["FCFS"].per_bin_attainment.get(0, 0.0)
    multi_b0 = results["MultiSLO"].per_bin_attainment.get(0, 0.0)
    print(f"\n  Bin 0 (tight SLO) comparison: MultiSLO={multi_b0:.1%} vs FCFS={fcfs_b0:.1%}")
    if multi_b0 > fcfs_b0:
        print(f"  MultiSLO improves tight-SLO attainment by {(multi_b0 - fcfs_b0)*100:.1f} percentage points")


def test_optimal_throughput_ratio():
    print("\n" + "=" * 72)
    print("  2. OPTIMAL THROUGHPUT RATIO TEST")
    print("=" * 72)

    workload = _generate_workload(num_requests=500, arrival_rate=200.0, **SLO_CONFIG)
    wrapper = _make_queue_wrapper(SLORequestQueue)
    result = _simulate(wrapper, workload, label="MultiSLO")

    total_tokens = sum(r.total_tokens for r in workload)
    total_output = sum(r.max_output_tokens for r in workload)
    total_prompt = sum(r.prompt_tokens for r in workload)

    prefill_steps = math.ceil(total_prompt / TOKEN_BUDGET)
    decode_steps = math.ceil(total_output / MAX_SEQS)
    min_steps = max(prefill_steps, decode_steps)
    optimal_time_ms = min_steps * STEP_DURATION_MS
    optimal_throughput = total_tokens / (optimal_time_ms / 1000.0)

    ratio = result.throughput_tokens_per_sec / optimal_throughput if optimal_throughput > 0 else 0
    goodput_ratio = result.goodput_tokens_per_sec / optimal_throughput if optimal_throughput > 0 else 0

    print(f"\n  Total tokens:             {total_tokens}")
    print(f"  Min prefill steps:        {prefill_steps} (budget={TOKEN_BUDGET}/step)")
    print(f"  Min decode steps:         {decode_steps} (max_seqs={MAX_SEQS})")
    print(f"  Optimal throughput:       {optimal_throughput:.0f} tokens/sec")
    print(f"  MultiSLO throughput:      {result.throughput_tokens_per_sec:.0f} tokens/sec")
    print(f"  MultiSLO goodput:         {result.goodput_tokens_per_sec:.0f} tokens/sec")
    print(f"  Throughput/optimal:       {ratio:.1%}")
    print(f"  Goodput/optimal:          {goodput_ratio:.1%}")
    print(f"  Steps used:               {result.scheduling_steps} (min: {min_steps})")
    print(f"  SLO attainment:           {result.overall_slo_attainment:.1%}")
    print(f"\n  PolyServe paper target:   92.5% of optimal goodput")


def test_burst_load_handling():
    print("\n" + "=" * 72)
    print("  3. BURST LOAD HANDLING TEST")
    print("=" * 72)

    print(f"\n  {'Config':>20} | {'SLO Att':>8} | {'Bin0':>6} | {'Bin1':>6} | "
          f"{'Bin2':>6} | {'Avg Wait':>8} | {'P99 Wait':>8} | {'Avg Lat':>8}")
    print("  " + "-" * 100)

    for label, q_cls, pattern in [
        ("MultiSLO-burst", SLORequestQueue, "burst"),
        ("MultiSLO-uniform", SLORequestQueue, "uniform"),
        ("FCFS-burst", FCFSRequestQueue, "burst"),
        ("FCFS-uniform", FCFSRequestQueue, "uniform"),
    ]:
        wl = _generate_workload(
            num_requests=400, arrival_rate=50.0,
            arrival_pattern=pattern, **SLO_CONFIG,
        )
        r = _simulate(_make_queue_wrapper(q_cls), wl, label=label)
        print(f"  {label:>20} | {r.overall_slo_attainment:>7.1%} | "
              f"{r.per_bin_attainment.get(0, 0):>5.1%} | "
              f"{r.per_bin_attainment.get(1, 0):>5.1%} | "
              f"{r.per_bin_attainment.get(2, 0):>5.1%} | "
              f"{r.avg_wait_ms:>6.1f}ms | {r.p99_wait_ms:>6.1f}ms | "
              f"{r.avg_latency_ms:>6.1f}ms")


def test_cost_efficiency():
    print("\n" + "=" * 72)
    print("  4. COST EFFICIENCY TEST")
    print("=" * 72)

    load_levels = [10, 20, 50, 100, 200]

    print(f"\n  --- Throughput vs SLO Attainment at Different Load Levels ---")
    print(f"  {'Load(rps)':>10} | {'Policy':>10} | {'Throughput':>12} | "
          f"{'Goodput':>12} | {'SLO Att':>8} | {'Bin0 Att':>8} | {'Steps':>6}")
    print("  " + "-" * 85)

    for load in load_levels:
        for name, q_cls in [("FCFS", FCFSRequestQueue), ("MultiSLO", SLORequestQueue)]:
            wl = _generate_workload(num_requests=300, arrival_rate=float(load), **SLO_CONFIG)
            r = _simulate(_make_queue_wrapper(q_cls), wl, label=name)
            print(f"  {load:>10} | {name:>10} | "
                  f"{r.throughput_tokens_per_sec:>10.0f} t/s | "
                  f"{r.goodput_tokens_per_sec:>10.0f} t/s | "
                  f"{r.overall_slo_attainment:>7.1%} | "
                  f"{r.per_bin_attainment.get(0, 0):>7.1%} | "
                  f"{r.scheduling_steps:>6}")

    print(f"\n  --- Impact of SLO Distribution (100 rps, MultiSLO) ---")
    print(f"  {'Distribution':>25} | {'Throughput':>12} | {'Goodput':>12} | "
          f"{'Bin0':>6} | {'Bin1':>6} | {'Bin2':>6}")
    print("  " + "-" * 85)

    for dist_name, dist in [
        ("balanced (33/33/34)",    {0: 0.33, 1: 0.34, 2: 0.33}),
        ("tight-heavy (60/20/20)", {0: 0.60, 1: 0.20, 2: 0.20}),
        ("loose-heavy (10/20/70)", {0: 0.10, 1: 0.20, 2: 0.70}),
        ("all-tight (100/0/0)",    {0: 1.00, 1: 0.00, 2: 0.00}),
        ("all-loose (0/0/100)",    {0: 0.00, 1: 0.00, 2: 1.00}),
    ]:
        wl = _generate_workload(
            num_requests=300, arrival_rate=100.0, slo_distribution=dist, **SLO_CONFIG,
        )
        r = _simulate(_make_queue_wrapper(SLORequestQueue), wl)
        print(f"  {dist_name:>25} | "
              f"{r.throughput_tokens_per_sec:>10.0f} t/s | "
              f"{r.goodput_tokens_per_sec:>10.0f} t/s | "
              f"{r.per_bin_attainment.get(0, 0):>5.1%} | "
              f"{r.per_bin_attainment.get(1, 0):>5.1%} | "
              f"{r.per_bin_attainment.get(2, 0):>5.1%}")


def test_scheduler_efficiency():
    print("\n" + "=" * 72)
    print("  5. SCHEDULER EFFICIENCY TEST")
    print("=" * 72)

    print(f"\n  --- Queue Operation Latency ---")
    print(f"  {'Size':>6} | {'Policy':>10} | {'Add avg (us)':>13} | "
          f"{'Pop avg (us)':>13} | {'Pop p99 (us)':>13}")
    print("  " + "-" * 70)

    for size in [100, 500, 1000, 5000]:
        for name, q_cls in [
            ("FCFS", FCFSRequestQueue),
            ("Priority", PriorityRequestQueue),
            ("MultiSLO", SLORequestQueue),
        ]:
            wl = _generate_workload(num_requests=size, arrival_rate=10000.0)
            wrapper = _make_queue_wrapper(q_cls)

            add_ns = []
            for sr in wl:
                t0 = time.perf_counter_ns()
                wrapper.add(sr, BASE_TIME)
                add_ns.append(time.perf_counter_ns() - t0)

            pop_ns = []
            pop_count = min(size, 200)
            for _ in range(pop_count):
                t0 = time.perf_counter_ns()
                wrapper.pop()
                pop_ns.append(time.perf_counter_ns() - t0)

            add_avg = statistics.mean(add_ns) / 1000.0
            pop_avg = statistics.mean(pop_ns) / 1000.0
            pop_p99 = sorted(pop_ns)[int(len(pop_ns) * 0.99)] / 1000.0

            print(f"  {size:>6} | {name:>10} | {add_avg:>11.1f} us | "
                  f"{pop_avg:>11.1f} us | {pop_p99:>11.1f} us")

    print(f"\n  --- Full Simulation Step Latency ---")
    print(f"  {'Requests':>10} | {'Steps':>6} | {'Avg (us)':>10} | "
          f"{'P99 (us)':>10} | {'Total (ms)':>10}")
    print("  " + "-" * 60)

    for n in [100, 500, 1000, 2000]:
        wl = _generate_workload(num_requests=n, arrival_rate=100.0)
        r = _simulate(_make_queue_wrapper(SLORequestQueue), wl)
        total_ms = sum(r.per_step_wall_us) / 1000.0
        print(f"  {n:>10} | {r.scheduling_steps:>6} | "
              f"{r.avg_step_wall_us:>8.1f} us | "
              f"{r.p99_step_wall_us:>8.1f} us | "
              f"{total_ms:>8.1f} ms")


def test_slo_profiler_accuracy():
    print("\n" + "=" * 72)
    print("  6. SLO PROFILER ACCURACY TEST")
    print("=" * 72)

    profiler = SLOProfiler(num_bins=3, attainment_threshold=0.8)

    for _ in range(50):
        profiler.record_request_completion(0, time.time() + 10.0, 100, time.time() - 0.1)
    att0 = profiler.get_bin_attainment(0)
    print(f"\n  After 50 met deadlines (bin 0):  attainment={att0:.1%}, boost={profiler.needs_urgency_boost(0)}")

    for _ in range(50):
        profiler.record_request_completion(1, time.time() - 1.0, 50, time.time() - 10.0)
    att1 = profiler.get_bin_attainment(1)
    boost1 = profiler.needs_urgency_boost(1)
    print(f"  After 50 missed deadlines (bin 1): attainment={att1:.1%}, boost={boost1}, factor={profiler.get_urgency_boost_factor(1):.1f}x")
    print(f"  Avg token time: {profiler.avg_token_time * 1000:.2f} ms/token")


def test_pd_routing_efficiency():
    print("\n" + "=" * 72)
    print("  7. PD ROUTING EFFICIENCY TEST")
    print("=" * 72)

    coord = PDCoordinator(num_slo_bins=3, max_requests_per_instance=128)
    for i in range(4):
        coord.register_prefill(f"pf-{i}", f"http://pf-{i}:8000")
        coord.register_decode(f"dc-{i}", f"http://dc-{i}:8001")

    for i in range(4):
        coord.update_heartbeat(f"pf-{i}", 10 + i * 5, {0: 3, 1: 4, 2: 3}, estimated_latency_ms=40.0)
        coord.update_heartbeat(f"dc-{i}", 10, {0: 3, 1: 4, 2: 3})

    print(f"\n  --- Load Gradient Routing ---")
    for slo, name in [(30.0, "tight"), (100.0, "medium"), (500.0, "loose")]:
        pf_counts = defaultdict(int)
        dc_counts = defaultdict(int)
        for i in range(100):
            r = coord.route_request(f"r-{name}-{i}", slo_per_token_latency_ms=slo)
            if r:
                pf_counts[r["prefill_instance_id"]] += 1
                if r["decode_instance_id"]:
                    dc_counts[r["decode_instance_id"]] += 1
        print(f"  {name:>6}: prefill={dict(pf_counts)}, decode={dict(dc_counts)}")

    print(f"\n  --- Saturation: pf-0 overloaded (80ms latency) ---")
    coord.update_heartbeat("pf-0", 120, {0: 50, 1: 50, 2: 20}, estimated_latency_ms=80.0)
    coord.update_heartbeat("pf-1", 5, {0: 2, 1: 2, 2: 1}, estimated_latency_ms=25.0)
    coord.update_heartbeat("pf-2", 10, {0: 3, 1: 4, 2: 3}, estimated_latency_ms=35.0)
    coord.update_heartbeat("pf-3", 8, {0: 2, 1: 3, 2: 3}, estimated_latency_ms=30.0)

    pf_counts = defaultdict(int)
    for i in range(50):
        r = coord.route_request(f"r-sat-{i}", slo_per_token_latency_ms=30.0)
        if r:
            pf_counts[r["prefill_instance_id"]] += 1
    print(f"  Tight SLO (30ms): prefill routing = {dict(pf_counts)}")
    pf0_count = pf_counts.get("pf-0", 0)
    print(f"  pf-0 (80ms latency) got {pf0_count} tight-SLO requests "
          f"({'PASS' if pf0_count == 0 else 'expected 0'} — can't meet 30ms SLO)")

    print(f"\n  --- Cross-SLO Sharing ---")
    coord2 = PDCoordinator(num_slo_bins=3, max_requests_per_instance=50)
    coord2.register_prefill("pf-tight", "http://pf-tight:8000")
    coord2.register_prefill("pf-loose", "http://pf-loose:8000")
    coord2.register_decode("dc-tight", "http://dc-tight:8001")
    coord2.register_decode("dc-loose", "http://dc-loose:8001")
    coord2.update_heartbeat("pf-tight", 5, {0: 5}, estimated_latency_ms=25.0)
    coord2.update_heartbeat("pf-loose", 45, {2: 45}, estimated_latency_ms=200.0)

    r = coord2.route_request("loose-overflow", slo_per_token_latency_ms=500.0)
    if r:
        print(f"  Loose SLO request routed to: {r['prefill_instance_id']}")
        print(f"  (Loose-SLO can borrow tight-SLO instance when its own is saturated)")


def test_scaling_latency():
    print("\n" + "=" * 72)
    print("  8. SCALING LATENCY TEST")
    print("=" * 72)

    print(f"\n  {'N':>6} | {'Queue Fill (ms)':>15} | {'Queue Drain (ms)':>16} | "
          f"{'Sort Key (us)':>14}")
    print("  " + "-" * 65)

    for n in [100, 500, 1000, 2000, 5000]:
        wl = _generate_workload(num_requests=n, arrival_rate=10000.0)
        wrapper = _make_queue_wrapper(SLORequestQueue)

        t0 = time.perf_counter()
        for sr in wl:
            wrapper.add(sr, BASE_TIME)
        fill_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        while len(wrapper) > 0:
            wrapper.pop()
        drain_ms = (time.perf_counter() - t0) * 1000.0

        real_req = _make_real_request(SimRequest("x", 10, 16, BASE_TIME, 50.0))
        real_req.wait_start_time = BASE_TIME
        t0 = time.perf_counter_ns()
        for _ in range(10000):
            wrapper.queue._compute_sort_key(real_req)
        sort_us = (time.perf_counter_ns() - t0) / 10000.0 / 1000.0

        print(f"  {n:>6} | {fill_ms:>13.2f} ms | {drain_ms:>14.2f} ms | "
              f"{sort_us:>12.2f} us")


def test_pd_ratio_performance():
    """Benchmark P:D=1:3 vs P:D=1:1 vs no PD with realistic pipeline.

    Models the full PD disaggregation pipeline:
      [Arrive] → [Prefill Queue (SLO-aware)] → [Prefill GPU] → [KV Transfer]
             → [Decode GPU(s)] → [Done]

    Key: prefill and decode run on SEPARATE GPUs in PARALLEL.
    While decode processes batch N, prefill can start batch N+1.
    """
    print("\n" + "=" * 72)
    print("  9. PD PIPELINE PERFORMANCE TEST")
    print("=" * 72)

    wl = _generate_workload(num_requests=500, arrival_rate=100.0, **SLO_CONFIG)
    base_max = MAX_SEQS  # 16

    configs = [
        ("No PD (1 GPU)",
         dict(prefill_max_seqs=base_max, dc_max_seqs_per_inst=base_max,
              num_dc_instances=0, transfer_steps=0)),
        ("P:D=1:1 (2 GPU)",
         dict(prefill_max_seqs=max(int(base_max * 0.67), 1),
              dc_max_seqs_per_inst=base_max,
              num_dc_instances=1, transfer_steps=1)),
        ("P:D=1:3 (4 GPU)",
         dict(prefill_max_seqs=max(int(base_max * 0.67), 1),
              dc_max_seqs_per_inst=base_max,
              num_dc_instances=3, transfer_steps=1)),
    ]

    results = {}
    for label, cfg in configs:
        if cfg["num_dc_instances"] == 0:
            results[label] = _simulate_pd_baseline(wl, label, base_max)
        else:
            results[label] = _simulate_pd_pipeline(wl, label, **cfg)

    # --- Summary table ---
    print(f"\n  {'Config':>22} | {'GPUs':>4} | {'PF Slots':>8} | {'DC Slots':>8} | "
          f"{'Throughput':>10} | {'Goodput':>10} | {'SLO Att':>8} | "
          f"{'Bin0':>6} | {'Bin1':>6} | {'Bin2':>6}")
    print("  " + "-" * 110)

    for label, r in results.items():
        gpus = 1 if "1 GPU" in label else (2 if "1:1" in label else 4)
        pf_s = r.get("prefill_slots", base_max)
        dc_s = r.get("decode_slots", base_max)
        pr = r["result"]
        print(f"  {label:>22} | {gpus:>4} | {pf_s:>8} | {dc_s:>8} | "
              f"{pr.throughput_tokens_per_sec:>8.0f} t/s | "
              f"{pr.goodput_tokens_per_sec:>8.0f} t/s | "
              f"{pr.overall_slo_attainment:>7.1%} | "
              f"{pr.per_bin_attainment.get(0, 0):>5.1%} | "
              f"{pr.per_bin_attainment.get(1, 0):>5.1%} | "
              f"{pr.per_bin_attainment.get(2, 0):>5.1%}")

    # --- PD-specific metrics ---
    print(f"\n  --- PD Pipeline Metrics ---")
    print(f"  {'Config':>22} | {'Avg TTFT':>9} | {'P99 TTFT':>9} | "
          f"{'Avg E2E':>9} | {'P99 E2E':>9} | {'PF Util':>7} | "
          f"{'DC Util':>7} | {'Overlap':>7} | {'Steps':>6}")
    print("  " + "-" * 110)

    for label, r in results.items():
        pr = r["result"]
        has_pipeline = "pipeline" in r and r["pipeline"]
        if has_pipeline:
            p = r["pipeline"]
            print(f"  {label:>22} | "
                  f"{p.avg_ttft_ms:>7.1f}ms | {p.p99_ttft_ms:>7.1f}ms | "
                  f"{p.avg_e2e_ms:>7.1f}ms | {p.p99_e2e_ms:>7.1f}ms | "
                  f"{p.prefill_utilization:>6.1%} | "
                  f"{p.decode_utilization:>6.1%} | "
                  f"{p.pipeline_overlap_ratio:>6.1%} | "
                  f"{p.scheduling_steps:>6}")
        else:
            print(f"  {label:>22} | "
                  f"{'N/A':>9} | {'N/A':>9} | "
                  f"{pr.avg_latency_ms:>7.1f}ms | {'N/A':>9} | "
                  f"{'mixed':>7} | {'mixed':>7} | {'N/A':>7} | "
                  f"{pr.scheduling_steps:>6}")

    # --- Cost efficiency (throughput per GPU) ---
    print(f"\n  --- Cost Efficiency (Throughput per GPU) ---")
    for label, r in results.items():
        pr = r["result"]
        gpus = 1 if "1 GPU" in label else (2 if "1:1" in label else 4)
        per_gpu = pr.throughput_tokens_per_sec / gpus
        print(f"  {label:>22}: {pr.throughput_tokens_per_sec:.0f} t/s "
              f"/ {gpus} GPU = {per_gpu:.0f} t/s/GPU")

    # --- Pipeline analysis ---
    pd13 = results.get("P:D=1:3 (4 GPU)", {}).get("pipeline")
    if pd13:
        print(f"\n  --- P:D=1:3 Pipeline Analysis ---")
        print(f"  Pipeline overlap:     {pd13.pipeline_overlap_ratio:.1%} "
              f"of steps had both PF and DC active")
        print(f"  Prefill utilization:  {pd13.prefill_utilization:.1%}")
        print(f"  Decode utilization:   {pd13.decode_utilization:.1%}")
        print(f"  Avg TTFT:             {pd13.avg_ttft_ms:.1f}ms")
        print(f"  Avg E2E latency:      {pd13.avg_e2e_ms:.1f}ms")

    baseline = results.get("No PD (1 GPU)", {}).get("result")
    pd13_result = results.get("P:D=1:3 (4 GPU)", {}).get("result")
    if baseline and pd13_result:
        speedup = (pd13_result.throughput_tokens_per_sec
                   / baseline.throughput_tokens_per_sec)
        slo_diff = (pd13_result.overall_slo_attainment
                    - baseline.overall_slo_attainment)
        b0_diff = (pd13_result.per_bin_attainment.get(0, 0)
                   - baseline.per_bin_attainment.get(0, 0))
        print(f"\n  P:D=1:3 vs No PD:")
        print(f"  Throughput speedup:   {speedup:.2f}x")
        print(f"  SLO attainment delta: {slo_diff:+.1%}")
        print(f"  Bin0 attainment delta:{b0_diff:+.1%}")


# ---------------------------------------------------------------------------
# PD Pipeline Simulation
# ---------------------------------------------------------------------------


@dataclass
class PDReqState:
    """Tracks a request through the PD pipeline."""
    req: SimRequest
    arrival_time: float
    prefill_start: float = 0.0
    prefill_end: float = 0.0
    decode_start: float = 0.0
    decode_end: float = 0.0
    decode_instance: int = -1
    prefill_done: int = 0
    decode_done: int = 0


@dataclass
class PDPipelineResult:
    """Result of a PD pipeline simulation."""
    config_name: str
    total_requests: int = 0
    completed_requests: int = 0
    total_tokens: int = 0
    total_sim_time_ms: float = 0.0
    scheduling_steps: int = 0
    bin_slo_met: dict[int, int] = field(default_factory=dict)
    bin_total: dict[int, int] = field(default_factory=dict)
    ttft_ms: list[float] = field(default_factory=list)
    e2e_latency_ms: list[float] = field(default_factory=list)
    prefill_utilization: float = 0.0
    decode_utilization: float = 0.0
    pipeline_overlap_ratio: float = 0.0

    @property
    def overall_slo_attainment(self) -> float:
        total_met = sum(self.bin_slo_met.values())
        total_all = sum(self.bin_total.values())
        return total_met / total_all if total_all > 0 else 1.0

    @property
    def per_bin_attainment(self) -> dict[int, float]:
        return {
            b: self.bin_slo_met.get(b, 0) / t if t > 0 else 1.0
            for b, t in self.bin_total.items()
        }

    @property
    def throughput_tokens_per_sec(self) -> float:
        if self.total_sim_time_ms <= 0:
            return 0.0
        return self.total_tokens / (self.total_sim_time_ms / 1000.0)

    @property
    def goodput_tokens_per_sec(self) -> float:
        if self.total_sim_time_ms <= 0:
            return 0.0
        return (self.total_tokens * self.overall_slo_attainment
                / (self.total_sim_time_ms / 1000.0))

    @property
    def avg_ttft_ms(self) -> float:
        return statistics.mean(self.ttft_ms) if self.ttft_ms else 0.0

    @property
    def p99_ttft_ms(self) -> float:
        if not self.ttft_ms:
            return 0.0
        s = sorted(self.ttft_ms)
        return s[int(len(s) * 0.99)]

    @property
    def avg_e2e_ms(self) -> float:
        return statistics.mean(self.e2e_latency_ms) if self.e2e_latency_ms else 0.0

    @property
    def p99_e2e_ms(self) -> float:
        if not self.e2e_latency_ms:
            return 0.0
        s = sorted(self.e2e_latency_ms)
        return s[int(len(s) * 0.99)]


def _simulate_pd_pipeline(
    requests: list[SimRequest],
    label: str = "",
    prefill_max_seqs: int = 10,
    dc_max_seqs_per_inst: int = 16,
    num_dc_instances: int = 3,
    token_budget: int = TOKEN_BUDGET,
    transfer_steps: int = 1,
) -> dict:
    """Simulate a realistic PD disaggregation pipeline.

    Prefill and decode run on SEPARATE GPUs in parallel:
      Step N: [Prefill GPU: batch K] | [Decode GPU(s): batch K-1, K-2, ...]

    This overlap is the key benefit — prefill doesn't block decode.
    """
    result = PDPipelineResult(config_name=label)
    result.total_requests = len(requests)

    sim_time = BASE_TIME
    step_s = STEP_DURATION_MS / 1000.0
    req_idx = 0

    # Prefill instance
    pf_queue = _make_queue_wrapper(SLORequestQueue)
    pf_running: dict[str, PDReqState] = {}

    # KV transfer buffer: req_id -> countdown
    transfer_countdown: dict[str, int] = {}
    # Ready for decode
    decode_ready: list[PDReqState] = []

    # Decode instances
    dc_running: list[dict[str, PDReqState]] = [
        {} for _ in range(num_dc_instances)
    ]
    dc_rr_idx = 0

    # All tracked requests
    all_pd_reqs: dict[str, PDReqState] = {}

    # Utilization
    pf_active_steps = 0
    dc_active_steps = 0
    both_active_steps = 0

    max_steps = len(requests) * 100

    for step in range(max_steps):
        sim_time += step_s
        step_end = sim_time + step_s
        pf_queue.set_time(sim_time)

        # ---- Arrive new requests ----
        while req_idx < len(requests) and requests[req_idx].arrival_time <= sim_time:
            sr = requests[req_idx]
            pd_req = PDReqState(req=sr, arrival_time=sr.arrival_time)
            all_pd_reqs[sr.req_id] = pd_req
            pf_queue.add(sr, sim_time)
            req_idx += 1

        if hasattr(pf_queue.queue, 'recompute_priorities'):
            pf_queue.queue.recompute_priorities()

        # ---- Prefill GPU: process prompt tokens ----
        pf_had_work = False

        # Complete any requests that had all tokens prefilled last step
        finished_prefill = []
        for req_id, pd_req in list(pf_running.items()):
            if pd_req.prefill_done >= pd_req.req.prompt_tokens:
                finished_prefill.append(req_id)
        for req_id in finished_prefill:
            pd_req = pf_running.pop(req_id)
            pd_req.prefill_end = step_end
            transfer_countdown[req_id] = transfer_steps

        # Schedule new prefill requests
        budget = token_budget
        while (len(pf_queue) > 0
               and len(pf_running) < prefill_max_seqs
               and budget > 0):
            popped = pf_queue.pop()
            if popped is None:
                break
            real, sr = popped
            pd_req = all_pd_reqs[sr.req_id]
            pd_req.prefill_start = sim_time

            to_fill = min(sr.prompt_tokens, budget)
            pd_req.prefill_done = to_fill
            budget -= to_fill
            pf_had_work = True

            if pd_req.prefill_done >= sr.prompt_tokens:
                # Finished in one shot
                pd_req.prefill_end = step_end
                transfer_countdown[sr.req_id] = transfer_steps
            else:
                pf_running[sr.req_id] = pd_req

        if finished_prefill or len(pf_running) > 0:
            pf_had_work = True

        # ---- KV Transfer countdown ----
        transfer_done_ids = []
        for req_id, remaining in list(transfer_countdown.items()):
            transfer_countdown[req_id] = remaining - 1
            if transfer_countdown[req_id] <= 0:
                transfer_done_ids.append(req_id)
        for req_id in transfer_done_ids:
            del transfer_countdown[req_id]
            decode_ready.append(all_pd_reqs[req_id])

        # ---- Decode GPU(s): assign from ready buffer ----
        while decode_ready:
            assigned = False
            for _ in range(num_dc_instances):
                inst = dc_rr_idx % num_dc_instances
                dc_rr_idx += 1
                if len(dc_running[inst]) < dc_max_seqs_per_inst:
                    pd_req = decode_ready.pop(0)
                    pd_req.decode_start = sim_time
                    pd_req.decode_instance = inst
                    dc_running[inst][pd_req.req.req_id] = pd_req
                    assigned = True
                    break
            if not assigned:
                break

        # ---- Decode GPU(s): generate 1 token per request ----
        dc_had_work = False
        for inst_idx in range(num_dc_instances):
            completed_ids = []
            for req_id, pd_req in list(dc_running[inst_idx].items()):
                pd_req.decode_done += 1
                dc_had_work = True
                if pd_req.decode_done >= pd_req.req.max_output_tokens:
                    completed_ids.append(req_id)
            for req_id in completed_ids:
                pd_req = dc_running[inst_idx].pop(req_id)
                pd_req.decode_end = sim_time

                b = _classify_bin(pd_req.req.slo_per_token_ms)
                result.bin_total[b] = result.bin_total.get(b, 0) + 1
                result.completed_requests += 1
                result.total_tokens += pd_req.req.total_tokens

                ttft = (pd_req.prefill_end - pd_req.arrival_time) * 1000.0
                result.ttft_ms.append(max(ttft, 0.0))
                e2e = (pd_req.decode_end - pd_req.arrival_time) * 1000.0
                result.e2e_latency_ms.append(e2e)

                met = sim_time <= pd_req.req.slo_deadline
                if met:
                    result.bin_slo_met[b] = result.bin_slo_met.get(b, 0) + 1
                else:
                    result.bin_slo_met.setdefault(b, 0)

        # Utilization
        if pf_had_work:
            pf_active_steps += 1
        if dc_had_work:
            dc_active_steps += 1
        if pf_had_work and dc_had_work:
            both_active_steps += 1

        result.scheduling_steps = step + 1

        all_done = (req_idx >= len(requests)
                    and len(pf_running) == 0
                    and len(transfer_countdown) == 0
                    and len(decode_ready) == 0
                    and all(len(dc) == 0 for dc in dc_running))
        if all_done:
            break

    result.total_sim_time_ms = (sim_time - BASE_TIME) * 1000.0
    if result.scheduling_steps > 0:
        result.prefill_utilization = pf_active_steps / result.scheduling_steps
        result.decode_utilization = dc_active_steps / result.scheduling_steps
        result.pipeline_overlap_ratio = (both_active_steps
                                         / result.scheduling_steps)

    total_dc_slots = dc_max_seqs_per_inst * num_dc_instances
    return {
        "result": result,
        "pipeline": result,
        "prefill_slots": prefill_max_seqs,
        "decode_slots": total_dc_slots,
    }


def _simulate_pd_baseline(
    requests: list[SimRequest],
    label: str,
    max_seqs: int,
) -> dict:
    """Baseline: single GPU doing mixed prefill + decode (no PD)."""
    wrapper = _make_queue_wrapper(SLORequestQueue)
    result = _simulate(wrapper, requests, label=label, max_seqs=max_seqs)
    return {
        "result": result,
        "pipeline": None,
        "prefill_slots": max_seqs,
        "decode_slots": max_seqs,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("PolyServe Multi-SLO Performance Benchmark Suite")
    print("=" * 72)

    test_throughput_improvement()
    test_optimal_throughput_ratio()
    test_burst_load_handling()
    test_cost_efficiency()
    test_scheduler_efficiency()
    test_slo_profiler_accuracy()
    test_pd_routing_efficiency()
    test_scaling_latency()
    test_pd_ratio_performance()

    print("\n" + "=" * 72)
    print("  All performance benchmarks completed.")
    print("=" * 72)
