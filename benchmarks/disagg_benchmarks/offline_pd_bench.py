#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline SLO Benchmark — FCFS vs Multi-SLO under resource contention.

Creates real scheduling pressure so that:
- Tight-SLO requests get delayed under FCFS (miss deadline)
- Multi-SLO prioritizes tight-SLO requests (meet deadline)

Usage:
    python offline_pd_bench.py
"""

import gc
import random
import statistics
import time
from dataclasses import dataclass

import torch
from vllm import LLM, SamplingParams

# ---------------------------------------------------------------------------
# Configuration — tuned for resource contention
# ---------------------------------------------------------------------------

MODEL = "/root/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"
MAX_MODEL_LEN = 2000
MAX_NUM_SEQS = 4           # Very low → strong contention
NUM_PROMPTS = 200          # High request count → queue pressure

# SLO thresholds for Qwen3-8B on A800 (~2-3ms/token decode at low load).
# Tight: ~5x idle decode speed — achievable when prioritized, missed under contention.
SLO_TIERS = {
    "tight":  {"slo_ms": 15.0,  "weight": 0.2, "max_tokens": 30},
    "medium": {"slo_ms": 40.0,  "weight": 0.3, "max_tokens": 100},
    "loose":  {"slo_ms": 150.0, "weight": 0.5, "max_tokens": 300},
}

# Varied prompt lengths to create prefill pressure
LONG_PROMPTS = [
    "Write a detailed essay about the history and evolution of artificial intelligence from its origins in the 1950s through modern deep learning. Cover the key milestones, influential researchers, and paradigm shifts that have shaped the field. Include discussion of expert systems, neural networks, backpropagation, convolutional networks, transformers, and large language models.",
    "Explain the theoretical foundations of distributed consensus algorithms, including Paxos, Raft, and Byzantine Fault Tolerance. Compare their fault tolerance guarantees, message complexity, and practical deployment considerations in modern cloud systems like etcd, ZooKeeper, and CockroachDB.",
    "Describe the architecture of modern GPU computing pipelines, from hardware thread scheduling through CUDA kernels, tensor cores, and memory hierarchy. Explain how these components interact during matrix multiplication and attention computation in large language model inference.",
    "Provide a comprehensive analysis of reinforcement learning algorithms including Q-learning, policy gradients, actor-critic methods, PPO, and SAC. Discuss their theoretical convergence properties, sample efficiency tradeoffs, and applications in robotics, game playing, and language model alignment.",
    "Analyze the design tradeoffs in modern database systems: row-oriented vs column-oriented storage, B-trees vs LSM-trees, synchronous vs asynchronous replication, and strong vs eventual consistency. Explain how these choices affect read/write performance, storage efficiency, and distributed coordination.",
]

SHORT_PROMPTS = [
    "What is machine learning?",
    "Explain REST APIs briefly.",
    "Define containerization.",
    "What is a load balancer?",
    "Describe microservices.",
    "What is cloud computing?",
    "Explain CI/CD pipelines.",
    "Define serverless architecture.",
]


@dataclass
class Result:
    tier: str
    slo_ms: float
    e2e_ms: float
    ttft_ms: float
    tokens: int
    per_token_ms: float
    slo_met: bool


def run_benchmark(scheduling_policy: str, label: str) -> tuple[list[Result], dict]:
    """Run benchmark with given scheduling policy."""
    print(f"\n{'='*70}")
    print(f"  {label}  (policy={scheduling_policy})")
    print(f"{'='*70}")

    llm = LLM(
        model=MODEL,
        enforce_eager=True,
        dtype="float16",
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=MAX_NUM_SEQS,
        max_num_batched_tokens=MAX_MODEL_LEN,
        gpu_memory_utilization=0.85,
        scheduling_policy=scheduling_policy,
        trust_remote_code=True,
    )

    # Assign tiers and prompts.
    prompts_tiers: list[tuple[str, str, dict]] = []
    for i in range(NUM_PROMPTS):
        r = random.random()
        cumulative = 0.0
        tier_name, tier_cfg = "loose", SLO_TIERS["loose"]
        for name, cfg in SLO_TIERS.items():
            cumulative += cfg["weight"]
            if r <= cumulative:
                tier_name, tier_cfg = name, cfg
                break
        # Tight requests get short prompts; loose get long prompts → more
        # prefill work, creating contention that FCFS handles poorly.
        if tier_name == "tight":
            prompt = random.choice(SHORT_PROMPTS)
        else:
            prompt = random.choice(LONG_PROMPTS)
        prompts_tiers.append((prompt, tier_name, tier_cfg))

    sampling_params_list = []
    for _, tier_name, tier_cfg in prompts_tiers:
        sp = SamplingParams(
            max_tokens=tier_cfg["max_tokens"],
            temperature=0.7,
            slo_per_token_latency_ms=tier_cfg["slo_ms"],
        )
        sampling_params_list.append(sp)

    prompts_only = [p for p, _, _ in prompts_tiers]

    # Run inference.
    start = time.monotonic()
    outputs = llm.generate(prompts_only, sampling_params_list)
    wall_time = time.monotonic() - start

    # Collect per-request results using vLLM metrics.
    results: list[Result] = []
    total_tokens = 0
    for i, output in enumerate(outputs):
        tier_name = prompts_tiers[i][1]
        tier_cfg = prompts_tiers[i][2]
        num_tokens = len(output.outputs[0].token_ids)
        total_tokens += num_tokens

        # Use vLLM's per-request metrics if available.
        m = output.metrics
        if i < 3:
            print(f"  [DEBUG] req={i} tier={tier_name} tokens={num_tokens} "
                  f"metrics={m} "
                  f"arrival={m.arrival_time if m else 0:.4f} "
                  f"queued={m.queued_ts if m else 0:.6f} "
                  f"sched={m.scheduled_ts if m else 0:.6f} "
                  f"first_tok={m.first_token_ts if m else 0:.6f} "
                  f"last_tok={m.last_token_ts if m else 0:.6f} "
                  f"ftl={m.first_token_latency if m else 0:.6f}")

        if m is not None and hasattr(m, 'last_token_ts') and m.last_token_ts > 0:
            ttft_s = m.first_token_latency if m.first_token_latency > 0 else 0.0
            # Decode phase only: monotonic delta / (tokens - 1)
            if m.first_token_ts > 0 and num_tokens > 1:
                decode_time_s = m.last_token_ts - m.first_token_ts
                per_token_ms = (decode_time_s / (num_tokens - 1)) * 1000
            else:
                # Single-token output — fall back to first_token_latency
                per_token_ms = ttft_s * 1000
            e2e_ms = per_token_ms * num_tokens
            ttft_ms = ttft_s * 1000
        else:
            e2e_ms = (wall_time / NUM_PROMPTS) * 1000
            ttft_ms = e2e_ms * 0.3
            per_token_ms = e2e_ms / max(num_tokens, 1)

        results.append(Result(
            tier=tier_name,
            slo_ms=tier_cfg["slo_ms"],
            e2e_ms=e2e_ms,
            ttft_ms=ttft_ms,
            tokens=num_tokens,
            per_token_ms=per_token_ms,
            slo_met=per_token_ms <= tier_cfg["slo_ms"],
        ))

    throughput = total_tokens / wall_time if wall_time > 0 else 0

    # Print.
    print(f"  Wall time:    {wall_time:.2f}s")
    print(f"  Total tokens: {total_tokens}")
    print(f"  Throughput:   {throughput:.1f} tokens/s")
    print()

    tier_results: dict[str, list[Result]] = {}
    for r in results:
        tier_results.setdefault(r.tier, []).append(r)

    print(f"  {'Tier':<8} {'SLO(ms)':>7} {'Count':>6} {'Attn':>6} "
          f"{'E2E p50':>9} {'E2E p99':>9} {'TTFT p50':>9} {'tok/req':>8}")
    print(f"  {'-'*68}")

    overall_met = 0
    overall_total = 0
    tier_stats = {}
    for tier_name in ["tight", "medium", "loose"]:
        tier_list = tier_results.get(tier_name, [])
        if not tier_list:
            continue
        slo_ms = SLO_TIERS[tier_name]["slo_ms"]
        met = sum(1 for r in tier_list if r.slo_met)
        overall_met += met
        overall_total += len(tier_list)
        attn = met / len(tier_list)
        e2es = [r.e2e_ms for r in tier_list]
        ttfts = [r.ttft_ms for r in tier_list]
        e2e_p50 = statistics.median(e2es)
        e2e_p99 = sorted(e2es)[min(int(len(e2es)*0.99), len(e2es)-1)]
        ttft_p50 = statistics.median(ttfts)
        avg_tok = statistics.mean(r.tokens for r in tier_list)
        tier_stats[tier_name] = {"attn": attn, "e2e_p50": e2e_p50, "e2e_p99": e2e_p99}

        print(f"  {tier_name:<8} {slo_ms:>7.0f} {len(tier_list):>6} "
              f"{attn:>5.1%} {e2e_p50:>8.0f}ms {e2e_p99:>8.0f}ms "
              f"{ttft_p50:>8.0f}ms {avg_tok:>8.1f}")

    print(f"  {'-'*68}")
    overall_attn = overall_met / overall_total if overall_total > 0 else 0
    print(f"  {'Overall':<8} {'':>7} {overall_total:>6} {overall_attn:>5.1%}")
    print()

    # Cleanup.
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    return results, {
        "throughput": throughput,
        "wall_time": wall_time,
        "total_tokens": total_tokens,
        "slo_attainment": overall_attn,
        "tier_stats": tier_stats,
    }


def main():
    random.seed(42)

    _, fcfs_stats = run_benchmark("fcfs", "FCFS Baseline")
    _, slo_stats = run_benchmark("multi_slo", "Multi-SLO (PolyServe)")

    # Compare.
    print("=" * 70)
    print("  Comparison: FCFS vs Multi-SLO")
    print("=" * 70)
    ratio = slo_stats['throughput'] / fcfs_stats['throughput'] if fcfs_stats['throughput'] > 0 else 0
    print(f"  {'Metric':<25} {'FCFS':>12} {'Multi-SLO':>12} {'Delta':>10}")
    print(f"  {'-'*62}")
    print(f"  {'Throughput (tok/s)':<25} {fcfs_stats['throughput']:>12.1f} "
          f"{slo_stats['throughput']:>12.1f} {ratio-1:>+9.1%}")
    print(f"  {'Wall time (s)':<25} {fcfs_stats['wall_time']:>12.2f} "
          f"{slo_stats['wall_time']:>12.2f} "
          f"{slo_stats['wall_time']-fcfs_stats['wall_time']:>+10.2f}")
    print(f"  {'SLO Attainment':<25} {fcfs_stats['slo_attainment']:>12.1%} "
          f"{slo_stats['slo_attainment']:>12.1%} "
          f"{slo_stats['slo_attainment']-fcfs_stats['slo_attainment']:>+9.1%}")

    # Per-tier SLO comparison.
    print(f"\n  Per-tier SLO attainment:")
    print(f"  {'Tier':<8} {'FCFS':>10} {'Multi-SLO':>10} {'Delta':>10}")
    print(f"  {'-'*40}")
    for tier in ["tight", "medium", "loose"]:
        fcfs_attn = fcfs_stats["tier_stats"].get(tier, {}).get("attn", 0)
        slo_attn = slo_stats["tier_stats"].get(tier, {}).get("attn", 0)
        print(f"  {tier:<8} {fcfs_attn:>10.1%} {slo_attn:>10.1%} "
              f"{slo_attn - fcfs_attn:>+10.1%}")
    print()


if __name__ == "__main__":
    main()
