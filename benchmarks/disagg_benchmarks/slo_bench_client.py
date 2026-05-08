#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SLO Benchmark Client for PolyServe P:D=1:3 Disaggregated Inference.

Sends requests with different SLO tiers via the OpenAI SDK, measures
TTFT, E2E latency, throughput, and SLO attainment per bin.

Usage:
    python slo_bench_client.py \
        --base-url http://localhost:10001/v1 \
        --model /root/share/Qwen3-VL-30B-A3B-Instruct \
        --num-prompts 100 \
        --request-rate 5
"""

import argparse
import asyncio
import json
import random
import statistics
import time
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# SLO tiers matching Request.SLO_BIN_THRESHOLDS = [50.0, 200.0]
# bin 0: ≤50ms/token (tight)
# bin 1: ≤200ms/token (medium)
# bin 2: >200ms/token (loose)
SLO_TIERS = {
    "tight":  {
        "slo_ms": 30.0,
        "weight": 0.2,
        "bin": 0,
    },
    "medium": {
        "slo_ms": 100.0,
        "weight": 0.3,
        "bin": 1,
    },
    "loose":  {
        "slo_ms": 500.0,
        "weight": 0.5,
        "bin": 2,
    },
}

# Varied prompts to avoid KV cache hits.
PROMPT_TEMPLATES = [
    "Explain the concept of {topic} in simple terms.",
    "What are the key principles behind {topic}?",
    "Describe how {topic} works step by step.",
    "Compare and contrast different approaches to {topic}.",
    "What is the historical background of {topic}?",
    "Analyze the impact of {topic} on modern technology.",
    "What are the challenges in implementing {topic}?",
    "Summarize recent developments in {topic}.",
]

TOPICS = [
    "machine learning", "distributed systems", "quantum computing",
    "blockchain technology", "neural networks", "cloud architecture",
    "container orchestration", "microservices", "data pipelines",
    "reinforcement learning", "natural language processing", "computer vision",
    "edge computing", "serverless architecture", "graph databases",
    "stream processing", "load balancing", "consensus algorithms",
    "vector databases", "attention mechanisms", "transformer models",
    "gradient descent", "backpropagation", "convolutional networks",
    "generative AI", "diffusion models", "retrieval augmented generation",
]


@dataclass
class RequestResult:
    request_id: str
    tier: str
    slo_ms: float
    slo_bin: int
    ttft_ms: float | None = None
    e2e_ms: float | None = None
    tokens_generated: int = 0
    slo_met: bool | None = None
    error: str | None = None


@dataclass
class TierStats:
    tier: str
    slo_ms: float
    bin: int
    total: int = 0
    errors: int = 0
    ttft_values: list[float] = field(default_factory=list)
    e2e_values: list[float] = field(default_factory=list)
    slo_met_count: int = 0

    def record(self, result: RequestResult) -> None:
        self.total += 1
        if result.error:
            self.errors += 1
            return
        if result.ttft_ms is not None:
            self.ttft_values.append(result.ttft_ms)
        if result.e2e_ms is not None:
            self.e2e_values.append(result.e2e_ms)
        if result.slo_met:
            self.slo_met_count += 1

    @property
    def slo_attainment(self) -> float:
        completed = self.total - self.errors
        if completed == 0:
            return 0.0
        return self.slo_met_count / completed

    def summary(self) -> dict[str, Any]:
        completed = self.total - self.errors
        return {
            "tier": self.tier,
            "slo_ms": self.slo_ms,
            "bin": self.bin,
            "total": self.total,
            "completed": completed,
            "errors": self.errors,
            "slo_attainment": self.slo_attainment,
            "ttft_mean_ms": (
                statistics.mean(self.ttft_values) if self.ttft_values else None
            ),
            "ttft_p50_ms": (
                _percentile(self.ttft_values, 50) if self.ttft_values else None
            ),
            "ttft_p99_ms": (
                _percentile(self.ttft_values, 99) if self.ttft_values else None
            ),
            "e2e_mean_ms": (
                statistics.mean(self.e2e_values) if self.e2e_values else None
            ),
            "e2e_p50_ms": (
                _percentile(self.e2e_values, 50) if self.e2e_values else None
            ),
            "e2e_p99_ms": (
                _percentile(self.e2e_values, 99) if self.e2e_values else None
            ),
        }


def _percentile(data: list[float], pct: float) -> float:
    if not data:
        return 0.0
    sorted_data = sorted(data)
    idx = max(0, int(len(sorted_data) * pct / 100))
    return sorted_data[min(idx, len(sorted_data) - 1)]


def _pick_tier() -> tuple[str, dict[str, Any]]:
    """Weighted random tier selection."""
    r = random.random()
    cumulative = 0.0
    for name, cfg in SLO_TIERS.items():
        cumulative += cfg["weight"]
        if r <= cumulative:
            return name, cfg
    return "loose", SLO_TIERS["loose"]


def _generate_prompt() -> str:
    template = random.choice(PROMPT_TEMPLATES)
    topic = random.choice(TOPICS)
    return template.format(topic=topic)


# ---------------------------------------------------------------------------
# Async benchmark
# ---------------------------------------------------------------------------


async def send_request(
    base_url: str,
    model: str,
    request_id: str,
    tier_name: str,
    tier_cfg: dict[str, Any],
    max_tokens: int,
    semaphore: asyncio.Semaphore,
) -> RequestResult:
    result = RequestResult(
        request_id=request_id,
        tier=tier_name,
        slo_ms=tier_cfg["slo_ms"],
        slo_bin=tier_cfg["bin"],
    )

    prompt = _generate_prompt()
    slo_ms = tier_cfg["slo_ms"]
    start = time.monotonic()

    async with semaphore:
        try:
            import aiohttp
            import json as _json

            body = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.7,
                "stream": False,
                "slo_per_token_latency_ms": slo_ms,
            }

            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{base_url}/chat/completions",
                    json=body,
                    timeout=aiohttp.ClientTimeout(total=600),
                ) as resp:
                    raw_body = await resp.read()
                    try:
                        resp_json = _json.loads(raw_body)
                    except _json.JSONDecodeError:
                        result.error = f"Non-JSON response (status={resp.status}): {raw_body[:500]}"
                        return result

            end = time.monotonic()

            # Parse response
            if request_id.endswith("0000") or "req-0001" in request_id:
                print(f"  [DEBUG] resp keys: {list(resp_json.keys())}")
                print(f"  [DEBUG] raw_body[:300]: {raw_body[:300]}")
            choices = resp_json.get("choices", [])
            if choices:
                message = choices[0].get("message", {})
                content = message.get("content", "")
                # Count completion_tokens from usage if available
                usage = resp_json.get("usage", {})
                result.tokens_generated = usage.get("completion_tokens", 0)
                if result.tokens_generated == 0 and content:
                    result.tokens_generated = len(content.split())

            # TTFT ≈ time to first token from openai-compatible latency info
            latency_info = resp_json.get("latency", {})
            if latency_info:
                result.ttft_ms = latency_info.get("first_token_time_ms", None)

            result.e2e_ms = (end - start) * 1000

            # Estimate TTFT from prefill time if not provided
            if result.ttft_ms is None and result.tokens_generated > 0:
                result.ttft_ms = result.e2e_ms * 0.3

            # Check SLO: per-token latency should be <= slo_ms
            if result.tokens_generated > 0 and result.e2e_ms is not None:
                per_token_ms = result.e2e_ms / result.tokens_generated
                result.slo_met = per_token_ms <= slo_ms
            elif result.e2e_ms is not None:
                result.slo_met = result.e2e_ms <= slo_ms

        except Exception as e:
            result.error = str(e)

    return result


async def run_benchmark(
    base_url: str,
    model: str,
    num_prompts: int,
    request_rate: float,
    max_tokens: int = 100,
) -> dict[str, Any]:
    semaphore = asyncio.Semaphore(50)

    # Build tier stats collectors.
    tier_stats = {
        name: TierStats(name, cfg["slo_ms"], cfg["bin"])
        for name, cfg in SLO_TIERS.items()
    }

    tier_info = ", ".join(
        f"{n}({c['slo_ms']}ms, {c['weight']:.0%})"
        for n, c in SLO_TIERS.items()
    )
    print(f"Sending {num_prompts} requests at {request_rate} req/s...")
    print(f"  SLO tiers: {tier_info}")
    print(f"  Max tokens per request: {max_tokens}")
    print()

    wall_start = time.monotonic()
    tasks: list[asyncio.Task] = []

    for i in range(num_prompts):
        tier_name, tier_cfg = _pick_tier()
        task = asyncio.create_task(
            send_request(
                base_url, model, f"req-{i:04d}", tier_name, tier_cfg,
                max_tokens, semaphore,
            )
        )
        tasks.append(task)

        # Rate limiting.
        if request_rate > 0 and i < num_prompts - 1:
            interval = 1.0 / request_rate
            await asyncio.sleep(interval)

    # Collect results.
    results = await asyncio.gather(*tasks, return_exceptions=True)
    wall_end = time.monotonic()
    wall_time = wall_end - wall_start

    all_results: list[RequestResult] = []
    for r in results:
        if isinstance(r, Exception):
            print(f"  ERROR: {r}")
            continue
        all_results.append(r)
        tier_stats[r.tier].record(r)

    # Compute aggregate metrics.
    total_completed = sum(
        ts.total - ts.errors for ts in tier_stats.values()
    )
    total_tokens = sum(
        r.tokens_generated for r in all_results if r.error is None
    )
    throughput = total_tokens / wall_time if wall_time > 0 else 0

    overall_slo_met = sum(
        1 for r in all_results if r.slo_met is True
    )
    overall_slo_total = sum(
        1 for r in all_results if r.slo_met is not None and r.error is None
    )
    overall_attainment = (
        overall_slo_met / overall_slo_total if overall_slo_total > 0 else 0.0
    )

    report = {
        "config": {
            "base_url": base_url,
            "model": model,
            "num_prompts": num_prompts,
            "request_rate": request_rate,
            "max_tokens": max_tokens,
        },
        "summary": {
            "wall_time_s": round(wall_time, 2),
            "total_completed": total_completed,
            "total_errors": sum(ts.errors for ts in tier_stats.values()),
            "total_tokens": total_tokens,
            "throughput_tokens_per_s": round(throughput, 1),
            "overall_slo_attainment": round(overall_attainment, 4),
        },
        "tiers": {name: ts.summary() for name, ts in tier_stats.items()},
    }

    return report


def print_report(report: dict[str, Any]) -> None:
    print("=" * 72)
    print("  SLO Benchmark Results")
    print("=" * 72)

    cfg = report["config"]
    print(f"  Model:        {cfg['model']}")
    print(f"  URL:          {cfg['base_url']}")
    print(f"  Prompts:      {cfg['num_prompts']}")
    print(f"  Request rate: {cfg['request_rate']} req/s")
    print(f"  Max tokens:   {cfg['max_tokens']}")
    print()

    s = report["summary"]
    print(f"  Wall time:    {s['wall_time_s']:.2f}s")
    print(f"  Completed:    {s['total_completed']}/{cfg['num_prompts']}")
    print(f"  Errors:       {s['total_errors']}")
    print(f"  Throughput:   {s['throughput_tokens_per_s']:.1f} tokens/s")
    print(f"  SLO Attn:     {s['overall_slo_attainment']:.1%}")
    print()

    print("-" * 72)
    print(f"  {'Tier':<8} {'Bin':>3} {'SLO(ms)':>7} {'Total':>6} {'Errors':>6} "
          f"{'Attn':>6} {'TTFT p50':>9} {'TTFT p99':>9} {'E2E p50':>9} {'E2E p99':>9}")
    print("-" * 72)

    for name, ts in report["tiers"].items():
        ttft_p50 = f"{ts['ttft_p50_ms']:.1f}" if ts["ttft_p50_ms"] else "N/A"
        ttft_p99 = f"{ts['ttft_p99_ms']:.1f}" if ts["ttft_p99_ms"] else "N/A"
        e2e_p50 = f"{ts['e2e_p50_ms']:.1f}" if ts["e2e_p50_ms"] else "N/A"
        e2e_p99 = f"{ts['e2e_p99_ms']:.1f}" if ts["e2e_p99_ms"] else "N/A"
        attn = f"{ts['slo_attainment']:.1%}" if ts["total"] > ts["errors"] else "N/A"

        print(f"  {name:<8} {ts['bin']:>3} {ts['slo_ms']:>7.0f} "
              f"{ts['total']:>6} {ts['errors']:>6} {attn:>6} "
              f"{ttft_p50:>9} {ttft_p99:>9} {e2e_p50:>9} {e2e_p99:>9}")

    print("-" * 72)
    print()


def main():
    parser = argparse.ArgumentParser(
        description="SLO Benchmark Client for PolyServe P:D disaggregation"
    )
    parser.add_argument(
        "--base-url", type=str, required=True,
        help="Base URL for the API (e.g., http://localhost:10001/v1)",
    )
    parser.add_argument(
        "--model", type=str, required=True,
        help="Model name or path",
    )
    parser.add_argument(
        "--num-prompts", type=int, default=100,
        help="Number of prompts to send (default: 100)",
    )
    parser.add_argument(
        "--request-rate", type=float, default=5.0,
        help="Requests per second (default: 5)",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=100,
        help="Max tokens per request (default: 100)",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output JSON file path (default: none)",
    )
    args = parser.parse_args()

    report = asyncio.run(
        run_benchmark(
            base_url=args.base_url,
            model=args.model,
            num_prompts=args.num_prompts,
            request_rate=args.request_rate,
            max_tokens=args.max_tokens,
        )
    )

    print_report(report)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
