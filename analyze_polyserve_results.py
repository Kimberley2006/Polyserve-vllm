#!/usr/bin/env python3
"""
PolyServe-Style SLO Analysis for PD Disaggregated Benchmark Results.

Aligns with PolyServe (arXiv:2507.17769) evaluation metrics:
  - DSLO (deadline-based SLO) attainment per TPOT tier
  - TTFT / TPOT / E2EL latency breakdown
  - Raw throughput vs effective goodput
  - Per-tier SLO attainment rates

SLO Tiers (adapted for Qwen3-30B-A3B on A800):
  Tight:       TPOT <= 30ms   TTFT <= 500ms  (20% weight)
  Medium:      TPOT <= 60ms   TTFT <= 1000ms (30% weight)
  Loose:       TPOT <= 120ms  TTFT <= 2000ms (30% weight)
  Best-effort: TPOT <= 500ms  TTFT <= 5000ms (20% weight)
"""

import json
import sys
import os
import glob
import time
from collections import defaultdict
from dataclasses import dataclass

import numpy as np


# ---- SLO Definitions (PolyServe-aligned, adapted for A800) ----
# PolyServe uses TPOT tiers: 20ms, 30ms, 50ms, 100ms on H200
# We scale by ~1.5x for A800 → 30ms, 60ms, 120ms, 500ms
SLO_TIERS = {
    "tight": {
        "tpot_ms": 30.0,
        "ttft_ms": 500.0,
        "weight": 0.20,
        "label": "P1-Tight",
    },
    "medium": {
        "tpot_ms": 60.0,
        "ttft_ms": 1000.0,
        "weight": 0.30,
        "label": "P2-Medium",
    },
    "loose": {
        "tpot_ms": 120.0,
        "weight": 0.30,
        "ttft_ms": 2000.0,
        "label": "P3-Loose",
    },
    "best_effort": {
        "tpot_ms": 500.0,
        "ttft_ms": 5000.0,
        "weight": 0.20,
        "label": "P4-BestEffort",
    },
}

TIER_ORDER = ["tight", "medium", "loose", "best_effort"]


def classify_tpot(tpot_ms: float) -> str:
    """Classify a TPOT value into an SLO tier (tightest match)."""
    for tier in TIER_ORDER:
        if tpot_ms <= SLO_TIERS[tier]["tpot_ms"]:
            return tier
    return "violation"


def classify_ttft(ttft_ms: float) -> str:
    for tier in TIER_ORDER:
        if ttft_ms <= SLO_TIERS[tier]["ttft_ms"]:
            return tier
    return "violation"


def compute_dslo_met(ttft_ms: float, tpot_ms: float, tokens: int) -> bool:
    """Check DSLO: ith token must be produced by TTFT + i * TPOT budget.

    For the last token (token i), total time <= TTFT_budget + i * TPOT_budget.
    We check if the request meets the tightest tier it could belong to.
    """
    for tier in TIER_ORDER:
        budget_ttft = SLO_TIERS[tier]["tpot_ms"]
        budget_tpot = SLO_TIERS[tier]["tpot_ms"]
        deadline = budget_ttft + tokens * budget_tpot
        actual = ttft_ms + tokens * tpot_ms
        if actual <= deadline:
            return True, tier
    return False, "violation"


def load_result(filepath: str) -> dict | None:
    try:
        with open(filepath) as f:
            data = json.load(f)
        return data
    except Exception as e:
        print(f"  [WARN] Cannot load {filepath}: {e}")
        return None


def analyze_slo_client_result(data: dict) -> dict | None:
    """Analyze slo_bench_client.py results."""
    if "tiers" not in data:
        return None

    cfg = data.get("config", {})
    summary = data.get("summary", {})
    tiers = data.get("tiers", {})

    result = {
        "source": "slo_client",
        "config": cfg,
        "summary": {
            "wall_time_s": summary.get("wall_time_s", 0),
            "completed": summary.get("total_completed", 0),
            "errors": summary.get("total_errors", 0),
            "throughput_tokens_per_s": summary.get("throughput_tokens_per_s", 0),
            "overall_slo_attainment": summary.get("overall_slo_attainment", 0),
        },
        "tiers": {},
    }

    for tier_name, ts in tiers.items():
        result["tiers"][tier_name] = {
            "total": ts.get("total", 0),
            "completed": ts.get("completed", 0),
            "errors": ts.get("errors", 0),
            "slo_attainment": ts.get("slo_attainment", 0),
            "ttft_mean_ms": ts.get("ttft_mean_ms"),
            "ttft_p50_ms": ts.get("ttft_p50_ms"),
            "ttft_p99_ms": ts.get("ttft_p99_ms"),
            "e2e_mean_ms": ts.get("e2e_mean_ms"),
            "e2e_p50_ms": ts.get("e2e_p50_ms"),
            "e2e_p99_ms": ts.get("e2e_p99_ms"),
        }

    return result


def analyze_vllm_bench_result(data: dict) -> dict | None:
    """Analyze vllm bench serve results with detailed per-request metrics."""
    if "ttfts" not in data:
        return None

    ttfts_s = np.array(data["ttfts"])
    itls_s = data.get("itls", [])
    e2els_s = np.array(data["e2els"]) if "e2els" in data else None
    output_lens = np.array(data.get("output_lens", []), dtype=int)
    input_lens = np.array(data.get("input_lens", []), dtype=int)

    n = len(ttfts_s)
    completed = data.get("completed", n)
    failed = data.get("failed", 0)

    ttfts_ms = ttfts_s * 1000

    # Compute per-request TPOT from ITLs
    tpots_ms = np.zeros(n)
    for i in range(n):
        if i < len(itls_s) and len(itls_s[i]) > 0:
            tpots_ms[i] = np.mean(itls_s[i]) * 1000

    # Compute E2EL
    if e2els_s is not None and len(e2els_s) == n:
        e2els_ms = e2els_s * 1000
    else:
        e2els_ms = np.zeros(n)
        for i in range(n):
            if i < len(itls_s) and len(itls_s[i]) > 0:
                e2els_ms[i] = ttfts_ms[i] + np.sum(itls_s[i]) * 1000
            else:
                e2els_ms[i] = ttfts_ms[i]

    metadata = data.get("metadata", {})
    result = {
        "source": "vllm_bench",
        "config": {
            "input_len": metadata.get("input_len", int(input_lens.mean()) if len(input_lens) > 0 else "N/A"),
            "output_len": metadata.get("output_len", int(output_lens.mean()) if len(output_lens) > 0 else "N/A"),
            "request_rate": data.get("request_rate", metadata.get("request_rate", "N/A")),
            "pd_ratio": metadata.get("pd_ratio", "N/A"),
            "scheduling_policy": metadata.get("scheduling_policy", "N/A"),
            "completed": completed,
            "failed": failed,
        },
        "latency": {
            "ttft": {
                "mean": float(np.mean(ttfts_ms)),
                "median": float(np.median(ttfts_ms)),
                "p90": float(np.percentile(ttfts_ms, 90)),
                "p99": float(np.percentile(ttfts_ms, 99)),
            },
            "tpot": {
                "mean": float(np.mean(tpots_ms)),
                "median": float(np.median(tpots_ms)),
                "p90": float(np.percentile(tpots_ms, 90)),
                "p99": float(np.percentile(tpots_ms, 99)),
            },
            "e2el": {
                "mean": float(np.mean(e2els_ms)),
                "median": float(np.median(e2els_ms)),
                "p90": float(np.percentile(e2els_ms, 90)),
                "p99": float(np.percentile(e2els_ms, 99)),
            },
        },
        "throughput": {
            "request_per_s": data.get("request_throughput", 0),
            "output_tokens_per_s": data.get("output_throughput", 0),
            "total_tokens_per_s": data.get("total_token_throughput", 0),
        },
        "slo": {},
    }

    # ---- Per-request SLO classification ----
    tier_counts = defaultdict(lambda: {"total": 0, "ttft_met": 0, "tpot_met": 0, "dslo_met": 0})
    overall_dslo_met = 0

    for i in range(n):
        tpot_v = tpots_ms[i]
        ttft_v = ttfts_ms[i]
        olen = int(output_lens[i]) if i < len(output_lens) else 512

        # TPOT tier
        tpot_tier = classify_tpot(tpot_v)
        tier_counts[tpot_tier]["total"] += 1

        # TTFT check
        if ttft_v <= 1000:
            tier_counts[tpot_tier]["ttft_met"] += 1

        # TPOT check against its tier
        if tpot_v <= SLO_TIERS.get(tpot_tier, SLO_TIERS["best_effort"])["tpot_ms"]:
            tier_counts[tpot_tier]["tpot_met"] += 1

        # DSLO check
        for tier in TIER_ORDER:
            budget = SLO_TIERS[tier]
            deadline = budget["ttft_ms"] + olen * budget["tpot_ms"]
            actual = ttft_v + olen * tpot_v
            if actual <= deadline:
                tier_counts[tpot_tier]["dslo_met"] += 1
                overall_dslo_met += 1
                break

    for tier in TIER_ORDER + ["violation"]:
        tc = tier_counts[tier]
        total = tc["total"]
        result["slo"][tier] = {
            "total": total,
            "ttft_met": tc["ttft_met"],
            "tpot_met": tc["tpot_met"],
            "dslo_met": tc["dslo_met"],
            "ttft_rate": tc["ttft_met"] / total if total > 0 else 0,
            "tpot_rate": tc["tpot_met"] / total if total > 0 else 0,
            "dslo_rate": tc["dslo_met"] / total if total > 0 else 0,
        }

    result["slo"]["overall_dslo_attainment"] = overall_dslo_met / n if n > 0 else 0

    # Effective goodput (only tokens from DSLO-met requests)
    effective_tokens = 0
    for i in range(n):
        tpot_v = tpots_ms[i]
        ttft_v = ttfts_ms[i]
        olen = int(output_lens[i]) if i < len(output_lens) else 512
        for tier in TIER_ORDER:
            budget = SLO_TIERS[tier]
            deadline = budget["ttft_ms"] + olen * budget["tpot_ms"]
            actual = ttft_v + olen * tpot_v
            if actual <= deadline:
                effective_tokens += olen
                break

    duration = data.get("duration", 0)
    result["throughput"]["effective_output_tokens_per_s"] = effective_tokens / duration if duration > 0 else 0
    result["throughput"]["effective_request_per_s"] = overall_dslo_met / duration if duration > 0 else 0

    return result


def fmt_ms(v: float) -> str:
    if v is None:
        return "      N/A"
    if v >= 10000:
        return f"{v/1000:>8.2f}s"
    return f"{v:>8.1f}ms"


def print_header(title: str, width: int = 100):
    print()
    print("=" * width)
    print(f"  {title}")
    print("=" * width)


def print_slo_definitions():
    print_header("SLO Tier Definitions (PolyServe-aligned, Qwen3-30B-A3B on A800)")
    print()
    print(f"  {'Tier':<15} {'TPOT':>10} {'TTFT':>10} {'Weight':>8}")
    print(f"  {'-'*45}")
    for tier in TIER_ORDER:
        cfg = SLO_TIERS[tier]
        print(f"  {cfg['label']:<15} {cfg['tpot_ms']:>8.0f}ms {cfg['ttft_ms']:>8.0f}ms {cfg['weight']:>7.0%}")
    print()
    print("  DSLO: ith token must arrive by TTFT_budget + i * TPOT_budget")
    print("  PolyServe reference (H200): TPOT tiers = 20ms, 30ms, 50ms, 100ms")
    print("  Our adaptation (A800): TPOT tiers = 30ms, 60ms, 120ms, 500ms (~1.5x)")


def print_slo_client_results(results: list[dict]):
    print_header("SLO Client Benchmark Results (PolyServe-style Multi-SLO)")
    print()

    for r in results:
        cfg = r["config"]
        sm = r["summary"]
        print(f"  Rate: {cfg.get('request_rate', 'N/A')} req/s | "
              f"Completed: {sm['completed']}/{cfg.get('num_prompts', '?')} | "
              f"Errors: {sm['errors']}")
        print(f"  Throughput: {sm['throughput_tokens_per_s']:.1f} tok/s | "
              f"SLO Attainment: {sm['overall_slo_attainment']:.1%}")
        print()
        print(f"  {'Tier':<10} {'SLO(ms)':>8} {'Count':>6} {'Errors':>6} {'Attn':>8} "
              f"{'TTFT p50':>10} {'TTFT p99':>10} {'E2E p50':>10} {'E2E p99':>10}")
        print(f"  {'-'*80}")

        for tier_name, ts in r.get("tiers", {}).items():
            ttft_p50 = f"{ts['ttft_p50_ms']:.1f}" if ts.get("ttft_p50_ms") else "N/A"
            ttft_p99 = f"{ts['ttft_p99_ms']:.1f}" if ts.get("ttft_p99_ms") else "N/A"
            e2e_p50 = f"{ts['e2e_p50_ms']:.1f}" if ts.get("e2e_p50_ms") else "N/A"
            e2e_p99 = f"{ts['e2e_p99_ms']:.1f}" if ts.get("e2e_p99_ms") else "N/A"
            attn = f"{ts['slo_attainment']:.1%}" if ts.get("total", 0) > ts.get("errors", 0) else "N/A"
            slo_ms = SLO_TIERS.get(tier_name, {}).get("tpot_ms", 0)

            print(f"  {tier_name:<10} {slo_ms:>7.0f}ms {ts.get('total', 0):>6} "
                  f"{ts.get('errors', 0):>6} {attn:>8} "
                  f"{ttft_p50:>10} {ttft_p99:>10} {e2e_p50:>10} {e2e_p99:>10}")
        print()


def print_vllm_bench_results(results: list[dict]):
    print_header("vLLM Bench Serve Results (Detailed Latency + DSLO Analysis)")

    # Latency table
    print()
    print(f"  {'Config':<30} {'TTFT med':>10} {'TTFT p99':>10} "
          f"{'TPOT med':>10} {'TPOT p99':>10} {'E2E med':>10} {'E2E p99':>10}")
    print(f"  {'-'*30} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")

    for r in results:
        cfg = r["config"]
        lat = r["latency"]
        label = f"in={cfg['input_len']},out={cfg['output_len']},r={cfg['request_rate']}"
        print(f"  {label:<30} "
              f"{fmt_ms(lat['ttft']['median'])} {fmt_ms(lat['ttft']['p99'])} "
              f"{fmt_ms(lat['tpot']['median'])} {fmt_ms(lat['tpot']['p99'])} "
              f"{fmt_ms(lat['e2el']['median'])} {fmt_ms(lat['e2el']['p99'])}")

    # Throughput table
    print()
    print_header("Throughput: Raw vs Effective Goodput")
    print()
    print(f"  {'Config':<30} {'Raw req/s':>10} {'Raw tok/s':>12} "
          f"{'Eff req/s':>10} {'Eff tok/s':>12} {'DSLO%':>8}")
    print(f"  {'-'*30} {'-'*10} {'-'*12} {'-'*10} {'-'*12} {'-'*8}")

    for r in results:
        cfg = r["config"]
        tp = r["throughput"]
        slo = r.get("slo", {})
        dslo = slo.get("overall_dslo_attainment", 0)
        label = f"in={cfg['input_len']},out={cfg['output_len']},r={cfg['request_rate']}"
        print(f"  {label:<30} "
              f"{tp['request_per_s']:>10.2f} {tp['output_tokens_per_s']:>12.1f} "
              f"{tp.get('effective_request_per_s', 0):>10.2f} "
              f"{tp.get('effective_output_tokens_per_s', 0):>12.1f} "
              f"{dslo:>7.1%}")

    # DSLO breakdown table
    print()
    print_header("DSLO Attainment Breakdown by TPOT Tier")
    print()
    print(f"  {'Config':<30}", end="")
    for tier in TIER_ORDER:
        print(f" {SLO_TIERS[tier]['label']:>12}", end="")
    print(f" {'Violation':>10} {'Overall':>10}")
    print(f"  {'-'*30}", end="")
    for _ in TIER_ORDER:
        print(f" {'-'*12}", end="")
    print(f" {'-'*10} {'-'*10}")

    for r in results:
        cfg = r["config"]
        label = f"in={cfg['input_len']},out={cfg['output_len']},r={cfg['request_rate']}"
        slo = r.get("slo", {})
        print(f"  {label:<30}", end="")
        for tier in TIER_ORDER:
            ts = slo.get(tier, {})
            rate = ts.get("dslo_rate", 0)
            total = ts.get("total", 0)
            print(f" {rate:>11.1%}", end="")
        viol = slo.get("violation", {})
        print(f" {viol.get('total', 0):>10}", end="")
        print(f" {slo.get('overall_dslo_attainment', 0):>9.1%}")


def print_polyserve_comparison(results: list[dict]):
    """Print comparison context against PolyServe paper targets."""
    print_header("Comparison with PolyServe Paper Targets")
    print()
    print("  PolyServe (arXiv:2507.17769) key results:")
    print("    - Model: LLaMA3.1-8B on H200, 20 instances")
    print("    - DSLO attainment: 90%+ at optimal throughput")
    print("    - Goodput gain: 1.23x over best baseline (PD disaggregation)")
    print("    - Achieves 92.5% of optimal goodput")
    print()
    print("  Our setup:")
    print("    - Model: Qwen3-30B-A3B (MoE, 30B total/3B active) on A800-80GB")
    print("    - 1 Prefill + 3 Decode instances (P:D = 1:3)")
    print("    - SLO tiers scaled ~1.5x for A800 vs H200")
    print()

    # Aggregate metrics across all vllm_bench results
    dslo_values = []
    throughput_values = []
    for r in results:
        if r["source"] == "vllm_bench":
            slo = r.get("slo", {})
            dslo = slo.get("overall_dslo_attainment", 0)
            tp = r["throughput"]["output_tokens_per_s"]
            dslo_values.append(dslo)
            throughput_values.append(tp)

    if dslo_values:
        avg_dslo = np.mean(dslo_values)
        max_dslo = np.max(dslo_values)
        avg_tp = np.mean(throughput_values)
        max_tp = np.max(throughput_values)

        print(f"  Our Results Summary:")
        print(f"    Average DSLO attainment: {avg_dslo:.1%}")
        print(f"    Best DSLO attainment:    {max_dslo:.1%}")
        print(f"    Average throughput:      {avg_tp:.1f} tok/s")
        print(f"    Best throughput:         {max_tp:.1f} tok/s")
        print()

        if avg_dslo >= 0.90:
            print("  ✓ DSLO attainment target MET (>=90%)")
        elif avg_dslo >= 0.80:
            print("  ~ DSLO attainment CLOSE to target (80-90%)")
        else:
            print("  ✗ DSLO attainment BELOW target (<80%)")
            print("    Recommendations:")
            print("    - Increase MAX_NUM_SEQS for higher batching")
            print("    - Adjust SLO tiers to match hardware capability")
            print("    - Tune max_num_batched_tokens")


def main():
    if len(sys.argv) < 2:
        print("Usage: python analyze_polyserve_results.py <results_dir>")
        sys.exit(1)

    results_dir = sys.argv[1]
    if not os.path.isdir(results_dir):
        print(f"Error: {results_dir} is not a directory")
        sys.exit(1)

    json_files = sorted(glob.glob(os.path.join(results_dir, "*.json")))
    json_files = [f for f in json_files if "polyserve_analysis_report" not in f]

    if not json_files:
        print(f"No JSON files found in {results_dir}")
        sys.exit(1)

    print(f"Found {len(json_files)} result files")

    slo_client_results = []
    vllm_bench_results = []

    for f in json_files:
        data = load_result(f)
        if data is None:
            continue
        print(f"  Processing: {os.path.basename(f)}")

        if "tiers" in data:
            result = analyze_slo_client_result(data)
            if result:
                slo_client_results.append(result)
        elif "ttfts" in data:
            result = analyze_vllm_bench_result(data)
            if result:
                vllm_bench_results.append(result)

    if not slo_client_results and not vllm_bench_results:
        print("No valid results to analyze!")
        sys.exit(1)

    title = "PolyServe PD Disaggregation Benchmark — Qwen3-30B-A3B"
    print_header(title)
    print(f"\n  Model: Qwen3-30B-A3B (MoE, 30B total / 3B active)")
    print(f"  Architecture: Prefill-Decode Disaggregation (1P:3D)")
    print(f"  Connector: P2pNcclConnector")
    print(f"  Result files: {len(slo_client_results)} SLO client + {len(vllm_bench_results)} vLLM bench")

    print_slo_definitions()

    if slo_client_results:
        print_slo_client_results(slo_client_results)

    if vllm_bench_results:
        print_vllm_bench_results(vllm_bench_results)

    all_results = slo_client_results + vllm_bench_results
    print_polyserve_comparison(all_results)

    # Save analysis report
    output_path = os.path.join(results_dir, "polyserve_analysis_report.json")
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": "Qwen3-30B-A3B",
        "architecture": "PD disaggregation (1P:3D)",
        "slo_tiers": SLO_TIERS,
        "slo_client_results": slo_client_results,
        "vllm_bench_results": vllm_bench_results,
    }
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  Detailed analysis saved to: {output_path}")
    print("=" * 100)


if __name__ == "__main__":
    main()
