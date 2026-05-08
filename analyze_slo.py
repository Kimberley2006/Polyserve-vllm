#!/usr/bin/env python3
"""
SLO Analysis Tool for vLLM Benchmark Results (Dynamic P:D).

Handles:
  - ttfts: list[float]  in SECONDS (per-request)
  - itls:  list[list[float]] in SECONDS (per-token, per-request)
  - e2els: list[float] or missing (in SECONDS)
  - output_lens / input_lens: list[int]

Computes:
  - TTFT, TPOT, E2EL statistics (mean, median, P90, P99) in ms
  - Raw throughput
  - Effective throughput (only requests meeting SLO)
  - Overall SLO achievement rate
  - Per-tier SLO achievement rates

SLO Tiers:
  TTFT:  P1<300ms, P2<600ms, P3<1000ms, P4>=1000ms
  TPOT:  P1<30ms,  P2<50ms,  P3<100ms,  P4>=100ms
  E2EL:  Dynamic (base=3s + output_len * 100ms per token)
"""

import json
import sys
import os
import glob
from collections import defaultdict

import numpy as np


# ---- SLO Definitions (all in ms) ----
SLO_TIERS = {
    "ttft": {
        "excellent": 300,
        "good": 600,
        "acceptable": 1000,
    },
    "tpot": {
        "excellent": 30,
        "good": 50,
        "acceptable": 100,
    },
}

TIER_NAMES = ["excellent", "good", "acceptable", "poor"]


def classify_metric(value_ms: float, slo_tiers: dict) -> str:
    if value_ms < slo_tiers["excellent"]:
        return "excellent"
    elif value_ms < slo_tiers["good"]:
        return "good"
    elif value_ms < slo_tiers["acceptable"]:
        return "acceptable"
    else:
        return "poor"


def compute_e2el_slo_ms(output_len: int) -> dict:
    """E2EL SLO scales with expected output length."""
    base_ms = 3000
    per_token_budget_ms = 100
    e2el_slo_ms = base_ms + output_len * per_token_budget_ms
    return {
        "excellent": e2el_slo_ms * 0.3,
        "good": e2el_slo_ms * 0.5,
        "acceptable": e2el_slo_ms,
    }


def load_result(filepath: str) -> dict | None:
    try:
        with open(filepath) as f:
            data = json.load(f)
        if "ttfts" not in data:
            print(f"  [WARN] {os.path.basename(filepath)}: no ttfts field, skipping")
            return None
        return data
    except Exception as e:
        print(f"  [ERROR] loading {filepath}: {e}")
        return None


def analyze_single(data: dict) -> dict:
    """Analyze a single benchmark result file."""

    # ---- Extract raw data (in seconds) ----
    ttfts_s = np.array(data["ttfts"])                    # seconds
    itls_s = data.get("itls", [])                         # list[list[float]] seconds
    e2els_s = np.array(data["e2els"]) if "e2els" in data else None
    output_lens = np.array(data.get("output_lens", []), dtype=int)
    input_lens = np.array(data.get("input_lens", []), dtype=int)

    completed = data.get("completed", len(ttfts_s))
    failed = data.get("failed", 0)
    n_requests = len(ttfts_s)

    # ---- Compute per-request TPOT from ITLs ----
    # ITLs are per-token; TPOT per request = mean(itls for that request)
    tpots_ms = np.zeros(n_requests)
    for i in range(n_requests):
        if i < len(itls_s) and len(itls_s[i]) > 0:
            tpots_ms[i] = np.mean(itls_s[i]) * 1000  # s -> ms
        else:
            tpots_ms[i] = 0.0

    # ---- TTFT in ms ----
    ttfts_ms = ttfts_s * 1000

    # ---- E2EL in ms ----
    if e2els_s is not None and len(e2els_s) == n_requests:
        e2els_ms = e2els_s * 1000
    else:
        # Derive: E2EL = TTFT + sum(ITLs) for each request
        e2els_ms = np.zeros(n_requests)
        for i in range(n_requests):
            if i < len(itls_s) and len(itls_s[i]) > 0:
                e2els_ms[i] = ttfts_ms[i] + np.sum(itls_s[i]) * 1000
            else:
                e2els_ms[i] = ttfts_ms[i]

    # Default output_len for SLO
    default_output_len = int(output_lens.mean()) if len(output_lens) > 0 else 768

    # ---- Build config ----
    metadata = data.get("metadata", {})
    result = {
        "config": {
            "input_len": metadata.get("input_len", int(input_lens.mean()) if len(input_lens) > 0 else "N/A"),
            "output_len": metadata.get("output_len", int(output_lens.mean()) if len(output_lens) > 0 else "N/A"),
            "pd_ratio_approx": metadata.get("pd_ratio_approx", "N/A"),
            "request_rate": data.get("request_rate", metadata.get("request_rate", "N/A")),
            "range_ratio": metadata.get("range_ratio", metadata.get("range_ratio", 0.0)),
            "tp": data.get("tp", metadata.get("tp", "N/A")),
            "completed": completed,
            "failed": failed,
        },
        "ttft": {},
        "tpot": {},
        "e2el": {},
        "throughput": {},
        "slo": {},
    }

    # ---- Latency stats (all in ms) ----
    result["ttft"] = {
        "mean": float(np.mean(ttfts_ms)),
        "median": float(np.median(ttfts_ms)),
        "p90": float(np.percentile(ttfts_ms, 90)),
        "p99": float(np.percentile(ttfts_ms, 99)),
        "min": float(np.min(ttfts_ms)),
        "max": float(np.max(ttfts_ms)),
    }

    result["tpot"] = {
        "mean": float(np.mean(tpots_ms)),
        "median": float(np.median(tpots_ms)),
        "p90": float(np.percentile(tpots_ms, 90)),
        "p99": float(np.percentile(tpots_ms, 99)),
        "min": float(np.min(tpots_ms)),
        "max": float(np.max(tpots_ms)),
    }

    result["e2el"] = {
        "mean": float(np.mean(e2els_ms)),
        "median": float(np.median(e2els_ms)),
        "p90": float(np.percentile(e2els_ms, 90)),
        "p99": float(np.percentile(e2els_ms, 99)),
        "min": float(np.min(e2els_ms)),
        "max": float(np.max(e2els_ms)),
    }

    # ---- Raw throughput ----
    result["throughput"]["raw"] = {
        "request_per_s": data.get("request_throughput", 0),
        "output_tokens_per_s": data.get("output_throughput", 0),
        "total_tokens_per_s": data.get("total_token_throughput", 0),
    }

    # ---- Per-request SLO classification ----
    ttft_tiers = defaultdict(int)
    tpot_tiers = defaultdict(int)
    e2el_tiers = defaultdict(int)
    overall_tiers = defaultdict(int)

    slo_met_count = 0
    effective_output_tokens = 0

    for i in range(n_requests):
        ttft_v = ttfts_ms[i]
        tpot_v = tpots_ms[i]
        e2el_v = e2els_ms[i]
        olen = int(output_lens[i]) if i < len(output_lens) else default_output_len

        req_e2el_slo = compute_e2el_slo_ms(olen)

        ttft_tier = classify_metric(ttft_v, SLO_TIERS["ttft"])
        tpot_tier = classify_metric(tpot_v, SLO_TIERS["tpot"])
        e2el_tier = classify_metric(e2el_v, req_e2el_slo)

        ttft_tiers[ttft_tier] += 1
        tpot_tiers[tpot_tier] += 1
        e2el_tiers[e2el_tier] += 1

        # Overall = worst tier among three
        tier_rank = {"excellent": 0, "good": 1, "acceptable": 2, "poor": 3}
        worst = max(ttft_tier, tpot_tier, e2el_tier, key=lambda x: tier_rank[x])
        overall_tiers[worst] += 1

        # Meeting SLO = not "poor" on any metric
        if tier_rank[ttft_tier] < 3 and tier_rank[tpot_tier] < 3 and tier_rank[e2el_tier] < 3:
            slo_met_count += 1
            effective_output_tokens += olen

    result["slo"] = {
        "total_requests": n_requests,
        "slo_met_count": slo_met_count,
        "slo_achievement_rate": slo_met_count / n_requests if n_requests > 0 else 0,
        "ttft_tiers": {k: ttft_tiers.get(k, 0) for k in TIER_NAMES},
        "tpot_tiers": {k: tpot_tiers.get(k, 0) for k in TIER_NAMES},
        "e2el_tiers": {k: e2el_tiers.get(k, 0) for k in TIER_NAMES},
        "overall_tiers": {k: overall_tiers.get(k, 0) for k in TIER_NAMES},
        "ttft_tiers_pct": {k: ttft_tiers.get(k, 0) / n_requests * 100 for k in TIER_NAMES},
        "tpot_tiers_pct": {k: tpot_tiers.get(k, 0) / n_requests * 100 for k in TIER_NAMES},
        "e2el_tiers_pct": {k: e2el_tiers.get(k, 0) / n_requests * 100 for k in TIER_NAMES},
        "overall_tiers_pct": {k: overall_tiers.get(k, 0) / n_requests * 100 for k in TIER_NAMES},
    }

    # ---- Effective throughput ----
    duration_s = data.get("duration", 0)
    if duration_s > 0:
        result["throughput"]["effective"] = {
            "request_per_s": slo_met_count / duration_s,
            "output_tokens_per_s": effective_output_tokens / duration_s,
        }
    else:
        result["throughput"]["effective"] = {
            "request_per_s": 0,
            "output_tokens_per_s": 0,
        }

    return result


# ===================== Report Printing =====================

def print_header(title: str, width: int = 100):
    print()
    print("=" * width)
    print(f"  {title}")
    print("=" * width)


def print_section(title: str):
    print(f"\n  ---- {title} ----")


def fmt_ms(v: float) -> str:
    if v >= 10000:
        return f"{v/1000:>8.2f}s "
    return f"{v:>8.1f}ms"


def print_latency_table(results: list[dict]):
    print()
    hdr = f"  {'Config':<28} {'Metric':<6} {'Mean':>10} {'Median':>10} {'P90':>10} {'P99':>10} {'Min':>10} {'Max':>10}"
    print(hdr)
    print(f"  {'-'*28} {'-'*6} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")

    for r in results:
        cfg = r["config"]
        pd = cfg.get("pd_ratio_approx", "")
        label = f"in={cfg['input_len']},out={cfg['output_len']},r={cfg['request_rate']}"
        for metric_name in ["ttft", "tpot", "e2el"]:
            m = r.get(metric_name, {})
            if not m:
                continue
            print(f"  {label:<28} {metric_name.upper():<6} {fmt_ms(m['mean'])} {fmt_ms(m['median'])} {fmt_ms(m['p90'])} {fmt_ms(m['p99'])} {fmt_ms(m['min'])} {fmt_ms(m['max'])}")


def print_throughput_table(results: list[dict]):
    print()
    print(f"  {'Config':<28} {'Raw req/s':>10} {'Raw out/s':>12} {'Raw total/s':>12} {'Eff req/s':>10} {'Eff out/s':>12}")
    print(f"  {'-'*28} {'-'*10} {'-'*12} {'-'*12} {'-'*10} {'-'*12}")

    for r in results:
        cfg = r["config"]
        label = f"in={cfg['input_len']},out={cfg['output_len']},r={cfg['request_rate']}"
        raw = r["throughput"]["raw"]
        eff = r["throughput"]["effective"]
        print(f"  {label:<28} {raw['request_per_s']:>10.2f} {raw['output_tokens_per_s']:>12.1f} {raw['total_tokens_per_s']:>12.1f} {eff['request_per_s']:>10.2f} {eff['output_tokens_per_s']:>12.1f}")


def print_slo_table(results: list[dict]):
    print()
    print(f"  {'Config':<28} {'SLO达成率':>10} {'P1(优秀)':>10} {'P2(良好)':>10} {'P3(可接受)':>12} {'P4(不达标)':>12}")
    print(f"  {'-'*28} {'-'*10} {'-'*10} {'-'*10} {'-'*12} {'-'*12}")

    for r in results:
        cfg = r["config"]
        label = f"in={cfg['input_len']},out={cfg['output_len']},r={cfg['request_rate']}"
        slo = r["slo"]
        rate = slo["slo_achievement_rate"] * 100
        t = slo["overall_tiers_pct"]
        print(f"  {label:<28} {rate:>9.1f}% {t['excellent']:>9.1f}% {t['good']:>9.1f}% {t['acceptable']:>11.1f}% {t['poor']:>11.1f}%")

    # Per-metric breakdowns
    for metric_name, label_zh in [("ttft", "TTFT"), ("tpot", "TPOT"), ("e2el", "E2EL")]:
        print_section(f"{label_zh} SLO Tier Breakdown")
        print(f"  {'Config':<28} {'P1(优秀)':>10} {'P2(良好)':>10} {'P3(可接受)':>12} {'P4(不达标)':>12}")
        print(f"  {'-'*28} {'-'*10} {'-'*10} {'-'*12} {'-'*12}")
        for r in results:
            cfg = r["config"]
            label = f"in={cfg['input_len']},out={cfg['output_len']},r={cfg['request_rate']}"
            t = r["slo"][f"{metric_name}_tiers_pct"]
            print(f"  {label:<28} {t['excellent']:>9.1f}% {t['good']:>9.1f}% {t['acceptable']:>11.1f}% {t['poor']:>11.1f}%")


def print_slo_definitions():
    print_section("SLO Tier Definitions")
    print(f"  TTFT:  P1(优秀) < {SLO_TIERS['ttft']['excellent']}ms, P2(良好) < {SLO_TIERS['ttft']['good']}ms, "
          f"P3(可接受) < {SLO_TIERS['ttft']['acceptable']}ms, P4(不达标) >= {SLO_TIERS['ttft']['acceptable']}ms")
    print(f"  TPOT:  P1(优秀) < {SLO_TIERS['tpot']['excellent']}ms, P2(良好) < {SLO_TIERS['tpot']['good']}ms, "
          f"P3(可接受) < {SLO_TIERS['tpot']['acceptable']}ms, P4(不达标) >= {SLO_TIERS['tpot']['acceptable']}ms")
    print(f"  E2EL:  动态阈值 (base=3s + output_len * 100ms)")
    for olen in [128, 256, 512, 1024, 2048]:
        slo = compute_e2el_slo_ms(olen)
        print(f"         output={olen}: P1<{slo['excellent']/1000:.1f}s, P2<{slo['good']/1000:.1f}s, P3<{slo['acceptable']/1000:.1f}s")


def print_pd_ratio_summary(results: list[dict]):
    """Group results by P:D ratio for cross-comparison."""
    print_section("P:D Ratio Summary (grouped by approximate ratio)")
    ratio_groups = defaultdict(list)
    for r in results:
        pd = r["config"].get("pd_ratio_approx", "N/A")
        ratio_groups[pd].append(r)

    for pd_ratio in sorted(ratio_groups.keys()):
        group = ratio_groups[pd_ratio]
        print(f"\n  P:D ~ {pd_ratio}:")
        for r in group:
            cfg = r["config"]
            slo = r["slo"]
            t = r["tpot"]
            tt = r["ttft"]
            e = r["e2el"]
            print(f"    in={cfg['input_len']},out={cfg['output_len']},r={cfg['request_rate']}: "
                  f"TTFT_mean={tt['mean']:.1f}ms, TPOT_mean={t['mean']:.2f}ms, "
                  f"E2EL_mean={e['mean']/1000:.2f}s, SLO={slo['slo_achievement_rate']*100:.1f}%")


def print_policy_comparison(results: list[dict]):
    """Side-by-side comparison of scheduling policies (fcfs vs multi_slo)."""
    policy_groups = defaultdict(list)
    for r in results:
        # Detect policy from metadata/label
        meta = r["config"]
        # Check config for scheduling_policy field (from metadata)
        p = "unknown"
        for f in results:  # not used, placeholder
            break
        # We store policy in the result config from metadata
        # The label format is: {policy}_dynamic_pd-...
        # Or metadata has scheduling_policy
        p = meta.get("scheduling_policy", meta.get("request_rate", "unknown"))
        policy_groups[p].append(r)

    # Try to detect from file labels if metadata doesn't have it
    if len(policy_groups) <= 1:
        # Group by looking at first part of label (metadata)
        for r in results:
            meta = r.get("_raw_metadata", {})
            p = meta.get("scheduling_policy", "unknown")
            if p == "unknown":
                # Try to infer from result
                p = "default"
            if p not in policy_groups or r not in policy_groups[p]:
                policy_groups[p].append(r)

    if len(policy_groups) < 2:
        return  # No comparison needed

    print_header("5. Scheduling Policy Comparison (FCFS vs Multi-SLO)")

    # Match configs across policies
    policies = sorted(policy_groups.keys())
    print(f"\n  Policies compared: {', '.join(policies)}")

    # Build lookup: (input, output, rate) -> {policy: result}
    lookup = defaultdict(dict)
    for policy, group in policy_groups.items():
        for r in group:
            cfg = r["config"]
            key = (cfg["input_len"], cfg["output_len"], cfg["request_rate"])
            lookup[key][policy] = r

    print()
    print(f"  {'Config':<25} ", end="")
    for p in policies:
        print(f"  | {p:^20} ", end="")
    print()
    print(f"  {'-'*25}", end="")
    for p in policies:
        print(f"--+{'-'*22}", end="")
    print()

    # SLO achievement comparison
    print(f"\n  --- SLO Achievement Rate (%) ---")
    print(f"  {'Config':<25} ", end="")
    for p in policies:
        print(f"  | {'SLO%':>10} {'EffTPS':>10} ", end="")
    print()
    print(f"  {'-'*25}", end="")
    for p in policies:
        print(f"--+{'-'*22}", end="")
    print()

    for key in sorted(lookup.keys()):
        il, ol, rate = key
        label = f"in={il},out={ol},r={rate}"
        print(f"  {label:<25} ", end="")
        for p in policies:
            if p in lookup[key]:
                r = lookup[key][p]
                slo = r["slo"]["slo_achievement_rate"] * 100
                eff = r["throughput"]["effective"]["output_tokens_per_s"]
                print(f"  | {slo:>9.1f}% {eff:>9.1f}t/s ", end="")
            else:
                print(f"  | {'N/A':>10} {'N/A':>10} ", end="")
        print()

    # TTFT/TPOT comparison
    print(f"\n  --- Mean TTFT (ms) ---")
    print(f"  {'Config':<25} ", end="")
    for p in policies:
        print(f"  | {'TTFT':>10} {'TPOT':>10} ", end="")
    print()
    for key in sorted(lookup.keys()):
        il, ol, rate = key
        label = f"in={il},out={ol},r={rate}"
        print(f"  {label:<25} ", end="")
        for p in policies:
            if p in lookup[key]:
                r = lookup[key][p]
                print(f"  | {r['ttft']['mean']:>9.1f}ms {r['tpot']['mean']:>9.2f}ms ", end="")
            else:
                print(f"  | {'N/A':>10} {'N/A':>10} ", end="")
        print()


def main():
    if len(sys.argv) < 2:
        print("Usage: python analyze_slo.py <results_dir>")
        sys.exit(1)

    results_dir = sys.argv[1]
    if not os.path.isdir(results_dir):
        print(f"Error: {results_dir} is not a directory")
        sys.exit(1)

    json_files = sorted(glob.glob(os.path.join(results_dir, "*.json")))
    json_files = [f for f in json_files if "slo_analysis_report" not in f]
    if not json_files:
        print(f"No JSON files found in {results_dir}")
        sys.exit(1)

    print(f"Found {len(json_files)} result files")

    all_results = []
    for f in json_files:
        data = load_result(f)
        if data is None:
            continue
        print(f"  Processing: {os.path.basename(f)}")
        result = analyze_single(data)
        # Preserve raw metadata for policy comparison
        result["_raw_metadata"] = data.get("metadata", {})
        # Store scheduling_policy from metadata into config
        if "scheduling_policy" in data.get("metadata", {}):
            result["config"]["scheduling_policy"] = data["metadata"]["scheduling_policy"]
        all_results.append(result)

    if not all_results:
        print("No valid results to analyze!")
        sys.exit(1)

    # Detect if multi-policy comparison
    policies = set()
    for r in all_results:
        p = r["config"].get("scheduling_policy", r["_raw_metadata"].get("scheduling_policy", ""))
        if p:
            policies.add(p)
    has_comparison = len(policies) >= 2

    title = "Official vLLM Dynamic P:D + Multi-SLO Benchmark Report (Qwen3-30B-A3B)"
    if has_comparison:
        title = f"Official vLLM FCFS vs Multi-SLO Comparison (Qwen3-30B-A3B)"

    print_header(title)
    print(f"\n  Model: Qwen3-30B-A3B (MoE, 30B total / 3B active)")
    print(f"  Strategy: Dynamic P:D (varied input/output with random range)")
    if has_comparison:
        print(f"  Policies: {', '.join(sorted(policies))}")
    print(f"  Result files: {len(all_results)}")

    print_slo_definitions()
    print_header("1. Latency Metrics (TTFT / TPOT / E2EL)")
    print_latency_table(all_results)
    print_header("2. Throughput: Raw (原始) vs Effective (有效)")
    print_throughput_table(all_results)
    print_header("3. SLO Achievement Rates (SLO达成率)")
    print_slo_table(all_results)
    print_header("4. P:D Ratio Cross-Comparison")
    print_pd_ratio_summary(all_results)

    if has_comparison:
        print_policy_comparison(all_results)

    output_path = os.path.join(results_dir, "slo_analysis_report.json")
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n  Detailed analysis saved to: {output_path}")
    print("=" * 100)


if __name__ == "__main__":
    main()
