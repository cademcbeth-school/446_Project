"""
analysis.py
-----------
Statistical analysis and capacity planning driver for the CSC 446
Multi-Tier Edge-to-Cloud Packet Processing Network DES.

Author(s): [Add Team Member Name(s)]
"""

import numpy as np
import matplotlib.pyplot as plt
from simulation import Simulation, build_nodes

# ==============================================================================
# 1. Constants & Experimental Scenarios
# ==============================================================================
N_REPS = 8
WARMUP_MS = 12_000
MEASURE_TIME_MS = 48_000

T_CRIT = 2.3646  # 95% CI t-value for N = 8 replications (df = 7)
T_BONF = 3.1276  # Bonferroni t-value for C = 3 comparisons, alpha_E = 0.05, df = 7

NODE_NAMES = [
    "Ingress",
    "DPI",
    "LoadBal",
    "ClusterA",
    "ClusterB",
    "Quarantine",
    "Database",
]

SCENARIOS = {
    "Proposed (+1 Ing, +1 Q)": {"Ingress": 1, "Quarantine": 1},
    "Alt 1 (+2 Ingress)":      {"Ingress": 2},
    "Alt 2 (+1 Ing, +1 ClB)":  {"Ingress": 1, "ClusterB": 1},
    "Alt 3 (+1 Ing, +1 DPI)":  {"Ingress": 1, "DPI": 1},
}


# ==============================================================================
# 2. Statistical Helpers
# ==============================================================================
def confidence_interval(values):
    """Calculate mean, 95% CI half-width, lower bound, and upper bound (df = N - 1)."""
    arr = np.array(values, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr))
    half = float(T_CRIT * np.std(arr, ddof=1) / np.sqrt(n))
    return mean, half, mean - half, mean + half


def report_metric(name, values, unit=""):
    """Print a single metric formatted with its 95% Confidence Interval."""
    mean, half, low, high = confidence_interval(values)
    suffix = f" {unit}" if unit else ""
    print(f"{name:<28} {mean:.4f} ± {half:.4f}{suffix}  (95% CI: [{low:.4f}, {high:.4f}])")


def print_per_run_table(scenario_name, results):
    """Print individual replication outputs (Seeds 1..N) for the report."""
    print(f"\n--- Per-Run Results: {scenario_name} ---")
    print(
        f"{'Seed':<6} {'Throughput':>11} {'Mean Lat':>10} {'P99 Lat':>10} "
        f"{'Avg Util':>10} {'N3 Lq':>8} {'Blk Prob':>10}"
    )
    for seed, r in enumerate(results, start=1):
        print(
            f"{seed:<6} {r['throughput']:>11.4f} {r['mean_latency']:>10.2f} "
            f"{r['p99_latency']:>10.2f} {r['avg_util']:>10.4f} "
            f"{r['lq_node3']:>8.4f} {r['block_prob_node3']:>10.4f}"
        )


def paired_t_comparison(proposed_vals, alt_vals, label):
    """CRN paired t-test: D_r = Y_{r, Proposed} - Y_{r, Alt} (df = N - 1 = 7)."""
    d = np.array(proposed_vals, dtype=float) - np.array(alt_vals, dtype=float)
    n = len(d)
    d_bar = float(np.mean(d))
    se = float(np.std(d, ddof=1) / np.sqrt(n))
    t_stat = d_bar / se

    h95 = T_CRIT * se
    h_bonf = T_BONF * se
    sig = "SIGNIFICANT" if (d_bar + h_bonf < 0 or d_bar - h_bonf > 0) else "NOT SIG"

    print(
        f"Proposed vs {label:<22} | "
        f"D_bar = {d_bar:+6.2f} ms, SE = {se:.2f}, t = {t_stat:+6.2f} | "
        f"95% CI: [{d_bar - h95:.2f}, {d_bar + h95:.2f}] | "
        f"Bonf CI: [{d_bar - h_bonf:.2f}, {d_bar + h_bonf:.2f}] ({sig})"
    )


# ==============================================================================
# 3. Replication Runners (CRN-Enabled via Integer Seeds 1..8)
# ==============================================================================
def run_scenario(extra_cores=None, n_reps=N_REPS, warmup=WARMUP_MS, measure_time=MEASURE_TIME_MS):
    """Run N independent replications using integer seeds 1..N for synchronized CRN streams."""
    results = []
    for seed in range(1, n_reps + 1):
        sim = Simulation(
            build_nodes(extra_cores),
            seed,
            warmup=warmup,
            measure_time=measure_time,
        )
        sim.run()
        results.append(sim.get_results())
    return results


def run_baseline(n_reps=N_REPS, warmup=WARMUP_MS, measure_time=MEASURE_TIME_MS):
    """Run baseline configuration (no extra cores) across seeds 1..N."""
    return run_scenario(extra_cores=None, n_reps=n_reps, warmup=warmup, measure_time=measure_time)


# ==============================================================================
# 4. Main Execution: Part 2 Baseline & Part 3 Capacity Planning
# ==============================================================================
if __name__ == "__main__":
    # --- PART 2: BASELINE ---
    baseline_results = run_baseline()
    print_per_run_table("Baseline", baseline_results)

    print("\n=== BASELINE METRICS (N=8, 95% CI) ===")
    report_metric("1. Throughput",           [r["throughput"] for r in baseline_results],       "pkts/ms")
    report_metric("2a. Mean E2E Latency",    [r["mean_latency"] for r in baseline_results],     "ms")
    report_metric("2b. P99 E2E Latency",     [r["p99_latency"] for r in baseline_results],      "ms")
    report_metric("3. Avg Node Utilization", [r["avg_util"] for r in baseline_results])
    report_metric("4a. Node 3 Avg Lq",       [r["lq_node3"] for r in baseline_results],         "pkts")
    report_metric("4b. Node 3 Block Prob",   [r["block_prob_node3"] for r in baseline_results])

    print("\n=== PER-NODE UTILIZATION (95% CI) ===")
    for i, name in enumerate(NODE_NAMES):
        report_metric(f"  {name}", [r["node_util"][i] for r in baseline_results])

    print("\n=== 5. LITTLE'S LAW VERIFICATION (L vs. lam*W, 95% CI) ===")
    print(f"{'Node':<12} {'L (95% CI)':<26} {'lam*W (95% CI)':<26} {'% Diff':>8}")
    for i, name in enumerate(NODE_NAMES):
        L_m, L_h, _, _ = confidence_interval([r["little_L"][i] for r in baseline_results])
        lw_m, lw_h, _, _ = confidence_interval([r["little_lamW"][i] for r in baseline_results])
        pct = 100.0 * (L_m - lw_m) / L_m if L_m > 0 else 0.0
        print(f"{name:<12} {L_m:.4f} ± {L_h:.4f}          {lw_m:.4f} ± {lw_h:.4f}          {pct:>7.2f}%")

    # --- PART 3: CAPACITY PLANNING (+2 CORES, CRN) ---
    print("\n=== PART 3: CAPACITY PLANNING (+2 CORES, CRN, P99 LATENCY) ===")
    p99_map = {"Baseline": [r["p99_latency"] for r in baseline_results]}
    report_metric("Baseline", p99_map["Baseline"], "ms")

    for name, extra in SCENARIOS.items():
        scen_res = run_scenario(extra)
        print_per_run_table(name, scen_res)
        p99_map[name] = [r["p99_latency"] for r in scen_res]
        report_metric(name, p99_map[name], "ms")

    print("\n=== PER-RUN P99 LATENCY ACROSS ALL SCENARIOS (ms) ===")
    cols = list(p99_map.keys())
    print(f"{'Seed':<6}" + "".join(f"{c:>25}" for c in cols))
    for i in range(N_REPS):
        print(f"{i + 1:<6}" + "".join(f"{p99_map[c][i]:>25.2f}" for c in cols))

    print("\n=== CRN PAIRED t-TESTS (Proposed - Alternative, df=7) ===")
    prop_p99 = p99_map["Proposed (+1 Ing, +1 Q)"]
    for alt_name in ["Alt 1 (+2 Ingress)", "Alt 2 (+1 Ing, +1 ClB)", "Alt 3 (+1 Ing, +1 DPI)"]:
        paired_t_comparison(prop_p99, p99_map[alt_name], alt_name)

    # Save P99 comparison boxplot
    plt.figure(figsize=(9, 4.5))
    plt.boxplot(list(p99_map.values()), tick_labels=list(p99_map.keys()))
    plt.ylabel("99th Percentile E2E Latency (ms)")
    plt.title("Part 3 Capacity Planning: P99 Latency Across +2 Core Allocations (CRN, N=8)")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig("part3_p99_comparison.png", dpi=300)
    plt.close()
    print("\nSaved part3_p99_comparison.png")
