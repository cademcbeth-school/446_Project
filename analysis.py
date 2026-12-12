import numpy as np
import matplotlib.pyplot as plt
from simulation import Simulation, build_nodes

# 1. CONSTANTS (top of file)
T_CRIT = 2.3646  # 95% CI t-value for N = 8 replications (df = 7)
T_BONF = 3.1276  # Bonferroni t-value for C = 3 comparisons, alpha_E = 0.05, df = 7
NODE_NAMES = ["Ingress", "DPI", "LoadBal", "ClusterA", "ClusterB", "Quarantine", "Database"]

SCENARIOS = {
    "Proposed (+1 Ing, +1 Q)": {"Ingress": 1, "Quarantine": 1},
    "Alt 1 (+2 Ingress)":      {"Ingress": 2},
    "Alt 2 (+1 Ing, +1 ClB)":  {"Ingress": 1, "ClusterB": 1},
    "Alt 3 (+1 Ing, +1 DPI)":  {"Ingress": 1, "DPI": 1},
}

# 2. EXISTING HELPERS
def confidence_interval(values):
    """Calculate mean, 95% CI half-width, lower bound, and upper bound. Author: Cade"""
    values = np.array(values, dtype=float)
    n = len(values)
    mean = np.mean(values)
    half = T_CRIT * np.std(values, ddof=1) / np.sqrt(n)
    return mean, half, mean - half, mean + half

def report_metric(name, values, unit=""):
    """Takes values from confidence_interval and formats for clean Confidence Interval stats. Author: Cade"""
    mean, half, low, high = confidence_interval(values)
    suffix = f" {unit}" if unit else ""
    print(f"{name:<28} {mean:.4f} ± {half:.4f}{suffix}  (95% CI: [{low:.4f}, {high:.4f}])")

def print_per_run(title, results):
    """Gathers and prints statistics for individual runs. Author: Cade"""
    print(f"\n=== PER-RUN: {title} ===")
    print(f"{'Seed':<6} {'Thru':>8} {'MeanLat':>9} {'P99':>8} {'AvgUtil':>9} {'Lq3':>8} {'BlockP':>8}")
    for seed, r in enumerate(results, start=1):
        print(f"{seed:<6} {r['throughput']:>8.4f} {r['mean_latency']:>9.2f} "
              f"{r['p99_latency']:>8.2f} {r['avg_util']:>9.4f} "
              f"{r['lq_node3']:>8.4f} {r['block_prob_node3']:>8.4f}")

def run_baseline(n_reps=8, warmup=12_000, measure_time=48_000):
    """Run N=8 replications of baseline test (no extra cores). Author: Owen"""
    results = []
    for seed in range(1, n_reps + 1):
        # Pass integer `seed` (not np.random.default_rng(seed)) to enable CRN streams
        sim = Simulation(build_nodes(), seed, warmup=warmup, measure_time=measure_time)
        sim.run()
        results.append(sim.get_results())
    return results

# 3. NEW PART 3 HELPERS (right after run_baseline)
def run_scenario(extra_cores, n_reps=8, warmup=12_000, measure_time=48_000):
    """Run N=8 replications using integer seeds 1..8 so all scenarios share CRN streams. Author: Owen"""
    results = []
    for seed in range(1, n_reps + 1):
        sim = Simulation(build_nodes(extra_cores), seed, warmup=warmup, measure_time=measure_time)
        sim.run()
        results.append(sim.get_results())
    return results

def paired_t_comparison(proposed_vals, alt_vals, label):
    """CRN paired t-test: D_r = Y_{r, Proposed} - Y_{r, Alt} (df = N - 1 = 7). Author: Owen"""
    d = np.array(proposed_vals) - np.array(alt_vals)
    n = len(d)
    d_bar = np.mean(d)
    se = np.std(d, ddof=1) / np.sqrt(n)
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

# 4. MAIN RUNNER (Part 2 baseline + Part 3 appended at bottom)
if __name__ == "__main__":
    results = run_baseline()

    print_per_run("Baseline", results)
    print("\n")

    print("=== BASELINE METRICS (N=8, 95% CI) ===")
    report_metric("1. Throughput",           [r["throughput"] for r in results],       "pkts/ms")
    report_metric("2a. Mean E2E Latency",    [r["mean_latency"] for r in results],     "ms")
    report_metric("2b. P99 E2E Latency",     [r["p99_latency"] for r in results],      "ms")
    report_metric("3. Avg Node Utilization", [r["avg_util"] for r in results])
    report_metric("4a. Node 3 Avg Lq",       [r["lq_node3"] for r in results],         "pkts")
    report_metric("4b. Node 3 Block Prob",   [r["block_prob_node3"] for r in results])

    print("\n=== PER-NODE UTILIZATION (95% CI) ===")
    for i, name in enumerate(NODE_NAMES):
        report_metric(f"  {name}", [r["node_util"][i] for r in results])

    print("\n=== 5. LITTLE'S LAW VERIFICATION (L vs. lam*W, 95% CI) ===") # Author: Owen
    print(f"{'Node':<12} {'L (95% CI)':<26} {'lam*W (95% CI)':<26} {'% Diff':>8}")
    for i, name in enumerate(NODE_NAMES):
        L_m, L_h, _, _ = confidence_interval([r["little_L"][i] for r in results])
        lw_m, lw_h, _, _ = confidence_interval([r["little_lamW"][i] for r in results])
        pct = 100.0 * (L_m - lw_m) / L_m if L_m > 0 else 0.0
        print(f"{name:<12} {L_m:.4f} ± {L_h:.4f}          {lw_m:.4f} ± {lw_h:.4f}          {pct:>7.2f}%")

    # --- PART 3 STARTS HERE ---
    # Author: Owen
    print("\n=== PART 3: CAPACITY PLANNING (+2 CORES, CRN, P99 LATENCY) ===")
    p99_map = {"Baseline": [r["p99_latency"] for r in results]}
    report_metric("Baseline", p99_map["Baseline"], "ms")

    for name, extra in SCENARIOS.items():
        scen_res = run_scenario(extra)
        p99_map[name] = [r["p99_latency"] for r in scen_res]
        report_metric(name, p99_map[name], "ms")

    print("\n=== CRN PAIRED t-TESTS (Proposed - Alternative, df=7) ===")
    prop_p99 = p99_map["Proposed (+1 Ing, +1 Q)"]
    for alt_name in ["Alt 1 (+2 Ingress)", "Alt 2 (+1 Ing, +1 ClB)", "Alt 3 (+1 Ing, +1 DPI)"]:
        paired_t_comparison(prop_p99, p99_map[alt_name], alt_name)

    # Produces boxplot comparison for Pt. 3. Author Owen
    plt.figure(figsize=(9, 4.5))
    plt.boxplot(list(p99_map.values()), tick_labels=list(p99_map.keys()))
    plt.ylabel("99th Percentile E2E Latency (ms)")
    plt.title("Part 3 Capacity Planning: P99 Latency Across +2 Core Allocations (CRN, N=8)")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig("part3_p99_comparison.png", dpi=300)
    plt.close()
    print("\nSaved part3_p99_comparison.png")
