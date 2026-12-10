import numpy as np
from simulation import Simulation, build_nodes

T_CRIT = 2.365

def confidence_interval(values):
    """Function for calculating confidence intervals, as well as mean and half values"""
    values = np.array(values)
    n = len(values)
    mean = np.mean(values)
    # Calculate half. We use ddof = 1 to account for small sample
    half = T_CRIT * np.std(values, ddof = 1) / np.sqrt(n)
    return mean, half, mean - half, mean + half


def report_metric(name, values, unit=""):
    """Function for formatting"""
    mean, half, low, high = confidence_interval(values)
    print(f"{name}: {mean:.4f} ± {half:.4f} {unit}  (95% CI: [{low:.4f}, {high:.4f}])")

results = []
for seed in range(1,9):
    sim = Simulation(build_nodes(), np.random.default_rng(seed),
                 warmup=12_000, measure_time=48_000)
    sim.run()                       # run() takes no arguments now
    results.append(sim.get_results())