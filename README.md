# Performance Modeling and Bottleneck Optimization of a Distributed Cloud Edge-to-Core Network Pipeline

Discrete event-driven simulation (DES) of a network of queues representing a packet-processing network. The simulation includes NHPP arrivals, Welch's method for determining the warm-up period, specified node routing and blocking, and common random numbers (CRN) for scenario comparison.

## Requirements

- Python 3.9+
- Packages: `numpy`, `matplotlib`

## Setup

```bash
pip install -r requirements.txt
```

## How to Run

Baseline analysis (required statistics with 95% confidence intervals) plus the Part 3 scenarios:

```bash
python analysis.py
```

Single run with Little's Law verification and the Welch warm-up graph:

```bash
python simulation.py
```

## Output

**`analysis.py`** prints statistics for Part 2 and Part 3:

- Baseline statistics with 95% confidence intervals
- Utilization of each node
- Little's Law comparison
- Part 3 scenario comparisons, and `part3_p99_comparison.png`, which shows the P99 latency difference across the Part 3 scenarios

**`simulation.py`** prints statistics from one run of the simulation and saves `welch_warmup.png`, the plot used to determine the warm-up period.

## Authorship

Owen Butler and Cade McBeth. Individual function authorship can be found in function docstrings. If a section of code was built entirely by one team member, authorship is noted in the section header.