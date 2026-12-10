import numpy as np
import heapq
import matplotlib.pyplot as plt
from collections import deque

"""INITIAL DEFINITIONS"""

"Create our random number generator"
rng = np.random.default_rng(42)

# Build nodes for run

# Run sim

# Report

"""DISTRIBUTION FUNCTIONS"""

def lognormal_distribution(rng, mean, sd):
    "Dist. for Node 1"
    sigma2 = np.log(1 + (sd / mean) ** 2)
    mu = np.log(mean) - sigma2 / 2
    return rng.lognormal(mu, np.sqrt(sigma2))
    
def exponential_distribution(rng, rate):
    "Dist. for Node 2"
    return rng.exponential(1 / rate)

def triangular_distribution(rng, min, mode, max):
    "Dist. for Node 3"
    return rng.triangular(min, mode, max)

def weibull_distribution(rng, alpha, beta):
    "Dist. for Node 4"
    return beta * rng.weibull(alpha)

def erlang_distribution(rng, k, mean):
    "Dist. for Node 5"
    return rng.gamma(k, mean / k)

def gamma_distribution(rng, alpha, beta):
    "Dist. for Node 6"
    return rng.gamma(alpha, beta)

def uniform_distribution(rng, min, max):
    "Dist. for Node 7"
    return rng.uniform(min, max)

def build_nodes():
    node1 = Node("Ingress",    3, lognormal_distribution,   {"mean": 4.0, "sd": 1.2})
    node2 = Node("DPI",        2, exponential_distribution, {"rate": 0.5})
    node3 = Node("LoadBal",    4, triangular_distribution,  {"low": 1.0, "mode": 2.0, "high": 4.0}, size=15)
    node4 = Node("ClusterA",   5, weibull_distribution,     {"alpha": 1.5, "beta": 6.0})
    node5 = Node("ClusterB",   3, erlang_distribution,      {"k": 3, "mean": 8.0})
    node6 = Node("Quarantine", 1, gamma_distribution,       {"alpha": 2.0, "beta": 5.0})
    node7 = Node("Database",   4, uniform_distribution,     {"low": 2.0, "high": 5.0})
    return [node1, node2, node3, node4, node5, node6, node7]

class Node:
    """Define a class called Node"""
    def __init__(self, name, servers, distribution, params, size=float('inf')):
        """Initialization function"""

        # Specify input parameters
        self.name = name
        self.servers = servers
        self.distribution = distribution
        self.params = params
        self.size = size

        # Initialize state variables
        self.queue = deque()
        self.busy = 0
        self.blocked = deque()

        # Initialize statistical counters.
        self.num_custs_delayed = 0
        self.total_of_delays = 0.0
        self.area_q = 0.0
        self.area_busy = 0.0
    
    def service_time(self, rng):
        "Uses distribution functions to calculate service time"
        return self.distribution(rng, **self.params)
    
class Packet:
    """Define a class called Packet"""
    def __init__(self, id, t_created):
        self.id = id
        self.t_created = t_created
        self.t_node_arrival = 0.0
        self.t_blocked = 0.0

class Simulation:
    """Define a class called Simulation"""
    def __init__(self, nodes, rng, warmup, measure_time):
        self.nodes = nodes
        self.rng = rng
        self.warmup = warmup                # ms of warm-up to discard
        self.measure_time = measure_time    # 48,000 ms measured window

        self.num_completed = 0
        self.latencies = []
        self.transfer_attempts = 0          # Node 2/6 -> Node 3 attempts
        self.blocked_attempts = 0           # attempts that found Node 3 full

        # Initialize simulation clock.
        self.sim_time = 0.0

        # We use a heap for the FEL: makes earliest event easy / consistent to obtain
        self.heap = []
        self.event_count = 0
        self.next_id = 0                    # packet ID counter

        # Warmup / Welch's init
        self.window_size = 500.0
        self.window_sums = {}
        self.window_counts = {}

    def schedule(self, time, event_type, node, packet):
        self.event_count += 1
        heapq.heappush(self.heap, (time, self.event_count, event_type, node, packet))

    # ---------- event list ----------
    def schedule(self, time, event_type, node, packet): ...

    # ---------- main loop ----------
    def run(self): ...
        # pop events until warmup + measure_time
        # at t = warmup, call reset_stats()
        # for each event: update_time_avg_stats(), advance clock, dispatch

    # ---------- event handlers ----------
    def external_arrival(self): ...     # NHPP: create packet, schedule next arrival, call enter(node1)
    def complete(self, node, packet): ...   # a server finished: route onward or block, then pull next from queue

    # ---------- packet movement ----------
    def enter(self, node, packet): ...          # packet arrives at a node: start service or queue
    def start_service(self, node, packet, delay): ...   # claim server, record delay, schedule COMPLETE
    def route(self, node, packet): ...          # decide next node (90/10, 60/40, to Node 7)

    def sink(self, packet):
        latency = self.sim_time - packet.t_created
        self.num_completed += 1
        self.latencies.append(latency)

        w = int(self.sim_time // self.window_size)
        self.window_sums[w] = self.window_sums.get(w, 0.0) + latency
        self.window_counts[w] = self.window_counts.get(w, 0) + 1

    def get_time_series(self):
        """Mean latency per window, in window order."""
        n = max(self.window_counts) + 1
        return [self.window_sums[w] / self.window_counts[w] if w in self.window_counts else np.nan
                for w in range(n)]

    # ---------- blocking (Node 3) ----------
    def node3_has_space(self):              # True if Node 3 holds fewer than K
        num_packets = self.nodes[2].busy + len(self.nodes[2].queue)
        return num_packets < self.nodes[2].size
    
    def block(self, node, packet):           # server stays busy, packet goes to node.blocked list
        node.blocked.append(packet)

    def unblock(self):                      # when Node 3 frees space, release first blocked packet (FIFO)
        node2 = self.nodes[1]
        while node2.blocked and self.node3_has_space():
            packet = node2.blocked.popleft()
            node2.busy -= 1                        # the held server is released
            self.enter(self.nodes[2], packet)      # packet finally enters Node 3
            if node2.queue:                        # freed server takes the next waiting packet
                nxt = node2.queue.popleft()
                self.start_service(node2, nxt, self.sim_time - nxt.t_node_arrival)
                
    # ---------- arrival rate ----------
    def arrival_rate(self, t): ...              # lambda(t) for the NHPP
    def next_arrival_time(self): ...            # thinning: draw candidates at lambda_max, accept w.p. lambda(t)/lambda_max

    # ---------- statistics ----------
    def update_time_avg_stats(self, new_time): ...  # add area_q, area_busy, area_system for each node
    def reset_stats(self): ...                  # zero all counters at the warm-up cutoff
    def get_results(self): ...                  # returns the dict we agreed on

def welch(n_reps=8, run_length=60_000, w=5):
    # run replications, collect one time series each
    series = []
    for seed in range(1, n_reps + 1):
        sim = Simulation(build_nodes(), np.random.default_rng(seed),
                         warmup=0, measure_time=run_length)
        sim.run()
        series.append(sim.get_time_series())

    # trim to the same length, then average across replications, window by window
    m = min(len(s) for s in series)
    data = np.array([s[:m] for s in series])      # shape: (n_reps, m)
    avg = np.nanmean(data, axis=0)                # one averaged curve

    # moving average with half-width w to smooth it
    smooth = []
    for i in range(m):
        lo, hi = max(0, i - w), min(m, i + w + 1)
        smooth.append(np.mean(avg[lo:hi]))

    return avg, smooth

# welch stuff for later

# avg, smooth = welch()
# plt.plot(avg, alpha=0.4, label="averaged across replications")
# plt.plot(smooth, label="moving average")
# plt.xlabel("window (500 ms each)")
# plt.ylabel("mean latency (ms)")
# plt.legend()
# plt.show()
