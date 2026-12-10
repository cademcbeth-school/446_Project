import numpy as np
import math
import heapq
import matplotlib.pyplot as plt
from collections import deque

"""INITIAL DEFINITIONS"""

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

def triangular_distribution(rng, low, mode, high):
    "Dist. for Node 3"
    return rng.triangular(low, mode, high)

def weibull_distribution(rng, alpha, beta):
    "Dist. for Node 4"
    return beta * rng.weibull(alpha)

def erlang_distribution(rng, k, mean):
    "Dist. for Node 5"
    return rng.gamma(k, mean / k)

def gamma_distribution(rng, alpha, beta):
    "Dist. for Node 6"
    return rng.gamma(alpha, beta)

def uniform_distribution(rng, low, high):
    "Dist. for Node 7"
    return rng.uniform(low, high)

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


        self.area_system = 0.0         # time-integral of number in node
        self.num_arrivals = 0
        self.num_departures = 0
        self.total_time_in_node = 0.0  # sum of (leave time - enter time)
    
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
        self.lambda_max = 0.75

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

    # ---------- main loop ----------
    def run(self):
        end_time = self.warmup + self.measure_time

        self.schedule(self.next_arrival_time(), "ARRIVAL", self.nodes[0], None)
        if self.warmup > 0:
            self.schedule(self.warmup, "WARMUP_END", None, None)

        while self.heap:
            time, _, event_type, node, packet = heapq.heappop(self.heap)
            if time > end_time:
                break

            self.update_time_avg_stats(time)
            self.sim_time = time

            if event_type == "ARRIVAL":
                self.external_arrival()
            elif event_type == "COMPLETE":
                self.complete(node, packet)
            elif event_type == "WARMUP_END":
                self.reset_stats()

        self.update_time_avg_stats(end_time)
        self.sim_time = end_time

    # ---------- event handlers ----------
    def external_arrival(self):
        packet = Packet(self.next_id, self.sim_time)
        self.next_id += 1
        self.schedule(self.next_arrival_time(), "ARRIVAL", self.nodes[0], None)
        self.enter(self.nodes[0], packet)

    def depart(self, node, packet):
        """Helper for counting departures"""
        node.num_departures += 1
        node.total_time_in_node += self.sim_time - packet.t_node_arrival

    def complete(self, node, packet):
        dest = self.route(node, packet)

        # Node 2 -> Node 3 transfer: check for space BEFORE freeing the server
        if dest is self.nodes[2]:
            self.transfer_attempts += 1
            if not self.node3_has_space():
                self.blocked_attempts += 1
                self.block(node, packet)     # server stays busy, packet is held
                return                       # nothing else happens until unblock()

        # Normal case: free the server
        node.busy -= 1

        # Work-conserving pull from this node's own queue
        if node.queue:
            nxt = node.queue.popleft()
            self.start_service(node, nxt, self.sim_time - nxt.t_node_arrival)

        # Send the finished packet onward
        self.depart(node, packet)
        if dest is None:
            self.sink(packet)
        else:
            self.enter(dest, packet)

        # If Node 3 just finished a packet, a slot may have opened
        if node is self.nodes[2]:
            self.unblock()

    # ---------- packet movement ----------
    def enter(self, node, packet):
        node.num_arrivals += 1
        packet.t_node_arrival = self.sim_time
        if node.busy < node.servers:
            self.start_service(node, packet, 0.0)
        else:
            node.queue.append(packet)

    def start_service(self, node, packet, delay):
        node.busy += 1
        node.total_of_delays += delay
        node.num_custs_delayed += 1
        svc = node.service_time(self.rng)
        self.schedule(self.sim_time + svc, "COMPLETE", node, packet)

    def route(self, node, packet):
        """Return the next Node for a finished packet, or None for Node 8 (Sink)."""
        if node.name == "Ingress":
            return self.nodes[1]  # 100% -> Node 2 (DPI)

        elif node.name == "DPI":
            # 90% Clean -> Node 3 (LoadBal); 10% Suspect -> Node 6 (Quarantine)
            return self.nodes[2] if self.rng.random() < 0.90 else self.nodes[5]

        elif node.name == "LoadBal":
            # 60% -> Node 4 (ClusterA); 40% -> Node 5 (ClusterB)
            return self.nodes[3] if self.rng.random() < 0.60 else self.nodes[4]

        elif node.name in ("ClusterA", "ClusterB", "Quarantine"):
            return self.nodes[6]  # 100% -> Node 7 (Database)

        elif node.name == "Database":
            return None           # 100% -> Node 8 (Sink)

        raise ValueError(f"Unknown node: {node.name}")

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
            self.depart(node2, packet)
            node2.busy -= 1                        # the held server is released
            self.enter(self.nodes[2], packet)      # packet finally enters Node 3
            if node2.queue:                        # freed server takes the next waiting packet
                nxt = node2.queue.popleft()
                self.start_service(node2, nxt, self.sim_time - nxt.t_node_arrival)
                
    # ---------- arrival rate ----------
    def arrival_rate(self, t):
        """Time-varying arrival rate lambda(t) in packets/ms (12s peak/off-peak cycle)."""
        return 0.55 + 0.15 * math.sin(2 * math.pi * t / 12_000)

    def next_arrival_time(self):
        """Lewis-Shedler thinning: propose at lambda_max, accept w.p. lambda(t)/lambda_max."""
        t = self.sim_time
        while True:
            t += self.rng.exponential(1.0 / self.lambda_max)
            lam_t = self.arrival_rate(t)
            if lam_t > self.lambda_max:
                raise ValueError(f"arrival_rate({t})={lam_t} exceeds lambda_max={self.lambda_max}")
            if self.rng.random() <= lam_t / self.lambda_max:
                return t

    # ---------- statistics ----------
    def update_time_avg_stats(self, new_time):
        dt = new_time - self.sim_time
        if dt > 0:
            for node in self.nodes:
                node.area_q += len(node.queue) * dt
                node.area_busy += node.busy * dt
                node.area_system += (len(node.queue) + node.busy) * dt

    def reset_stats(self):
        """Zero all statistical counters at t = warmup while keeping live state intact."""
        for node in self.nodes:
            node.num_custs_delayed = 0
            node.total_of_delays = 0.0
            node.area_q = 0.0
            node.area_busy = 0.0
            node.area_system = 0.0
            node.num_arrivals = 0
            node.num_departures = 0
            node.total_time_in_node = 0.0
        self.num_completed = 0
        self.latencies = []
        self.transfer_attempts = 0
        self.blocked_attempts = 0
 
    def get_results(self):                  # returns the dict we agreed on
        T = self.measure_time

        util, L, lam, W, lam_W = [], [], [], [], []

        for n in self.nodes:
            util.append(n.area_busy / (n.servers * T))
            L.append(n.area_system / T)
            lam.append(n.num_arrivals / T)

            if n.num_departures > 0:
                w = n.total_time_in_node / n.num_departures
            else:
                w = 0.0
            W.append(w)

            lam_W.append(n.num_arrivals / T * w)

        return {
            # 1. Throughput (packets/ms)
            "throughput": self.num_completed / T,

            # 2. End-to-end latency (ms)
            "mean_latency": np.mean(self.latencies),
            "p99_latency":  np.percentile(self.latencies, 99),
            "latencies":    self.latencies,                        # keep the raw list too

            # 3. Utilization
            "node_util": util,                                     # list of 7
            "avg_util":  np.mean(util),

            # 4. Node 3 congestion
            "lq_node3": self.nodes[2].area_q / T,
            "block_prob_node3": (self.blocked_attempts / self.transfer_attempts
                                if self.transfer_attempts > 0 else 0.0),

            # 5. Little's Law (lists of 7, one entry per node)
            "little_L":    L,
            "little_lam":  lam,
            "little_W":    W,
            "little_lamW": lam_W,
        }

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

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    nodes = build_nodes()
    sim = Simulation(nodes, rng, warmup=12_000, measure_time=48_000)
    sim.run()

    expected_shares = [1.00, 1.00, 0.90, 0.54, 0.36, 0.10, 1.00]
    print(f"{'Node':<12} {'Rate (pkts/ms)':>15} {'Expected':>10} {'Util':>8} {'Wq (ms)':>9}")
    for n, share in zip(nodes, expected_shares):
        rate = n.num_custs_delayed / sim.measure_time
        util = n.area_busy / (n.servers * sim.measure_time)
        wq = n.total_of_delays / n.num_custs_delayed if n.num_custs_delayed else 0.0
        print(f"{n.name:<12} {rate:>15.4f} {0.55 * share:>10.4f} {util:>8.4f} {wq:>9.3f}")

    print(f"\nSink throughput:  {sim.num_completed / sim.measure_time:.4f} pkts/ms (expected 0.5500)")
    print(f"Mean E2E latency: {np.mean(sim.latencies):.2f} ms | P99: {np.percentile(sim.latencies, 99):.2f} ms")

    r = sim.get_results()

    print(f"\n{'Node':<12} {'L':>10} {'lam*W':>10} {'% diff':>8}")
    for i, n in enumerate(nodes):
        L = r["little_L"][i]
        lamW = r["little_lamW"][i]
        diff = 100 * (L - lamW) / L if L > 0 else 0.0
        print(f"{n.name:<12} {L:>10.4f} {lamW:>10.4f} {diff:>8.2f}")
