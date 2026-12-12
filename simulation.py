import numpy as np
import math
import heapq
import matplotlib.pyplot as plt
from collections import deque

# ==============================================================================
# DISTRIBUTION FUNCTIONS (Author: Cade)
# ==============================================================================

def lognormal_distribution(rng, mean, sd):
    """Dist. for Node 1: Log-Normal with target mean and standard deviation (ms)."""
    sigma2 = np.log(1 + (sd / mean) ** 2)
    mu = np.log(mean) - sigma2 / 2
    return rng.lognormal(mu, np.sqrt(sigma2))


def exponential_distribution(rng, rate):
    """Dist. for Node 2: Exponential with service rate (packets/ms)."""
    return rng.exponential(1 / rate)


def triangular_distribution(rng, low, mode, high):
    """Dist. for Node 3: Triangular(low, mode, high) in ms."""
    return rng.triangular(low, mode, high)


def weibull_distribution(rng, alpha, beta):
    """Dist. for Node 4: Weibull(shape=alpha, scale=beta) in ms."""
    return beta * rng.weibull(alpha)


def erlang_distribution(rng, k, mean):
    """Dist. for Node 5: Erlang-k with total mean service time (ms)."""
    return rng.gamma(k, mean / k)


def gamma_distribution(rng, alpha, beta):
    """Dist. for Node 6: Gamma(shape=alpha, scale=beta) in ms."""
    return rng.gamma(alpha, beta)


def uniform_distribution(rng, low, high):
    """Dist. for Node 7: Continuous Uniform(low, high) in ms."""
    return rng.uniform(low, high)


# ==============================================================================
# CORE ENTITIES: NODE & PACKET 
# ==============================================================================

class Node:
    """Represents a processing node with s parallel servers and optional capacity K. Author: Cade"""
    def __init__(self, name, servers, distribution, params, size=float('inf')):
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

        # Initialize statistical counters
        self.num_custs_delayed = 0
        self.total_of_delays = 0.0
        self.area_q = 0.0
        self.area_busy = 0.0
        self.area_system = 0.0
        self.num_arrivals = 0
        self.num_departures = 0
        self.total_time_in_node = 0.0

    def service_time(self, rng):
        """Uses the node's distribution function to draw a service time (ms)."""
        return self.distribution(rng, **self.params)


class Packet:
    """Represents a single network packet flowing from Ingress to Sink. Author: Cade"""
    def __init__(self, id, t_created):
        self.id = id
        self.t_created = t_created
        self.t_node_arrival = 0.0
        self.t_blocked = 0.0


def build_nodes(extra_cores=None):
    """Instantiate fresh Node objects for a replication, with optional +cores overrides. Author: Cade"""
    extra = extra_cores or {}
    node1 = Node("Ingress",    3 + extra.get("Ingress", 0),    lognormal_distribution,   {"mean": 4.0, "sd": 1.2})
    node2 = Node("DPI",        2 + extra.get("DPI", 0),        exponential_distribution, {"rate": 0.5})
    node3 = Node("LoadBal",    4 + extra.get("LoadBal", 0),    triangular_distribution,  {"low": 1.0, "mode": 2.0, "high": 4.0}, size=15)
    node4 = Node("ClusterA",   5 + extra.get("ClusterA", 0),   weibull_distribution,     {"alpha": 1.5, "beta": 6.0})
    node5 = Node("ClusterB",   3 + extra.get("ClusterB", 0),   erlang_distribution,      {"k": 3, "mean": 8.0})
    node6 = Node("Quarantine", 1 + extra.get("Quarantine", 0), gamma_distribution,       {"alpha": 2.0, "beta": 5.0})
    node7 = Node("Database",   4 + extra.get("Database", 0),   uniform_distribution,     {"low": 2.0, "high": 5.0})
    return [node1, node2, node3, node4, node5, node6, node7]


# ==============================================================================
# DISCRETE EVENT-DRIVEN SIMULATION ENGINE
# ==============================================================================

class Simulation:
    """Discrete Event-Driven Simulator for a single replication of the 7-node network."""
    def __init__(self, nodes, rng, warmup, measure_time):
        # Specify input parameters. Author: Cade
        self.nodes = nodes
        self.warmup = warmup                # ms of warm-up to discard
        self.measure_time = measure_time    # 48,000 ms measured window
        self.lambda_max = 0.75

        # Keep self.rng AND set up dedicated CRN streams when given an int seed. Author: Owen
        if isinstance(rng, (int, np.integer)):
            self.rng = np.random.default_rng(int(rng))
            ss = np.random.SeedSequence(int(rng))
            child = ss.spawn(10)
            self.rng_arrivals = np.random.default_rng(child[0])
            self.rng_route = {
                "DPI":     np.random.default_rng(child[1]),
                "LoadBal": np.random.default_rng(child[2]),
            }
            self.rng_service = {
                n.name: np.random.default_rng(child[3 + i])
                for i, n in enumerate(self.nodes)
            }
        else:
            # Backward-compatible if you pass np.random.default_rng(seed)
            self.rng = rng
            self.rng_arrivals = rng
            self.rng_route = {"DPI": rng, "LoadBal": rng}
            self.rng_service = {n.name: rng for n in self.nodes}

        self.num_completed = 0
        self.latencies = []
        self.transfer_attempts = 0          # Node 2 -> Node 3 attempts
        self.blocked_attempts = 0           # attempts that found Node 3 full

        # Initialize simulation clock & Future Event List (min-heap). Author: Cade
        self.sim_time = 0.0
        self.heap = []
        self.event_count = 0
        self.next_id = 0                    # packet ID counter

        # Warm-up / Welch's method time-series buckets. Author: Owen
        self.window_size = 500.0
        self.window_sums = {}
        self.window_counts = {}

    def schedule(self, time, event_type, node, packet):
        """Push a future event onto the min-heap with a unique tie-breaker. Author: Cade"""
        self.event_count += 1
        heapq.heappush(self.heap, (time, self.event_count, event_type, node, packet))

    # ---------- main loop (Author: Owen) ---------- 
    def run(self):
        """Advance the clock event-by-event until warmup + measure_time."""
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
        """Create a packet at Node 1 and schedule the next NHPP arrival. Author: Owen"""
        packet = Packet(self.next_id, self.sim_time)
        self.next_id += 1
        self.schedule(self.next_arrival_time(), "ARRIVAL", self.nodes[0], None)
        self.enter(self.nodes[0], packet)

    def depart(self, node, packet):
        """Record departure count and total sojourn time (including any blocking). Author: Cade"""
        node.num_departures += 1
        node.total_time_in_node += self.sim_time - packet.t_node_arrival

    def complete(self, node, packet):
        """Handle service completion, Node 3 backpressure blocking, and downstream routing. Author: Owen"""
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
        """Process a packet entering a node: start service if a server is free, else queue. Author: Cade"""
        node.num_arrivals += 1
        packet.t_node_arrival = self.sim_time
        if node.busy < node.servers:
            self.start_service(node, packet, 0.0)
        else:
            node.queue.append(packet)

    def start_service(self, node, packet, delay):
        """Assign a free server to packet and schedule its COMPLETE event. Author: Owen"""
        node.busy += 1
        node.total_of_delays += delay
        node.num_custs_delayed += 1
        svc = node.service_time(self.rng_service[node.name])
        self.schedule(self.sim_time + svc, "COMPLETE", node, packet)

    def route(self, node, packet):
        """Return the next Node for a finished packet, or None for Node 8 (Sink). Author: Owen"""
        if node.name == "Ingress":
            return self.nodes[1]  # 100% -> Node 2 (DPI)

        elif node.name == "DPI":
            # 90% Clean -> Node 3 (LoadBal); 10% Suspect -> Node 6 (Quarantine)
            return self.nodes[2] if self.rng_route["DPI"].random() < 0.90 else self.nodes[5]

        elif node.name == "LoadBal":
            # 60% -> Node 4 (ClusterA); 40% -> Node 5 (ClusterB)
            return self.nodes[3] if self.rng_route["LoadBal"].random() < 0.60 else self.nodes[4]

        elif node.name in ("ClusterA", "ClusterB", "Quarantine"):
            return self.nodes[6]  # 100% -> Node 7 (Database)

        elif node.name == "Database":
            return None           # 100% -> Node 8 (Sink)

        raise ValueError(f"Unknown node: {node.name}")

    def sink(self, packet):
        """Record completed packet latency and Welch time-series window stats. Author: Cade"""
        latency = self.sim_time - packet.t_created
        self.num_completed += 1
        self.latencies.append(latency)

        w = int(self.sim_time // self.window_size)
        self.window_sums[w] = self.window_sums.get(w, 0.0) + latency
        self.window_counts[w] = self.window_counts.get(w, 0) + 1

    def get_time_series(self):
        """Mean latency per window, in window order (for Welch's Method). Author: Cade"""
        n = max(self.window_counts) + 1
        return [
            self.window_sums[w] / self.window_counts[w] if w in self.window_counts else np.nan
            for w in range(n)
        ]

    # ---------- blocking (Node 3) (Author: Cade) ----------
    def node3_has_space(self):
        """Return True if Node 3 holds fewer than K packets (in service + queued)."""
        num_packets = self.nodes[2].busy + len(self.nodes[2].queue)
        return num_packets < self.nodes[2].size

    def block(self, node, packet):
        """Hold a finished packet on its server until Node 3 has buffer space."""
        node.blocked.append(packet)

    def unblock(self):
        """Release the oldest blocked packet at Node 2 (FIFO) when Node 3 frees space."""
        node2 = self.nodes[1]
        while node2.blocked and self.node3_has_space():
            packet = node2.blocked.popleft()
            self.depart(node2, packet)
            node2.busy -= 1                        # the held server is released
            self.enter(self.nodes[2], packet)      # packet finally enters Node 3
            if node2.queue:                        # freed server takes the next waiting packet
                nxt = node2.queue.popleft()
                self.start_service(node2, nxt, self.sim_time - nxt.t_node_arrival)

    # ---------- arrival rate (NHPP) (Author: Owen) ----------
    def arrival_rate(self, t):
        """Time-varying arrival rate lambda(t) in packets/ms (12s peak/off-peak cycle)."""
        return 0.55 + 0.15 * math.sin(2 * math.pi * t / 12_000)

    def next_arrival_time(self):
        """Lewis-Shedler thinning: propose at lambda_max, accept w.p. lambda(t)/lambda_max."""
        t = self.sim_time
        while True:
            t += self.rng_arrivals.exponential(1.0 / self.lambda_max)
            lam_t = self.arrival_rate(t)
            if lam_t > self.lambda_max:
                raise ValueError(f"arrival_rate({t})={lam_t} exceeds lambda_max={self.lambda_max}")
            if self.rng_arrivals.random() <= lam_t / self.lambda_max:
                return t

    # ---------- statistics ----------
    def update_time_avg_stats(self, new_time):
        """Accumulate time-weighted integrals BEFORE advancing clock or changing state. Author: Owen"""
        dt = new_time - self.sim_time
        if dt > 0:
            for node in self.nodes:
                node.area_q += len(node.queue) * dt
                node.area_busy += node.busy * dt
                node.area_system += (len(node.queue) + node.busy) * dt

    def reset_stats(self):
        """Zero all statistical counters at t = warmup while keeping live state intact. Author: Owen"""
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

    def get_results(self):
        """Return dictionary of single-run metrics for multi-replication analysis. Author: Cade"""
        T = self.measure_time
        util, L, lam, W, lam_W = [], [], [], [], []

        for n in self.nodes:
            util.append(n.area_busy / (n.servers * T))
            L.append(n.area_system / T)
            lam.append(n.num_arrivals / T)

            w = n.total_time_in_node / n.num_departures if n.num_departures > 0 else 0.0
            W.append(w)
            lam_W.append((n.num_arrivals / T) * w)

        return {
            # 1. Throughput (packets/ms)
            "throughput": self.num_completed / T,

            # 2. End-to-end latency (ms)
            "mean_latency": np.mean(self.latencies),
            "p99_latency":  np.percentile(self.latencies, 99),
            "latencies":    self.latencies,

            # 3. Utilization
            "node_util": util,
            "avg_util":  np.mean(util),

            # 4. Node 3 congestion
            "lq_node3": self.nodes[2].area_q / T,
            "block_prob_node3": (
                self.blocked_attempts / self.transfer_attempts
                if self.transfer_attempts > 0 else 0.0
            ),

            # 5. Little's Law (lists of 7, one entry per node)
            "little_L":    L,
            "little_lam":  lam,
            "little_W":    W,
            "little_lamW": lam_W,
        }


# ==============================================================================
# WELCH'S METHOD WARM-UP ANALYSIS
# ==============================================================================

def welch(n_reps=8, run_length=60_000, w=5):
    """Run pilot replications with warmup=0 and return raw + smoothed latency curves. Author: Cade"""
    series = []
    for seed in range(1, n_reps + 1):
        sim = Simulation(build_nodes(), seed, warmup=0, measure_time=run_length)
        sim.run()
        series.append(sim.get_time_series())

    # Trim to the same length, then average across replications window by window
    m = min(len(s) for s in series)
    data = np.array([s[:m] for s in series])
    avg = np.nanmean(data, axis=0)

    # Moving average with half-width w to smooth out noise
    smooth = []
    for i in range(m):
        lo, hi = max(0, i - w), min(m, i + w + 1)
        smooth.append(np.mean(avg[lo:hi]))

    return avg, smooth


if __name__ == "__main__":        # Both Owen and Cade
    nodes = build_nodes()
    sim = Simulation(nodes, 42, warmup=12_000, measure_time=48_000)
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

    # Generate and save Welch's Method warm-up plot
    avg, smooth = welch()
    plt.figure(figsize=(8, 4))
    plt.plot(avg, alpha=0.4, label="Averaged across replications")
    plt.plot(smooth, label="Moving average (w=5)")
    plt.axvline(12_000 / 500, color="red", linestyle="--", label="Warm-up cutoff (12,000 ms)")
    plt.xlabel("Window (500 ms each)")
    plt.ylabel("Mean E2E Latency (ms)")
    plt.title("Welch's Method Warm-Up Analysis")
    plt.legend()
    plt.savefig("welch_warmup.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("\nSaved welch_warmup.png")
