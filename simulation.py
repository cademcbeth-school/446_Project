import numpy as np
import math
import heapq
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

class Simulation:
    """Define a class called Simulation"""
    def __init__(self, nodes, rng, warmup, measure_time, const_rate=0.5):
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

    def schedule(self, time, event_type, node, packet):
        self.event_count += 1
        heapq.heappush(self.heap, (time, self.event_count, event_type, node, packet))

    # ---------- event list ----------
#    def schedule(self, time, event_type, node, packet): ...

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

    def complete(self, node, packet):
        node.busy -= 1
        dest = self.route(node, packet)

        # Step 4 (Node 3 blocking check) will drop in right here later.

        # Work-conserving pull from this node's own queue
        if node.queue:
            nxt = node.queue.popleft()
            delay = self.sim_time - nxt.t_node_arrival
            self.start_service(node, nxt, delay)

        # Send finished packet to next node or Sink
        if dest is None:
            self.sink(packet)
        else:
            self.enter(dest, packet)

    # ---------- packet movement ----------
    def enter(self, node, packet):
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
        self.num_completed += 1
        self.latencies.append(self.sim_time - packet.t_created)

    # ---------- blocking (Node 3) ----------
    def node3_has_space(self): ...              # True if Node 3 holds fewer than K
    def block(self, node, packet): ...          # server stays busy, packet goes to node.blocked list
    def unblock(self): ...                      # when Node 3 frees space, release first blocked packet (FIFO)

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

    def reset_stats(self):
        """Zero all statistical counters at t = warmup while keeping live state intact."""
        for node in self.nodes:
            node.num_custs_delayed = 0
            node.total_of_delays = 0.0
            node.area_q = 0.0
            node.area_busy = 0.0
        self.num_completed = 0
        self.latencies = []
        self.transfer_attempts = 0
        self.blocked_attempts = 0
 
    def get_results(self): ...                  # returns the dict we agreed on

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
        print(f"{n.name:<12} {rate:>15.4f} {0.5 * share:>10.4f} {util:>8.4f} {wq:>9.3f}")

    print(f"\nSink throughput:  {sim.num_completed / sim.measure_time:.4f} pkts/ms (expected 0.5000)")
    print(f"Mean E2E latency: {np.mean(sim.latencies):.2f} ms | P99: {np.percentile(sim.latencies, 99):.2f} ms")
