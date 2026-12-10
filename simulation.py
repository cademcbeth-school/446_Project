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

    def schedule(self, time, event_type, node, packet):
        self.event_count += 1
        heapq.heappush(self.heap, (time, self.event_count, event_type, node, packet))

    # ---------- event list ----------
    def schedule(self, time, event_type, node, packet): ...

    # ---------- main loop ----------
    def run(self): ...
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
        # Step 2 (route / sink) and Step 4 (Node 3 blocking) will plug in here
        if node.queue:
            nxt = node.queue.popleft()
            delay = self.sim_time - nxt.t_node_arrival
            self.start_service(node, nxt, delay)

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

    def route(self, node, packet): ...          # decide next node (90/10, 60/40, to Node 7)
    def sink(self, packet): ...                 # record latency, num_completed

    # ---------- blocking (Node 3) ----------
    def node3_has_space(self): ...              # True if Node 3 holds fewer than K
    def block(self, node, packet): ...          # server stays busy, packet goes to node.blocked list
    def unblock(self): ...                      # when Node 3 frees space, release first blocked packet (FIFO)

    # ---------- arrival rate ----------
    def arrival_rate(self, t): ...              # lambda(t) for the NHPP
    def next_arrival_time(self):
        return self.sim_time + self.rng.exponential(1 / self.const_rate)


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
