import numpy as np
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
    def __init__(self, nodes, rng):
        self.nodes = nodes
        self.rng = rng

        # Initialize simulation clock.
        self.sim_time = 0.0
        # We use a heap for the FEL: makes earliest event easy / consistent to obtain
        self.heap = []
        self.event_count = 0

    def schedule(self, time, event_type, node, packet):
        self.event_count += 1
        heapq.heappush(self.heap, (time, self.event_count, event_type, node, packet))

    # def get_results(self):
    #     return {
        # --- whole-system ---
    #     "measure_time": 48000.0,          # float: length of the measured window (after warm-up)
    #     "num_completed": 14213,           # int: packets that reached the sink in the window
    #     "latencies": [12.4, 9.8, ...],    # list of floats: sim_time - t_created, one per completed packet

        # --- per node (lists of 7) ---
    #     "servers":            [3, 2, 4, 5, 3, 1, 4],   # ints, the s_i values
    #     "area_busy":          [...],   # integral of (busy servers) dt
    #     "area_q":             [...],   # integral of (number waiting in queue) dt
    #     "area_system":        [...],   # integral of (number in node) dt: queue + in service + blocked
    #     "num_arrivals":       [...],   # ints: packets that entered the node in the window
    #     "num_departures":     [...],   # ints: packets that left the node in the window
    #     "total_time_in_node": [...],   # sum of (departure time - arrival time) over departed packets
    #     "total_of_delays":    [...],   # sum of queue waits (arrival to start of service)
    #    "num_custs_delayed":  [...],   # ints: packets that started service

        # --- Node 3 blocking ---
    #     "node3_transfer_attempts": 9120,   # int: times a Node 2/6 packet tried to enter Node 3
    #    "node3_blocked_attempts":  431,    # int: attempts that found the buffer full
    #     }
