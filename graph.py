"""
graph.py — Social Network Graph Representation
Supports large-scale graphs up to millions of nodes/edges.
Uses adjacency sets for O(1) neighbor lookup.
"""

import random
import time
from collections import defaultdict
from typing import List, Set, Tuple, Dict, Optional


class SocialGraph:
    """
    Efficient undirected graph using adjacency sets.
    Designed for social network analysis at scale.
    """

    def __init__(self):
        self.adj: Dict[int, Set[int]] = defaultdict(set)
        self.edges: List[Tuple[int, int]] = []
        self.edge_set: Set[Tuple[int, int]] = set()
        self.n_nodes: int = 0
        self.n_edges: int = 0

    def add_node(self, u: int):
        if u not in self.adj:
            self.adj[u]  # trigger defaultdict creation
            self.n_nodes += 1

    def add_edge(self, u: int, v: int):
        """Add undirected edge. Ignores self-loops and duplicate edges."""
        if u == v:
            return
        key = (min(u, v), max(u, v))
        if key in self.edge_set:
            return
        self.edge_set.add(key)
        self.edges.append(key)
        self.adj[u].add(v)
        self.adj[v].add(u)
        if u not in self.adj or len(self.adj[u]) == 1:
            self.n_nodes += 1
        if v not in self.adj or len(self.adj[v]) == 1:
            self.n_nodes += 1
        self.n_edges += 1

    def degree(self, u: int) -> int:
        return len(self.adj.get(u, set()))

    def neighbors(self, u: int) -> Set[int]:
        return self.adj.get(u, set())

    def nodes(self) -> List[int]:
        return list(self.adj.keys())

    def degree_sequence(self) -> List[int]:
        return sorted([len(nbrs) for nbrs in self.adj.values()], reverse=True)

    def is_covered(self, cover: Set[int]) -> bool:
        """Check if every edge has at least one endpoint in cover."""
        return all(u in cover or v in cover for u, v in self.edges)

    def coverage_ratio(self, cover: Set[int]) -> float:
        """Fraction of edges covered by the given set."""
        covered = sum(1 for u, v in self.edges if u in cover or v in cover)
        return covered / max(self.n_edges, 1)

    def subgraph(self, nodes: Set[int]) -> "SocialGraph":
        """Return induced subgraph on the given node set."""
        g = SocialGraph()
        for u, v in self.edges:
            if u in nodes and v in nodes:
                g.add_edge(u, v)
        return g

    def connected_components(self) -> List[Set[int]]:
        """BFS-based connected components."""
        visited = set()
        components = []
        for start in self.adj:
            if start in visited:
                continue
            comp = set()
            queue = [start]
            while queue:
                node = queue.pop()
                if node in visited:
                    continue
                visited.add(node)
                comp.add(node)
                queue.extend(self.adj[node] - visited)
            components.append(comp)
        return components

    def stats(self) -> Dict:
        degrees = [len(v) for v in self.adj.values()]
        return {
            "nodes": self.n_nodes,
            "edges": self.n_edges,
            "avg_degree": round(sum(degrees) / max(len(degrees), 1), 2),
            "max_degree": max(degrees) if degrees else 0,
            "min_degree": min(degrees) if degrees else 0,
            "density": round(2 * self.n_edges / max(self.n_nodes * (self.n_nodes - 1), 1), 6),
        }

    @staticmethod
    def generate_social_network(n: int, m: int, seed: int = 42) -> "SocialGraph":
        """
        Generate a realistic social network using a hybrid model:
        - Barabasi-Albert preferential attachment for hub nodes
        - Random cross-edges for small-world effect
        Targets approximately n nodes and m edges.
        """
        random.seed(seed)
        g = SocialGraph()

        # Phase 1: preferential attachment (produces power-law degree dist)
        m0 = min(50, n // 200)   # initial clique size
        nodes = list(range(m0))
        for i in range(m0):
            for j in range(i + 1, m0):
                g.add_edge(i, j)

        degree_list = []
        for nd in range(m0):
            degree_list.extend([nd] * m0)

        attachments = max(1, m // n)  # avg edges per new node

        for new_node in range(m0, n):
            targets = set()
            while len(targets) < min(attachments, len(nodes)):
                t = random.choice(degree_list)
                targets.add(t)
            for t in targets:
                g.add_edge(new_node, t)
                degree_list.extend([new_node, t])
            nodes.append(new_node)

        # Phase 2: top up with random edges to hit target m
        attempts = 0
        while g.n_edges < m and attempts < m * 3:
            u = random.randint(0, n - 1)
            v = random.randint(0, n - 1)
            g.add_edge(u, v)
            attempts += 1

        return g
