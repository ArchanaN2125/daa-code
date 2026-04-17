"""
test_vertex_cover.py — Unit & Integration Tests
================================================
Tests correctness, edge cases, and performance of all algorithms.
Run with: python test_vertex_cover.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import time
import random

from graph import SocialGraph
from algorithms import (
    vertex_cover_2approx,
    vertex_cover_greedy,
    vertex_cover_lp_rounding,
    vertex_cover_weighted,
    vertex_cover_randomized,
    run_all,
)


PASS = "  [PASS]"
FAIL = "  [FAIL]"


def check(condition: bool, name: str, detail: str = "") -> bool:
    if condition:
        print(f"{PASS}  {name}")
    else:
        print(f"{FAIL}  {name}" + (f"  — {detail}" if detail else ""))
    return condition


# ─── Helper graphs ────────────────────────────────

def triangle():
    g = SocialGraph()
    g.add_edge(0, 1); g.add_edge(1, 2); g.add_edge(0, 2)
    return g

def path(n):
    g = SocialGraph()
    for i in range(n - 1):
        g.add_edge(i, i + 1)
    return g

def star(n):
    """Hub node 0 connected to n-1 leaves."""
    g = SocialGraph()
    for i in range(1, n):
        g.add_edge(0, i)
    return g

def complete(n):
    g = SocialGraph()
    for i in range(n):
        for j in range(i + 1, n):
            g.add_edge(i, j)
    return g

def bipartite(a, b):
    g = SocialGraph()
    for i in range(a):
        for j in range(b):
            g.add_edge(i, a + j)
    return g

def empty():
    g = SocialGraph()
    for i in range(5):
        g.add_node(i)
    return g


# ─── Test suites ──────────────────────────────────

def test_graph_structure():
    print("\n── Graph Structure Tests ──")
    g = triangle()
    check(g.n_edges == 3, "Triangle has 3 edges")
    check(g.n_nodes == 3, "Triangle has 3 nodes")

    g2 = path(5)
    check(g2.n_edges == 4, "Path-5 has 4 edges")

    # Duplicate edge rejection
    g3 = SocialGraph()
    g3.add_edge(0, 1)
    g3.add_edge(1, 0)  # duplicate
    check(g3.n_edges == 1, "Duplicate edge not added")

    # Self-loop rejection
    g3.add_edge(2, 2)
    check(g3.n_edges == 1, "Self-loop not added")

    # Star graph degree
    g4 = star(10)
    check(g4.degree(0) == 9, "Star hub has degree 9")
    check(g4.degree(1) == 1, "Star leaf has degree 1")

    # Complete graph edge count
    g5 = complete(5)
    check(g5.n_edges == 10, "K5 has 10 edges")

    # Connectivity
    comps = path(4).connected_components()
    check(len(comps) == 1, "Path is connected")
    disc = SocialGraph()
    disc.add_edge(0, 1); disc.add_edge(2, 3)
    check(len(disc.connected_components()) == 2, "Disconnected graph: 2 components")


def test_algorithm_correctness():
    print("\n── Algorithm Correctness Tests ──")
    algos = [
        ("2-Approx", vertex_cover_2approx),
        ("Greedy", vertex_cover_greedy),
        ("LP Rounding", vertex_cover_lp_rounding),
        ("Weighted", vertex_cover_weighted),
        ("Randomized", vertex_cover_randomized),
    ]

    graphs = {
        "triangle": triangle(),
        "path-10": path(10),
        "star-20": star(20),
        "K5": complete(5),
        "bipartite(4,4)": bipartite(4, 4),
        "empty": empty(),
    }

    all_pass = True
    for gname, g in graphs.items():
        for aname, algo in algos:
            r = algo(g)
            ok = g.is_covered(r.cover) and r.is_valid
            all_pass &= ok
            check(ok, f"{aname} on {gname}")

    return all_pass


def test_empty_graph():
    print("\n── Edge Case: Empty Graph ──")
    g = empty()
    for name, algo in [
        ("2-Approx", vertex_cover_2approx),
        ("Greedy", vertex_cover_greedy),
    ]:
        r = algo(g)
        check(len(r.cover) == 0, f"{name} cover size 0 on empty graph")
        check(r.is_valid, f"{name} valid on empty graph")


def test_star_optimality():
    """
    Star graph has known OPT = 1 (just the hub).
    2-approx may return 2, but greedy returns 1.
    """
    print("\n── Optimality: Star Graph (OPT = 1) ──")
    g = star(50)
    r2 = vertex_cover_2approx(g)
    rg = vertex_cover_greedy(g)
    check(r2.cover_size <= 2, f"2-Approx ≤ 2 on star (got {r2.cover_size})")
    check(rg.cover_size == 1, f"Greedy finds OPT=1 on star (got {rg.cover_size})")
    check(0 in rg.cover, "Greedy picks hub node 0")


def test_path_optimality():
    """
    Path P_n: OPT = floor(n/2). 2-approx gives at most n-1 matches * 2 /2.
    """
    print("\n── Optimality: Path Graph ──")
    for n in [4, 6, 10]:
        g = path(n)
        opt = n // 2
        r = vertex_cover_2approx(g)
        check(r.cover_size <= 2 * opt, f"P_{n}: cover {r.cover_size} ≤ 2×OPT={2*opt}")
        check(r.is_valid, f"P_{n}: cover is valid")


def test_approximation_ratio():
    """
    On random graphs, verify ratio ≤ 2.1 (with small slack for our heuristic OPT estimate).
    True OPT is NP-hard to compute, so we use the matching lower bound: OPT ≥ matching_size.
    """
    print("\n── Approximation Ratio Verification ──")
    random.seed(0)
    for trial in range(5):
        g = SocialGraph.generate_social_network(200, 600, seed=trial)
        # Maximal matching gives lower bound on OPT
        matching = []
        covered = set()
        for u, v in g.edges:
            if u not in covered and v not in covered:
                matching.append((u, v))
                covered.add(u)
                covered.add(v)
        lb = len(matching)  # OPT ≥ lb

        r = vertex_cover_2approx(g)
        ratio = r.cover_size / max(lb, 1)
        check(ratio <= 2.0 + 1e-9, f"Trial {trial}: ratio={ratio:.4f} ≤ 2.0")
        check(r.is_valid, f"Trial {trial}: cover is valid")


def test_weighted_algorithm():
    print("\n── Weighted Algorithm Tests ──")
    g = bipartite(5, 5)
    # Assign high weight to left nodes (0-4), low to right (5-9)
    weights = {i: 10.0 for i in range(5)}
    weights.update({i: 1.0 for i in range(5, 10)})
    r = vertex_cover_weighted(g, weights=weights)
    check(r.is_valid, "Weighted cover is valid")
    # The algorithm should prefer low-weight nodes (right side)
    right_count = sum(1 for u in r.cover if u >= 5)
    check(right_count > 0, f"Weighted algo picks some right-side (cheap) nodes: {right_count}")


def test_large_scale_performance():
    """Verify all algorithms run in reasonable time on n=10,000, m=50,000."""
    print("\n── Large-Scale Performance (n=10,000, m=50,000) ──")
    g = SocialGraph.generate_social_network(10_000, 50_000, seed=1)
    print(f"  Graph: {g.n_nodes:,} nodes, {g.n_edges:,} edges")

    time_limits = {
        "2-Approximation (Matching)": 2000,
        "Greedy Max-Degree": 5000,
        "LP Rounding (Nemhauser-Trotter)": 5000,
        "Weighted 2-Approx (Primal-Dual)": 2000,
        "Randomized 2-Approx (5 trials)": 8000,
    }

    results = run_all(g)
    all_pass = True
    for r in results:
        limit = time_limits.get(r.name, 10000)
        ok = r.runtime_ms < limit and r.is_valid
        all_pass &= ok
        check(ok, f"{r.name}: {r.cover_size:,} nodes in {r.runtime_ms:.0f}ms (limit {limit}ms)")

    return all_pass


def test_cover_completeness():
    """Exhaustively verify cover validity on multiple random graphs."""
    print("\n── Cover Completeness (Exhaustive Verification) ──")
    for i in range(10):
        g = SocialGraph.generate_social_network(300, 1000, seed=i * 7)
        results = run_all(g)
        for r in results:
            ok = g.is_covered(r.cover)
            check(ok, f"Seed {i*7}, {r.name[:20]}: all edges covered")


# ─── Main runner ──────────────────────────────────

if __name__ == "__main__":
    print("=" * 56)
    print("  Vertex Cover Algorithm — Test Suite")
    print("=" * 56)

    test_graph_structure()
    test_algorithm_correctness()
    test_empty_graph()
    test_star_optimality()
    test_path_optimality()
    test_approximation_ratio()
    test_weighted_algorithm()
    test_large_scale_performance()
    test_cover_completeness()

    print("\n" + "=" * 56)
    print("  All tests complete.")
    print("=" * 56)
