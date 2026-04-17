"""
main.py — Vertex Cover on Social Network
==========================================
Simulates and solves the vertex cover problem on a synthetic social network
with 10,000 users and 50,000 friendships using multiple approximation algorithms.

Usage:
    python main.py                  # full run (n=10,000, m=50,000)
    python main.py --small          # quick demo (n=500, m=2,500)
    python main.py --bench          # scaling benchmark only
"""

import sys
import os
import argparse
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from graph import SocialGraph
from algorithms import run_all
from analysis import (
    generate_report,
    degree_distribution,
    power_law_exponent,
    benchmark_scaling,
)


def print_section(title: str):
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")


def main():
    parser = argparse.ArgumentParser(description="Vertex Cover on Social Networks")
    parser.add_argument("--small", action="store_true", help="Use small graph (n=500)")
    parser.add_argument("--bench", action="store_true", help="Scaling benchmark only")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    print("\n" + "╔" + "═" * 58 + "╗")
    print("║   Vertex Cover 2-Approximation on Social Networks        ║")
    print("║   3rd Year Algorithm Design Project                      ║")
    print("╚" + "═" * 58 + "╝")

    if args.bench:
        print_section("Scaling Benchmark")
        sizes = [(200, 800), (500, 2500), (1000, 5000), (5000, 25000), (10000, 50000)]
        records = benchmark_scaling(sizes, seed=args.seed)
        os.makedirs("results", exist_ok=True)
        import csv
        with open("results/scaling.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
        print(f"\n  Saved to results/scaling.csv")
        return

    # ── Generate social network ────────────────────
    if args.small:
        n, m = 500, 2_500
    else:
        n, m = 10_000, 50_000

    print_section(f"Generating Social Network  (target: n={n:,}, m={m:,})")
    print(f"  Model: Barabasi-Albert preferential attachment")
    print(f"  Seed : {args.seed}")

    t0 = time.perf_counter()
    graph = SocialGraph.generate_social_network(n, m, seed=args.seed)
    gen_time = (time.perf_counter() - t0) * 1000

    stats = graph.stats()
    pl = power_law_exponent(graph)
    print(f"\n  Generated in {gen_time:.0f} ms")
    print(f"  Nodes      : {stats['nodes']:,}")
    print(f"  Edges      : {stats['edges']:,}")
    print(f"  Avg degree : {stats['avg_degree']}")
    print(f"  Max degree : {stats['max_degree']}  (largest influencer)")
    print(f"  Density    : {stats['density']:.5f}")
    print(f"  Power-law α: {pl}  (real social nets: 2.0–3.0)")

    # ── Run all algorithms ─────────────────────────
    print_section("Running Vertex Cover Algorithms")
    print("  Algorithm                           Cover    Time (ms)")
    print("  " + "─" * 54)

    t_start = time.perf_counter()
    results = run_all(graph)
    total_time = (time.perf_counter() - t_start) * 1000

    for r in results:
        valid_mark = "✓" if r.is_valid else "✗"
        print(f"  {r.name:<36} {r.cover_size:>6,}   {r.runtime_ms:>8.1f}  {valid_mark}")

    print(f"\n  Total wall time: {total_time:.0f} ms")
    best = results[0]
    print(f"\n  Best cover: {best.name}")
    print(f"  → Remove {best.cover_size:,} influencers to disconnect all {graph.n_edges:,} friendships")
    print(f"  → That is {best.cover_size/graph.n_nodes*100:.1f}% of the user base")

    # ── Full report ────────────────────────────────
    print_section("Generating Full Report")
    generate_report(graph, results, out_dir="results")

    print_section("Problem Summary")
    matching = next(r for r in results if "Matching" in r.name)
    opt_lb = matching.cover_size // 2

    print(f"""
  Problem:
    Find the minimum set of users whose removal breaks all friendships.
    This is the Minimum Vertex Cover problem (NP-hard in general).

  Our approach (2-Approximation via Maximal Matching):
    1. Scan edges; pick any uncovered edge (u, v).
    2. Add BOTH u and v to the influencer set.
    3. Repeat until all edges are covered.

  Approximation guarantee:
    OPT  ≥  {opt_lb:,}  (lower bound from matching of size {matching.cover_size // 2:,})
    Cover ≤  {matching.cover_size:,}  ≤  2 × OPT  ✓

  Output files:
    results/results.csv   — per-algorithm metrics
    results/scaling.csv   — scaling across graph sizes (if run)
""")


if __name__ == "__main__":
    main()
