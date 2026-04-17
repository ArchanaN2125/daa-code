"""
analysis.py — Benchmarking, Analysis, and Reporting
=====================================================
Provides:
  - Comparative benchmarking across graph sizes
  - Degree distribution analysis (power-law fit)
  - Cover quality metrics (overlap, hub coverage)
  - ASCII and CSV report generation
"""

import time
import math
import csv
import os
from typing import List, Dict, Tuple
from collections import Counter

from graph import SocialGraph
from algorithms import AlgorithmResult, run_all


# ─────────────────────────────────────────────────
# Graph Analytics
# ─────────────────────────────────────────────────

def degree_distribution(graph: SocialGraph) -> Dict[int, int]:
    """Return degree → count mapping."""
    return dict(Counter(graph.degree(u) for u in graph.nodes()))


def power_law_exponent(graph: SocialGraph) -> float:
    """
    Estimate power-law exponent alpha via maximum likelihood estimator
    (Clauset, Shalizi, Newman 2009).
    For real social networks, alpha typically falls in [2.0, 3.0].
    """
    degrees = [graph.degree(u) for u in graph.nodes() if graph.degree(u) > 0]
    if not degrees:
        return 0.0
    d_min = max(1, min(degrees))
    n = len(degrees)
    # MLE: alpha = 1 + n / sum(ln(d_i / (d_min - 0.5)))
    s = sum(math.log(d / (d_min - 0.5)) for d in degrees if d >= d_min)
    return round(1 + n / max(s, 1e-9), 4)


def hub_analysis(graph: SocialGraph, cover: set, top_k: int = 10) -> List[Dict]:
    """
    Identify the highest-degree nodes in the cover.
    In social networks these represent 'super-influencers'.
    """
    cover_degrees = [(u, graph.degree(u)) for u in cover]
    cover_degrees.sort(key=lambda x: -x[1])
    return [
        {"node": u, "degree": d, "pct_edges": round(d / max(graph.n_edges, 1) * 100, 3)}
        for u, d in cover_degrees[:top_k]
    ]


def cover_overlap(results: List[AlgorithmResult]) -> Dict[str, float]:
    """
    Compute pairwise Jaccard similarity between algorithm covers.
    Jaccard(A,B) = |A ∩ B| / |A ∪ B|
    """
    overlap = {}
    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            a, b = results[i].cover, results[j].cover
            inter = len(a & b)
            union = len(a | b)
            key = f"{results[i].name[:12]} vs {results[j].name[:12]}"
            overlap[key] = round(inter / max(union, 1), 4)
    return overlap


# ─────────────────────────────────────────────────
# Benchmark Runner
# ─────────────────────────────────────────────────

def benchmark_scaling(sizes: List[Tuple[int, int]], seed: int = 42) -> List[Dict]:
    """
    Run all algorithms across multiple (n, m) sizes and record results.
    Returns list of records for CSV/report output.
    """
    records = []
    for n, m in sizes:
        print(f"  Generating graph n={n:,}, m={m:,}...", end="", flush=True)
        g = SocialGraph.generate_social_network(n, m, seed=seed)
        print(f" done ({g.n_nodes:,} nodes, {g.n_edges:,} edges)")

        results = run_all(g)
        best = min(r.cover_size for r in results)
        pl = power_law_exponent(g)

        for r in results:
            records.append({
                "n_target": n,
                "m_target": m,
                "n_actual": g.n_nodes,
                "m_actual": g.n_edges,
                "algorithm": r.name,
                "cover_size": r.cover_size,
                "ratio_vs_best": r.approximation_ratio,
                "runtime_ms": round(r.runtime_ms, 2),
                "valid": r.is_valid,
                "power_law_alpha": pl,
            })

    return records


# ─────────────────────────────────────────────────
# Report Generator
# ─────────────────────────────────────────────────

def print_banner(title: str):
    w = 64
    print("\n" + "=" * w)
    print(f"  {title}")
    print("=" * w)


def print_table(headers: List[str], rows: List[List], col_widths: List[int]):
    fmt = "  " + "  ".join(f"{{:<{w}}}" for w in col_widths)
    print(fmt.format(*headers))
    print("  " + "  ".join("-" * w for w in col_widths))
    for row in rows:
        print(fmt.format(*[str(v)[:w] for v, w in zip(row, col_widths)]))


def generate_report(graph: SocialGraph, results: List[AlgorithmResult], out_dir: str = "results"):
    os.makedirs(out_dir, exist_ok=True)
    stats = graph.stats()
    pl = power_law_exponent(graph)
    best_size = min(r.cover_size for r in results)

    # ── Graph Summary ────────────────────────────
    print_banner("Social Network Graph Summary")
    print(f"  Nodes (users)      : {stats['nodes']:,}")
    print(f"  Edges (friendships): {stats['edges']:,}")
    print(f"  Average degree     : {stats['avg_degree']}")
    print(f"  Max degree (hub)   : {stats['max_degree']}")
    print(f"  Graph density      : {stats['density']:.6f}")
    print(f"  Power-law exponent : α = {pl}  (social nets typically 2–3)")
    comps = graph.connected_components()
    print(f"  Connected components: {len(comps)}  (largest: {max(len(c) for c in comps):,} nodes)")

    # ── Algorithm Comparison ─────────────────────
    print_banner("Algorithm Results (sorted by cover size)")
    headers = ["Algorithm", "Cover Size", "vs Best", "Time (ms)", "Valid"]
    rows = [
        [r.name, f"{r.cover_size:,}", f"{r.approximation_ratio:.4f}×",
         f"{r.runtime_ms:.1f}", str(r.is_valid)]
        for r in results
    ]
    print_table(headers, rows, [32, 12, 10, 12, 7])

    # ── Top Influencers ──────────────────────────
    best_result = min(results, key=lambda r: r.cover_size)
    hubs = hub_analysis(graph, best_result.cover, top_k=10)
    print_banner(f"Top 10 Influencers  [{best_result.name}]")
    print(f"  These nodes have the highest degree within the vertex cover.")
    print(f"  Removing them (+ the rest of the cover) breaks all {graph.n_edges:,} connections.\n")
    hub_rows = [[h['node'], h['degree'], f"{h['pct_edges']}%"] for h in hubs]
    print_table(["Node ID", "Degree", "% of Edges"], hub_rows, [12, 10, 14])

    # ── Cover Overlap ────────────────────────────
    overlap = cover_overlap(results)
    print_banner("Pairwise Jaccard Similarity Between Covers")
    for pair, j in overlap.items():
        bar = "█" * int(j * 30)
        print(f"  {pair:<28} {j:.4f}  {bar}")

    # ── Key Insight ──────────────────────────────
    print_banner("2-Approximation Guarantee: Formal Proof Summary")
    matching_result = next(r for r in results if "Matching" in r.name)
    print(f"  Matching selected {matching_result.cover_size:,} nodes.")
    print(f"  OPT ≥ {matching_result.cover_size // 2:,}  (at least one per matched edge)")
    print(f"  Cover size ≤ 2 × OPT  →  ratio ≤ 2.0  ✓")
    print(f"  Empirical ratio on this graph: {matching_result.approximation_ratio:.4f}×")
    print()

    # ── Save CSV ─────────────────────────────────
    csv_path = os.path.join(out_dir, "results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "algorithm", "cover_size", "approximation_ratio",
            "runtime_ms", "is_valid", "edges_covered"
        ])
        writer.writeheader()
        for r in results:
            writer.writerow({
                "algorithm": r.name,
                "cover_size": r.cover_size,
                "approximation_ratio": r.approximation_ratio,
                "runtime_ms": round(r.runtime_ms, 2),
                "is_valid": r.is_valid,
                "edges_covered": r.edges_covered,
            })
    print(f"  CSV saved → {csv_path}")

    # ── Save scaling benchmark ────────────────────
    print_banner("Scaling Benchmark (multiple graph sizes)")
    sizes = [(500, 2500), (1000, 5000), (5000, 25000), (10000, 50000)]
    print("  Running algorithms on increasing graph sizes...")
    bench = benchmark_scaling(sizes)

    bench_path = os.path.join(out_dir, "scaling.csv")
    with open(bench_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=bench[0].keys())
        writer.writeheader()
        writer.writerows(bench)
    print(f"  Scaling CSV saved → {bench_path}")

    # Print scaling summary
    print()
    alg_names = list(dict.fromkeys(b["algorithm"] for b in bench))
    size_labels = [f"n={b['n_actual']:,}" for b in bench if b["algorithm"] == alg_names[0]]
    print(f"  {'Algorithm':<32} " + "  ".join(f"{s:<14}" for s in size_labels))
    print(f"  {'-'*32} " + "  ".join("-" * 14 for _ in size_labels))
    for alg in alg_names:
        row_data = [b for b in bench if b["algorithm"] == alg]
        cells = [f"{b['cover_size']:,} ({b['runtime_ms']}ms)" for b in row_data]
        print(f"  {alg:<32} " + "  ".join(f"{c:<14}" for c in cells))
