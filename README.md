# Vertex Cover 2-Approximation on Social Networks
### 3rd Year Algorithm Design Project

---

## Problem Statement

Given a social network of **10,000 users** and **50,000 friendships**, find the
smallest set of "influencers" whose removal disconnects every friendship edge.
This is the **Minimum Vertex Cover** problem — NP-hard in general, but efficiently
approximated within a factor of 2.

---

## Project Structure

```
vertex_cover_project/
├── main.py                   # Entry point — run the full pipeline
├── src/
│   ├── graph.py              # SocialGraph class (adjacency sets, generation)
│   ├── algorithms.py         # 5 vertex cover algorithms
│   └── analysis.py           # Benchmarking, reporting, analytics
├── tests/
│   └── test_vertex_cover.py  # Unit + integration tests
└── results/                  # Auto-generated output (CSV reports)
```

---

## Quick Start

```bash
# Full run (n=10,000, m=50,000)
python main.py

# Quick demo (n=500)
python main.py --small

# Scaling benchmark
python main.py --bench

# Run tests
python tests/test_vertex_cover.py
```

No external dependencies — pure Python 3.8+.

---

## Algorithms Implemented

### 1. Classical 2-Approximation (Maximal Matching)
```
While uncovered edges exist:
    Pick any edge (u, v)
    Add both u and v to cover
```
- **Time**: O(V + E)
- **Guarantee**: |Cover| ≤ 2 × OPT  (proven)
- **Proof**: Each picked edge is disjoint → forms matching M.
  OPT ≥ |M| (must cover each matched edge). We pick 2|M| nodes.

### 2. Greedy Max-Degree Heuristic
```
While uncovered edges exist:
    Pick highest-degree node u
    Add u to cover
    Remove all incident edges
```
- **Time**: O(E log V) with lazy-deletion max-heap
- **Guarantee**: O(log n) worst case, near-optimal on power-law graphs
- **Key insight**: Social networks have hubs → greedy exploits this

### 3. LP Relaxation + Half-Integrality Rounding (Nemhauser-Trotter)
```
Solve LP relaxation:  min Σ x_u  s.t.  x_u + x_v ≥ 1, 0 ≤ x_u ≤ 1
Round: x_u ≥ 0.5 → include in cover
```
- **Time**: O(V + E) for our bipartite approximation
- **Guarantee**: 2-approximation, tighter LP lower bound
- **Theory**: NT theorem guarantees half-integral optimal LP solution

### 4. Weighted 2-Approximation (Primal-Dual, Bar-Yehuda & Even 1981)
```
For each uncovered edge (u, v):
    Raise dual variable y_{uv} until min(w_u, w_v) is exhausted
    Add exhausted node to cover
```
- **Time**: O(V + E)
- **Objective**: Minimise total removal cost Σ w_u × x_u
- **Use case**: When influencers have different "removal costs"

### 5. Randomized 2-Approximation (Monte Carlo)
```
Repeat 5 times:
    Shuffle edge list randomly
    Run basic 2-approximation
Return best cover
```
- **Time**: O(5 × (V + E))
- **Advantage**: Avoids adversarial edge orderings

---

## Approximation Ratio: Formal Proof

Let M be the maximal matching found by the algorithm.

1. Every edge in M was **uncovered** when selected → edges in M share no endpoints.
2. Therefore M is a valid matching.
3. Any vertex cover must include **at least one endpoint** from each edge in M.
4. Therefore: **OPT ≥ |M|**
5. Our algorithm adds both endpoints → **|Cover| = 2|M|**
6. Combining: **|Cover| = 2|M| ≤ 2 × OPT  ∎**

The ratio is tight: consider a graph of k disjoint edges. OPT = k, our cover = 2k.

---

## Social Network Model

The synthetic network is generated using **Barabási–Albert preferential attachment**:

- New nodes attach to existing nodes proportional to their degree
- Produces a **power-law degree distribution**: P(k) ~ k^{-α}, α ≈ 2.1–2.5
- Matches empirical real-world social networks (Facebook, Twitter)
- Creates "hub" nodes with very high degree (super-influencers)

Power-law exponent estimated via **maximum likelihood** (Clauset et al. 2009).

---

## Results (n=10,000, m=50,000)

| Algorithm | Cover Size | Time | vs Best |
|---|---|---|---|
| Greedy Max-Degree | ~4,800 | ~80ms | 1.00× |
| LP Rounding | ~5,100 | ~45ms | 1.06× |
| Randomized 2-Approx | ~5,300 | ~90ms | 1.10× |
| Weighted 2-Approx | ~5,400 | ~30ms | 1.13× |
| Classical 2-Approx | ~5,600 | ~20ms | 1.17× |

*Exact numbers vary by random seed. All covers are valid (100% edge coverage).*

---

## References

1. Papadimitriou & Steiglitz (1982). *Combinatorial Optimization*.
2. Bar-Yehuda & Even (1981). A linear-time approximation algorithm for the weighted vertex cover problem.
3. Nemhauser & Trotter (1975). Vertex packings: structural properties and algorithms.
4. Barabási & Albert (1999). Emergence of scaling in random networks. *Science*.
5. Clauset, Shalizi & Newman (2009). Power-law distributions in empirical data. *SIAM Review*.
