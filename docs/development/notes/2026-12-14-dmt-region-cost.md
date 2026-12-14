# Connected-region size, computational cost and cut caching

Increasing ℓ enlarges both the geometric inventory and the numerical
protection problem. Caching removes repeated geometric planning, while
evolving tensors still require fresh contractions and rank resolution.

## Counts and ranks

For a fixed MPO cut b, let C_b be the number of crossing connected ℓ-spin
regions, and let s_L,s_R count selected operator strings, including the two
trace directions. For qubits, a region has 4^ℓ product operators. A split
into k and ℓ-k sites contributes at most
(4^k-1)(4^(ℓ-k)-1) nontrivial graph edges before deduplication. Shared strings
and edges can considerably reduce the combined graph.

The minimum vertex cover minimizes selected string count, not virtual rank:

$$
{\color{blue}p=\operatorname{rank}F_L\le s_L},\qquad
{\color{blue}q=\operatorname{rank}F_R\le s_R}.
$$

The fixed-row/column constraints are sufficient for the requested regional
RDM equalities; they can preserve additional data. They are not an equivalent
description of only those RDM equalities. The conservative paper family uses
χ-p-q residual directions. This is not a general strict-feasibility lower
bound: optimized completion can need less, and fitting targets can pass
through exactly. The bulk 1D values 8,20,32 for ℓ=3,4,5 refer to generic
full ranks in a particular interval cover, not universal values in 2D.
See the [mathematical reference](../../../.github/skills/mpo-dmt/references/mathematics.md).

Direct geometry probe on an **open 4×4** square lattice, `snake-row-major`
mapping, MPO cut `7|8`, and `region_selection="min_cover"`:

| ℓ | All regions | Crossing regions C_b | Selected left strings s_L | Selected right strings s_R |
| --- | --- | --- | --- | --- |
| 1 | 16 | 0 | 1 | 1 |
| 2 | 24 | 4 | 13 | 1 |
| 3 | 52 | 20 | 13 | 13 |
| 4 | 113 | 71 | 88 | 13 |
| 5 | 244 | 196 | 106 | 106 |

These counts are geometric, not measured numerical ranks. Equivalent
minimum covers may distribute strings differently between sides.

## Cost per evolving cut

At fixed local dimension, write κ for the incoming MPO bond scale and D for
the balanced two-site matrix dimension, typically D≈4κ for qubits. Let U_b
count contraction work units after sharing repeated prefixes, suffixes and
one-site projections. Dense leading-order estimates are

$$
T_{\rm vectors}=O(U_b\kappa^2),\qquad
T_{\rm bases}=O\!\left(
D s_L\min(D,s_L)+D s_R\min(D,s_R)\right),\qquad
T_{\rm split}=O(D^3).
$$

The first estimate assumes prepared trace environments and bounded local
dimension. Gauge moves, environment updates, diagnostics and optional
alternating refinement add work. Rectangular matrices use their actual
dimensions. Protection-map storage is O(D(s_L+s_R)); dense split storage is
O(D²), in addition to the MPO and cached contraction intermediates.

Increasing ℓ can enlarge C_b, the string counts and their MPO spans. In a
large 2D lattice away from finite-size effects, the number of connected
shapes also grows rapidly with ℓ; a single one-dimensional interval does
not describe this overhead. Larger protected ranks consume the residual
budget at fixed χ. Raising χ to recover that budget increases the dense
cubic cost. Full RDM verification additionally reads 4^ℓ entries per region.

## Reuse boundary

For K repeated uses whose plans remain in the cache,

$$
T(K)\approx T_{\rm plan}
+K\left(T_{\rm lookup}+T_{\rm vectors}+T_{\rm bases}+T_{\rm split}\right).
$$

The lookup term includes canonicalizing/hashing its geometry metadata.
The global region inventory is cached by canonical JSON. Fixed-layout full
sweeps already share all-cut plans. The new single-cut cache also reuses
plans in routed replay, whose temporary permutations change the supports
seen by each cut. Its key contains crossing storage supports, bond,
operator dimension, identity label and selection policy. It keeps at most
128 entries. Ignoring the changed routing layout would be incorrect.
The limit counts entries, not bytes; larger ℓ can make each plan larger.

Trace environments have changed-range invalidation. Shared numerical string
contractions live only within one assembly; p,q and protected bases are
recomputed after tensor or gauge changes. Rank-aware candidate plans may
be reused, but their numerical scoring cannot be frozen.

This is **adopted immutable geometry memoization**, without changes to the
truncation rule or upstream calls. The unchanged-environment audit from
[the review fixes](2026-12-14-dmt-review-fixes.md) applies. No end-to-end
compression speedup follows from a planning-only measurement.

Local CPU planning probe for the ℓ=5 middle-cut row above, after importing
the matching backend: median of five cache misses was **90.1 ms**; median
per-call time over five batches of 1,000 warm requests was **0.0649 ms**.
Each timed request used `_region_pattern` including metadata preparation.
Warm requests returned the same immutable plan object (5,000 hits, one
retained miss after the last clear). Timing excludes numerical tensors,
contractions and SVDs; this is not an end-to-end compression benchmark.
