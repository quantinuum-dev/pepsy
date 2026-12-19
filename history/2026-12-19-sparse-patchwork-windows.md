# 2026-12-19 — Sparse windows, orientation probes, and BP leaf removal

Filled planar windows gave stronger scalar corrections than hollow
rings of similar size. With converged BP, removing dangling trees and
factoring intersections reduced the contraction count. The original
and reduced log estimates agreed to about $10^{-12}$.

- **Scope.** Positive scalar networks with open boundaries. Tested
  22 networks on 4×4×4 at bond dimension two, four on 4×4×3 at bond
  dimension three, and eight examples in the two-end response audit.
- **Benchmark baseline.** Pepsy `develop` at `6f7ffbc`.
  [Patchwork plan](../docs/development/plans/asymmetric-patch-window-strategy.md)

## Shapes and probe budgets

Each cover used all fitting stride-one translations and distinct
orientations of its admitted shapes, unless a probe budget selected
a subset. The hollow planar ring had the eight perimeter sites of a
3×3×1 window. The skew 3D cycle had eight sites and fit in 3×2×2.
Within each BP budget, every method used the same directed caps,
normalized to unit overlap on each bond.

The table gives median absolute relative scalar error on 16 random
bond-dimension-two cubes after four BP sweeps. Work estimates include
BP cap application and the greedy contractions of all weighted or
probed regions. Each row that adds patches starts from the 2×2×2 cover.

| Cover or selection rule | Median error | Estimated work |
| --- | ---: | ---: |
| 2×2×2 base | 0.00911% | 105k |
| Pick six strips after probing 18 positions across orientations | 0.00657% | 135k |
| Pick one strip orientation from four shorter probes per orientation | 0.00799% | 162k |
| Add all 3×3×1 hollow rings | 0.00899% | 362k |
| Add all 3×2×2 skew eight-site cycles | 0.00889% | 1888k |
| Add all 4×2×1 filled strips | 0.00129% | 242k |
| Add all 3×3×1 filled windows | 0.00115% | 300k |
| 3×2×2 union | 0.00101% | 339k |
| 4×2×2 union | 0.000641% | 282k |

The local strip policy ranked sampled positions by the magnitude of
the exact, single-window addition to the base cover. The estimate used
the inclusion–exclusion union of the six chosen windows. It improved
12 of 16 random cubes, while the full 4×2×1 cover improved 14 of 16.
The orientation policy probed local 3×2×1 additions at spatially spread
positions. Even one probe per orientation picked a strongest 4×2×1
orientation on all three anisotropic Potts cubes. Four probes per
orientation picked the largest full 4×2×1 correction on only one of
the 16 random cubes. The full 3×2×1 probe picked it on 15 of 16 and
cost 322k total work. The strongest correction here means largest
absolute change in log scalar.

On the three random bond-dimension-three networks, median errors were
0.00141% for the base, 0.00140% with all 4×2×1 strips, 0.0000650% with
filled 3×3×1 windows, and 0.0000985% with the 3×2×2 union. These higher
bond-dimension data cover just three random seeds.

## Reuse the fixed-point contractions

Factoring disconnected intersections is exact for any frozen product
caps. At a BP fixed point, each leaf can also be replaced by its
outgoing BP message with a scalar equal to its singleton contraction.
Let $K(R)$ be the graph left after repeatedly removing vertices of
degree zero or one from the region $R$. With unit overlap on each
opposite message pair,

$$
{\color{blue}\log Z_R^{\rm BP}}
= \log Z_{K(R)}^{\rm BP}
  + {\color{purple}\sum_{i\in R\setminus K(R)} \log Z_{\{i\}}^{\rm BP}}.
$$

Split disconnected cores and combine coefficients of identical cores
before contracting. Across all 26 scalar cases, with BP converged to
an L1 update tolerance of $10^{-12}$, the largest difference between
the original and reduced log estimates was $1.25\times10^{-12}$.

| 4×4×4 cover | Original regions | Reduced regions | Warm numeric time, seed 17 |
| --- | ---: | ---: | ---: |
| 2×2×2 plus 4×2×1 strips | 455 | 263 | 25.7 → 19.1 ms |
| 2×2×2 plus 3×3×1 rings | 665 | 193 | 30.6 → 13.0 ms |
| 2×2×2 plus skew eight-site cycles | 2443 | 361 | 138.6 → 30.3 ms |
| 3×2×2 union | 275 | 239 | 26.0 → 24.2 ms |

Times are medians of seven single-thread numeric evaluations with
precomputed region coefficients and cached contraction paths. They
exclude BP and geometry setup. On the random bond-dimension-two
cubes, median BP times were 38 ms for four sweeps and 213 ms to
converge, so the pruning speedup applied to the contraction phase.

For a finite BP budget, let $a_i(x)$ be a leaf's outgoing vector from
contracting its other legs. The log ratio
$\log[a_i(x)/(Z_{\{i\}}^{\rm BP}m_{i\to j}(x))]$ has a minimum and a
maximum over the bond states $x$. Positivity bounds the log error of
one leaf removal within this interval. Combining intervals with the
signed inclusion–exclusion coefficients bounds the total change in
the log estimate. This bounds the pruning error relative to the
unpruned cover with the same messages.

With a $10^{-4}$ log-error budget on three random cubes, the thin
cover kept 449–453 of 455 regions at four sweeps, 368–397 at eight,
and 263 at twelve. The bound and coefficient-assembly prototype
added about 6 ms for the thin cover. Removing every leaf after four
sweeps without applying the bound changed some estimates in the
26-case audit by up to $2.8\times10^{-4}$ in log scalar.

## A joint environment for separated ends

Keep the two perturbed virtual bonds as a joint two-index distribution
and contract the connecting corridor with frozen product caps on its
exterior. The table gives the mixed log response to the two end
perturbations on strong Potts networks with $J=0.88$. Both perturbations
used weights $(1.5,0.5)$. [Thin-window audit](2026-12-19-thin-and-disconnected-patch-windows.md)

| Environment around the ends | 4×4×4, separation 3 | 6×4×4, separation 5 |
| --- | ---: | ---: |
| Disconnected end sites | 0 | 0 |
| Single-file path | 0.04189 | 0.00729 |
| 2×1 cross-section | 0.05629 | 0.01716 |
| 2×2 cross-section | 0.09413 | 0.06104 |
| 3×3 cross-section | 0.16410 | 0.16081 |
| Exact full network | 0.17579 | 0.17588 |

A single-file path can transmit correlations between probes even
though its unperturbed scalar contribution cancels at a BP fixed
point. The 2×2 corridor recovered 54% of the exact response at
separation three and 35% at separation five. Increasing the
cross-section to 3×3 recovered 93% and 91%, with greater contraction
work. This measurement concerns the joint response. The scalar-cover
error comparisons above use unperturbed networks.

## Validation

Scalar references used tensor-by-tensor exact sweeps and independent
spin transfer for every Potts scalar case. Explicit sparse-window
covers agreed with Pepsy `PatchContract` on the seed-17 cube. The
corridor audit checked recovery of the unperturbed scalar when the
four joint entries were summed. The pruning audit checked the
predicted intervals against direct evaluation at every budget.

Scripts and JSON are in `/tmp/pepsy-scalar-square-cube-20261219/`
with the names `window_sparse_probes.py`, `window_corridor_response.py`,
`window_leaf_bounds.py`, `window-sparse-probes.json`,
`window-corridor-response.json` and `window-leaf-bounds.json`.
