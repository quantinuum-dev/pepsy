# Branching sparse MPS · 2026-12-22

At $K=1024,\ \chi=32,\ b=96$ the branching sweep reduced relative error
on 12 of 12 squares and one of five cubes. It took longer than the
[earlier suffix sweep](2026-12-22-frontier-budgets.md) on both sets.

## One weighted edge per interval

The [experimental compiler](../../../examples/sparse_frontier/branching.py)
retains a prefix tree on the left and deterministic continuations on the
right. A pattern starts at its first nonzero symbol, emits one weighted
edge at position $p$, then returns to idle on its last nonzero symbol.

$$
{\color{blue}u}\ \xrightarrow{\;s,\ {\color{purple}w_{usv}}\;}\ {\color{green}v},
\qquad
{\color{purple}w_{usv}}=c({\color{blue}u}\,s\,{\color{green}v}).
$$

The prefix $u$ has one incoming route. The suffix $v$ has one continuation.
Their labels occupy distinct namespaces. This preserves each selected
connected coefficient while allowing disjoint patterns to concatenate.
The compiler can branch at nonidle states. It still has more structure
than an arbitrary sparse MPS with learned transition weights.

- **K** limits the candidate patterns including the vacuum. Insert in
  decreasing magnitude, breaking ties by the encoded word.
- **χ** includes idle. A prefix or suffix already present at a bond costs
  no extra state. Missing states on saturated bonds restrict the range of $p$.
- **b** limits the number of nonzero symbol/destination pairs per state,
  including the idle self-loop. Use the nearest feasible site to the center
  for $p$, or drop the pattern if none fits. The measured $b=96$ cannot
  bind when $D=3$ and $\chi\le32$, since a row has at most $D\chi$ slots.
  The original suffix baseline uses a different selection rule with no
  hard row cap. These measurements compare the two complete algorithms.

The retained transition count is bounded by $m\chi b$. Pattern keys, cache
metadata and temporary products have separate costs. Incremental projection
extends right while a pending prefix could still branch. The projection
can span most of the boundary.

## Exact capacity check

On seven legs with $D=3$, put the weighted edge at the middle site whenever
the interval spans it. Clip its position to the interval otherwise. Up to
three digits identify either side, so $3^3=27$ bond states suffice. A row
has at most $3\times27=81$ outgoing slots. This constructive bound uses
no SVD. The [tests](../../../examples/sparse_frontier/test_branching.py)
also verify the amplitudes of an arbitrary signed set of 2186 nonzero
patterns plus vacuum against an independent tiling recurrence.

Both full-capacity sweeps ($K=4096$) agreed with exact contraction on
all 12 squares to within $10^{-11}$ relative error.

| Sweep | Peak states | Peak row size | Peak transitions | ms | Peak MiB |
|---|---:|---:|---:|---:|---:|
| Suffix | 729 | 1459 | 3279 | 113.6 | 1.74 |
| Branching | 27 | 80 | 2265 | 193.0 | 1.65 |

The 27-fold reduction in bond states saved about 31% of stored transitions
and only about 5% of traced peak memory. Building the branching graph added
work. Storing every coefficient at full capacity still scales exponentially
with width.

## Relative RMSE in percent

Rows fix K and χ. Columns vary b. In the smaller tables, branching settings
are K / χ / b. Suffix settings are K / χ. Peak counts need not occur on
the same step or sample.

### 6×6, D = 3

| K / χ | b = 2 | 4 | 8 | 16 | 32 | 96 | Suffix |
|---|---:|---:|---:|---:|---:|---:|---:|
| 256 / 8 | 0.105 | 0.025 | 0.00835 | 0.00804 | 0.00813 | 0.00813 | 0.0115 |
| 256 / 16 | 0.105 | 0.0276 | 0.00341 | 0.000465 | 0.000504 | 0.000502 | 0.00107 |
| 256 / 32 | 0.105 | 0.0302 | 0.00346 | 0.000397 | 0.000366 | 0.000135 | 0.000145 |
| 1024 / 8 | 0.105 | 0.025 | 0.00835 | 0.00804 | 0.00813 | 0.00813 | 0.0115 |
| 1024 / 16 | 0.105 | 0.0276 | 0.00341 | 0.000462 | 0.000385 | 0.000383 | 0.00106 |
| 1024 / 32 | 0.105 | 0.0302 | 0.00346 | 0.000391 | 0.000247 | 3.35e-7 | 5.98e-5 |

| Method | RMSE % | ms | Peak MiB | Peak patterns | Peak transitions |
|---|---:|---:|---:|---:|---:|
| Suffix 256 / 16 | 0.00107 | 54.6 | 0.62 | 155 | 231 |
| Branch 256 / 16 / 16 | 0.000465 | 66.2 | 0.74 | 227 | 276 |
| Suffix 1024 / 32 | 5.98e-5 | 68.6 | 0.80 | 273 | 408 |
| Branch 1024 / 32 / 96 | 3.35e-7 | 130.6 | 1.23 | 1024 | 1102 |
| BP + 1024 assignments | 2.51e-6 | 32.5 | 1.10 | 1024 | — |
| Dense MPS χ = 32 | 1.62e-13 | 4.1 | 0.21 | — | 3825 |

### 3×3×3, D = 3

| K / χ | b = 2 | 4 | 8 | 16 | 32 | 96 | Suffix |
|---|---:|---:|---:|---:|---:|---:|---:|
| 256 / 8 | 0.017 | 0.0179 | 0.0159 | 0.0224 | 0.0224 | 0.0224 | 0.0244 |
| 256 / 16 | 0.0172 | 0.0131 | 0.0127 | 0.0125 | 0.0143 | 0.0143 | 0.014 |
| 256 / 32 | 0.0172 | 0.0112 | 0.0124 | 0.00816 | 0.00826 | 0.00738 | 0.00745 |
| 1024 / 8 | 0.017 | 0.0177 | 0.0171 | 0.0206 | 0.0206 | 0.0206 | 0.0227 |
| 1024 / 16 | 0.0171 | 0.011 | 0.0125 | 0.0141 | 0.0147 | 0.0147 | 0.0114 |
| 1024 / 32 | 0.0171 | 0.0111 | 0.00903 | 0.00942 | 0.00806 | 0.00852 | 0.00456 |

| Method | RMSE % | ms | Peak MiB | Peak patterns | Peak transitions |
|---|---:|---:|---:|---:|---:|
| Suffix 256 / 16 | 0.014 | 76.6 | 10.09 | 194 | 328 |
| Branch 256 / 16 / 16 | 0.0125 | 100.6 | 7.05 | 215 | 336 |
| Suffix 1024 / 32 | 0.00456 | 147.4 | 25.16 | 493 | 771 |
| Branch 1024 / 32 / 96 | 0.00852 | 369.0 | 41.84 | 924 | 1133 |
| BP + 1024 assignments | 0.00346 | 47.9 | 2.63 | 1024 | — |
| Dense MPS χ = 32 | 2.91e-5 | 60.1 | 12.28 | — | 22182 |

The larger 3D cut exposes up to 13 legs. At $K=1024,\chi=32,b=96$
the extra retained patterns on the cubes did not improve aggregate error.
On these inputs dense MPS remains a stronger time/accuracy baseline.
Greedy pattern insertion is sensitive to order and signed cancellation.
Increasing b does not guarantee a smaller error.

## Reproduction

[Run instructions](../../../examples/sparse_frontier/README.md#quick-start)
and [driver](../../../examples/sparse_frontier/branching_bench.py).
823 evaluations across 17 positive random open grids, including 624 with
branching enabled. The squares used seeds 0–11 and a saved Cotengra order.
The cubes used seeds 900–904 and a layer order. Each method used the same
site order per shape and the exact greedy reference. Error is
$100\sqrt{\operatorname{mean}[(\hat Z/Z-1)^2]}$. No beam bound was unresolved
at the fixed prefix beam of 4096. That diagnostic covers top-K candidate
search only. Subsequent pattern rejection remains approximate.

Times are warmed CPU medians with one BLAS thread. Trial order was shuffled.
BP-based methods include the same D1BP solve. Plans are reusable and excluded.
Memory is a separate `tracemalloc` pass on the first seed per grid, including
the solve when used. Native workspace can be missing. These results do not
establish performance on larger networks or other tensor distributions.

**Compatibility.** Prototype in the examples only. Reused the
[upstream audit](2026-12-22-patch-frontier.md#upstream-audit) in the same
environment and checked the installed CSR and BP signatures. NumPy 2.5.2,
SciPy 1.18.0, Quimb 1.15.0, Cotengra 0.8.5.dev2+g6d7f7578b,
Autoray 0.8.4 and Symmray 0.5.1.dev5+g2105c828f. No dependency or public
package API change.
