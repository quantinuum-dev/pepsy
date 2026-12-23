# Sparse Frontier budgets · 2026-12-22

**At fixed $\chi$, increasing $K$ soon gave little improvement.** With
$K=256,\ \chi=32$, the sparse sweep reduced absolute error relative to
BP with 256 complete assignments on 10 of 12 squares and 4 of 5 cubes.
The same-order dense MPS was faster and more accurate at $\chi=16$ on both
ensembles. These are small positive grids with exact references.

## What each limit controls

1. Project to the vacuum and at most $K-1$ connected interval patterns.
2. Sweep the virtual bonds from left to right. Each state $a$ is either idle
   or a unique unfinished suffix. For a core $A_i$, sum across emitted symbols
   using absolute transition weights. Contract from each side to the cut.

$$
M_i=\sum_s|A_i^s|,\qquad
{\color{purple}S_a} =
{\color{blue}(e_0^\top M_1\cdots M_i)_a}
{\color{green}(M_{i+1}\cdots M_m e_0)_a}.
$$

3. Keep idle and up to $\chi-1$ suffixes with the highest scores. Remove
   all patterns crossing a discarded state. Keep the original signed
   coefficients of the survivors. Update the incremental cache accordingly.

The [implementation](../../../examples/sparse_frontier/sparse_paths.py)
sums over disjoint intervals using the deterministic suffixes. A right
environment depends only on patterns starting after that suffix ends.
The [tests](../../../examples/sparse_frontier/test_k_chi.py) independently
rebuild the absolute transfer matrices after each decision. This score
measures path mass **inside the current boundary**. It ignores cancellation
and the remaining tensor network. Neither stage optimizes scalar error.

## A ceiling on stored patterns

A connected pattern is specified by its first occupied position, one of
$D-1$ nonzero symbols there, and a suffix. With $j$ remaining digits there
are at most $\min(\chi,D^j)$ suffixes including idle. At width $m$ this gives

$$
{\color{purple}K_{\rm retained}}\leq
\min\!\left({\color{blue}K},\ 1+(D-1)
\sum_{j=0}^{m-1}\min({\color{green}\chi},D^j)\right).
$$

The extra one is the protected vacuum. Disjoint intervals can combine to
represent many more complete assignments. This bound is specific to this
deterministic suffix representation.

| χ | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|
| Width 7, D = 3, ceiling | 49 | 89 | 155 | 273 | 465 |
| Observed peak at K = 4096 | 49 | 89 | 155 | 273 | 465 |
| Width 13, D = 3, ceiling | 97 | 185 | 347 | 657 | 1233 |
| Observed peak at K = 4096 | 89 | 167 | 329 | 605 | 1038 |

A dense MPS can represent any seven-leg $D=3$ tensor with bond dimension
at most $3^3=27$ by matrix rank. The uncapped sparse sweep used up to
729 states on the same width. A suffix label and a singular vector give
very different ways to share information. Larger K can still change the
candidate set before the state cap is applied.

## Relative RMSE in percent

BP + K keeps full assignments in the same dual BP basis, including zero.
No cap removes only the virtual-state limit.

### 6×6, D = 3

| K / χ | 4 | 8 | 16 | 32 | 64 | No cap | BP + K |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.0422 | 0.0102 | 0.00783 | 0.00746 | 0.00746 | 0.00746 | 0.0129 |
| 256 | 0.0416 | 0.0115 | 0.00107 | 0.000145 | 0.000136 | 0.000135 | 0.000419 |
| 1024 | 0.0416 | 0.0115 | 0.00106 | 5.98e-5 | 7.90e-6 | 3.35e-7 | 2.51e-6 |
| 4096 | 0.0416 | 0.0115 | 0.00106 | 5.98e-5 | 7.89e-6 | 1.67e-13 | 2.77e-13 |

| Method | RMSE % | ms | Peak MiB | Peak nonzeros |
|---|---:|---:|---:|---:|
| BP | 0.13 | 20.7 | 0.43 | — |
| BP loops 4 | 0.00395 | 36.3 | 0.66 | — |
| BP loops 6 | 0.00375 | 70.8 | 0.74 | — |
| BP + K = 256 | 0.000419 | 25.7 | 0.62 | — |
| Sparse 256 / 32 | 0.000145 | 59.1 | 0.73 | 388 |
| Sparse 256 / no cap | 0.000135 | 57.3 | 0.75 | 443 |
| Sparse 4096 / 64 | 7.89e-6 | 88.3 | 1.18 | 696 |
| Sparse 4096 / no cap | 1.67e-13 | 92.4 | 1.62 | 3279 |
| MPS χ = 8 | 0.000242 | 3.7 | 0.09 | 738 |
| MPS χ = 16 | 8.44e-9 | 3.9 | 0.14 | 1812 |
| MPS χ = 32 | 1.62e-13 | 4.1 | 0.21 | 3825 |

### 3×3×3, D = 3

| K / χ | 4 | 8 | 16 | 32 | 64 | No cap | BP + K |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.0202 | 0.0166 | 0.0152 | 0.0161 | 0.0161 | 0.0161 | 0.0153 |
| 256 | 0.0267 | 0.0244 | 0.014 | 0.00745 | 0.00907 | 0.00906 | 0.0149 |
| 1024 | 0.0268 | 0.0227 | 0.0114 | 0.00456 | 0.00109 | 0.00105 | 0.00346 |
| 4096 | 0.0268 | 0.0226 | 0.0112 | 0.00432 | 0.000204 | 0.000109 | 0.000177 |

| Method | RMSE % | ms | Peak MiB | Peak nonzeros |
|---|---:|---:|---:|---:|
| BP | 0.0154 | 21.7 | 0.44 | — |
| BP loops 4 | 0.000381 | 51.0 | 0.73 | — |
| BP loops 6 | 0.000463 | 245.2 | 1.03 | — |
| BP + K = 256 | 0.0149 | 29.3 | 1.02 | — |
| Sparse 256 / 32 | 0.00745 | 85.3 | 19.20 | 503 |
| Sparse 256 / no cap | 0.00906 | 86.3 | 19.87 | 665 |
| Sparse 4096 / 64 | 0.000204 | 397.6 | 50.73 | 1616 |
| Sparse 4096 / no cap | 0.000109 | 523.3 | 56.57 | 8617 |
| MPS χ = 8 | 0.0108 | 7.6 | 0.96 | 1890 |
| MPS χ = 16 | 0.000541 | 17.9 | 3.23 | 6420 |
| MPS χ = 32 | 2.91e-5 | 60.1 | 12.28 | 22182 |

The 3D cap at 32 improved RMSE at K = 256 on this small sample. It improved
three individual cubes and worsened two. At K = 4096, capping at 64 cut
peak transitions from 8617 to 1616. Traced peak memory fell only from
56.57 to 50.73 MiB. Temporary projections can dominate memory.

## Measurement scope

- [Driver](../../../examples/sparse_frontier/k_chi.py) and
  [reproduction commands](../../../examples/sparse_frontier/README.md).
  Independent uniform positive entries on open grids. Seeds 0–11 for 2D,
  900–904 for 3D. The square uses a saved Cotengra order. The cube uses
  layer order. Both boundary methods share leg permutations. Conventional
  MPS uses the original basis, QR and local SVD.
- For each method, $100\sqrt{\operatorname{mean}[(\widehat Z/Z-1)^2]}$
  uses exact greedy contraction as reference. Its median time was 0.60 ms
  on the squares and 22.22 ms on the cubes. The grid measures compression
  quality on tractable inputs. It demonstrates no speed advantage over exact
  contraction. All 408 sparse runs used a fixed prefix beam of 4096.
  No step had an unresolved prefix bound. The χ projection is still greedy.
- Median wall time with one BLAS thread, warmed dispatch and loop geometry.
  Trial order was shuffled per input. Each BP method includes the same
  D1BP solve. Virtual-state selection includes the full scan of K candidates.
  Setup of the reusable order and plan is excluded. Loop degrees count
  excited bonds. No loop terms were skipped.
- Peak nonzeros count all retained core entries with nonzero values,
  maximized across steps and samples. Peak memory is a separate
  `tracemalloc` pass on seed 0 or 900 including BP when used. Cached
  geometry and native allocations may be absent. Counts and memory need
  not peak on the same input.

## Compatibility

Prototype only, based on `c750c012`. Reused the
[Frontier upstream audit](2026-12-22-patch-frontier.md#upstream-audit)
in the same environment. Checked the local BP and contraction signatures.
NumPy 2.5.2, SciPy 1.18.0, Quimb 1.15.0, Cotengra 0.8.5.dev2+g6d7f7578b,
Autoray 0.8.4 and Symmray 0.5.1.dev5+g2105c828f. No dependency or public
Pepsy API changes.
