# Sparse patch frontiers · 2026-12-22

The [experimental API](../../api/boundary/sweeps.md#sparse-frontier-sweeps-experimental)
targets real nonnegative closed networks. Baseline `develop` at `991beb6b`.
The [regressions](../../../tests/test_patch_frontier.py) cover overlapping
patches, exact and sampled cuts, hyperindices, scales, ordering and input limits.

## Numerical decisions

- **Adopt** the ordered patch plan. Group retained labels by just the inputs
  touching the next patch, condition those indices, sum the interior and merge
  equal labels before pruning. A 64-leg test keeps 64 rows without allocating
  the joint array. The local tensor over newly opened legs can still be large.
- **Adopt** binary log weights. For prefixes $(10^{200},10^{-200})$ and reversed
  continuations the exact contraction is 2. Normalizing the prefixes in linear
  float64 arithmetic erased a viable path. Use integer intervals for systematic
  sampling so extreme ratios retain support. The local dense contraction and
  final scalar still have floating-point range limits.
- **Prototype** Cotengra order search. Compare forward and reversed tree leaves
  with connected traversals using leaf position as a tie-breaker. Score the
  peak joint cut dimension, branch count bound and mean log dimension.
  Candidate scores never require an exact full contraction.
- **Defer** signed arrays, device kernels, grading and open outputs. No dense
  coercion of Symmray or differentiated tensors.

## Original dictionary sweep on 6 by 6 lattices

Open spatial boundaries, CPU float64. The classical model used Quimb's
single-layer Ising builder at $\beta=0.44$, unit coupling and zero field.
The unpruned reference gave $\log Z=31.564145959482$. A row sweep needed 128
entries at its widest cut. A local Hadamard change of basis on both ends of
each bond reduced the exact support to 64. The basis change is external to
the sweep.

The transverse-field example used $J=h=\beta=1$ with four periodic time
slices. One patch introduces each spin via a vector of ones and absorbs
all bonds to earlier spins. Each spatial pair contributes
$e^{z_i z_j/4}$ and each time pair contributes
$\langle z'|e^{X/4}|z\rangle$. A fixed Cotengra-derived order exposed up to
23 spin indices. The independent column-transfer and exact hypergraph
contractions gave $\log Z_4=67.675442349696$. This checks the discretized
network only.

| Generic reweighted sweep, K = 64 | Relative RMSE | Mean signed relative error |
| --- | ---: | ---: |
| Prefix weights | 48.19% | −5.99% |
| Local lookahead, exponent 0.8 | 12.18% | −3.77% |

Each row uses seeds 0–31. Errors compare single runs to the same exact
scalar. These figures depend on the order and representation. The generic
runner does not merge globally flipped spins. The [order and sampling
tests](../../../tests/test_patch_frontier.py) exercise the estimator
independently of these measurements.

## Vectorized engine and Quimb adapter

**Adopt for experimental use.** [FrontierOptimizer](../../../src/pepsy/boundary/frontier_optimizer.py)
implements Cotengra's `search` protocol. An unsliced linear tree supplies
`get_contractor` for sparse execution on current arrays. Its path alone
has dense semantics. The installed Cotengra bypasses custom optimizers on
one or two operands. Use the explicit patch runner for these cases.

The [sparse kernels](../../../src/pepsy/boundary/_frontier_kernels.py)
gather implicit deltas, batch local contractions over a shared state
index, and sum repeated assignments with log-addition. Only the discrete
selection uses ranking or systematic sampling. Prefix sums for sampling
use arbitrary-size integer intervals to preserve very small probabilities.
Power-of-two scales are removed before scoring when representable without
losing positive entries. This fixed all four paired scaling checks in the
[seeded regression](../../../tests/test_frontier_optimizer.py). Changed
rounding and ticket intervals can change realizations relative to the
[original reference](../../../tests/_frontier_reference.py).

### Classical comparison

Use the same zero-field Ising builder as above. The optimizer and reference
use the same order from `optimize="greedy"` inside `FrontierOptimizer`
with `selection="reweighted"` and `lookahead=0.8`. This fixes the tree
for comparisons. The default optimizer searches multiple trees.
The 6×6 sweep reached width 8 at K = 64 and 10×10 reached width 13 at
K = 256. Exact greedy log partition functions were 31.564145959482 and
89.618404735944.

| Method | 6×6 ms | 6×6 KiB | 6×6 error | 10×10 ms | 10×10 KiB | 10×10 error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact greedy | 0.24 | 42 | reference | 0.73 | 240 | reference |
| Boundary MPS, $\chi=8$ | 3.44 | 131 | $1.2\times10^{-15}$ | 11.86 | 311 | $1.55\times10^{-6}$ |
| D1BP | 4.54 | 282 | 62.51% | 13.24 | 720 | 96.71% |
| Dictionary sweep | 5.35 | 627 | 7.75% | 80.62 | 2010 | 14.77% |
| Vectorized `PatchContract` | 2.17 | 99 | 7.94% | 21.36 | 412 | 13.93% |
| `FrontierOptimizer` | 2.47 | 167 | 7.94% | 22.32 | 602 | 13.93% |

Timings are medians of seven warm CPU runs with one BLAS thread and
seed 42. Search time is excluded. Peak allocations use `tracemalloc` on
a separate warm call, which can miss native workspaces. Errors are relative
to exact $Z$, using single-run RMSE over seeds 0–31 for sampled methods and
absolute relative error for deterministic methods. Boundary MPS used
`contract_flat` with cutoff $10^{-12}$ and greedy final contraction.
`one_norm_bp(method="d1bp")` converged at tolerance $10^{-9}$ within 200
iterations. Exact contraction was fastest on both small lattices.

### Transverse-field comparison

Repeating the four-slice 6×6 test above with the same explicit patches,
order, lookahead 0.8 and seeds 0–31 gave the following errors relative
to the exact discretized scalar. These results use `PatchContract`.

| K | Relative RMSE | Mean signed relative error | Worst absolute relative error |
| ---: | ---: | ---: | ---: |
| 64 | 11.89% | +1.73% | 28.79% |
| 256 | 3.36% | +0.04% | 7.20% |

The largest cut had 23 spin indices. The 2×2 two-slice check agreed with
the exact value to floating-point precision at K = 64. No continuum or
large-system accuracy claim follows from these finite tests.

## Upstream audit

Python 3.12, NumPy 2.5.2, Quimb 1.15.0, Autoray 0.8.4, Cotengra
0.8.5.dev2+g6d7f7578b, Cotengrust 0.2.1 and Symmray 0.5.1.dev5+g2105c828f.
Checked installed `TensorNetwork.contraction_tree`, `isel`, single-tensor
traces, `ContractionTree.get_leaves_ordered`, `node_to_input` and the
callable objective's trial fields. No compatibility shim or dependency update.

Consulted the [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html),
[Autoray dispatch](https://github.com/jcmgray/autoray),
[Cotengra documentation](https://cotengra.readthedocs.io/en/latest/),
[Cotengra changelog](https://cotengra.readthedocs.io/en/latest/changelog.html),
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
and [Symmray repository](https://github.com/jcmgray/symmray).
