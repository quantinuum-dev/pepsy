# 2026-12-24 — Blockwise BP and Gram readiness

Assessed [BP-guided Frontier](../docs/api/boundary/sweeps.md#bp-guided-frontier-experimental)
on `develop` at `816d9840`. Only this working-tree handoff was added.
No package changes, staging, commit or publication in this check.

The [sweep](../src/pepsy/boundary/_bp_frontier.py) applies
[per-bond frames](../src/pepsy/boundary/_frontier_basis.py) before
absorbing patches. A binary bond leaves one direction after fixing
the BP column. Contracting disjoint 2×2 blocks with `qtn.tensor_contract`
and calling `TensorNetwork.fuse_multibonds()` first gives one dimension-four
bond between neighbors. The current Gram code then rotates three directions.
Automatic grouping of arbitrary live legs remains [proposed](../docs/development/plans/k_state_frontier.md).

## Fixed-order probe

Mean absolute relative scalar error at $K=16$ on 6×6 open grids.

| Input | Original graph, 2×2 patches, BP or Gram | Fused blocks, BP | Fused blocks, Gram |
| --- | ---: | ---: | ---: |
| Uniform | 6.28e−6 | 5.61e−5 | 1.13e−6 |
| Lognormal | 4.18e−5 | 6.21e−4 | 2.26e−5 |

Quimb 1.16.0 `TN2D_from_fill_fn`, binary bonds, NumPy float64,
`default_rng(seed)` seeds 0–11 per family, `random` or standard
`lognormal`. Row-major block and within-block orders. Each graph used
one converged D1BP solve shared across bases, tolerance 1e−10, no DIIS.
Environment ranking, power 0.8, reverse cap equal to K, window one.
Compared with exact greedy contraction of the original network.

Gram on fused blocks improved on fused BP in 24/24 cases and on the
original graph in 20/24. Blocking changes the BP graph. Only comparisons
on the same graph isolate the rotation. At K = 256 no rows were pruned
and maximum relative error was below 5.2e−15. Two runs reproduced the
results. No DEM, accelerator or matched-runtime conclusion.

BP Frontier, patch Frontier, Frontier optimizer, guided and Evenbly
checks gave 90 passed and two Torch skips. Both skipped guards passed
in the secondary CPU environment. No full suite run.
