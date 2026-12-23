# 2026-12-22 — K-state and sparse MPS Frontier

- Scope was to commit and publish the Frontier work on Pepsy `develop`.
- Local base `991beb6b`. The fetched `origin/develop` was 15 commits
  ahead at `1ec19c52`. Replayed the single local K-state commit onto
  that base as `62ee73d3`. This handoff accompanies the example commit.

The [K-state API](../docs/api/boundary/sweeps.md#sparse-frontier-sweeps-experimental)
preserves the upstream geometry cache, BP routes, CMI execution and exact
sweep limits. Sparse sweeps reject the dense ceilings and take a retained
assignment budget. [Sparse MPS Frontier](../examples/sparse_frontier/README.md)
is a separate reproducible experiment. It includes the BP basis, a dense
small-cut reference, the saved orders, incremental projection and the
2D/3D comparison scripts. Generated CSVs stay local.

On the updated base, 190 focused API, layout, patch, optimizer and BP
tests passed with three CUDA skips and two existing deprecation warnings.
All 32 sparse example tests passed. The [replay](../examples/sparse_frontier/incremental_check.py)
recomputed 336 small-cut references within 1.2e-14 and reproduced the
24×24 sweep speedup. Verified the quick start and one 3³ comparison
(seed 900). Ruff passed for package, tests and example. The full Pepsy
suite and full benchmark matrix were not rerun for publication.

The [previous comparison](2026-12-22-incremental-3d.md) describes the
limits of 3D segment reuse. A follow-up could rank sweep orders by active
interval length at a matched time budget.
