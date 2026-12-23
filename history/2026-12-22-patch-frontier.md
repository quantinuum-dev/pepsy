# 2026-12-22 — Sparse patch contraction

- Scope was to integrate the experimental K-state sweep into `PatchContract`.
- Branch `develop` started at `991beb6b`.
- Changes remain local, unstaged and uncommitted. No push.

## Changes and decisions

The [patch API](../docs/api/boundary/sweeps.md#sparse-frontier-sweeps-experimental)
keeps existing defaults. The [sweep](../src/pepsy/boundary/frontier.py) sums
each patch interior and merges equal labels before pruning. Binary log weights
preserve small prefixes with large continuations. Deterministic top-K and
reweighted sampling share optional local lookahead and per-patch diagnostics.
[Order search](../src/pepsy/boundary/frontier_order.py) scores Cotengra trees
for sequential sweeps. Model-specific basis and symmetry changes stay external.

## Validation and limits

- 136 focused tests passed, including 28 [frontier tests](../tests/test_patch_frontier.py).
  The separate default smoke run passed 114 tests. Both reported two existing
  alias deprecations. Ruff passed for `src` and `tests`.
- 180 random, unpruned small-network comparisons agreed with exact contraction.
  See [6 by 6 checks and dependency audit](../docs/development/notes/2026-12-22-patch-frontier.md).
- Only closed nonnegative real NumPy networks are supported. K bounds the
  retained table. Local workspace can exceed K, and sampled results can vary
  substantially. A useful follow-up is to benchmark accuracy against runtime
  across orders and budgets on the same fixed networks.
