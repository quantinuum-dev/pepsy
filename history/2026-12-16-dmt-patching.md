# 2026-12-16 — DMT patching for MPS and MPO

- Scope: implement user-requested local patch grouping in `DmtOptimizer`
  for pure MPS and density MPO inputs, with shapes, stride and term control.
- Branch / baseline: `develop`, `943a7ea3`; initial working tree clean.
- Commit status: working-tree changes; nothing staged, committed or pushed.

## Implemented

- Optional `patching` configuration plans and verifies a physical connected-
  support cover. Supports multiple shapes, periodic edges, greedy selection,
  patch-count and enumeration budgets, and diagnostic counts.
- Scalar patch targets work for exact MPS gate batches as well as density
  MPOs. Existing normalization remains in the loss. Protected initialization
  retains original small-region constraints.
- Closed-network unit-axis simplification supports long product states
  without NumPy rank-limit failures; open DMRG window axes are retained.
- Updated [API](../docs/api/optimizers/dmt.md#dmt-patching), changelog,
  and [design/audit evidence](../docs/development/notes/2026-12-16-dmt-patching.md).

## Validation

- Focused new tests: 41 passed; two additional directional-gradient and
  scale-invariance cases passed. Existing scalar/dense and closed-contraction
  regressions plus the first 41 new cases: 48 passed.
- Broader DMT/density-fit/geometry/public-API/package selection: **391 passed,
  11 skipped** in 192.57 s. Skips require optional dependencies or hardware;
  details are in `/tmp/pepsy-dmt-patching-domain.log`.
- Default smoke selection: **114 passed** in 30.01 s.
- Full-suite attempt: **1251 passed, 83 skipped**, then interrupted after
  independently reproducing the pre-existing installed-Quimb blocker in
  `test_energy_readout.py::test_envs_shares_one_sweep_and_rebuilds_after_state_change`.
  The standalone test fails at attribute lookup because `TensorNetwork1D`
  lacks `gen_block_environments`, before exercising the changed code. See
  the earlier [record](2026-12-14-dmt-review-fixes.md). No full pass is claimed.
- Ruff `src tests`, whitespace and changed local Markdown link targets passed.
- No speedup claim, GPU validation or full-suite success is implied.
