# 2026-12-13 — Direct MPO DMT replay API

- Scope covered truncation naming, layout-aware square-lattice regions, and
  physical errors for ordinary MPO DMT.
- Branch `develop` started at `82b3b12`. Changes are in the working tree.
- `protected-svd` names the original split. The `paper` alias uses the same
  numerical path. Explicit regions select optimized truncation by default.
- `MpoOptimizer.dmt_lattice_regions` resolves a 2D mapper through the active
  storage layout. The periodic setting describes the physical lattice.
- `dmt_measure_errors` records distances to each exact post-gate target.
  Whole-update diagnostics compare MPOs in a common canonical ordering.
  With preservation verification disabled, full and routed gates use two
  regional contractions per measured update.
- The focused replay, cost, preservation, and interval selection passed
  62 tests. The API and layout selection with two replay checks passed
  59 tests. The documented 3×3 periodic L-region example also ran on CPU.
  A broader selection had 241 passes and one obsolete private-module test
  hook. The corrected test passed in the focused rerun.
  Validation used Quimb 1.15.0, Autoray 0.8.4, Cotengra
  0.8.5.dev2+g6d7f7578b, and Torch 2.14.1+cu126.

[MPO replay guide](../docs/api/optimizers/mpo.md#dmt-gate-stream-replay)
