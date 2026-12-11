# 2026-12-11 — DensityFit scalar defaults and grid timings

- Scope covered default selection for the MPO-to-MPS patch objective,
  Torch L-BFGS performance on 5×5 and 6×6 grids, and the DensityFit skill.
- Branch `develop` at baseline `bbf5d7b`. Changes are in the working tree.

## What changed

- `rdm_loss="auto"` uses closed scalar replica contractions for eligible
  MPO-provided fits. `rdm_loss="dense"` selects matrix readouts.
- Torch L-BFGS traces the existing Cotengra paths once per fit. Autoray
  shares operations across patches and folds fixed target computations.
- The skill records the exact contraction, scope, cache, and seed rules.

## Validation

- [Grid timings](../docs/development/notes/2026-12-11-density-fit-scalar-grids.md)
  record CPU and CUDA speedups against eager scalar contractions, cold
  and warm path costs, a canonical-seed check, and a higher-bond probe.
- Scalar Torch and JAX tests, the skill and catalog validators, Ruff, and
  `git diff --check` passed.
- Across the DensityFit, target, TDVP, and API suites, 223 cases passed with
  three skips before two default-transition fixes. The dense-only readout
  test now selects the dense path explicitly. Invalid evolution MPO targets
  retain their existing diagnostic. Both cases passed the focused rerun.
- The complete `tests/test_density_fit.py` rerun passed all 58 cases.
