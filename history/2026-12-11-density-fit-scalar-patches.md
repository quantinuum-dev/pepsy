# 2026-12-11 — DensityFit scalar patch contractions

- Scope was the patch Frobenius objective for pure MPSs evolved by an MPO.
- Branch `develop` at baseline `bbf5d7b`. Changes are in the working tree.

## What changed

- Added `rdm_loss="scalar"` on the MPO-provided MPS gradient path. Closed
  two-copy contractions share the fit's Cotengra planner and reuse target
  exteriors and purities across solver calls.
- Dense readouts remain the default because the eight-layer virtual
  frontier can be large. Local sweeps and warm-up use the dense path.
- Exact local targets are kept when a separate or bond-capped MPS supplies
  the global reference.

## Validation

- Added scalar-versus-dense Torch L-BFGS and JAX layout-reuse regressions.
- DensityFit, target, TDVP, public API, and package-layout suites passed
  with 218 passed and 3 skipped. Ruff and `git diff --check` passed.
- The [development note](../docs/development/notes/2026-12-11-density-fit-scalar-patches.md)
  records gradient, constraint, and default Cotengra tree checks.
