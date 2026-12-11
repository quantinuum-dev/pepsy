# 2026-12-11 — DensityFit vmap and L-BFGS tolerances

- Scope covered the native `vmap` default and automatic L-BFGS stopping
  tolerances. Branch `develop` at baseline `bbf5d7b`. Changes are in the
  working tree.

## What changed

- Verified native Torch and JAX `vmap` on matching closed replica
  contractions and aligned the API and skill documentation with that
  default. Sliced scalar paths retain their memory constraints.
- Torch L-BFGS now honors the fit's relative loss threshold and forwards
  its gradient threshold to native L-BFGS. Finite gradients are checked
  before accepting relative loss convergence.
- Both native L-BFGS solvers read `ftol_rel` and `xtol_rel` aliases. An
  explicit top-level DensityFit gradient tolerance takes priority over a
  conflicting native Torch option. The automatic settings are 500 outer
  steps, `ftol=1e-12`, and `gtol=1e-9`.

## Validation

- The 6×6 Torch CUDA fit reached loss 0.0300212618 in 13 calls with both
  execution paths. Timings and setup are in the
  [benchmark note](../docs/development/notes/2026-12-11-density-fit-batched-lbfgs.md).
- The CUDA-configured batching tests passed. The focused tests check
  default selection, both stopping conditions and aliases, and gradient
  validation before accepting a loss plateau.
- The final focused selection passed 19 cases. In an end-to-end smoke
  fit, both native solvers used the 500-step budget and stopped on the
  first step with an explicit loose `gtol`.
- The broader DensityFit, target, and gradient solver suites passed 394
  cases with three skips. Ruff, skill validation, and `git diff --check`
  passed.
