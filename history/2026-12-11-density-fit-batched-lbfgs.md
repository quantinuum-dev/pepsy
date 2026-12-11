# 2026-12-11 — DensityFit replica batching and L-BFGS budget

- Scope covered Torch and JAX batching experiments, faster scalar L-BFGS
  execution, and a default budget of 500 steps for DensityFit L-BFGS.
- Branch `develop` at baseline `bbf5d7b`. Changes are in the working tree.

## What changed

- Use an explicit batch index for exact Torch and JAX CUDA replica
  contractions and `vmap` for JAX CPU. Preserve each scalar Cotengra path
  and bound each batch.
- Share the Torch solver trace with diagnostics and reduce accelerator
  synchronization for gradient checks.
- Honor Torch's native gradient tolerance in the outer loop and keep
  explicit `n_steps` overrides. The default trust-region budget stays 100.

## Validation

- [Benchmarks](../docs/development/notes/2026-12-11-density-fit-batched-lbfgs.md)
  include warm value-and-gradient timings, compilation costs, and an
  end-to-end Torch CUDA fit. The grouped and scalar values and gradients
  agreed to roundoff.
- The 20 focused tests passed. Both native L-BFGS solvers received the
  500-step budget and reported gradient convergence after one step on an
  exact identity-target fit.
- DensityFit, target, and gradient solver suites reported 386 passed and
  three skipped before the final CUDA batching selection. The backend
  comparison checks exercise both JAX batch implementations.
- After the CUDA selection, the focused CPU run passed 21 cases and the
  CUDA-configured run passed three backend comparisons. A native JAX CUDA
  fit selected the explicit batch index and reduced loss in one outer step.
