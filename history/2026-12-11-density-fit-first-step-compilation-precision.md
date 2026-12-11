# 2026-12-11 — First-step JAX compilation and L-BFGS precision

- Scope covered repeated evolution fits and DensityFit L-BFGS defaults.
  Branch `develop` at baseline `bbf5d7b`. This work is included in the
  DensityFit objectives and compilation reuse commit.

## What changed

- Native JAX L-BFGS now compiles JAX-backed target and candidate readouts
  during the first fit for a layout. Compatible evolution steps reuse
  those programs alongside the compiled solver kernels.
- DensityFit L-BFGS defaults to `complex128` working precision, 500 steps,
  `ftol=1e-12`, and `gtol=1e-9`. `dtype=None` infers precision from the inputs,
  and `dtype="complex64"` explicitly requests single precision.

## Validation

- [The three-step probe](../docs/development/notes/2026-12-11-density-fit-compilation-reuse.md#first-fit-readout-compilation)
  used changing MPO data and loss weights. It reused all four compiled
  solver and readout programs after step one. The final fit agreed with
  a fresh fit and all losses agreed with dense calculations.
- The focused compile and precision selection passed 14 cases. A JAX CUDA
  evolution reused its program on the second complex128 fit. A Torch CUDA
  check verified default complex128 and the explicit complex64 override.
- The CPU run of `test_density_fit.py`, `test_density_fit_targets.py`, and
  `test_gradient_solver_jax.py` completed successfully.
- The publication check of the public API, gradient solvers, and MPS
  compression and normalization had 442 passes. The two failures, the
  long-range one-site DMRG seed rank and MPO compression timing tests,
  also failed on `bbf5d7b` with the same assertions. Ruff, the skill
  catalog, and the staged whitespace check passed.
