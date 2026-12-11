# 2026-12-11 — Reuse compilation across DensityFit steps

- Scope covered JAX and Torch compilation and reuse across evolution fits.
- Branch `develop` at baseline `bbf5d7b`. Changes are in the working tree.

## What changed

- Cache native JAX L-BFGS value, gradient, and scan kernels for compatible
  DensityFit objectives. Pass current targets and the step budget as inputs.
- Keep four recent loss and target layouts on each fitter. Preserve fresh
  optimizer state and target arrays at every call.
- Measure a Torch FX and Inductor prototype with dynamic target arrays.
  Retain the existing Torch trace as the production path given the cold cost.

## Validation

- [Compilation measurements](../docs/development/notes/2026-12-11-density-fit-compilation-reuse.md)
  record fresh-target checks and JAX compilation counts.
- The JAX solver and gradient regression suites passed all 143 tests.
  The focused fitting and target selections had 49 passes and four skips.
  Ruff, the skill catalog, and `git diff --check` passed.

## Default reuse and precision follow-up

- Cache the Torch scalar L-BFGS contraction program with the fitter's
  layout. Bind fresh tensors and weights on each fit and prepare
  target-only operations once per fit.
- Seven runs across two Torch bond layouts required two traces and
  matched the baseline losses. A dense-reference regression verifies
  reused programs with different cap ranks, targets, and patch weights.
- Native Torch and JAX adaptive gate tests covered the `complex128`
  working default and explicit `complex64` override. The default iteration
  budget and tolerance checks passed for both backends.
- The full DensityFit, target, and JAX solver suites had 242 passes and
  11 skips. On CPU, the JAX fit also promoted the input with global x64
  disabled and restored that setting after the solve.
