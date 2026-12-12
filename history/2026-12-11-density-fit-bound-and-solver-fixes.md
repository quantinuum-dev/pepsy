# 2026-12-11 — DensityFit bound and solver fixes

- Scope covered the three findings in the overall DensityFit review. Branch
  `develop` at baseline `33e2598`. The commit covers the RDM bounds, Torch
  L-BFGS termination, and the TDVP retraction center.

## What changed

- For absolute RDM constraints and the short-patch RDM-first fit, subtract
  matching normalized patch blocks before squaring. Keep the MPO/MPS
  layers and limit the open output to 4096 entries per block.
- Propagate explicit zero `ftol` or `ftol_rel` to the native Torch L-BFGS
  change threshold. An explicit `tolerance_change` still takes precedence.
- Normalize TDVP retractions at the rightmost MPS center produced by the
  left-to-right truncation sweep.

## Validation

- Adopted the [Quimb index selection API](https://quimb.readthedocs.io/en/latest/autoapi/quimb/tensor/tensor_core/index.html)
  with the installed Quimb 1.15.0, Autoray 0.8.4, Cotengra
  0.8.5.dev2+g6d7f7578b, and Symmray 0.5.1.dev5+g2105c828f. Torch's lazy
  path uses size-one slices for static selections. JAX uses a traced loop
  for sliced outputs.
- The complex64 three-site repro had a dense patch error of about `2e-8`
  against a `1e-12` bound. The corrected initial check rejects this point.
  A Torch L-BFGS probe with sliced outputs fit the same target and matched
  the dense residual path. The CUDA Torch probe returned complex64 tensors
  on `cuda:0` and a dense patch error of `1.64e-23`. A seven-site patch
  produced at most 4096 open entries per block and rejected the same
  infeasible seed.
- The focused TDVP checks passed dense timestep and canonical-center
  comparisons. The gradient solver groups passed all 224 cases. Ruff
  and both skill checks passed.
- The three-step soft scalar JAX fit reused both compiled solver kernels
  and readouts after the first step. The final fit agreed with a fresh fit.
- The combined run had 420 passes and three JAX GPU skips. Its two failures
  came from an interim quadratic test whose step reflected the iterate
  across the minimum. The corrected tests passed in the 224-case solver
  run. The final three bounded-loss cases passed on JAX and Torch.
- The publication review checked reordered, noncontiguous patches on a
  `2 x 3 x 2 x 2` chain with an independent global reference. Hard and
  RDM-first residuals matched dense calculations on JAX and Torch with
  block sizes from one entry to an unsliced output.
- The final publication run passed all 241 selected solver, TDVP, RDM
  bound, RDM-first refinement, and soft scalar loss tests.
