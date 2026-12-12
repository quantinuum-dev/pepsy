# 2026-12-11 — DensityFit MMA refinement

- Scope covered the RDM-first solver default and a 4×4 comparison. Branch
  `develop` at baseline `fbfd1eb`. Changes are in the working tree.

## What changed

- `refine_solver="auto"` selects NLopt MMA for RDM-first refinement when
  available and falls back to SciPy `trust-constr`. Explicit hard-bound
  fits default to `trust-constr`. Callers can select either refiner.
- Both methods reuse the same autodiff objective and constraint callbacks.
  The fit retains the best feasible candidate and reports the method it
  actually used.

## Validation

- Adopted NLopt 2.11.0's gradient and nonlinear inequality callbacks and
  checked them against its Python API. Compared with SciPy 1.17.1 on the
  same layered target, seed, and measured constraint.
  [NLopt Python reference](https://nlopt.readthedocs.io/en/latest/NLopt_Python_Reference/#nonlinear-constraints)
- On the [4×4 MPO step](../docs/development/notes/2026-12-11-density-fit-mma-refinement.md),
  MMA achieved lower feasible infidelity than `trust-constr` at zero and
  5% slack for both tested CPU bond caps. Independent dense checks covered
  the returned CPU and CUDA fits. The timings cover warm refinement.
- All 17 targeted pytest cases passed. They covered default MMA, explicit
  solver selection, the optional-dependency fallback, and hard bounds.
  Ruff, the skill validators, and the whitespace check passed.
