# 30 December 2026 — Weighted and protected PEPO replay

Implemented the immediate [review recommendations](2026-12-30-pepo-protected-review.md)
on `develop` at `36e993c6`. All changes remain unstaged and uncommitted.
No push. Existing fermionic MPO, DMT and other edits were preserved.

- Added [weighted SVD](../docs/api/optimizers/pepo.md#weighted-svd)
  without trace BP, independent trace and dense diagnostics, actual
  solver and rank information, and optional protected norm growth checks.
- Both paths apply physical gates before weighting. Fixed signed trace
  initialization, virtual scale handling, local reality and boundary
  checks. Cached unchanged BP inputs within each replay. Global BP
  iterations, patch corrections and accelerator support remain separate.
- The [4×4 results](../docs/development/notes/2026-12-30-pepo-weighted.md)
  include the small-cap instability, guard behavior and eight-step errors.
  A converged frozen residual cannot certify physical observables.
- A clean export with the five Python changes passed 268 tests with 26
  optional Torch/JAX skips on Quimb 1.16 across both PEPO optimizer
  modules, operator trace, public API, layout, Pauli DMT and cutoffs.
  Quimb 1.15 with JAX and Torch passed 269 selected tests before the
  final optional guard, then all 65 PEPO protected/weighted tests and
  the density-fit check. Ruff and whitespace checks passed.
- The full run on Quimb 1.16 stopped after 888 passes and 633 skips at
  `test_density_fit_scalar_gate_options_require_a_shared_reference`
  because JAX was absent. This failure reproduced on the unmodified
  baseline and the test passed on the JAX-enabled environment. The
  remainder of the full suite is unverified.
