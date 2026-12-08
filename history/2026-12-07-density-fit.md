# 2026-12-07 — DensityFit

- Scope — add `pepsy.fitting.DensityFit` and prepare use with higher-order
  MPO time evolution.
- Branch and baseline — `develop`, `bbaff40e`. Working-tree edits.

The new class fits a normalized dense MPS using a layered MPO–MPS target,
patch density matrices, and weighted MPO observables. Ordinary FIT provides
the warm start. The existing autodiff solver refines the candidate at fixed
ranks. The [API guide](../docs/api/fitting/local.md#densityfit-for-mpo-time-steps)
shows repeated time steps with a commutator observable.

The [contraction audit](../docs/development/notes/2026-12-07-density-fit.md)
records the installed versions and backend behavior. Six DensityFit tests
passed. The preceding FIT/JAX solver selection passed with 120 tests, and the
public API and package layout selection passed with 55 tests. Ruff and
whitespace checks passed. These are focused CPU checks.
