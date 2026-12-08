# 2026-12-07 — DensityFit contraction reuse and 1D Ising

- Scope — improve the contraction and autodiff costs and run the global
  versus global + local comparison for a transverse-field Ising chain.
- Branch and baseline — `develop`, `bbaff40e`, with the initial DensityFit
  implementation already in the working tree. Working-tree edits.

DensityFit reuses the Pepsy Cotengra planner and passes fresh tensor arrays
to compiled JAX host-solver derivatives. The same layout was used on the
last eight steps of the benchmark after initial bond growth. The [audit and
benchmark](../docs/development/notes/2026-12-07-density-fit.md#1d-transverse-field-ising-quench)
records the contraction estimates and errors at bond caps two and four.
The benchmark compares both fits against full propagation with the same
MPO and reports the remaining MPO error against the exact Hamiltonian.

The FIT, solver and API selection passed 325 checks, and the contraction
dependency selection passed five. Ruff, whitespace and new documentation
links passed. The broader suite was interrupted after 711 passed and 71
skipped, with no failures reported up to that point.
