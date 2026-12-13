# 2026-12-13 — Density norm guard for MPO sandwiches

- Scope covered the trace-one Frobenius bound during ordinary MPO DMT,
  strict rejection and trace-preserving relaxed retries, and the default
  full-sandwich Ising replay.
- Baselines were Pepsy `develop` at `f5e2f2a` and Examples `main`
  at `02e24a2`. The changes are in the working trees.
- The guard is a public option of `MpoOptimizer.apply_mpo_sandwich`.
  The Ising example enables it for the full ZZ sandwich.
- The [5×6 validation record](../docs/development/notes/2026-12-13-dmt-density-norm-guard.md)
  documents the unguarded Schur norm growth and the guarded 120-gate replay.
  Both guarded Torch runs completed with array conversion and SciPy SVD blocked.
- The MPO DMT selection passed 202 tests with one optional CuPy case
  deselected. The public API, package layout and Pauli DMT selection
  passed 154 tests. Six example tests and the default 4×4 replay passed.
- The follow-up made the guard automatic for trace-one targets and moved
  its norm check to the canonical center factor. It reuses the
  Schmidt decomposition across retries. The optimized default passed
  the full native 5×6 replay. The validation record includes paired
  timings and SVD call counts.
- After that optimization, the ordinary DMT selection passed 175 tests
  with one optional CuPy case deselected. The Pauli DMT selection passed
  97 tests, and all six examples tests passed.
