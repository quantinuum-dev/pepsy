# 2026-12-08 — DensityFit for density MPOs

- Scope — add density MPO fitting to the shared MPS autodiff workflow.
- Branch and baseline — `develop`, `2137d687`.
- Commit status — working-tree edits.

`DensityFit.run` accepts a Quimb density MPO for direct fitting or conjugation
by an evolution MPO. A real Hermitian basis preserves Hermiticity at the
requested cap. The output is normalized to trace one and can have negative
eigenvalues. Both representations share the existing solver and JAX cache.
The [API guide](../docs/api/fitting/local.md#mixed-state-density-mpos) gives
the usage and diagnostic keys.

The [implementation and validation note](../docs/development/notes/2026-12-08-density-fit-mpo.md)
records the dense references, trust-region coverage, and the existing PEPS
test failure reproduced on the baseline.
