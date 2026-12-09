# 2026-12-08 — Constrained RDM-first refinement

- Scope — optimize short-patch RDMs, then refine global or larger-patch
  agreement under the fitted short-patch error bound.
- Branch and baseline — `develop`, `2137d687`.
- Commit status — working-tree edits.

`local_slack=0` uses the local objective value itself as the bound. The
second solve starts from the locally fitted state and uses SciPy
`trust-constr` with the shared autodiff callbacks. The API also supports
previous-state seeds, a geometry-wide connected cover, and adjoint action.
The [API guide](../docs/api/fitting/local.md#rdm-first-fit-with-constrained-refinement)
and [implementation note](../docs/development/notes/2026-12-08-density-fit-refinement.md)
describe both solves and their diagnostics.

The combined DensityFit, public API and layout selection passed 76 tests.
