# 2026-12-14 — Global fidelity in RDM-first DMT refinement

Worked on Pepsy `develop` at `34565e8` with the existing DMT edits.
The changes are uncommitted.

- `refine_objective="fidelity"` selects the global normalized infidelity
  for the second stage of a `local_slack` fit. The density-MPO option
  reports squared Hilbert–Schmidt distance alongside the fidelity. With
  the default objective, density-MPO refinement still minimizes the
  squared distance. MPS refinement uses infidelity in either case.
- The first solve still minimizes the short-patch mean squared RDM error.
  The second solve uses the same hard upper bound and acceptance check.
  `refine_solver="mma"` selects NLopt's nonlinear inequality solver.
  [DmtOptimizer API](../docs/api/optimizers/dmt.md#rdm-first-mma-refinement)
  · [NLopt Python reference](https://nlopt.readthedocs.io/en/latest/NLopt_Python_Reference/#nonlinear-constraints).
- A two-site complex128 Torch CPU density MPO at $\chi=1$ used the same
  finite-step evolution MPO throughout. The zero-slack MMA fit raised
  independently checked Hilbert–Schmidt fidelity from 0.678900 to
  0.993353. The RDM error was $3.53693350\times10^{-5}$ under the
  first-stage bound of $3.53693363\times10^{-5}$. The regression also
  checks 5% slack, the trace, the bond cap, and the reported objectives.

Focused numerical refinement checks and the public API and package
layout checks passed. Ruff and `git diff --check` passed.
