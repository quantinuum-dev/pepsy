# 2026-12-09 — DensityFit stopping defaults

- Scope — Set common stopping defaults for the selectable DensityFit solvers.
- Branch and baseline — `develop`, `b27f9de`.
- Commit status — working-tree edits.

[DensityFit](../src/pepsy/fitting/density.py) supplies `ftol=1e-12` and
`gtol=1e-9` to its first-stage solver. These match the settings in the
8×8 L-BFGS-B, Trust-NCG and Trust-Krylov comparison. Explicit tolerances take
precedence, including zero and aliases supported by the selected solver.
The defaults also apply when callers replace `solver_options` between runs.
See the [DensityFit API](../docs/api/fitting/local.md#densityfit-for-pure-mps-and-density-mpos).

The three DensityFit, target and JAX solver suites passed all 146 CPU tests.
They covered tolerance defaults and overrides, MPS and MPO trust-region
fits, Hessian-vector product budgets, and constrained refinement. Ruff and
Git whitespace checks passed.

The density-MPO follow-up verified both defaults and explicit overrides at
solver dispatch through `run(rho)`. The `run(rho, W)` dense-reference checks
passed for SciPy L-BFGS-B on JAX and Torch, Trust-Krylov on JAX, and Trust-NCG
on Torch. All 23 focused CPU cases passed. The six dispatch and dense-reference
cases passed again on the final worktree, with overrides for both tolerances.
