# 2026-12-07 — DensityFit local-first experiment

- Scope — fit local patch densities first, then recover fidelity within a
  density-error budget and compare the result on the 20-site Ising chain.
- Branch and baseline — `develop`, `bbaff40e`, with DensityFit already in
  the working tree. Working-tree edits.

`local_slack` enables local-only refinement followed by feasibility checks
along the path back to ordinary FIT. The returned diagnostics report the
local reference and budget. The [benchmark record](../docs/development/notes/2026-12-07-density-fit.md#local-fit-with-a-density-budget-for-global-recovery)
compares the zero, 5%, 25% and 75% cases against the earlier weighted fit.

Seven DensityFit tests passed. The new dense-reference test checks a genuine
fidelity improvement, the density bound and the output bond cap. The
reported steps in all four large trajectories satisfied the constraint.
Ruff and `git diff --check` passed.
