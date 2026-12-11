# 2026-12-11 — Gate-based DensityFit acceptance check

- Scope — Resume the gate-based DensityFit work and check adaptive replay across four consecutive Strang periods.
- Branch and baseline — `develop` at `bbf5d7b` with the existing planner and weighted observable working changes.
- Commit status — Working tree.

The [adaptive gate guide](../docs/api/fitting/local.md#adaptive-gate-batches)
now specifies the accepted batch reference as the source for the global,
RDM, and automatic weighted expectation targets.

The [four-period check](../docs/development/notes/2026-12-11-density-fit-adaptive-gates.md#four-period-check-with-the-default-budget)
uses the saved 4×4 input at $t|J|=1$. Both adaptive schedules applied every
gate exactly once and stayed within the default replay budget. Mountain
ordering saved four fits over the trajectory. Whole-block fitting had lower
final errors and took less time at the same number of accepted sweeps.

The gate-reference and adaptive test selection passed 22 tests with four
CUDA skips under the CPU profile. The dense-target, planner, and TDVP
selection passed 11 tests. Ruff and the Git whitespace check passed.
