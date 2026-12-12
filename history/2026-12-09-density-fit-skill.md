# 2026-12-09 — DensityFit cost guide and skill

- Scope — document step scaling, add a DensityFit workflow skill, and check contraction ordering.
- Branch and baseline — `develop` at `5ffce5e`, with existing local edits.
- Commit status — working-tree documentation and skill changes.

The [API cost section](../docs/api/fitting/local.md#one-step-contraction-cost)
summarizes the layered MPO, capped reference, and Ising gate costs. The
[DensityFit skill](../.github/skills/dmt-optimizer/SKILL.md) routes target,
solver, and Cotengra reviews. Its catalog entry and upload manifest are
synchronized with the maintainer router.

The [path-order cross-check](../docs/development/notes/2026-12-09-density-fit-step-cost.md#path-order-cross-check)
compares greedy and default planners against dense results, including both
orders of a nonconsecutive patch. The implementation was left as supplied
by the working tree.

The focused mapped-gate, light-cone, and joint-sweep checks passed 19 tests.
Skill validation, catalog validation, local links, and Git whitespace
checks passed.
