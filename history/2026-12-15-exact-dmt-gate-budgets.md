# 2026-12-15 — Budgeted exact MPS gate replay

The working-tree changes on `develop` at `5ac0af9` add post-handoff
contraction limits to `DmtOptimizer`. Matching fixed MPS layouts and gate
schedules reuse a plan. Existing exact replay keeps its sized batches
unless a limit is supplied.

[API and diagnostics](../docs/api/optimizers/dmt.md#contraction-budget-batching)
· [Numerical checks and pilot measurements](../docs/development/notes/2026-12-15-exact-dmt-gate-budgets.md).
