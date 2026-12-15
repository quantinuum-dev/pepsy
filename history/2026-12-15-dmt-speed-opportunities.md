# 2026-12-15 — DMT speed opportunities

- Scope: identify potential improvements to make the DMT code faster.
- Branch / baseline: `develop`, `8c1a4494` plus existing working-tree repairs.
- Status: numerical repository implementation unchanged this turn; no commit
  or publication. Prior uncommitted work is preserved.

## Findings

- A temporary normalization prototype removes the redundant maximum/scaling
  pass after entries have already been bounded. Eight warmed alternating CPU
  samples show 3.3%/3.7% lower cached-adjacent time on NumPy/Torch. Complete
  compression reductions range from noise-level 0.3% to 3.6% across one/seven
  observables. Physical output differences are below 2.4e-17 HS.
- Forty selected scale, native-backend, contraction and gradient regressions
  passed with process-local substitution; numerical source was not edited.
- Further proposals: explicit prepared-observable snapshots, batched metadata
  synchronization and an opt-in interval replay route. Raw NumPy mutation
  detection and current-target protected directions must remain correct.
- The earlier measured interval/full-route factor of 4.6–4.8 is specific to
  that probe; its compression schedules can produce different approximants.

Settings, measured values and qualifications were appended to the
[review note](../docs/development/notes/2026-12-15-dmt-deeper-review.md).
The unchanged-environment same-task upstream audit still applies. Relevant
Markdown links and whitespace were checked. No full-suite or GPU claim.

Subsequent implementation and validation of the first two proposals:
[observable preparation speedups](2026-12-15-dmt-observable-preparation-speedups.md).
