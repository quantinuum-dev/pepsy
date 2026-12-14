# 2026-12-14 — DMT review fixes

- Scope: fix the issues identified in the preceding DMT/`DmtOptimizer` review.
- Branch / baseline: `develop`, `371dc7da`.
- Commit status: uncommitted; no push.

## Changes

- Saturate absolute-cutoff conversion at extreme external MPO scales;
  preserve the residual-only cutoff policy and protected marginal data.
- Keep reference-accuracy diagnostics independent of the selected fit loss,
  including explicit scalar losses and cached objective layouts.
- Isolate the reference normalization counter from cold-process MPS norm
  capability probes; retain its exact one-normalization assertion.
- Require Autoray 0.9.1 or newer. The warmed-native-SVD gradient regression
  fails with 0.8.4/0.9.0 and passes with 0.9.1/0.11.0.
- Add regressions, API/install documentation and changelog entries.

Rationale and upstream audit:
[DMT review fixes](../docs/development/notes/2026-12-14-dmt-review-fixes.md).
The [original review](2026-12-14-dmt-code-review.md) remains a record of the
pre-fix state, rather than current validation status.

## Validation

- Initial affected regressions: 17 passed; extended diagnostic/backend and
  warmed-SVD regressions: 12 passed.
- Autoray 0.9.1 ordinary MPO DMT/refinement/dependency selection: 65 passed.
- Broad DMT, replay, preservation, region/cache, density-fit and target suites:
  **527 passed, 12 skipped**. All skips require unavailable CuPy.
- Default smoke profile: 114 passed.
- Ruff `src tests` and `git diff --check`: passed.
- Local link targets in the changed documentation: passed.
- Full-suite attempt: **1142 passed, 83 skipped**, then interrupted after
  independently reproducing the known Quimb compatibility blocker in
  `test_energy_readout.py::test_envs_shares_one_sweep_and_rebuilds_after_state_change`.
  Installed Quimb's `TensorNetwork1D` has no `gen_block_environments` method;
  the standalone check fails at attribute lookup before exercising Pepsy's
  readout. This failure was recorded before these changes. No full pass is
  claimed. Log: `/tmp/pepsy_dmt_fix_baseline.log`.
- After the broad run, the norm-counter setup was adjusted to warm a copy
  rather than the input state. Its isolated regression passed again; Ruff
  and whitespace checks also passed after this test-only adjustment.

Checks use the required `genpy` interpreter with one BLAS thread,
`XDG_CACHE_HOME` under `/tmp`, and at most two Cotengra workers. The broad
DMT run uses the normal configured planners, without the review's greedy
planner substitution. Logs are under `/tmp/pepsy_dmt_fix_*.log`.

## Shared environment

Autoray in `genpy` was updated from 0.8.4 to 0.11.0. A subsequent `pip check`
identified PennyLane 0.45.1's conflicting `autoray==0.8.4` requirement.
That requirement is incompatible with Pepsy's existing 0.9 floor as well as
the corrected 0.9.1 floor. No PennyLane files or requirement metadata were
modified. The user was asked whether to prioritize Pepsy in the shared
environment or isolate Pepsy's Autoray while preserving PennyLane's pin;
the preference remains pending.
Until that preference is supplied, the environment remains configured for
the requested Pepsy work with Autoray 0.11.0. `pip check` therefore still
reports the PennyLane pin conflict; a clean shared dependency graph is not
claimed.
