# 2026-12-23 — Hermitian environment for reduced PEPS ALS

Branch `develop`, baseline `e85234f3`. Unstaged and uncommitted, following
the [SU initialization change](2026-12-23-peps-fu-su-warmstart.md).

The user selected direct Hermitian averaging even for indefinite matrices.
The [reduced solver](../src/pepsy/optimizers/peps/_full_update.py) skips the
environment eigendecomposition for standard PEPS ALS, keeps signed costs
and reports invalid local overlaps explicitly. The [API guide](../docs/api/optimizers/peps.md#two-site-full-update)
documents the `psd_project` override. Older horizontal-wall checkpoints
resume with projection. The sibling roughening two-site policy is now 9.

[Timing and validation](../docs/development/notes/2026-12-23-peps-hermitian-environment.md)
cover one shared-GPU pair and focused CPU checks. Neither trajectory
was restarted. Testing long-time stability would need a fresh trajectory.
Pepsy Ruff and changed benchmark files passed. Broader benchmark Ruff
still reports six unrelated issues in correlations and theta tests.
