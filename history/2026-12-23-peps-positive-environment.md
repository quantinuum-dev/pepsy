# 2026-12-23 — Positive norm environments by default

On `develop` at `7a60908b`, the requested change to `PepsOptimizer`
restores Hermitian averaging and eigenvalue clipping for reduced full
update. The working tree contains these edits and earlier unrelated
changes. Nothing was staged or committed.

See the [API](../docs/api/optimizers/peps.md#two-site-full-update) and
[four checkpoint replays](../docs/development/notes/2026-12-23-peps-positive-environment.md).
The SU guess, exact SVD shortcut, explicit projection opt-out, gauge
setting and native PEPO behavior are preserved.

Five checks failed before changing the default. The focused PEPS,
PEPO, exact warm-start, restart and pair objective suites then passed
243 tests with 53 skips. A temporary wheel installation passed 58 public
API and package layout tests. Pepsy Ruff and diff checks passed.
The sibling benchmark passed ten focused checks, including restoration
of saved projection settings. Its full Ruff scan reported six unrelated
issues in the effective correlations and theta files. Full suites were
not run.

The independent projected sweep uses explicit projection for every
truncated fit. Its fresh trajectories were still in progress at handoff.
