# 2026-12-24 — Seeded SRC on explicit sub-MPO events

Branch `develop` at `816d9840`. The changes remain local and uncommitted.
Existing PEPS and DMT edits were left in place.

The surface-code comparison in `tensy_examples` exercised
[MpsOptimizer](../docs/api/optimizers/mps.md) in SRC and one-site DMRG
modes. Explicit sub-MPO replay now uses Pepsy's existing Quimb seed
dispatch. Added a regression and updated the API guide and changelog.

The [compatibility note](../docs/development/notes/2026-12-24-mps-submpo-src.md)
records the environment, 70 focused passes and four failures reproduced
on the original commit. Ruff and the whitespace check passed. No full-suite
or native-backend claim.
