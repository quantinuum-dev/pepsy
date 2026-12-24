# 2026-12-23 — SU guess for two-site PEPS full update

Branch `develop`, baseline `e85234f3`. Changes remain unstaged and
uncommitted. Unrelated DMT, VMC and changelog edits were preserved.

The requested PEPS default now uses SU for truncated pairs and keeps
environment conditioning off. The [optimizer](../src/pepsy/optimizers/peps/optimizer.py)
delays SU initialization for exact PEPS gates. The
[API guide](../docs/api/optimizers/peps.md#two-site-full-update) explains
the fixed outer bases and the QR/LQ operation on the fitted bond.
Native PEPO retains its prior default.

[Numerical checks and dependency review](../docs/development/notes/2026-12-23-peps-fu-su-warmstart.md)
cover the 285 passing optimizer checks, 62 skips, 58 passing installed
API checks and two pre-existing refinement failures. Ruff passed in Pepsy.

The sibling magnetization benchmark records the guess and restores
legacy compression on resume. Its two-site roughening identity is now
version 8. All 23 focused checks passed. Eight unrelated row/column
sweep cases also failed on the original checkout with ALS maxeval,
boundary policy and automatic batching differences. Existing simulations
and saved plots were left in place. A comparison with SU-initialized
trajectories would require fresh output directories.
