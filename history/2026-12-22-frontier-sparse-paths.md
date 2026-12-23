# 2026-12-22 — Sparse paths on BP boundaries

- Scope was to investigate a sparse MPS extension of the [BP basis
  experiment](2026-12-22-bp-signed-frontier.md).
- Branch `develop` at `991beb6b`. No Pepsy source changes, commit or push.
- Local diagnostic scripts, data and note live under
  `prac/decoding/frontier_ising/bp_paths*`.

A weighted path can return to the idle state and start another disjoint
interval. Subtracting shorter path products before top-K projection avoids
double counting. With 256 coefficients including the scale, the spatial
version reduced RMSE for all three previous groups, with 67/96 individual
improvements. On the original 12 cases, 256 coefficients produced a median
of 2,145 nonzero strings on a seven-leg cut.

Checked explicit sparse transitions against the recursive decoder through
width seven. Replayed the original BP-basis global estimates, validated
unpruned scalars on the original 12 cases, and ran Ruff on both scripts.
No Pepsy suite run for this external study. The reference enumerates the
cut before projection. No efficiency or loop-degree advantage established.
