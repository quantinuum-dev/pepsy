# 2026-12-22 — Incremental sparse projection and 3D checks

- Scope was to reuse unchanged parts of the [direct sparse sweep](2026-12-22-direct-sparse-paths.md)
  and compare with BP loops and a boundary MPS on 2D and 3D scalar networks.
- Branch `develop` at `991beb6b`. Uncommitted. No Pepsy library changes,
  staging, commit or push. Existing worktree changes preserved.

The [experiment](../examples/sparse_frontier/README.md)
resides under `prac/decoding/frontier_ising`. The standalone plan has an
opt-in local projection. Paths crossing the edit carry prefix weights or
deterministic suffixes. Exterior coefficients still compete globally.
Retained cores must match all transitions before reuse. Ranking raw scores
before normalization fixed a floating-point tie on the 5³ Ising case.

All 32 focused tests and scratch Ruff passed. All 336 replays of saved
small-cut results agreed within 1.2e-14 relative to the exact scalar.
On three 24×24 cases the median K = 256 sweep fell from 1.55 to 0.74 s.
The exact 5³ spin-transfer reference gave 6.82% error at K = 256,
34.42% with degree-six Pepsy loops and 0.00069% for the same-order MPS
at χ = 32. Sparse and conventional MPS took about 0.61 s each. Small random 3D
cases also favor MPS at comparable time. Two K = 64 beam warnings in
the D = 3 random cubes disappeared with a wider beam and no material
scalar change. No package-wide test run.

Local projection still inspects all signatures and often spans most
of the cut in 3D. A future ordering study could measure the length of
the active interval and the number of crossing paths.
