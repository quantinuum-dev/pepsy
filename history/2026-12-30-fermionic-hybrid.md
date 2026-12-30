# 2026-12-30 · Fixed on-site distributions and hybrid Hubbard chains

Continues the [convergence review](2026-12-30-fermionic-gaps.md) from
`ca254506` on `develop`. Concurrent DMT and Majorana work is separate.

- [Projection](../docs/api/optimizers/fermionic_ccs.md#constrain-the-overlap-covariance)
  can now fix each site's double occupancy. All modes on the six saved
  60-site trajectories retained their on-site probabilities. The stopping
  rule also checks both particle-number variances after reconstruction.
- [Hybrid operator readout](../docs/api/optimizers/fermionic_blocks.md#combine-overlap-and-mps-correlations)
  reuses the interval calculation across ranks and returns both source
  results. The single-layout CLI saves all three estimates. The offline
  Table III scorer accepts them via `--include-raw`.
- See the [study](../docs/development/notes/2026-12-30-fermionic-hybrid.md)
  for rank, width and distance sensitivity, comparisons with zero
  long-range covariance, and two short-time counterexamples. The hybrid
  is experimental. It does not establish long-time MPS convergence.
  We tested both 16-site layouts at requested rank 1024 over the last
  six readouts. The late hybrid pair RMSE was 0.003392.
  Native gates, SVD policy and software versions are unchanged from
  the [upstream review](../docs/development/notes/symmray.md#upstream-audit-and-current-opportunities).

The isolated CCS, MPS fermion, symmetric tensor selection, public API
and layout checks gave 840 passes, 151 skips and 169 deselections,
including the slow 6×6 plan. The separate CUDA-enabled precision checks
gave 10 passes. Ran the API example, a separate two-layout sweep on
16 sites and the single-layout archive driver. Rechecked both component
scores against the public reference. Some long runs used Quimb's SciPy
SVD fallback. Ruff passed. The full repository suite was not run.
