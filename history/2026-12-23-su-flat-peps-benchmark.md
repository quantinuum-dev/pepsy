# 2026-12-23 — Sliding SU windows on 6×6 flat PEPS

Benchmarked `develop` at `ae53242a` using [SU boundaries](../docs/api/boundary/sweeps.md#simple-update-boundaries).
The benchmark itself required no library changes. Local scripts, timings, the plot and
360 checked results are in the ignored directory
`store/su-flat-peps-6x6-d4-20261223/`. See its `README.md` for reproduction.

- The open single-layer grids have 60 virtual bonds of dimension four.
  Seeds 17, 42 and 83 follow the [earlier complex benchmark](2026-12-18-complex-flat-peps-benchmark.md)
  with a positive counterpart. Median relative errors for four batched
  SU sweeps and 4×4 windows were 1.13e-7 positive and 3.68e-7 weak phase.
  The corresponding D1BP windows gave 1.14e-7 and 3.47e-7.
  Direct greedy contraction was faster on this small grid.
- D1BP failed to converge for all three complex Gaussian inputs.
  SU singular values converged in 28–30 sweeps while the phase-aligned
  one-step BP residual exceeded 1.3. Partial windows remained unreliable.
  The largest full-window SU error across all cases was 4.26e-11.
- The default degree-eight edge series gave median weak-phase error
  0.0334. With pair overlaps set to one and resummation disabled,
  the linear series gave 7.25e-6. A separate 2×2 cycle test isolated
  the message-pair phase dependence at fixed resummation settings.
  These are benchmark diagnostics. The production series remains unchanged.
