# 2026-12-13 — Native Torch ALS convergence in the 6×6 replay

- Scope covered a χ = 128 benchmark of one full 6×6 periodic Strang
  period at $\Delta t=0.25$ and recovery from a native Torch ALS error.
  The base was Pepsy `be1b214` and Pepsy Examples `9b8002f`.
  Changes are in the working trees.
- The first run stopped after 91 gates when an optional pseudoinverse
  failed to converge. The refiner now keeps the best accepted split
  when that native solve fails. The focused regression injects the
  Torch exception and checks the retained result against the seed.
- The retry ran all 144 gates with 36 periodic plaquettes, the density
  norm guard and 16 pinned CPU threads. Native Torch complex128 took
  198.6 s for the period, including 197.15 s in DMT and 1.27 s in the
  combined Z and Z² readouts. The final moments were 0.72462012 and
  0.54495386. Exact first-period light-cone calculations give 0.72462549
  and 0.54482981. Independent contractions of the saved MPO reproduced
  the reported moments to roundoff.
- The DMT refinement suite passed 30 tests, and the DMT example suite
  passed seven. The gate CSV, timings, and saved state are under
  `DMT/store/dmt_6x6_pbc_chi128_cpu16_retry.B28o7m` in Pepsy Examples.
