# 2026-12-13 — Reuse partial contractions in DMT marginal scans

- The implementation based on `be1b214` reuses intermediate panels
  across overlapping requested RDMs. Each scan owns its left and right
  caches. The key includes the current site and the sites retained so far.
  The original contraction and log-scaling order is preserved. This
  applies through the ordinary MPO optimizer and the Pauli MPO APIs.
- The matched full-sandwich probe used the previously reconstructed input
  to ZZ gate 82 on the 5×6 torus, $\chi=128$, 570 four-site regions,
  complex128 Torch, eight threads, a warm protection plan and enabled
  error measurements. Over two alternating trials per implementation,
  combined RDM scan time averaged 2.27 s before and 0.74 s after the
  change. Full update time averaged 9.13 s before and 7.47 s after.
  All 30 output cores were bitwise equal and the error reports matched.
- At 24 threads the first complete scan on that same input took 12.79 s.
  The previous profile recorded 44.89 s for that scan. The new
  24-thread probe ended after the scan.
- The independent partial-trace tests now include overlapping four-site
  regions with both shared and distinct contraction paths, for ordinary
  and Pauli cores on NumPy, Torch and JAX. All 32 focused RDM and
  verification tests passed. The broader selection had 155 passes and
  one CuPy failure. Direct CuPy panels and scales matched the previous
  implementation. The CuPy compression test fails before marginal
  computation with an unhashable device error from Autoray. The same
  failure reproduced with the previous panel routine.
