# 2026-12-13 — Reuse of DMT region plans

- The implementation based on `be1b214` reuses immutable physical
  protection plans across full sweeps. The cache holds up to 16 plans.
  The protected vectors and numerical decompositions are rebuilt from each
  target MPO.
- The 570-region plan on the 5×6 torus took a median of 1.65 s to build
  and 11 µs to retrieve over three cold/warm pairs. On the same reconstructed
  input to gate 64, the four-thread full sandwich took 4.17 s with a cold
  plan and 2.64 s with a warm plan. All 30 output cores were bitwise equal.
- The late-gate probe reused a snapshot before ZZ gate 82 from an
  `ell=3` prefix. With all 570 four-site regions, `chi=128`,
  complex128 Torch and per-gate diagnostics, it reached rank 512 on ten
  cuts and relaxed constraints on those cuts. At eight threads it took
  11.12 s with a cold plan. The four-thread cold and warm runs took
  12.75 s and 10.74 s, with bitwise equal MPO cores.
- At 24 threads on the same snapshot and CPU affinity, the target RDM
  scan alone took 44.89 s, and one SVD took 9.53 s. The gate was stopped
  at the probe's 85 s limit. The eight-thread profile spent 2.23 s on
  both RDM scans and 2.51 s on all bond splits.
- At eight threads the warm-plan gate took 8.98 s with error measurements
  and 5.66 s with `measure_errors=False`. The pre-compression RDM scan
  took 1.59 s in the warm measured run. All three eight-thread outputs
  had bitwise equal MPO cores. The measured outputs also reported the
  same peak RDM error and global Hilbert–Schmidt distance.
- The focused window, protection-vector, verification-cost, ordinary MPO,
  and replay suites passed 196 tests. Ruff and `git diff --check` passed.
- The stopped four-site replay had no saved period checkpoint. The probe
  used a reconstructed input and measured individual gates. The replay
  stayed stopped.
