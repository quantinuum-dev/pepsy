# 29 December 2026 — DMT compression and identity transport

Development started on `develop` at `79ce419a`. This commit includes the
reviewed DMT changes on top of `e79b3b14`. The separate scalar-observable
work remains outside the commit. Both production queues kept their
original snapshot.

- The [optimized density splitter](../docs/api/operators/mpo_dmt.md#optional-improved-bond-truncation)
  tries direct completion automatically, including for explicit regions
  with automatic relative cutoff and a positive refinement limit. A failed
  check retries the original solver. Implicit triples still select protected SVD.
- [Interval replay](../docs/api/optimizers/pauli_dmt.md#exact-interval-transfer-mpos)
  transports exact shared identities through QR/LQ and checks the
  target trace independently. Trainable bridges stay explicit.
- The [measurement record](../docs/development/notes/2026-12-29-dmt-direct-schur.md)
  covers four 98-site checkpoint replays, a 24-gate six-site trajectory,
  an ordinary MPO sweep and the upstream review. GPU and full production
  trajectory timings remain unverified.

The reviewed checkout passed 1,179 DMT tests. Four CUDA checks skipped
on the CPU run. The selection excluded slow tests, JAX cases and the
separate DMT fitting optimizer. Four focused JAX cases passed separately.
The checkout also passed 116 smoke tests, the independent DMT mathematics
checks, Ruff and relative link checks. After integration, 329 selected
tests passed alongside the existing observable edits.
Reversing the patch on a temporary copy reproduced the original local
edits byte for byte. The full repository suite was not run.
