# 2026-12-29 — Blocked MPS and OC-CCS review

The user requested completion, review and commit on `develop`. The
work began at `42efbd4b`. The [sampling correction](2026-12-29-mps-sampling-review.md)
was committed separately as `e86f5609`. This commit collects the
earlier [blocked solver](2026-12-29-blocked-mps.md), [direct star
compression](2026-12-29-star-compression.md) and [ensemble work](2026-12-29-blocked-ensembles.md).
It also adds identity routing, reuse of parity products and explicit
CUDA driver selection in the examples. Concurrent DMT, BP, PEPS and
boundary work was excluded. No push.

The [review](../docs/development/notes/2026-12-29-blocked-review.md)
records cross-checks against an independent simulation, physical
diagnostics for all 70 Table III seed positions at rank 32, the
seed-zero comparisons and three paired CUDA measurements. The local
archive is `store/ccs-ensembles-20261229/blocked-ensembles-reviewed.zip`.
All 355 entries were verified. The SHA-256 digest is
`215f3b6f4e7a3ae399ce64409d915394cae2e9c490fe591a805dc3d679cadf9b`.
King's correlation vectors remain unavailable. The full rank-128
ensembles and the paper's reported mean errors remain unverified.

The isolated selection passed 1,656 checks with three skips. The JAX
device mismatch test passed separately with two virtual CPUs. Metal
and a second GPU were unavailable. Another 463 native fermion and
symmetry tests passed. Smoke passed 116 checks and the base environment
passed 283 nonoptional checks. These selections overlap.

The full suite stopped after 442 passes and two skips at
`test_fermionic_long_range_hopping_sign_survives_su_and_bp_gauges`.
An export of the unchanged `42efbd4b` failed at the same test with the
same counts and Symmray einsum exception. All 53 tests in
`tests/test_bp_symmray.py` passed separately in the reviewed export.
No BP implementation was changed.
