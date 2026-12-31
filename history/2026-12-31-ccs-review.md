# CCS review, 31 December 2026

- Reviewed the Hubbard coupling and scaling work on `develop` at
  `e3d5f20a`. This follow-up is part of the requested commit and push.
  Concurrent DMT and PEPO edits remain in the working tree.
- The [review note](../docs/development/notes/2026-12-31-ccs-review.md)
  covers both fixes, the dense SVD checks, the CUDA rerun, the comparison
  with seeded OTOC samples and the replay of 24 ladder cases.
- The [Schmidt control](../docs/api/optimizers/fermionic_ccs.md#schmidt-bath-control)
  uses the smaller side of each charge block. The
  [echo estimator](../docs/api/optimizers/ccs_response.md#shared-history-otocs)
  limits each draw of Pauli labels to 1 MiB.
- The isolated regression run passed 886 tests. The one skipped PDF
  test passed separately with `pypdf`. All 117 smoke tests and Ruff
  passed. The full nightly suite was outside the review.
- The 16-site sector result requires the entire ket. Long-time
  accuracy at larger sizes remains open. A useful follow-up is to
  compare [interface ranks](../docs/development/notes/2026-12-31-ccs-coupling.md)
  at matched runtime on longer chains.
