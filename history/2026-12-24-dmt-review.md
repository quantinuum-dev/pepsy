# 24 December 2026 — Review of the adaptive DMT commit

Reviewed and improved `develop` at `d361b020` at the user's request.
All review changes remain unstaged. No new commit or push.

- Strict [tier selection](../docs/api/optimizers/pauli_dmt.md#protect-regions-in-priority-order)
  now propagates failed numerical preservation for an affordable seed.
  Rectangular retries share the target SVD. Planning and compression use
  the same weighted cover solver. Weighted purity sums scale logs in double
  precision. [Measurements and limitations](../docs/development/notes/2026-12-24-dmt-review.md)
  include the large overlapping windows, rank and accuracy probes.
- Updated the [MPS compression checks](../tests/test_mps_compression_modes.py)
  and optimizer tests for native modes, seeded SRC ranks, nonunitary
  diagnostics and signature-dependent forwarding. Fixed PEPS test doubles,
  requested DMRG explicitly for [cache comparisons](../tests/test_peps_ordered_environment_cache.py)
  and corrected the documented direct default. No optimizer policy changed.
- The 24-module CPU DMT selection passed 796 cases across NumPy, Torch
  and JAX with one CUDA skip and one known float32 trace xfail. MPS
  compression and forwarding passed 128 cases on each of Quimb 1.15 and
  1.16. With Torch, PEPS orchestration passed 160 and full update plus
  ordered caches passed 82. Ruff, catalog, DMT math and whitespace passed.
- The [full CPU comparison](../docs/development/notes/2026-12-24-dmt-review.md#repository-wide-comparison)
  still has 130 failures, all reproduced on the original commit. Ten also
  failed on its parent independently of missing imports. GPU behavior and
  long-time evolution remain unverified.
