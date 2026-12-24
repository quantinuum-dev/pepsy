# 24 December 2026 — Real Pauli MPO diagnostics

The user requested a code and literature review of square-lattice DMT, a comparison with MPS norm tracking and inexpensive compression diagnostics.

- Branch `develop` started at `b64217c6` with unrelated and overlapping uncommitted edits, including deferred region planning in `_pauli_dmt.py`.
- Added opt-in [`PauliDMT` center diagnostics](../docs/api/optimizers/pauli_dmt.md#track-compression-at-the-canonical-center), [regressions](../tests/test_pauli_dmt_overlap.py) and a changelog note. Work remains unstaged and uncommitted.
- The [review](../docs/development/notes/2026-12-24-real-pauli-dmt-review.md) records cost, limitations, numerical and cache tests, paper comparisons and follow-up designs. Existing production runs and dependency installations were untouched.

## Validation

The final CPU selection passed 38 cases with one CUDA skip. The installed development environment passed 58 public API and layout checks. Ruff and whitespace checks passed. The broader runs, existing float32 expected failure and environment-specific failures are detailed in the review.

A local overlap product can differ substantially from the true final overlap. Benchmark-specific external Pauli weighting changes the metric. The grouped support-cover prototype and diagonal SVD shortcut remain outside the library. Recheck cover ordering and capacity overflow before considering integration.
