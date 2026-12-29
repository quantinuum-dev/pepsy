# 29 December 2026 — DMT gate stream review

Prepared on `develop` from `0920f093` for the requested commit and push.
The verification checkout excludes the unrelated scalar-observable and
coherent-core work. The earlier same-day compiler notes describe the state
at those checkpoints. No production snapshots or jobs changed.

- [Pauli queue replay](../docs/api/optimizers/pauli_dmt.md#replay-a-gate-stream)
  uses the MPS gate parser, snapshots matrices and reuses actions in
  operand order. Adjacent updates retain the original direct split.
  Fixed distant ordinary conjugations reuse transfers only when the
  source, signed span, backend, device, precision and gate values match.
- [Cross-optimizer tests](../tests/test_dmt_gate_stream.py) cover NumPy
  and Torch replay, mixed dense and named entries, cache invalidation,
  Heisenberg order and trainable angles. The review reproduced and fixed
  missing backend conversion for bundled-only MPS descriptors and Torch
  matrix size handling for named MPO rotations.
- The isolated CPU checks passed 631 DMT tests and a subsequent overlapping
  145-test replay selection after cache changes. Each skipped three CuPy
  cases. The final compiler and stream selection passed 62 tests, public
  API and layout passed 58 and the repository smoke profile passed 116.
  Ruff, whitespace, skill validation, relative paths and three documentation
  examples passed. No full extended suite, GPU rerun or production replay.
