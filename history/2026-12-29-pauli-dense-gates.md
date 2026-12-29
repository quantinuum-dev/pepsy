# 29 December 2026 — Dense nonlocal gates for Pauli DMT

Branch `develop` started at `0920f093`. The changes are unstaged and
uncommitted. The working tree already contained
separate scalar observable work, including
edits in the same implementation and documentation files. Those remain
in place. The simulation snapshots and queues are unchanged.

- [Public API](../docs/api/optimizers/pauli_dmt.md#dense-gates-on-distant-sites)
  adds reusable `compile_gate` and extends `PauliDMT.apply_gate` to one
  site or any ordered pair. Adjacent pairs retain their direct split.
- [Construction and validation](../docs/development/notes/2026-12-29-pauli-dense-gates.md)
  give the transfer rank, Torch gradient assumptions and comparisons
  against stored gate maps. The standalone `PauliMPO.apply_gate_dmt`
  remains adjacent only.
- CPU checks passed 322 tests across the new dense gates, Pauli DMT,
  layout, tiers, public interval and observable protection modules.
  The [compiler suite](../tests/test_pauli_dmt_dense_gates.py) then
  passed 26 cases after adding a rank-three nonunitary gate. An eager
  JAX check covered float32 and float64.
- The Quimb 1.16 environment passed 58 public API and layout tests,
  the new documentation example and 23 initial compiler cases. Two
  Torch cases skipped there and passed in the shared environment.
  Ruff, link and whitespace checks passed. No CUDA execution or full
  repository test run.
