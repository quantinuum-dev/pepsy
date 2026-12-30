# 2026-12-29 — Scalar observable protection in DMT

Tested BCH5 energy and square-lattice ZZ averages during real Pauli replay.
Work began on `develop` at `0920f093`. The changes remained local during
the [feature branch integration](2026-12-29-develop-integration.md).
This entry accompanies their separate commit on `develop` after `b2bd6c9d`.

## Changes and findings

- [Scalar protection](../docs/api/operators/dmt_protection.md#scalar-observable-protection)
  adjusts the retained center in ordinary and Pauli DMT. The default
  channel policy is unchanged. Interval checks reuse valid exteriors.
- The [derivation and CPU profile](../docs/development/notes/2026-12-29-dmt-scalar-observables.md)
  explain when the fixed isometry can make a measurement infeasible.
  [Dense tests](../tests/test_dmt_observable_protection.py) cover both
  sweep directions and rollback. [Environment tests](../tests/test_dmt_observable_environments.py)
  check cached reads against direct contractions.
- In the sibling examples checkout, `DMT/BCH5_ZZ_6X6.md` records 20-period
  comparisons. Protecting nine ZZ class means and the energy density at
  $\chi=64$ kept the maximum single-gate defect below $10^{-13}$.
  The revival was absent and some nearest-pair states lost positivity.

## Validation and limits

- Two CPU selections across 28 DMT modules with Quimb 1.16 and Symmray
  0.5 passed 936 tests. Four CUDA checks skipped. The unresolved float32
  trace case remained an expected failure. Torch was available from the
  shared environment. The installed package passed 58 API and layout checks.
- The shared Quimb 1.15 environment passed 21 downstream checks. Its
  broader DMT selection reproduced the same four failures on the baseline
  and the edits. Symmray lacked `get_symmetry` for
  `test_native_symmray_rejected_without_densification`. Order-dependent
  Torch failures were `test_torch_fixed_rank_gate_gradient_matches_finite_difference`,
  `test_torch_trace_gradient_through_actual_compression` and
  `test_center_distance_is_detached_on_torch`. These passed in isolation.
  The isolated layout subprocess also needs Pepsy installed.
- The DMT kernel math check, Ruff and diff whitespace checks passed.
  No full repository suite or GPU run. Any future comparison should
  retain independent checks of individual pairs and positivity.
