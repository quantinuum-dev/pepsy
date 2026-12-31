# 2026-12-30 — DAOE publication review

Reviewed the [MPO filter](2026-12-30-mpo-daoe.md),
[native replay](2026-12-30-pauli-dmt-daoe.md) and
[adaptive study](2026-12-30-daoe-convergence.md) for publication on
`develop`. During review the base advanced from `cd9da0d6` to
`126bc862`. The staged changes exclude separate PEPO and fermionic work.

- The [4×4 check](../docs/development/notes/2026-12-30-daoe-convergence.md#reproducibility-check)
  identified a dependency on restoring the protected projections in the
  shared Schur split. The [regression](../tests/test_dmt_refinement.py)
  failed with the previous split and passed with the correction.
- On the first base, isolated focused suites passed 762 tests on Quimb
  1.16 and 119 on 1.15, with 98 and one skip respectively. The separate
  refinement suite passed 28 with seven skips and 35 with no skips.
- On the updated base, 270 replay, DAOE, public API and package checks
  passed with 49 skips in the lightweight environment. Adding Symmray
  0.5.0 to the Quimb 1.15 environment produced 13 fermionic replay
  failures. All 13 tests raised the same exceptions on unmodified
  `126bc862`. With Quimb 1.16, Symmray 0.5.0, Torch and JAX, all 141
  selected cases passed, including those 13. No shared installation
  was changed.
- The DMT mathematical probe, example and documentation checks, Ruff
  and whitespace checks passed. Earlier full-suite limitations are
  recorded in the [convergence handoff](2026-12-30-daoe-convergence.md).
