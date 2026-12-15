# 2026-12-14 — DMT measurement-protection follow-up review

- Scope: review the selected-region and exact observable capabilities again,
  fix findings and commit under the user's existing synchronization request.
- Branch / baseline: `develop`, `05bc2f11`; examples `main`, `f338d73`.
- Publication: prepared for commit/push; see Git history for the resulting ref.

## Findings and fixes

- Empty `required_supports=[]` unnecessarily enumerated connected regions.
  Reproduced a `max_clusters=1` failure on a 3×3 lattice although no regional
  constraints were requested. Empty requests now return before enumeration.
- Different measurement selections rebuilt the same connected inventory.
  Selection keys now delegate to the shared bounded geometry-only cache;
  support-specific covers remain cached separately. Regression probes count
  one inventory build across distinct selections and ordinary inventory calls,
  starting with either a cold or warm cache.
- Reviewed observable transpose/scaling conventions, changed-range
  invalidation, cached replay refresh, exact-factorization shortcuts and
  transactional replacement. No additional correctness issue found.

## Validation

- Observable protection, connected-region and planning-cache suites:
  **103 passed**. Includes the three new regression cases and existing
  NumPy/Torch/JAX, lossy preservation and Torch-gradient coverage.
- Downstream `DMT/test_dmt.py`: **9 passed**; no downstream edits needed.
- Independent lossy four-qutrit probe preserved a complex non-Hermitian
  product-MPO expectation while reducing the bond cap from 12 to 5.
- Ruff `src tests`, whitespace and changed-document local links passed.
- Reused the unchanged-environment [upstream audit](../docs/development/notes/2026-12-14-dmt-observable-protection.md).
  No kernel, dependency or backend-dispatch changes were required.
- Full suite was not repeated for this geometry-cache-only fix. The
  [preceding run](2026-12-14-dmt-measurement-protection.md) passed 1466 tests
  before the known installed-Quimb `gen_block_environments` failure.

The [public guide](../docs/api/operators/dmt_protection.md) records the corrected
empty-selection and candidate-reuse behavior. No full-time simulation,
dependency installation or generated-data change was performed.
