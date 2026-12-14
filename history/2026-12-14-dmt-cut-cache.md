# 2026-12-14 — Cost versus ℓ and routed single-cut reuse

- Scope: explain connected-region computational cost and cache 2D region
  plans by MPO cut for faster repeated compression.
- Baseline: `develop`, `39f686db`; clean at entry.
- Status at validation: working-tree changes, before the authorized commit/push.

## Changes

- Existing fixed-layout all-cut planning was already cached. Routed updates
  called single-cut cover construction again after each temporary permutation.
- Added a bounded 128-entry cache for immutable single-cut string plans,
  keyed by crossing storage supports, cut, operator dimension, identity label
  and selection. Noncrossing requests do not affect the key. Containment
  elimination and cover construction run only on cache misses.
- Numerical vectors, bases and rank-aware scoring still use current tensors.
  The truncation algorithm, targets, tolerances and backend operations are unchanged.
- The connected replay regression revisits a routed cut with evolving data,
  verifies geometry-cache hits and independently checks every post-gate RDM.
- Added cache-key, one-sided-support and capacity regressions, and documented
  [cost estimates and deterministic region/string counts](../docs/development/notes/2026-12-14-dmt-region-cost.md).

## Checks

- Initial domain selection: 182 passed. Moved containment elimination inside
  the cached builder to avoid repeating its subset comparisons on warm calls.
- Final planning/vector/connected-region/replay/contraction selection:
  **182 passed**, including repeated routed replay for both truncation methods.
- Ruff `src tests`, whitespace and all **11** local links in the changed
  API/cost/handoff Markdown: passed.
- Planning-only ℓ=5 middle-cut probe: 90.1 ms median cache miss versus
  0.0649 ms per warm request. Five cold samples and five batches of 1,000
  warm requests, numerical tensors/SVD excluded. No full-compression speedup claimed.
- Reused the earlier upstream audit: same environment and upstream calls.
  Earlier full-suite and shared-environment limitations remain in the
  [review handoff](2026-12-14-dmt-review-fixes.md).
