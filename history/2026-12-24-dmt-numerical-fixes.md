# 24 December 2026 — Fix both DMT review reproductions

The user requested corrections to both findings in the
[second review](2026-12-24-dmt-review-b.md). Branch `develop` started
this pass at `d361b020` with the earlier review edits. All changes
remain unstaged. No commit or push.

- [Protected completion](../src/pepsy/operators/_dmt_refine.py) now
  distinguishes numerical uncertainty from insufficient rank and can
  retain weak pivots even when other directions couple to the free block.
  Stored complex tensors use component-wise division for real scales.
  [Evidence and limits](../docs/development/notes/2026-12-24-dmt-numerical-fixes.md)
  cover the dense comparison, subnormal inputs and Torch gradients.
- The 30-module DMT and Pauli CPU selection passed 1,071 cases with
  four skips and one known float32 trace xfail. The separate Quimb 1.16
  refinement, tier, reserve, public API and layout selection passed 153
  with 10 skips. Ruff, the DMT math probe, catalog and whitespace passed.
- The repository CPU run used 42 groups with fresh results for the six
  groups containing DMT tests after the final change. Across 10,716 cases
  there were 7,393 passes, 3,192 skips, one xfail and 130 failures.
  The failure IDs exactly matched the [earlier baseline](../docs/development/notes/2026-12-24-dmt-review.md#repository-wide-comparison).
  That environment lacked optional dependencies for 120 cases. The other
  ten remain open. GPU behavior remains unverified.
