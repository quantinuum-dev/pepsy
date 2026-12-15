# 2026-12-15 — deeper MPO DMT review and speed checks

- Scope: review more, test more, and assess speed and bugs.
- Branch / baseline: `develop`, `8c1a4494`, with the existing uncommitted fixes.
- Status: working-tree edits; nothing staged, committed or pushed.

## Findings and changes

- Found and fixed complex reciprocal overflow when normalizing finite
  subnormal observable cores. Real component divisions retain native dtype,
  backend and graphs in normalization, balancing and protected vectors.
- Added eight NumPy/Torch complex64/128 cases, including lossy six-site
  compression and finite physical units. First two failed before repair;
  all eight passed afterwards.
- Recorded complete compression and replay timings, independent readouts,
  scope and proposed optimizations in the
  [review note](../docs/development/notes/2026-12-15-dmt-deeper-review.md).
  Updated the API guide and changelog.
- Complete compression measured 1.15×/1.54× NumPy and 1.02×/1.10× Torch CPU
  baseline/final ratios for one/seven observables. Short cached adjacent
  updates were 11–13% slower; no blanket speedup is claimed. Explicit interval
  updates were 4.6–4.8× faster than the different full nonlocal schedule.

## Validation

- Final broader DMT, window/convergence/2D, public API and package-layout
  selection: **744 passed, 1 skipped** in 159.65 s. The skip is the optional
  CuPy/CUDA path. Log: `/tmp/pepsy_dmt_deeper_tests.log`. This selection does
  not include the documented large-chain auto-trace expected failure.
- Final randomized gauge probe: **160 cases passed**, no rejections or
  failures. Maximum independent defect was 4.00e-14 in float64 and 8.19e-6
  in float32. Results: `/tmp/pepsy_dmt_stress_review.json`.
- Mixed-gate stress probe: **160 updates passed**, no failures. Independent
  maximum complex expectation defect 2.06e-14; trace defect 3.24e-15.
- Installed versions/signatures match the unchanged environment and the
  same-active-task upstream audit. No shim or dependency modification.
- The known unresolved float32 auto-trace classification limitation remains;
  no numerical policy was weakened. No GPU or full-suite pass is claimed.
- Ruff `src tests`, whitespace and local Markdown links passed. Final timing
  samples and readouts: `/tmp/pepsy_dmt_speed_review.json`; durable settings
  and results are in the linked note. No further confirmed defect was found
  within this review's scope.
