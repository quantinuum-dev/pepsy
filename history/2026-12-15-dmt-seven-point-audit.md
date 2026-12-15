# 2026-12-15 — seven-point MPO DMT audit

- Scope: carefully check connected ℓ-site regions, caches/cut selection,
  protected MPO lists, explicit regions, canonical metadata, native backend
  arithmetic and optional efficient RDM/global errors with false defaults.
- Branch / baseline: `develop`, `8c1a4494`, preserving prior working-tree fixes.
- Status: uncommitted; nothing staged, committed or published.

## Findings and changes

- Corrected `apply_mpo_sandwich(measure_errors=False)` to match the requested
  default and the other ordinary DMT methods. Preservation checks stay separate.
- Added eight cost/default regressions. The two sandwich cases failed before
  repair; both full-check settings are now covered. Existing numerical error
  tests explicitly request measurements instead of relying on the old default.
- Added four combined Torch/JAX tests: all connected triples, two protected
  MPOs, actual lossy compression, optional error accuracy and warm canonical
  reuse, with array-to-NumPy and host matrix factorizations prohibited.
- Updated the owning API guide/changelog. The
  [audit note](../docs/development/notes/2026-12-15-dmt-seven-point-audit.md)
  records all seven findings, native/optimality limits and concrete controls.

## Validation and limits

- Default/cost and replay suites: **121 passed** in 24.68 s.
- New native combined tests: **4 passed** in 35.11 s.
- Final DMT/domain, public API and package-layout selection: **756 passed,
  1 skipped** in 174.49 s. The skip is the optional CuPy/CUDA path.
  Log: `/tmp/pepsy_dmt_requirements_suite.log`. No full-suite pass is claimed.
- Final Ruff `src tests`, whitespace and relevant local documentation links
  passed. The migration guide documents the sandwich default change.
- Same-active-task upstream audit and unchanged environment are reused; this
  follow-up changes a diagnostic default, not the numerical compression policy.
- Geometry/scalar host work and configurable SciPy fallbacks are distinguished
  from native tensor arithmetic. Minimum physical-string cover is not globally
  minimum virtual rank; a global MPO list is not a cut-to-list mapping API.
- One measurement flag enables RDM/global errors together. Manual full
  compression/sandwich still uses full preservation verification by default.
