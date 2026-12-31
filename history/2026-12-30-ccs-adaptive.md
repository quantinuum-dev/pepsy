# 30 December 2026 — Adaptive CCS, XY response and scrambling

Worked on the three stages in the user's CCS gap report on `develop`
at baseline `36e993c65b8bc78d399ed311f922dc019740772d`. The changes remain
unstaged and uncommitted. Nothing was published. Unrelated PEPO,
MPO and DMT work in the same checkout is outside the CCS patch.

## Implementation and evidence

- [Adaptive hybrid](../docs/api/optimizers/fermionic_blocks.md#select-rank-and-distance-automatically)
  selects rank and distance per readout. The 16-site final maximum fell
  from 0.0715 to 0.0372. Only the run with an explicit full INT12 sector
  fallback met 0.001 throughout. That solver supplied the last 19 steps.
- [XY and OTOC workflows](../docs/api/optimizers/ccs_response.md)
  include a Gaussian control and stochastic cluster histories. The
  [experiments](../docs/development/notes/2026-12-30-ccs-adaptive.md)
  cover six XY lengths, seeded echoes, saved 60-site predictions,
  a fresh 4×4 Hubbard comparison and matched small ladder timings.
- Local artifacts in `store/ccs-adaptive-20261230/` include a two-page
  PDF and a ZIP with the scoped patch, checkpoints and replay scripts.
  The public TDVP reference is a separate input.

## Validation on 30 December

- Broader CPU selection covering CCS, MPS, symmetry and public API
  checks passed 895 and skipped 333. In a separate CUDA-capable
  environment, 993 passed and one skipped. The sole failure,
  `test_tied_singular_values_report_actual_bond`, also failed on the
  unchanged baseline there. The expected warning was absent.
- Applied the final patch to a fresh baseline archive and reran the
  affected suites and API/layout checks. 105 passed and two skipped.
  Ruff and whitespace checks passed. No full-repository test run.
- Reopened the ZIP, verified all 64 file hashes and replayed the
  reconstructions and external TDVP scoring from the patched checkout.

## Open work

Test improvements to the local occupations and doublons against exact
small chains before trusting long-time accuracy at larger sizes. Zenodo
returned HTTP 403 for both Willow archives. Large-scale competitive
benchmarks, paper-specific OTOC variance reduction, original block
layouts and the published INT12 rounding discrepancy remain open.
