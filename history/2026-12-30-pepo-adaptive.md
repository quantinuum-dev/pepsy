# 30 December 2026 — Adaptive PEPO protection and local BP

On `develop` at `36e993c6`, continued the
[weighted replay work](2026-12-30-pepo-weighted.md). Changes remain
unstaged and uncommitted. No push. Preserved concurrent CCS and MPO edits.

- Added opt-in [adaptive protection](../docs/api/optimizers/pepo.md#adaptive-protection)
  and local BP scheduling. Strict pair protection and global sweeps
  remain the defaults. Each relaxation records the reason and measured
  pair defect. Local solves require a full residual check.
- The [Ising study](../docs/development/notes/2026-12-30-pepo-adaptive.md)
  covers the small-cap failure, accuracy and trace trade-offs, the
  weight and entropy sweep and 6×6 timings. Online weight selection
  and loop corrections remain open.
- Quimb 1.16.0 passed 321 focused tests with 26 optional skips on a clean
  export of the five PEPO Python files over the baseline. The working
  tree passed 320 with 26 skips before the entropy test, which also
  passed separately. Quimb 1.15.0 passed all 97 protected and weighted
  tests and the JAX density-fit regression. Ruff and whitespace checks
  passed.
- The full clean-export run on Quimb 1.16.0 stopped at
  `test_density_fit_scalar_gate_options_require_a_shared_reference`
  with JAX absent after 888 passes and 633 skips. The remainder of
  that suite is unverified.
