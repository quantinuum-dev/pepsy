# 2026-12-15 — DMT observable preparation speedups

- Scope: implement the first two recommended speedups: redundant-normalization
  removal and reusable fixed-observable preparation with batched scalar checks.
- Branch / baseline: `develop`, `8c1a4494` plus prior working-tree fixes.
- Status: uncommitted; nothing staged, committed or published. Prior changes
  are preserved. Compression/replay schedules remain unchanged.

## Changes and results

- Added public `pepsy.operators.prepare_dmt_observables`, with owned snapshots,
  bounded compiled weight variants and safe reuse of the owning workspace's
  correctly invalidated observable environments. Raw inputs still refresh.
- Removed redundant maximum/scaling inside observable normalization. Batched
  finite checks and balancing-order metadata reads on NumPy/Torch/JAX,
  preserving stable tie order and the fallback on other dense backends.
- Fixed inputs are explicit; trainable observables retain the ordinary path.
  State gradients, inference-mode transitions and custom physical bases are
  handled without retaining state arrays or traced graphs in prepared caches.
- Matched warmed CPU benchmarks measured prepared-path speedups of
  **1.05–1.22×** for complete compression and **1.33–2.87×** for one-gate
  cached-adjacent calls. Raw-path gains vary; one Torch case was 1.7% slower.
  Physical differences stayed below 5.8e-17 HS and protected defects below
  4.67e-16. Settings and qualifications are in the
  [implementation note](../docs/development/notes/2026-12-15-dmt-observable-preparation-speedups.md).

## Validation

- Initial focused observable/prepared suites: **123 passed** in 63.74 s.
- Final broader DMT/domain/public API/package-layout selection: **791 passed,
  1 skipped** in 282.00 s. Skip: optional CuPy/CUDA path.
  Log: `/tmp/pepsy_dmt_speedups_domain.log`.
- Two final rollback/retry regressions were added after broad collection:
  **2 passed**. A subsequent final prepared suite, including those and an
  added same-dtype coordinate-switch readout, passed **17 tests** in 32.96 s.
  Numerical source was unchanged after the broad run.
  Logs: `/tmp/pepsy_dmt_speedups_rollback.log`,
  `/tmp/pepsy_dmt_speedups_prepared_final.log`.
- Independent stress probes: **160 raw + 160 prepared cases passed**;
  no failures/rejections. Maximum defects: float32 8.19e-6, float64 4.00e-14.
- Existing same-task upstream audit and unchanged dependency versions reused.
  No GPU or full-suite pass is claimed. Optional interval replay remains a
  separate proposal because it changes the compression schedule.
- Final Ruff `src tests`, whitespace and all 44 checked local links passed.
  Reviewed the implementation diff against the saved pre-speedup module;
  no unrelated source changes were introduced in this follow-up.
