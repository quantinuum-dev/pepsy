# 2026-12-15 — MPO DMT review fixes

- Scope: test more and fix findings from the
  [preceding review](2026-12-15-mpo-dmt-review.md).
- Branch / baseline: `develop`, `8c1a4494`.
- Status: working-tree changes; nothing committed or pushed.

## Changes

- Combine ordinary-state/observable exponent scales before restoring physical
  observable defects. Avoid separately materializing extreme state scales in
  norm reports; unrepresentable diagnostic magnitudes become infinity/zero.
- Use native matrix products in observable environments and reuse automatic
  side-selection ranks within each current cut. Keep constraints, snapshots,
  cache invalidation, truncation policy and nonlocal routing intact.
- Add numerical, backend, gradient, scale and replay regressions; update the
  public guide and changelog. Preserve the completed original review record.

Rationale, performance measurements and unchanged-environment upstream audit:
[scaling and contraction note](../docs/development/notes/2026-12-15-dmt-observable-scaling.md).

## Validation

- Before the fix, the new extreme-exponent regressions reproduced two
  `OverflowError` failures (stopped at two).
- Initial post-fix observable protection/scale suite: **68 passed**.
- Broad DMT/public API/package-layout selection: **869 passed, 1 skipped,
  1 xfailed** in 312.54 s. The skip requires unavailable CuPy; the existing
  expected failure concerns unresolved float32 trace classification in auto
  mode. Log: `/tmp/pepsy_dmt_fix_domain.log`.
- Two subsequently added lossy qutrit compression/replay regressions:
  **2 passed**. Only tests were added after the broad run; numerical source
  was unchanged. Log: `/tmp/pepsy_dmt_fix_qutrit.log`.
- Downstream `pepsy_examples/DMT/test_dmt.py`: **9 passed**. Pytest emitted a
  cache-directory permission warning under the shared parent; the tests passed
  without changing downstream source. Log: `/tmp/pepsy_dmt_fix_downstream.log`.
- Independent five-seed four-qutrit probes: **30 lossy compression/replay
  checks passed** across both splitting methods, including adjacent/nonlocal
  gates. Maximum complex non-Hermitian expectation defect: 2.14e-17.
- Complex Torch contraction gradients, rectangular/noncontiguous environment
  refreshes on NumPy/Torch/JAX and the scale regressions pass in the broad run.
  Thirty regression cases were added in total, including the final qutrit cases.
- Complete-compression CPU speedups versus baseline: **1.14×/1.66× NumPy**
  and **1.03×/1.22× Torch** for one/seven observables. Physical output
  differences below 1.02e-16; see the linked evidence for scope and settings.
- Ruff `src tests`, whitespace and all **8** local links in the changed/new
  documentation passed. Full suite not rerun; no full-suite pass is claimed.
  The unchanged-environment upstream audit is linked in the scaling note.

No full-time simulation, dependency modification or sibling-source edit.

## Follow-up — remaining confirmed defect

- Scope: resume the MPO DMT work and fix remaining confirmed issues.
- Branch / baseline remain `develop`, `8c1a4494`; changes are uncommitted.
- Reproduced silent loss of protected measurements under finite reciprocal
  observable-channel gauges. Float64 factors of `1e±200` changed the
  independent expectation by 0.0174 while reporting zero error; two new
  float32 regressions also failed before repair.
- Balance neighboring channel scales, largest mismatch first, before
  whole-core normalization. Detect remaining normalization/balancing
  underflow and raise before committing a candidate. Keep zero endpoints
  in the invertible gauge so their derivatives survive.
- Added twelve lossy ordinary/Pauli regressions on NumPy/Torch/JAX across
  float32/64, two complex-gradient cases and two transactional precision
  failures. The focused observable suites passed **93 tests** before the
  final two transactional cases were added; those **2 tests** also passed.
- Ruff `src tests` passed after the implementation change. Detailed rationale
  and unchanged-environment upstream checks are in the linked scaling note.
- Automatic classification cannot safely infer an unresolved float32 trace
  for raw Pauli operators; its documented expected failure remains. Explicit
  `trace_guard=True` remains available. The proposed automatic nonlocal
  interval route is a separate optimization, not an established defect.
- Broader DMT/public API/package-layout selection after the balancing and
  normalization repair: **707 passed, 1 skipped, 1 xfailed** in 184.04 s.
  The skip requires CuPy; the expected failure is the existing float32
  trace-classification case. Log: `/tmp/pepsy_dmt_remaining_domain.log`.
- Subsequently guard observable conversion too: a nonzero source entry can
  underflow while aligning to a lower-precision state, before normalization
  can inspect it. Added one transactional regression. This final guard was
  added after the broad run; final observable protection/environment suites
  passed **96 tests** in 48.48 s, including all seventeen follow-up cases.
  Log: `/tmp/pepsy_dmt_remaining_final_observables.log`.
- Final Ruff `src tests`, whitespace and all **10** local Markdown links
  passed. The earlier timing table predates channel balancing; final-path
  performance was not measured again.
- No commit, push, dependency change or installed-library edit. Full suite
  not rerun; no full-suite pass is claimed.
