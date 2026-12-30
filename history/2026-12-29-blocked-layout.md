# 2026-12-29 — Blocked MPS layout and GPU review

The user requested improvements to GPU performance and accuracy across
geometries, followed by review, commit and push. Branch `develop` started
at `e5f27840`, with that commit and `e86f5609` pending publication.
This entry accompanies the layout and SVD placement commit. Concurrent
BP, PEPS, boundary and DMT work was excluded.

The [benchmark runners](../docs/api/optimizers/blocked_mps.md#readout-and-benchmarks)
can search the coupling graph for a layout per seed. Torch batch replay
can transfer SVD panels to CPU together and return only retained factors.
Both options preserve the previous defaults. See the [measurements](../docs/development/notes/2026-12-29-blocked-layout.md)
for the five seed-zero cases, the comparisons on seeds 1–4, GPU timing
scope and regressions. The largest accuracy gap remains the 7 ns
cylinder. King ensemble errors and full-anneal GPU speedups are unverified.

The local archive `store/ccs-ensembles-20261229/blocked-layout-and-gpu.zip`
contains 90 verified entries. Its SHA-256 digest is
`b3db9de60790241f1e4570353a2e0a1d4da1907b0aeaedbe9d24ffca90529fc0`.
We checked all 60 full simulations and 25 independent comparisons.

An isolated export passed 1,668 tests with three skips in the CCS, MPS,
gate-stream, sampling, API and layout selection. Smoke passed 116 tests.
Ruff and whitespace checks passed. The full suite stopped at
`test_fermionic_long_range_hopping_sign_survives_su_and_bp_gauges`
after 442 passes and two skips with the same Symmray exception as the
[baseline](2026-12-29-blocked-review.md). All 53 tests in
`tests/test_bp_symmray.py` passed separately.
