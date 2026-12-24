# 24 December 2026 — Pauli DMT rank reserve and 2D order

Branch `develop` started at `b64217c6`. The user requested adaptive
hierarchical protection and layout selection, then a commit and push of
the full Pepsy working tree. This entry accompanies that combined change.
The other pending paths cover ordinary MPO interval replay, earlier
Pauli diagnostics and region caching, seeded MPS sub-MPO compression,
PEPS warm starts and environment projection, associated tests, docs
and agent guidance. Sibling checkouts are outside this publication.

- [API and examples](../docs/api/optimizers/pauli_dmt.md#reserve-rank-for-residual-correlations)
  cover the optional reserve, rejection reports, maps and order comparison.
  The full bond cap remains available. No layout change happens automatically.
- [Validation record](../docs/development/notes/2026-12-24-pauli-dmt-adaptive-layout.md)
  includes the 28-site order tradeoff and independent count comparisons.
  Diagonal prioritized plaquettes while column major minimized splits.
  Actual long-time accuracy and speed remain unmeasured.
- The CPU selection for Pauli tiers, overlap, reserve, layout, caches,
  policy, constraints, interval, coverage, refinement and ordinary MPO
  compression passed 265 tests with one skip and two Torch QR warnings.
  The replay, window, ALS, PEPS, PEPO and MPS SRC selection passed 396
  with 56 skips. Installed public API and package checks passed 58.
  These are focused checks. The full repository suite and GPU runs
  were outside the validation scope.
- Ruff, skill and catalog validators, the DMT mathematics probe and
  whitespace checks passed. The prior
  [partial 5 × 6 comparison](2026-12-24-pauli-dmt-tiers.md) remains stopped.
  A future comparison should hold gate order, weighting, observables
  and reference times fixed while tracking purity and minimum RDM eigenvalues.
