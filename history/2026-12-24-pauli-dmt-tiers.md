# 24 December 2026 — Pauli DMT physical samples and region tiers

The user requested code improvements to the persistent Pauli driver, then
deferred full benchmarking. Work is on `develop` at `b64217c6`, unstaged
and uncommitted. The checkout already had changes in the kernel, changelog,
optimizer and guide, including [earlier overlap work](2026-12-24-real-pauli-dmt-review.md).

- [Driver API](../docs/api/optimizers/pauli_dmt.md#sample-physical-density-matrices)
  covers physical samples, weighted storage and strict optional tiers.
  Existing defaults are unchanged.
- [Implementation and measurements](../docs/development/notes/2026-12-24-pauli-dmt-tiers.md)
  cover the grouped planner, bounded structural caches and split-local
  factorization reuse. The [tier tests](../tests/test_pauli_dmt_tiers.py)
  compare diagnostics with dense marginals.
- The last focused numerical run passed 132 tests, with two Torch QR
  rank-deficiency warnings. The installed development environment passed
  58 API and layout checks. Ruff, local documentation links and diff
  whitespace checks passed. Longer DMT selections were interrupted when
  the user deferred testing. No full-suite pass is claimed.
- Separate sibling benchmark entrypoint checks with Quimb 1.16 passed
  45 tests and failed four bubble cases using obsolete DMRG settings.
  Quimb 1.15 also lacked the SDC/SDCR paths for eight cases.
  Those entrypoints were unchanged.
- All long runs started for this investigation were stopped. The sibling
  example benchmark store contains `hierarchy_5x6_20261224.GwkIys/HANDOFF.md`,
  `run_status.csv`, partial trajectories, checkpoints and replay inputs.
  Checkpoints contain physical cores and omit the driver history. No
  benchmark notebook was replaced. The partial comparison cannot establish
  the best protection policy. No further simulations are scheduled.
