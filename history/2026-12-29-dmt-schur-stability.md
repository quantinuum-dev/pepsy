# 29 December 2026 — Direct DMT stability review

Branch `develop` at `6d4faa9d`. This follow-up commit tightens the
[direct solver checks](../docs/api/operators/mpo_dmt.md#optional-improved-bond-truncation)
for sensitive subspaces in both MPO bases. The original Schmidt solver
retains its rank and cutoff rules. Separate observable and CCS edits
remain outside this commit.

All four [new regression cases](../tests/test_dmt_direct_schur.py) failed
before the change and passed afterward. The [numerical review](../docs/development/notes/2026-12-29-dmt-direct-schur.md#stability-review-after-6d4faa9d)
records the near-degenerate examples and four 98-site checkpoint replays.
All 44 replayed cuts retained the direct solve. Both queues continued on
their pinned code.

The isolated CPU selection passed 557 tests across 14 DMT modules, with
one CUDA check skipped. A separate integration selection passed 173 tests
with the existing local observable edits. The 120 random cut comparisons,
independent DMT mathematics checks, Ruff and patch checks passed. This
review did not rerun JAX, the full repository suite or a full trajectory.
