# 29 December 2026 — Integrating the remaining Pepsy branches

The user requested merging all feature branches into `develop` and
removing their branch references. The starting point was `96643eef`.
`main`, the two local `agent/` branches and the TDVP stability tip
were already ancestors. The integration excludes uncommitted DMT work.

Merge `21f500a5` incorporates `26fd6092`. The newer dense ALS dispatch
and restart controls were already present on `develop`. The older
one-sided fixture now exercises only 144 entries after QR reduction.
The [joint-pair regression](../tests/test_pepo_dense_als_dispatch.py)
retains the check above 512 entries and compares with dense gate actions
in both complex precisions. Five selected CPU tests passed and three
CUDA cases were skipped.

This merge incorporates `a592d034`, including the
[periodic compression study](../docs/development/notes/2026-12-29-peps-pbc/README.md).
Both sets of unreleased changelog entries are retained. The patch
contract, open environment, update and strip suites passed 131 tests
with 58 skips. Ruff and Git whitespace checks passed. These were
focused runs on CPU.
