# 30 December 2026 — CCS pre-push review

The user requested review, commit and push of the accumulated CCS work
on `develop`, starting from `36e993c65b8bc78d399ed311f922dc019740772d`.
The earlier journal entries describe the work before commit authorization.

- `fb19e214` contains the [adaptive Hubbard, XY and OTOC work](2026-12-30-ccs-adaptive.md)
  and its [API review](2026-12-30-ccs-api-review.md).
- `d46f1d1f` adds the [mobile spin bath and MPS crossover](2026-12-30-ccs-spin-bath.md).
- This commit adds [independent density widths](2026-12-30-ccs-density.md).
  The experimental options remain opt-in. Long-range spin correlations
  still limit the exact 16-site comparison at late times.

Reconstructed the three changesets in a temporary index, retaining
only the CCS changelog entries. Excluded unrelated work and generated
artifacts. In the isolated source tree, 117 smoke tests passed.
The CCS, public API and layout selection passed 793 with one optional
PDF skip. All nine Hubbard dynamics tests passed separately with pypdf.
Ruff, the two CI type checks, catalog validation, local links and
whitespace checks passed. The isolated source build and wheel passed
Twine checks. The installed wheel imported without dependencies and
ran all three new CCS workflows with dependencies available.
These checks cover the selected suites. The full nightly suite and
large benchmark simulations were outside this pre-push review.
