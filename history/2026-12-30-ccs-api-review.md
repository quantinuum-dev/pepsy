# 30 December 2026 — CCS API and code review

Reviewed the [CCS extension](2026-12-30-ccs-adaptive.md) and the spin
and Hubbard interfaces on `develop` at `36e993c65b8bc78d399ed311f922dc019740772d`.
Changes are unstaged and uncommitted. Nothing was published. The patch
in `store/ccs-review-20261230/` includes the earlier CCS additions and
excludes concurrent PEPO, MPO and DMT work.

## Changes

- Documented [solver selection and validation boundaries](../docs/api/optimizers/ccs.md#choose-a-ccs-workflow).
  Exported the spin result and typed dictionary contracts from
  `pepsy.optimizers`. Ordinary dictionaries retain their existing keys.
- Centralized [Hubbard comparisons](../docs/api/optimizers/fermionic_ccs.md#compare-two-readouts)
  with site-order, shape and finiteness checks. Added estimator metadata,
  explicit fallback provenance and protection against replacing the
  reference archive with the prediction.
- Corrected [stochastic echoes](../docs/api/optimizers/ccs_response.md#shared-history-otocs).
  A redundant identity used to change C2 from −0.9163 to −0.6877 by
  collapsing a bath spin. Factoring separable phases now preserves
  interference, moving labels and physical cut positions.
- Traced the earlier [multiplet warning failure](../tests/test_ccs_fermionic_mps.py)
  to roundoff in the physical hopping matrix near 1/2. Tested the exact
  four-way tie and the original unmodified gate separately. Native SVD
  and truncation rules are unchanged.

## Validation

Applied the scoped patch to a fresh baseline archive. For the CCS,
public API and package layout selection, the CPU environment passed
492 and skipped 283. The CUDA-enabled environment passed 774 and skipped
only the PDF test. All nine Hubbard dynamics tests passed separately with
pypdf installed. Ruff, whitespace, 189 local links and seven documentation
examples passed. The full repository suite was outside this selection.

Verified the 664 legacy digests and reproduced the three annealing and
Hubbard score files byte for byte. Verified the 64 adaptive archive
digests and replayed the saved 16- and 60-site reconstructions.
Fresh 4×4 CUDA and seeded scrambling CSVs matched the archived runs.
All arrays in the six fresh XY runs from 50 to 100 spins matched the
rank-32 archives exactly. The largest response error was 0.0007411.
On 24 extra five-spin circuits, full-core echoes agreed with independent
dense matrices to within 1.8e−15. See the [benchmark record](../docs/development/notes/2026-12-30-ccs-adaptive.md)
for remaining limits. Long-time hybrid accuracy without fallback, the
published INT12 convention, exact diamond ordering and hardware scrambling
ensembles remain open.
