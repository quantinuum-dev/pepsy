# 30 December 2026 — Mobile Hubbard spin bath

The [experiment](../docs/development/notes/2026-12-30-ccs-spin-bath.md)
extends the reviewed CCS work on develop at
`36e993c65b8bc78d399ed311f922dc019740772d`. The working tree includes
other uncommitted changes. No staging, commit or publication.

- Added `FermionicCoreSimulator.run_spin_bath` for native open-chain
  sectors. The bath moves one species in a wider interval, keeps the other
  at its average filling outside the core, and averages over spin and depth.
  The ordinary cover provides the means. Projection remains optional.
- Added independent `bath_sites` and `mps_until` options to `run_hybrid`
  and the quench example. Default overlap, hard switching, adaptive
  selection, packed storage and fixed-parent behavior are unchanged.
- Recomputed 12-, 16- and 60-site controls. The two-site bath with a
  ramp reduced the 16-site maximum at the final step from 0.044526
  to 0.015806. The first miss remained step 16. On 60 sites, covariance
  improved while local doublons worsened versus finite-rank TDVP.
  Test changes to local densities independently before extending this method.

## Checks

Used the same upstream dependencies and capabilities as the
[earlier review](../docs/development/notes/2026-12-30-ccs-adaptive.md#numerical-environment).
The full CCS, public API and package layout selection passed 498 tests
with 285 optional skips on py312-pepsy and 782 with one skip on
py312-tensy. The nine Hubbard dynamics tests, including the optional
PDF check, passed on py312. The initial precision test spy needed
the added bath argument. It now checks both paths. The independent
dense test uses full bit strings and matrix exponentials.

The isolated archive plus both patches passed 218 focused CPU tests
with 16 optional skips. Both new API snippets ran. Width 6 was too
small for the longer CLI run, which correctly rejected invalid means.
The documented width-12 CUDA command completed all 30 steps.
Ruff and whitespace checks passed. Artifacts in
`store/ccs-spin-bath-20261230/` include the report, incremental patch
and review package. The two patches in the package apply in order to
the base above and exclude unrelated work.
