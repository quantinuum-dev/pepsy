# CCS environments and scaling, 31 December 2026

- Scope covered the five requested research directions, with priority on
  Hubbard long-range correlations and coherent core–bath propagation.
- Branch `develop`, baseline `5ab2a6b6`. Included in the requested
  CCS commit with the [coupling follow-up](../docs/development/notes/2026-12-31-ccs-coupling.md).
  Concurrent DMT and PEPO work remains separate.
- Added [embedded MPS and pilot placement](../docs/api/optimizers/fermionic_blocks.md#evolve-an-embedded-core),
  a [finite-sector control](../docs/api/optimizers/fermionic_ccs.md#schmidt-bath-control)
  and [batched echoes](../docs/api/optimizers/ccs_response.md#shared-history-otocs).
  The [research note](../docs/development/notes/2026-12-31-ccs-embedding.md)
  links the drivers, comparison tables, validation scope and commands.
  Corrected the saved F4 pair RMSE exponent in the earlier adaptive note.
- The initial embedding checks passed 859 tests. One skipped PDF test passed in
  a separate environment. Default smoke passed 117 tests. Ruff passed.
  No full nightly suite or paper-scale circuit reruns.
- At 16 sites the embedded hybrid reduced far spin RMSE by 19.4% against
  the prior hybrid. Its last maximum error grew. The 60-site comparison
  uses finite TDVP data. The MPS improved its products of spin means,
  which the hybrid takes from the overlap solver. Its gain disappeared
  in the hybrid. The Schmidt control needs full-sector memory.
  Block placement reduced the work estimate but took more time with the pilot.
  The follow-up implements independent interface caps, alternating
  whole-state FIT sweeps and connected spin correlations. Each step
  propagates the fitted state. Keep these experimental controls opt-in.
  Direct evolution at larger working ranks was more accurate and
  faster on the tested 60-site chain. Long-time accuracy remains open.
- The 60-site 32 / 64 / 128 fit improved far connected error by 1.3%
  at fixed output ranks. All reruns with up to 16 sweeps converged.
  An isolated copy of the final code passed 105 focused checks and
  117 smoke tests. The split regression runs passed 1,122 tests with
  one optional skip. See the coupling note for the interrupted combined
  command, separate reruns and matched controls.
