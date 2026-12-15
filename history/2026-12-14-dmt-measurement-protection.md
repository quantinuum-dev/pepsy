# 2026-12-14 — Selected regions, correlators and exact observable MPOs

- Scope: implement the user's requested selected connected regions and exact
  measurement-MPO protection during SVD, in addition to existing RDM protection.
- Baselines: Pepsy `develop` at `7c72f2bb`; examples `main` at `f5c506d`.
- Publication: validated for commit/push on the branches above under the
  existing synchronization request. See Git history for the resulting commits.

## Implemented

- Greedy `select_dmt_regions`, square-lattice `required_supports` with cached
  JSON geometry, and logical-support mapping through installed MPO layouts.
- `protected_observables` / `observable_side` for ordinary and Pauli compression,
  adjacent gates, persistent Pauli evolution, ordinary gate replay, sandwiches
  and interval transfers. Explicit empty regions select observable/trace only.
- Native MPO-channel environments and endpoint constraints feed the existing
  protected split. No ordinary SVD or penalty fallback may drop exact observables.
  Nonlocal observable-protected gates use exact full targets, avoiding incorrect
  observable ordering in the SWAP workspace.
- Physical observable error fields, reciprocal-gauge-resistant channel scaling,
  native real/complex dtypes and a transactional Pauli observable setter.
- Bond-three `PauliMPO.collective_z_squared`, public guide, ownership map and
  executable selected-region/Z² example. The downstream DMT CLI adds JSON
  `--required-supports`, exact `--protect-z2` and explicit constraint policy.
- DmtOptimizer's protected initializer forwards physical-basis information.
  Its subsequent weighted/bounded fit remains distinct from exact SVD protection;
  a complete projected global DMRG solver was not implemented in this change.

Design, proof and upstream audit:
[observable protection note](../docs/development/notes/2026-12-14-dmt-observable-protection.md).

## Validation

- New protection, backend, gradient, virtual-gauge, constructor, replay,
  setter, initializer and transaction selection: **46 passed**, rerun on the
  final numerical source after moving basis ownership to the fitting caller.
- Expanded DMT, density-fitting, public API and package selection:
  **873 passed, 12 skipped** (CuPy unavailable), in 425 seconds. The final
  focused rerun also covers the subsequent basis-ownership refinement.
- Downstream DMT tests: **9 passed**, including native collective-Z² setup
  and selected-support configuration; no full long-time study launched.
- Final 3×3 examples: nine connected three-spin parents cover 14 vertical/
  diagonal pair supports, source bond 96 compressed to 64. Independent
  output-pair readouts give Z² defects `4.22e-17` (optimized) and `1.39e-17`
  (protected SVD); selected RDM defects are below `2.68e-15` for both.
- Default-diagnostic ordinary replay retains observable reports for both
  adjacent and cached one-site updates. Downstream CLI help exposes the new
  flags with its documented local-source PYTHONPATH.
- Ruff and whitespace checks passed; **109 local Markdown links** resolved.
- Full-suite attempt: **1466 passed, 83 skipped**, then stopped at the known
  `test_energy_readout.py::test_envs_shares_one_sweep_and_rebuilds_after_state_change`
  failure. Installed Quimb's `TensorNetwork1D` lacks `gen_block_environments`;
  the test fails during its upstream attribute lookup. This matches the
  independently established baseline blocker, outside the changed DMT paths.
  No full-suite pass is claimed. Log: `/tmp/pepsy_measurement_full.log`.

Checks use the required genpy interpreter, single BLAS threads, local package
source, bounded Cotengra workers and `/tmp` caches. No dependencies changed.
The previously documented installed-Quimb full-suite blocker and shared
PennyLane/Autoray pin conflict remain separate from these features.
