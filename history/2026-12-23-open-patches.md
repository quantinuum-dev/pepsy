# 23 December 2026 — Open PEPS patches and reduced ALS

Implemented the requested open contraction on `develop` from `ae53242a`.
The publication commit groups the open contraction, reduced-update adapter,
tests and documentation. The independent DMT and VMC work stays separate.

## What changed

- [PatchContract](../src/pepsy/boundary/patches.py) accepts physical,
  virtual and reduced outputs with SU or D2BP closures through
  [contract_open](../docs/api/boundary/sweeps.md#open-peps-environments).
  [Region evaluation](../src/pepsy/boundary/_open_patches.py) pins the
  active tensors, completes intersections and normalizes on one reference.
  Only layouts and paths persist between evaluations.
- [Reduced updates](../src/pepsy/bp/reduced_update.py) share the local
  double-layer builder. `ReducedEnvironmentUpdateProblem.from_patches`
  supplies the same gate target to existing ALS solvers. The scalar
  contraction route and default evolution policy are unchanged.

## Validation

The [numerical record](../docs/development/notes/2026-12-23-open-patches.md)
documents the 192 matrix comparisons and the 32 four-way local gate fits.
Local scripts and individual costs are in `store/open-patches-20261223`.
The [new tests](../tests/test_patch_open.py) include independent complex
dense references, common-support intersections, frozen caps, gradients,
layout reuse, scale handling and signed PSD correction. The documented
SU and D2BP examples ran through ALS on the 10×10 wall. The finite D2BP
solve issued a convergence warning.

After review, all 298 selected tests passed in the isolated native
environment. This covered patch and frontier contraction, reduced updates,
cluster patches, PEPO legs, a graded compression regression, public API
and layout. Ruff, local documentation links and `git diff --check` passed.
The saved cost table was reproduced on a second run.

The shared interpreter passed the 12 new tests. Its isolated import
subprocess cannot see the source checkout, and the full run stopped after
402 passes and two skips because its Symmray lacks `BlockVector`. The
isolated full run was interrupted after 836 completed tests and five
minutes without another result in the cluster JIT section.
The [existing density-fit planner mismatch](../docs/development/notes/2026-12-23-su-scale-jax.md)
also reproduced independently. The new path is dense and eager.

## Publication checks

On `96b15782` with the open patch changes applied, 151 patch, frontier
and BP cluster tests passed and 18 skipped. The reduced-update and PEPO
leg tests added 71 passes. Ruff passed for `src` and `tests`.

Local follow-up runs under `store/open-wall-20261223` checked a single
cut on 6×6 grids and replayed the horizontal wall. The benchmark's
accelerated whole-lattice 4×3 ALS experiment improved final imbalance at
D = 2, but direct SU was closer to the MPS comparison at D = 3 and 4.
Only the SU replay and readout are part of the dedicated example in
`pepsy_examples`. The GPU checks there exercise boundary-MPS readout.
