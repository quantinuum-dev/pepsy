---
name: ccs-optimizer
description: 'Run, review or extend Pepsy CCS methods including CoherentCoreSimulator, BlockedMpsSimulator, FermionicCoreSimulator, FermionicMpsSimulator, xy_response and OtocCoreSimulator. Use for OC-CCS, star MPOs, Ising annealing, Hubbard sectors and hybrid covariance, XY chains, stochastic baths, OTOCs, gradients, precision and CPU/GPU placement.'
---

# Coherent core simulation in Pepsy

Start with the [CCS guide](../../../docs/api/optimizers/ccs.md) and
[implementation](../../../src/pepsy/optimizers/ccs/). Use the
[MPS optimizer skill](../mps-optimizer/SKILL.md) for changes to the shared
gate grammar or exact-batch engine. Use [DMT](../dmt-optimizer/SKILL.md)
for a comparison involving mapped DMT gate streams.

## Identify the method

| Entry point | State and execution | Placement |
| --- | --- | --- |
| `CoherentCoreSimulator` | Dense kets on NumPy or Torch | `to_backend` and optional CPU/CUDA split |
| `BlockedMpsSimulator` | Block MPS with NumPy or Torch arrays | `to_backend` |
| `FermionicCoreSimulator` | Particle sectors on NumPy CPU or CuPy CUDA | `device`, `dtype`, `storage` |
| `FermionicMpsSimulator` | Symmray blocks on NumPy or Torch CPU/CUDA | `to_backend` |
| `xy_response`, `OtocCoreSimulator` | NumPy complex128 | CPU |

- The [original CCS paper](https://arxiv.org/pdf/2612.17309#page=3)
  describes several environment models. Pepsy implements reciprocal
  fields between the core and independent quantum clusters for ZZ
  interactions. Frozen fields are a baseline.
- For [OC-CCS](https://arxiv.org/pdf/2612.39709v2#page=3), check
  Eqs. 4–13 for the readout, Appendix B for conditional projection and
  Appendix D.1 for execution. Each core has an independent ket.
- For [MPS-CCS](../../../docs/api/optimizers/blocked_mps.md), use
  `BlockedMpsSimulator` and check Eqs. 15–16 and Appendix D.2. One open
  MPS connects disjoint X-basis blocks. Verify that every edge is internal
  or in exactly one star. Keep periodic edges and alternate star order.
  Compare untruncated evolution with a small dense ket before assessing
  finite-rank error. Check the full physical legs after sector truncation.
  Check the shared chi cap on tied sectors with `diagnostics=True`.
  Compare against `compression="quimb"` where the multiplet fits. Request
  `overlap_diagnostics=True` only to examine preparation overlaps.
  Record the block order, grouping, parity mode, cutoff, chi and time grid.
  The [runner](../../../examples/ccs_blocked_mps.py) supplies example
  orders for cylinder and diamond. Use `--blocks` for a known ordering.
  Record the input and selected orders for weighted placement. For
  adaptive runs check expansions and tolerance misses per bond. Compare
  batched Torch predictions to separate runs and record panel counts.
  The [blocked ensemble runner](../../../examples/ccs_mps_ensemble.py)
  uses five seeds on the 2 and 7 ns cylinders and twenty elsewhere.

## Hubbard sectors and grouped MPS

- Use [FermionicCoreSimulator](../../../docs/api/optimizers/fermionic_ccs.md)
  for overlapping sectors, fixed-parent expansions and mobile spin baths.
  Match the directed bonds, flux, mapper, initial occupations, Trotter
  formula and step parity. Check a tiny full sector before comparing
  intervals, rectangles, perimeter corrections or closed walks.
  Record `device`, `dtype`, `storage` and repacking frequency. Compare
  CuPy CUDA and packed scaled-fp16 or int12 against native complex128.
- Use [FermionicMpsSimulator](../../../docs/api/optimizers/fermionic_blocks.md)
  for grouped Symmray blocks. Check the physical (up, down) occupations
  against native (down, up) charges. Pass `to_backend` for NumPy or Torch
  CPU/CUDA. Check generated gates, `backend_info()` and the grouped
  state before comparing host float64 readouts. Follow the
  [fermion conventions](../pepsy-fermion-operators/SKILL.md) for graded
  gates. For [MPO replay](../mpo-dmt/SKILL.md), include a distant hop,
  its reversed order and a subsequent adjacent hop. Check trace and
  occupations. Native fermionic DMT uses NumPy blocks.
- For fixed, gradual or adaptive hybrids, compare both inputs separately
  at each readout. Record the distance switch, rank, interval widths,
  density source and any covariance projection. Check particle sums,
  local doublons and error by separation. Preserve the adaptive estimates
  before full-sector fallback. Report instability and fallback steps.
  A fallback can replace an unstable estimate after a valid sweep.
  Infeasible local probabilities require a wider cover. Rank agreement
  alone cannot certify long-time accuracy.

## XY response and scrambling

Use the [response and stochastic echo guide](../../../docs/api/optimizers/ccs_response.md).
Both methods use NumPy CPU.

- For `xy_response` match the ground-state parity, preparation rank,
  core, probes and time grid. Compare the circuit against the Gaussian
  reference. Verify the mixed canonical center, isometries and norm.
  Keep the inclusive core tail bound separate from the fixed interface
  and bath rank. Check zero and equality at the truncation threshold.
- For `OtocCoreSimulator` check exact full-core C2 and C4 before sampling.
  Follow the moving labels through SWAPs. Check contacts for product
  phases at both input precisions and for genuine entangling phases.
  Reuse the same measurement history in the echo. Compare clustered
  baths at fixed seeds, record Sobol or random sampling and separate
  sampling uncertainty from the bath approximation. Exercise automatic
  selection on deep circuits and check the Pauli cut in physical gate order.

## Reproduce the Ising problem

1. Match the product preparation, lattice edge order, periodic seams,
   chain map, time units and observable before comparing results.
   `region_weights` uses physical labels. Each region's first site is
   bit zero internally and the leading axis in public `state` snapshots.
2. Use `hamiltonian=` and `(time_ns, Gamma_GHz, B_GHz)` rows for a fresh
   anneal. The transverse sign is negative. `ising_gates` exports the
   physical RX/RZZ step before boundary projection. Circuit replay retains
   both core and bath states across calls. Stage them together on success.
3. Reject repeated sites within a region, including mapped aliases.
   Keep all nonempty intersections in the counting calculation. Only
   spin-flip symmetric schedules with independent components allow the
   automatic split. A shared conditional neighbor can connect components.
4. Check the reconstruction explicitly. Circuits default to linear and
   schedules to inverse. `z_sq` averages the entire selected ZZ matrix.
   Preserve positivity failures in `result.failures` and report coverage
   when comparing errors. Keep linear results on nonlinear failure.
   Check borderline positive spectra by Cholesky on the original matrix.
   Never shift or clip a failed spectrum.

## Respect the environment

- `isolated` drops cuts. `mean-field` freezes exterior Z.
  `self-consistent` evolves an independent exterior per core and overlap.
  Intersect each disjoint `bath_clusters` group with the exterior, leaving
  unlisted sites as singletons. Apply internal gates exactly. Across cuts
  both ends read Z from the same incoming ZZ layer. The default longitudinal
  fields vanish for symmetric named Ising preparations. Exercise feedback
  with tilted spins.
- `conditional` needs a schedule. Keep both the bath energy shift and the
  transverse overlap. A shared exterior site contributes once per core.
- Use `iter_exact_batches` on internal circuit segments. Stop at bath
  operations and restore logical axes before evaluating moments. Preserve
  the symbolic RZZ generator angle across a cut. A dense matrix only
  determines the principal phase.

## Verify spin backends and gradients

Resolve the converter once using Pepsy's backend helpers. Check
`backend_info()`, the actual ket and readout devices, and the real precision
paired with the complex state. Use `sim.to_backend` for caller-supplied
dense gates. Keep each bath with its core on the assigned device. Reduce
moments on the selected state device. A detached validation copy cannot
carry gate gradients.

Compare a full core with exact-batch, then a reduced cover with the same
schedule or a dense projection. Check Torch reverse gradients and
`forward_ad` tangents against finite differences, including identity
gates, zero fields and repeated positive eigenvalues. A dual tensor can
carry a derivative even when `requires_grad` is false. Keep it out of
constant-gate, symmetry and raw CUDA shortcuts that lose the derivative.
Under `torch.func`, check constant layers too. A wrapped tensor may
have no accessible data pointer.

## Check execution plans

Compare `batch_size=1, cuda_fusion=False` with automatic execution at
identical readouts. For the full reference set `spin_flip_symmetry=False`
and select native complex128. Verify complementary pairs, the high-spin
flip, and zero Z in the even sector. Preserve full kets for trainable
product states and trainable frozen fields, even at zero bias. Compare
mixed propagation with the double reference and inspect the actual
`propagation_dtypes` by physical size. For schedules pass the last requested
step as `schedule_steps` to `execution_plan` to include interpolation.
Include the circuit's final readout and leave room for autograd and
allocator workspaces. Confirm the reported batch sizes and `fused_layers`
on CUDA. Test with CuPy unavailable, trainable fields, mixed core sizes
and ordered conditional baths. Equal core size alone cannot establish
that local circuits have the same ordered gates. Synchronize the target
device around timings and record warm-up and peak allocated bytes.

Check `gpu_min_size="auto"` against single-device execution. Inspect
`devices_by_size`, `spilled_sizes`, the two device budgets and the runtime
`concurrent` flag. Keep differentiable steps on the caller thread. Count
cluster kets in planning, including both generations of persistent replay.
Keep `cuda_fast_phase` opt-in. Compare the actual `fast_phase_layers`,
norm drift and pair residuals against the standard and double paths.
For the scaled CUDA phase, compare with explicit angles at the same
precision and exercise shared-spin corrections and gradient fallback.

## Validate an annealing paper comparison

Use the [validation record](../../../docs/development/notes/2026-12-29-coherent-cores.md)
for data sources and commands. Match the corrected ADV1 schedule, lattice,
seed, core cap, bath, step size and MPS reference bond dimension. The
runner's `--precision paper` matches precision thresholds. Add
`--backend torch-cuda --gpu-min-size paper` to match placement.
Report the relative error over distinct pairs, positivity failures and
the minimum of the Appendix G inequalities. Distinguish a Figure 7
seed-zero comparison from Tables II and III. For all 20 ns cases the
upper panel shows MPS-CCS. Compare OC-CCS log with the lower panel.
Use [the ensemble runner](../../../examples/ccs_ensemble.py) to keep all
20 seeds separate from Table III's first five diamond seeds. With missing
MPS files use `--diagnostics-only`. Use `--score-only` with the archive to
add errors. Never report a mean over only successful inverse solves.

After activating the repository environment, run the relevant checks.

```bash
python -m pytest -q -o addopts='' tests/test_coherent_core.py tests/test_ccs_*.py
python examples/ccs_replay.py
python examples/ccs_mean_field.py --backend numpy --clusters
```

Use `--backend torch-cpu` or `--backend torch-cuda` for the corresponding
device checks. Report skipped devices and separate measured agreement from
performance claims.
