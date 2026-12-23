# 2026-12-23 — Analytical PEPS time evolution

The requested solver, GPU benchmark, tests and documentation are grouped
in this local commit on `develop`, based on `31d5b462`. No push. Existing
MPO interval edits, including a separate changelog hunk, remain outside
this commit. The earlier paused trajectory was left untouched.

## Implementation

The [public guide](../docs/api/vmc.md#analytical-ising-peps-time-evolution)
covers dense Ising grids, the symbolic `VMC` adapter, corrected row
proposals, adaptive boundaries, held-out tests and midpoint evolution.
CPU ranks distribute the derivative contractions and Gram contributions.
The CUDA option fits on rank zero and leaves sampling on CPU.

## Validation

- [Focused checks](../tests/test_vmc_analytic.py) include a four-spin
  exact reference through time six, CPU/CUDA parity and MPI equivalence.
  The combined analytical, VMC API, Torch TDVP and import selection
  passed 115 checks with the development tensor libraries. Its one
  MPI skip passed separately with both two and three ranks. The 57
  public API and package layout checks passed. Ruff and whitespace
  were checked. The complete repository suite was not run.
- The original GPU environment gave 94 passes and five failures in
  the existing VMC API, Torch TDVP and import tests. All five reproduced
  on the unchanged baseline. Three need Symmray and the two
  `test_pepo_startup_then_fixed_d_tdvp_matches_dense_evolution` cases
  hit a Torch/NumPy reshape in Quimb. A process-local overlay of the
  development libraries resolved all five.
- The [validation record](../docs/development/notes/2026-12-23-analytic-ising.md)
  compares the archived 4,096-draw velocity, sample counts, shifts,
  D = 2 and D = 4. The first ten D = 4 steps at seed 20261227 were
  replayed after the MPI transfer change. Parameters and endpoints
  matched exactly. New raw data and plots are in the ignored local
  `store/analytic-wall-20261223/` folder.

## Limits

These wall runs diagnose undersampling. Energy drift is large even
when the regularized solve is accurate. Neither the six low-budget
runs nor the single previous-velocity trial establishes late-time
convergence. A high-sample time-six study remains open.
