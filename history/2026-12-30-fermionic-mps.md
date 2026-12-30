# 2026-12-30 · Fermionic Hubbard blocks and reference comparisons

Branch `develop`, baseline `43b78b43`. The initial working-tree changes
were reviewed together for one user-requested CCS commit and push.
Concurrent MPO DMT and Majorana edits are separate work.

- Added [FermionicMpsSimulator](../src/pepsy/optimizers/ccs/fermionic_mps.py)
  over the existing grouped Symmray product-state and gate helpers. Shares
  the ordered circuit with the sector solver. One open MPS carries all
  inter-block correlations. The [API guide](../docs/api/optimizers/fermionic_blocks.md)
  covers charge order, cutoff, measured ranks and normalized readout.
- Added MPS and sector execution options in the [driver](../examples/ccs_hubbard.py)
  and an offline [Table III scorer](../examples/ccs_hubbard_table.py).
  See the [numerical comparisons](../docs/development/notes/2026-12-30-fermionic-mps.md),
  [Symmray review](../docs/development/notes/symmray.md),
  [precision checks](2026-12-30-fermion-precision.md) and
  [loop checks](2026-12-30-hubbard-loops.md). The independent 6×6 F4
  and augmented perimeter sums leave a discrepancy of about 0.000012
  with Appendix D. The separate cover confirmed all changed weights.
- Focused CCS, MPS fermion, relevant symmetric tensor, public API and
  layout tests gave 796 passes, 147 skips and 169 deselections. The
  selection included the slow 6×6 geometry check. The subsequent scorer,
  MPS, public API and layout selection gave 78 passes. Two CUDA precision
  cases passed separately on one GPU. The full repository suite was not run.
  Ruff, local link checks and whitespace checks passed.
- Publication review added backend and charge metadata to the archives
  and rejected inconsistent pair matrices in the scorer. The isolated
  snapshot gave 800 passes, 147 skips and 169 deselections in the focused
  CPU run. Both CUDA precision tests passed separately. The 12-site CUDA
  check agreed with CPU double within 2.85e−8 for complex64 and 7.8e−16
  for complex128. The 16-site MPS replay matched every saved moment and
  all seven width-14 and IBM scores still matched Table III.

The blocked solver is a CPU complex128 research implementation. Results
at 60 sites and 6×6 still depend strongly on bond dimension. The tests
cover conversion of a DMRG dimer for native replay. The simulator itself
starts from Fock products. Width 18 with scaled half storage and INT12
quantization remain outside this change.
