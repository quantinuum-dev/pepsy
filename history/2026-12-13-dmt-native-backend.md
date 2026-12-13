# 2026-12-13 — Native DMT arrays and exact window preparation

- Scope covered the shared protected splitter and ALS refinement, computational
  MPO replay, and the Torch example's RDM and Hilbert–Schmidt readouts.
- The baselines were Pepsy `develop` at `0aba6c0` and Pepsy Examples `main`
  at `9068a41`. The changes are in the working trees.
- The [shared splitter](../src/pepsy/operators/_pauli_dmt.py) and
  [refinement](../src/pepsy/operators/_dmt_refine.py) allocate in the reference
  dtype and device, and reduce spectra on their backend before extracting
  scalar ranks. Global residual reporting also allocates its padding natively.
- Transfer replay retains exact thin QR/LQ before protected truncation. A
  regression checks that an eight-channel identity transfer is reduced to
  four channels by the tensor dimensions before the protected split.
- Explicitly disabling SciPy fallback now also reaches the optional Quimb
  Torch split drivers. The 4×4 example enables this policy and keeps its
  statevector, MPO cores, RDM panels, and moment contractions in Torch.
- CPU validation covered a full period at each of χ = 8, 16, and 32. The
  guarded χ = 32 replay covered 192 gates with Torch/NumPy array conversions
  and the SciPy SVD fallback blocked. A CUDA ALS check preserved dtype,
  device, and both protected borders.
- The refinement and Pauli DMT suites passed 125 cases. The ordinary MPO
  DMT suite passed 28 cases. The backend and Pauli MPO suites passed 95 with
  the optional CuPy case deselected. The four DMT example tests passed.
- The general magnetization entrypoint suite had 12 failures involving SDC
  availability and MPS modes. The same tests failed with Pepsy at `0aba6c0`.

## Full MPO sandwich

- [`MpoOptimizer.apply_mpo_sandwich`](../docs/api/optimizers/mpo.md#exact-mpo-sandwich-followed-by-dmt)
  uses Quimb's upper and lower operator methods to assemble $U^\dagger\rho U$
  before exact QR/LQ. The shared compressor starts at site zero, visits every
  bond and measures the completed sweep against the untruncated target.
- Regression coverage checks the dagger order against dense complex Torch,
  the canonical gauge before the first split, exponent accounting, post-sweep
  RDM and global errors, and rollback when compression rejects the update.
  Nine focused package tests and four DMT example tests passed.
- The downstream Ising replay defaults to the full sandwich for ZZ while RX
  uses an exact local action. The explicit interval mode supports matched
  comparisons. At two CPU threads its one-period pair runs took 3.30–4.93 s
  for χ = 8–32, compared with 5.52–7.77 s for the full sweep.
- Independent dense RDM and global error checks covered pure and mixed
  product inputs on 5, 6 and 8 sites with adjacent and distant ZZ gates.
  The largest discrepancy between a report and its dense reference was
  $2.5\times 10^{-16}$.
- The full-default replay passed 128 gate updates at χ = 16 with Torch/NumPy
  array conversions and SciPy SVD blocked. All six example tests passed.
