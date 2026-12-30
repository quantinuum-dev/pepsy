# 2026-12-30 · Fermionic CCS convergence and packed sectors

Prepared on `develop` from `e2151f80` for the requested commit and push.
Concurrent MPO DMT and Majorana work is outside this change.

- Added an independent rank sweep and optional two-layout mixture in
  [FermionicMpsSimulator](../docs/api/optimizers/fermionic_blocks.md#check-bond-convergence).
  The eight-site trajectory reaches the exact circuit. At 16 sites
  averaging improved late pair errors at high rank. Long-time 16- and
  60-site MPS convergence remains unestablished.
- Added an explicit [covariance projection](../docs/api/optimizers/fermionic_ccs.md#constrain-the-overlap-covariance)
  for complete overlap readouts. Raw values remain the default. The
  [driver](../examples/ccs_hubbard.py) can save both and the
  [Table III scorer](../examples/ccs_hubbard_table.py) can compare them.
- Added [scaled FP16 and INT12](../docs/development/notes/2026-12-30-packed-sectors.md)
  to the CPU and optional CuPy sector paths. Measured both on the 60-site
  chain. See the [study](../docs/development/notes/2026-12-30-fermionic-convergence.md)
  for the width, rank, storage and constraint comparisons. The existing
  [upstream review](../docs/development/notes/symmray.md#upstream-audit-and-current-opportunities)
  applies to the unchanged native MPS stack.
- Recomputed the 6×6 perimeter and two short-walk increments on CPU.
  The [support rule](../docs/development/notes/2026-12-30-hubbard-perimeters.md)
  matches all three printed Appendix D values. Retained the original
  full-perimeter option and 4×4 default.

The isolated CCS, MPS fermion, relevant symmetric tensor, public API
and package layout selection included the slow 6×6 plan. It gave
829 passes, 151 skips and 169 deselections. A separate CUDA-enabled
precision run gave 10 passes including all four packed cases. The
initial INT12 control missed an assumed 0.001 absolute error target
on a ring and parent. CPU quantization independently reproduced it.
Tests cover both accumulated storage error and CPU/CUDA agreement.
Ran the two new API examples and a width-10 INT12 archive through
the two-estimator scorer. Ruff and whitespace checks cover the
publication snapshot. The full repository suite, multi-GPU performance
and width-18 CPU evolution remain untested.
