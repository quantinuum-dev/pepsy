# 2026-12-12 — Physical errors in Pauli DMT reports

- `PauliDMT(measure_errors=True)` measures peak and RMS protected RDM
  Frobenius errors and the global Hilbert–Schmidt distance in physical
  units. A bond entry uses its immediate target. An interval report uses
  the exact post-gate MPO before any splits in that interval.
- A canonical difference measures interval error without subtracting two
  nearly equal overlap norms. Dense CPU tests cover both absorption
  directions, full and interval updates, mixed-size RDMs, relaxed splits,
  and the zero truncation error of a one-site transfer.
- The local `pepsy_examples/DMT/dmt.py` workflow now uses these reports and
  records both collective Z moments after every gate. Existing trajectory
  data remains in its original run directory.
- The CPU regression selection passed 114 tests. A four-thread Torch
  complex128 period on the 4×4 torus passed all 64 measured updates at
  cap 32. The Z replay matched the saved Z² results across all 3,840
  gate rows to `7.8e-16` in absolute error.
- Changes are in the working trees.

[Error measurement API](../docs/api/optimizers/pauli_dmt.md#accuracy-and-performance-controls)
