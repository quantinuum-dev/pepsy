# 2026-12-15 — Batch DMT protection vectors

Pepsy `develop` was at `39fc577` with existing working-tree edits. This change
is local and uncommitted. The periodic 5×6, $\ell=4$, $\chi=128$ optimized CPU
worker was stopped on request. Its period-2 checkpoint and gate CSV are in
the original Pepsy Examples run directory.

The shared [DMT kernel](../src/pepsy/operators/_pauli_dmt.py) batches string
contractions by site and physical projection. The
[normalization regression](../tests/test_pauli_dmt_optimizations.py) covers
tiny and zero directions in a single batch on NumPy and Torch. The
[checkpoint benchmark](../docs/development/notes/2026-12-15-dmt-projection-batching.md)
records both truncation modes, the MPO output differences, and the speedup.

The focused CPU DMT selection had 298 passes, with three failures reproduced
using the original projection function. The optional Symmray test lacked
`get_symmetry`, and two Torch gradient tests returned NaN. Ruff and
`git diff --check` passed. The selection excluded slow, JAX, CuPy, and variational
cases. The full suite remains incomplete.

The follow-up reused Schmidt projections and protected bases across retries on
the same bond. `MpoOptimizer.apply_mpo_sandwich` and `apply_transfer_mpo` now
default to zero ALS sweeps, matching gate-stream replay and retaining the
existing region-based splitter selection. The targeted CPU selection for the
kernel passed 306 tests with the three established failures excluded. A
separate check of the gate defaults and sandwich guards passed all 10 tests.
