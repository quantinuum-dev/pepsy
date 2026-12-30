# 2026-12-30 — Fermionic sector precision and CUDA

This part of the fermionic CCS work adds opt-in CUDA and mixed precision
to the [fixed-sector solver](../src/pepsy/optimizers/ccs/_fermion_sector.py).
Work started on `develop` at `43b78b43`. This was the initial uncommitted
handoff for the [combined CCS change](2026-12-30-fermionic-mps.md).

The default CPU path retains double precision. Single precision stores the
ket and gates at half the bytes per coefficient and computes normalized
moments in double precision. Optional CuPy runs disjoint hopping pairs and
moment reductions on one selected CUDA device. The public simulator
passes these choices to both region expansions.

The [precision checks](../tests/test_ccs_fermion_precision.py) and
[existing fermionic suite](../tests/test_ccs_fermionic.py) passed together
with 23 tests, including both CUDA precisions. Three CPU checks also passed
without the optional package overlay. Ruff and `git diff --check` passed.
The [numerical record](../docs/development/notes/2026-12-30-fermion-precision.md)
lists comparison sizes and errors. Large CUDA runs and timings remain
unverified.
