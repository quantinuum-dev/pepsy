# 2026-12-09 — Faster DensityFit sweeps and density MPOs

- Scope — Reduce repeated patch work and extend the DMRG solver to density operators.
- Branch and baseline — `develop` at `9a2ed89`.
- Commit status — working-tree edits.

Cache patch half windows across sites and batch matching center
contractions. A density MPO sweep projects onto the real unit-trace plane
and uses the quadratic RDM and Hilbert–Schmidt objective for its line step.
Both state types retain the full-loss rollback check. See the
[API guide](../docs/api/fitting/local.md#joint-dmrg-style-sweeps) and
[benchmark note](../docs/development/notes/2026-12-09-density-fit-joint-dmrg.md#cached-windows-batched-contractions-and-density-mpos).

The 8×8 JAX CUDA sweep time fell from 110.9 to 65.9 s for three-site patches
and from 356.1 to 180.8 s for four sites. Both runs reproduced the prior
losses. The 6×6 warmed NumPy timing fell from 4.79 to 2.84–2.91 s.
The focused CPU suites passed 105 cases and all 11 DMRG regression cases
passed separately. Density MPO CUDA smoke runs agreed across CuPy, JAX,
and Torch. Ruff and Git whitespace checks passed.
