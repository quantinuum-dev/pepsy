# 2026-12-11 — DensityFit fixed bond layouts

- Scope covered the common DensityFit layout and gauge policy on branch
  `develop` at baseline `067267c`. The changes are in the working tree.
- `fixed_bond_layout=True` sets compatible virtual dimensions and stable
  packed tensor keys across weighted fits and fidelity-gated replay. It
  defaults pure MPS fits to a middle-site gauge. Density MPOs keep trace
  normalization, and TDVP keeps its full-Schmidt-rank input manifold.
- Adopted Quimb 1.15.0's exact QR gauge moves and Autoray 0.8.4's native
  array padding. Tested layout reuse with JAX and with Torch's cached
  contraction trace on fresh MPO targets. The benchmark runner now uses
  the public option. [API guide](../docs/api/fitting/local.md#densityfit-for-pure-mps-and-density-mpos)
- Eight focused CPU regressions passed. They cover dense loss readouts,
  DMRG-to-DensityFit replay, gate windows, density MPOs, and the TDVP gauge.
  Ruff and `git diff --check` passed.
- The broader DensityFit and public API run passed 273 cases and had one
  failure from its original rank-one TDVP fixture, where the orthogonality
  center was ambiguous. The corrected test uses an entangled state and
  passed in the final focused selection and the complete TDVP module
  rerun, which passed all ten cases.
