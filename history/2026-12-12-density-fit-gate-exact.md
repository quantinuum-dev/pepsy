# 2026-12-12 — DensityFit gate modes

Branch `develop` started at `80cd5ac`. The changes are in the working tree.

`DensityFit.run` accepts `gate_mode="gate-exact"` for a whole-circuit fit
with layered global contractions and backward patch light cones.
`gate_mode="gate-compressed"` selects the existing replay path. Patch
cones skip diagonal gates wherever the propagated observable only carries
diagonal dependence. [API guide](../docs/api/fitting/local.md#exact-gate-targets).

The circuit, Ising and gate-mode selection passed 61 tests. The gate replay
selection passed 65 tests, and public API and package layout passed 55 tests.
Ruff and the Git whitespace check passed. A 4×4 Ising dense comparison and
CPU JAX, CPU Torch, and GPU CuPy checks verified target accuracy.
[Numerical checks and upstream support](../docs/development/notes/2026-12-12-density-fit-gate-exact.md).

The broader DensityFit test run was stopped after 85 passing tests.
