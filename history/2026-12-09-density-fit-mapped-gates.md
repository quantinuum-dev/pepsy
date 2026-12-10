# 2026-12-09 — DensityFit mapped gates

- Scope — accept `OneDMap` and unitary gate lists through the fit API.
- Branch and baseline — `develop` at `b27f9de`, with existing local edits.
- Commit status — working-tree edits.

Coordinate patches and gates now use a common chain ordering. Gate lists
build exact patch targets, with optional capped global replay for gates or
an MPO. The existing chain-index and precomputed-target paths remain
available. See the [implementation note](../docs/development/notes/2026-12-09-density-fit-mapped-gates.md)
and [2D example](../examples/density_fit_2d_targets.py).

The focused DensityFit, light-cone, public API, and package-layout selection
passed 196 tests with one skip. The skipped JAX device case passed separately
with two logical CPU devices. The three-step example completed on NumPy,
Torch, and JAX. The mapped CUDA probe preserved the output device and phase.
Ruff, local links, and Git whitespace checks passed.
The five mapped API regressions passed again with the current working-tree
reference-replay edits.

The full-suite attempt was stopped during cluster JIT checks. The independent
energy-readout test `test_envs_shares_one_sweep_and_rebuilds_after_state_change`
reproduced the existing missing Quimb `gen_block_environments` API failure.
