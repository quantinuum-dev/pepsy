# 2026-12-09 — DensityFit gate reference replay

- Scope — Default gate references to existing MPS DMRG replay.
- Branch and baseline — `develop` at `b27f9de`, with existing mapped-gate edits.
- Commit status — working-tree edits.

**Adopt** [MpsOptimizer's DMRG defaults](../docs/api/optimizers/mps.md) for
[gate reference replay](../src/pepsy/optimizers/mps/reference.py). The caller
sets the reference cap. DensityFit builds the candidate at its own cap with
zip-up followed by the ordinary two-site FIT initializer. See the
[DensityFit API](../docs/api/fitting/local.md#independent-local-rdms-and-global-mps-reference).

The installed Quimb 1.15.0 uses SRC for the NumPy guess. The Torch and JAX
examples used Pepsy's existing direct-guess fallback and completed DMRG
replay. The [mapped-gate note](../docs/development/notes/2026-12-09-density-fit-mapped-gates.md)
records the remaining dependency versions and upstream sources.

All 43 density-target tests and the three-step NumPy, Torch, and JAX CPU
examples passed. The regression compares the cap-two gate reference with
explicit `MpsOptimizer(mode="dmrg")` replay using `guess-src`.

## Direct candidate seed

The follow-up changes the default seed for a separate global MPS reference
to Quimb `direct` compression at the candidate cap. Explicit
`initial_guess="fit"` selects the prior zip-up and two-site FIT initializer.
The seed tests compare supplied and automatically built references with
independent direct compression and exact circuit RDMs. All 93 CPU tests in
the DensityFit and density-target suites passed. The three-step JAX and
Torch CPU gate examples, Ruff, and Git whitespace checks passed.
