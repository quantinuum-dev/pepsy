# 2026-12-30 — DAOE integration and 2D validation

Scope was further development of DAOE and 2D DMT before PEPO work.
Branch `develop` at `cd9da0d6` included the
[earlier uncommitted MPO implementation](2026-12-30-mpo-daoe.md).
All edits remain local, unstaged and uncommitted. Existing changes in
other subsystems were preserved.

## Implementation

- [PauliDMT](../docs/api/optimizers/pauli_dmt.md#daoe-with-physical-2d-regions)
  filters the native workspace and rolls a failed scheduled filter back
  with its gate. The filter is diagonal in the weighted basis too.
- The [shared diagnostic path](../src/pepsy/optimizers/_daoe.py) contracts
  physical Pauli weight fractions, separates damping from recompression
  and optionally rejects growth relative to the exact filtered target.
- Dense product MPO norm initialization now removes trivial virtual legs
  on a copy for DAOE and DMT. A 48-site binomial test covers the previous
  greedy contraction failure.

## Checks

The Quimb 1.16 focused run passed 779 with 94 skips. A final DAOE selection
including the additional spin-transport regression passed 30 with 8 skips.
Quimb 1.15 with CPU Torch/JAX passed 90 with one Symmray skip, then passed
the additional exchange test. Full first-failure testing in the primary
environment stopped after 932 passes and 635 skips on missing JAX in
`test_density_fit_scalar_gate_options_require_a_shared_reference`.
That case passed in the second environment. Ruff, API snippets, link and
whitespace checks passed.

## Findings

The [numerical record](../docs/development/notes/2026-12-30-pauli-dmt-daoe.md)
compares 4×4 Ising damping, metric, cadence and protection choices.
It also records the strict optimized-split precision failures for 3×3
exchange and the completed protected-SVD comparisons. The local error
benefit depended on the model. The guard checks filter recompression
only. No PEPO stability claim was tested.
