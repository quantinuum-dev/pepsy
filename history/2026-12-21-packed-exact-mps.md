# 2026-12-21 — Packed exact MPS replay

- Scope covers U1, U1U1, and Z2 replay in `exact-charge` and
  `exact-batch-charge` on `develop` from baseline `ce329b4`.
- The named modes supersede the draft constructor flag. Mode discovery,
  progress reporting, transitions, and the MPS optimizer skill use the names.
- The working-tree change preserves the physical gate order and native
  Symmray grading. A packed state can continue replay, expose a local support,
  or reconstruct the usual native exact state. The default exact modes retain
  their existing behavior.
- The [API guide](../docs/api/optimizers/mps.md#packed-symmray-exact-replay)
  describes the option and readouts. The [replay pilot](../docs/development/notes/2026-12-21-packed-exact-mps.md)
  records the matched 16-site check and the 24- and 28-site periodic runs.
- Focused checks cover periodic seam gates, both charge modes, U1, U1U1, Z2,
  parity-preserving pairing, virtual cyclic input, local readout, and gradients.
  The final CPU replay and layout selection passed 178 tests with six
  accelerator skips. The installed-environment public API and package layout
  suite passed 57 tests.
  A four-site Torch CUDA U1U1 smoke replay matched the original native path
  in a common physical basis. The CuPy dense exact tests reproduce an
  unhashable `Device` error on unchanged `ce329b4` with the same Autoray
  environment. Two U1U1 sampler failures and three Gibbs reference or scale
  failures also reproduce on that baseline. Ruff and the skill catalog check
  pass. The full suite was outside this validation scope.
