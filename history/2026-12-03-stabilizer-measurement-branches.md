# 2026-12-03 — Fixed-fault stabilizer branch replay

- Scope is cultivation branch replay for StabilizerMpsSimulator and
  StabilizerTreeSimulator with their usual truncation settings.
- Baseline is `develop` at `1e7e3d1`. Changes are in the working tree.

## Implementation

- `enumerate_measurement_branches` reuses the shared trajectory control
  path. It enumerates Born outcomes for a fixed circuit from a copy of the
  starting simulator and returns independent states and visible records.
  Forced outcomes retain their probability. Hidden reset outcomes contribute
  to the branch weights while remaining outside the visible record.
- The runner uses the existing measurement and compression methods in both
  backends. The NumPy exact-cooling and tree norm diagnostics skip the
  unsupported gradient-detachment operation on NumPy scalars.
- The [API guide](../docs/api/optimizers/noise.md#enumerating-branches-for-a-fixed-fault)
  documents the `1e-12` forced-measurement resolution and the live branch cap.

## Validation

- The branch, trajectory, import, and API selection passed 199 tests. Six
  additional checks passed for MPS compression parity and tree norm diagnostics.
- In a local 37-qubit real-T color-code growth probe, both backends reproduced
  16 visible records and matching probabilities and logical expectations for
  the clean circuit and for a circuit with a fixed boundary Z fault. All clean
  branches had the expected logical magic-state axis after growth.
- Validation used Pepsy 0.6.0, Stim 1.16.0, Quimb 1.15.0, Autoray 0.8.4,
  Cotengra 0.8.4.dev8, and Symmray 0.5.1.dev2. Ruff and diff checks passed.
- The broader stabilizer selection reported 713 passes, 2 skips, and 22
  failures. All 22 failed tests also failed on the starting revision. The
  full-suite run was stopped after 582 passes and 3 skips.
