# 2026-12-30 — Adaptive DAOE, extrapolation and 2D convergence

Branch `develop`, baseline `cd9da0d6`. Local changes only. No commit
or publication. The starting tree included earlier MPO, DMT and PEPO work.

- Both MPO drivers now share an optional physical displacement limit
  and cache transfers by effective strength in
  [the DAOE helper](../src/pepsy/optimizers/_daoe.py). Fixed damping
  and the independent recompression guard retain their previous defaults.
- Added [zero-strength fits](../docs/api/optimizers/pauli_dmt.md#zero-damping-extrapolation)
  for host observables. The [study](../examples/pauli_daoe_convergence.py)
  reuses the [mapped input](../examples/dmt_2d_dynamics.py) and checks
  4×4, 4×5 and 5×5. See the [methods, measurements and commands](../docs/development/notes/2026-12-30-daoe-convergence.md).
  Higher χ helped consistently. Positive-strength fits were sensitive
  to the fit window. Late 5×5 absolute error remains unknown.
- Quimb 1.16 CPU passed 790 focused MPO, DMT, geometry, dynamics and
  public API tests with 96 skips. The separate
  [convergence tests](../tests/test_daoe_convergence.py) passed 26 with
  two optional backend skips. A full run with `-x` stopped after 932
  passes and 635 skips at
  `test_density_fit_scalar_gate_options_require_a_shared_reference`
  because JAX was absent. Quimb 1.15 with CPU Torch and JAX passed 119
  including that case and all new tests. One Symmray case skipped.
- The DMT mathematical probe with `--check-kernel`, API examples, Ruff,
  relative links and whitespace checks passed. Accelerator execution,
  block-sparse filtering and native PEPO remain unverified here.
