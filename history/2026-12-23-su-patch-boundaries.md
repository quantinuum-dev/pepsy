# 2026-12-23 — Simple-update patches and batched bond splits

On `develop` at `f0ab27a0`, added SU closure and faster SU sweeps after
the [patch fixes](2026-12-23-patch-contraction-fixes.md). Both are in the
same local commit. Existing DMT and VMC edits were preserved.

- [PatchContract](../src/pepsy/boundary/patches.py) accepts `boundary="su"`
  for closed dense scalar covers. By default it runs two sequential sweeps
  on a copy. Pass separate gauges with the core to skip gauging. Final
  review added a warning and a batched retry for numerical failures during
  automatic gauging. Explicit schedules retain their requested order.
- [Gauge schedules](../src/pepsy/bp/gauges.py) reuse edge colors across
  sweeps. The [batched splits](../src/pepsy/bp/_batched_su.py) run on NumPy,
  Torch and eager JAX. Sequential remains the default because changing
  update order can change finite-sweep estimates.
- [Gauge tests](../tests/test_bp_local_gauges.py) and
  [patch checks](../tests/test_patch_contract.py) cover reconstruction,
  signed region estimates, weight reuse and Torch derivatives.
  The [measurements](../docs/development/notes/2026-12-23-su-patch-boundaries.md)
  compare gauging and end-to-end sliding-window timing separately.
- All 680 selected tests passed before final review. The staged fixes
  passed 56 focused tests on Quimb 1.16.0 and 24 on 1.15.0.
  Ruff and `git diff --check` passed.
  The full repository run again stopped at the baseline density-fit planner
  assertion. No packages were installed or changed in shared environments.
