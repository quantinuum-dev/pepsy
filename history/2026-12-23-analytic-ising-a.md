# 2026-12-23 — Sampling, numerical safeguards and restart

Branch `develop`, baseline `e793d677`. This follow-up is included in a
local commit. No push or production job. The separate MPO edits remain
outside the commit. The paused NetKet trajectory was left untouched.

The [driver guide](../docs/api/vmc.md#analytical-ising-peps-time-evolution)
and [example](../examples/analytic_ising_wall.py) cover collective restart,
effective sample counts, failed shifts and optional stage limits.
CPU/MPI remains the default. The existing CUDA mode handles Gram assembly,
solve and velocity on rank zero. Restart requires the new NPZ metadata.

The [fixed-state check](../docs/development/notes/2026-12-23-analytic-ising.md#follow-up-on-sampling-cost-and-restarts)
compares small-matrix QR paths on identical draws. Reused the tensor
dependency audit from the [implementation](2026-12-23-analytic-ising.md).
No higher-sample trajectory or end-to-end speedup was measured.

The analytical, VMC API and symmetric tensor suites passed 303 checks
including CUDA parity with the development tensor libraries. The one MPI
skip passed separately on two and three ranks, including checkpoint replay.
The isolated import in the package layout test could not find Pepsy in the
GPU environment. All 57 public API and layout checks passed in the installed
Pepsy development environment. Ruff, relative links and whitespace passed.
The complete repository suite was not run.
