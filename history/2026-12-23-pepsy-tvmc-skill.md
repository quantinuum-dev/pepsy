# 2026-12-23 — Pepsy tVMC agent guidance

Branch `develop`, baseline `e361c288`. This documentation commit adds
[`pepsy-tvmc`](../.github/skills/pepsy-tvmc/SKILL.md) and a
[usage guide](../docs/howto/tvmc.md) for sampled PEPS evolution.
The repository instructions, router, catalog and agent bundle point to
the new skill. Torch and NetKet implementation guidance remains in
`pepsy-vmc`, and deterministic PEPS TDVP stays in `peps-tdvp`.
See the [API review](2026-12-23-analytic-ising-d.md) for the code baseline.

Checked the four affected skills, catalog, UI metadata, local links and
whitespace. The wall preflight regression passed. Verified the Python setup
and fixed fit using synthetic spins. The 100-spin preview and a restart
preview with a temporary synthetic step-10 checkpoint passed with sampling
and evolution blocked. Checked the MPI launch example with shell syntax
validation only. No solver or preset changes, simulation or job submission.
The full numerical suite was outside this documentation task.
