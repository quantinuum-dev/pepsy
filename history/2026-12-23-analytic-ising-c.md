# 2026-12-23 — Analytical conditioning and full grid preflight

Branch `develop`, baseline `7c28e952`. This local commit adds opt-in
[fit conditioning](../docs/api/vmc.md#analytical-ising-peps-time-evolution)
and a [100-spin preset](../examples/analytic_ising_10x10.args) that
defaults to preflight. The 98-spin example keeps its defaults. No push,
job launch or change to the paused trajectory. Unrelated MPO work remains
outside this commit.

See the [preparation record](../docs/development/notes/2026-12-23-analytic-ising.md#full-grid-preflight)
for the proposed t = 1 endpoint, sample and update limits, and matrix
sizes. Reused the [dependency review](2026-12-23-analytic-ising.md).
The local development environment can discover mpi4py via the ignored
`.cache/ising-10x10` directory on `PYTHONPATH`. No shared environment
was changed.

The focused numerical and preflight selection passed 26 tests. The API
and package layout selection passed 57. Checked Ruff, links and whitespace.
Preflight created no results directory. The full suite, MPI, CUDA and
evolution checks were left out. The pilot settings need trajectory tests
before drawing conclusions about stability or cost.
