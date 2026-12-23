# 2026-12-23 — Adaptive analytical sampling

Branch `develop`, baseline `d97876d4`. This local follow-up adds batched
fixed-cut joins, reuse of occupied derivatives and optional adaptive chains
to the [analytical backend](../docs/api/vmc.md#analytical-ising-peps-time-evolution).
No push, production job or change to the earlier paused trajectory. Existing
MPO changes are outside this commit.

The [timing and mixing checks](../docs/development/notes/2026-12-23-analytic-ising.md#batched-joins-and-adaptive-sampling)
use a fixed 98-spin state. The stage improvement and sample requirements
are local observations. Memory use in large MPI runs and high-sample
trajectory convergence still need validation. Spin observables control
the sampling budget. Energy diagnostics and independent held-out checks
remain separate. The adaptive settings are part of restart metadata.

Reused the [tensor dependency audit](2026-12-23-analytic-ising.md).
The analytical, VMC API and symmetric tensor selections gave 313 passes,
including both CUDA cases. The two MPI skips passed on two and three ranks.
All 57 public API and layout checks passed in the installed development
environment. Checked Ruff, whitespace, documentation examples, links and
the standard-library normal quantile fallback. No full-suite run.
