# 2026-12-16 — DMT logarithmic contraction budgets

The `develop` working tree at `217b4f1` accepts log₁₀ FLOP and log₂ peak
live tensor-byte limits in both gate planning and exact gate replay.
Gate-only planning uses the effective precision of the fit, including
observable MPOs when the dtype is inferred. Density-MPO replay uses
the same real-coordinate chain norm that the planner estimates.

The Cotengra retry splits its trials between independent FLOP and peak
tensor objectives, after the planner estimates the other work. CMA-ES,
Optuna, and the built-in high-quality profile use trial-based termination.
Failed plans report both limits and the blocking estimates for the tested
gate orders. The downstream 5×6 runner uses these estimates in its CLI
and a fresh path cache for each optimizer profile.

[DMT API and settings](../docs/api/optimizers/dmt.md#contraction-budget-batching)

The archived periodic 5×6 circuit at χ=16 fit all 60 ZZ gates under
limits of log₁₀ FLOPs 8 and log₂ peak tensor bytes 25. The cold path cache
run chose ten batches with maxima 7.847 and 21.197. A repeat using the
disk cache chose nine batches with maxima 7.957 and 21.705. One accepted
batch used the two 128-trial overlap searches. A fit-scope probe with
the 30 scalar RDM patches and the same limits reached a candidate-only
estimate of 10.125 and 24.613 before planning any target overlap. For
archived ZZ gate (2, 12), the fit-scope estimate was 10.755 and 25.604,
including the RDM target and forward contractions. The gate fit
preflight passed limits of 11 and 26. Rebuilding the saved repaired
overlap path reproduced its reported FLOPs and peak estimate.

The DMT optimizer, patching, light-cone, input normalization, and
selected density-fit checks passed 259 cases on CPU. The final focused
optimizer selection passed 27 cases, including the CMA-ES and Optuna
retries. The isolated API and layout suites passed 57 checks. Ruff and
the Git whitespace checks passed in both checkouts. The changes are in
the working trees.
