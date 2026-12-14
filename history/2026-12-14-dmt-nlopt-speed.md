# 2026-12-14 — DMT NLopt refinement speed

Added a one-point callback cache, forward-only NLopt evaluations on Torch
and JAX, and reuse of traced Torch contraction programs for scalar pure-MPS
RDM refinement. The benchmarked work began on `develop` at `34565e8`.

`refine_solver_options` exposes `maxtime` and `inner_gradients` for NLopt.
The opt-in `mma-ccsaq` refiner gives MMA half the evaluation and wall-time
budgets, then starts CCSAQ at the best feasible MPS with the remaining
budget. Both solvers use the same constraint constructed from stage one.
The [API guide](../docs/api/fitting/local.md#rdm-first-fit-with-constrained-refinement)
describes evaluation counting and the exact feasibility check.

NLopt requested extra objective callbacks after `maxeval` when using
value-only inner trials. The callback now enforces the evaluation budget
and returns the best feasible iterate recorded before the limit.

## Measurements

All comparisons used the [same two lattice cases](2026-12-14-dmt-gauss-newton.md)
on single-threaded Torch CPU with complex128 and zero RDM slack. Each
configuration ran twice in reverse order with the same seed and cap within
a case. The 50-callback runs included production trace preparation or
rebinding. Rounded median solve times follow.

| Case | MMA before → after | CCSAQ before → after |
| --- | ---: | ---: |
| 3×3, χ = 4 | 1.80 s → 0.77 s | 1.44 s → 0.65 s |
| 4×4, χ = 16 | 4.31 s → 1.98 s | 4.00 s → 1.67 s |

At fixed work, final infidelity agreed within $5\times10^{-9}$ in all cases.
The traced contraction programs account for most of the improvement. The
one-point cache avoids duplicate evaluations at the same iterate. Combining
the eager objective and RDM forward contractions to share the norm gave
mixed results. With eager contractions, forcing `inner_gradients=False`
saved derivative calls but made less fidelity progress in the short budgets.
The traced Torch path made forward-only trials cheap enough to improve
fidelity at equal time, so that option remains explicit.

| Public solver configuration | 3×3 infidelity in 2 s | 4×4 infidelity in 4 s |
| --- | ---: | ---: |
| CCSAQ with inner gradients | 0.004117 | 0.066740 |
| CCSAQ with value-only inner trials | 0.004036 | 0.060662 |
| MMA then CCSAQ with value-only inner trials | 0.004031 | 0.054452 |

The numbers are medians over both run orders with the production restart.
All 12 timed runs satisfied the stage-one RDM cap. The dense check on the
4×4 restart verified infidelity 0.0544521 and mean squared RDM error
$4.40018\times10^{-7}$ against a cap of $5.07539\times10^{-7}$.

## Validation

All 114 smoke tests and 28 focused regressions passed. They cover the
new solver selections, the Torch trace cache with fresh MPO targets,
value-only callbacks on Torch and JAX, and the existing DMT,
Gauss–Newton, and hard-bound paths. Ruff and `git diff --check` passed.
GPU performance and longer time budgets remain unmeasured.
