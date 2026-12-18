# 2026-12-17 — Scalar RDM targets in stateful DMT

Pepsy `develop` started at `9ab0b0d`. The changes are in the working tree.

`DmtOptimizer` and `BudgetedDmtOptimizer` now use closed Cotengra traces by
default for full-chain tensor-network targets. Exact gate fits build layered
targets from the backward light cones of explicit patches and mapped
supports. The budget planner estimates the same scalar objective used in
replay. [DMT API](../docs/api/optimizers/dmt.md)

The [4×4 runner](../../pepsy_examples/DMT/strang_budget_4x4.py) passes
`rdm_loss="scalar"` explicitly. The [DMT optimizer skill](../.github/skills/dmt-optimizer/SKILL.md)
records this rule for future RDM fits. The [earlier pilot](2026-12-17-dmt-4x4-gpu.md)
records the separate dense-RDM measurements.

The RTX A5000 plan-only run selected one 32-gate batch with scalar RDMs.
A six-site GPU JAX L-BFGS check reduced the loss in two consecutive scalar
fits and reused the compiled loss and target layouts on the second fit.
All 80 DMT optimizer tests and five focused compatibility cases passed on
CPU. A direct MPS compression check matched the dense reference loss. Ruff
and the skill validators passed. The first 4×4 fit-scope scalar path search
stopped at the validation command's external `timeout 45s`. Pepsy passed
`max_time=None` to Cotengra. A broader compatibility run was stopped after
88 passes and a cache-mock failure that also reproduces at `9ab0b0d`. The
mock expects the planner call without its existing `optlib="cmaes"` argument.

The untimed per-term probe recorded 51 closed contraction trees for the
periodic 4×4 batch of 32 ZZ gates at χ=8. The RDM terms use full replica
networks with traced exteriors still represented by tensor factors. Across
the saved paths, the cost was 3,419,556,528 FLOPs with a maximum of 3,681,600
live tensor bytes for patch 12's target purity. Reconstructing all 51 trees
reproduced both metrics for each term. A cache-only replay of the fit-scope
planner reproduced the component costs. The probe ran no optimization fit.
The local artifacts are `term-trees.json` and `term-costs.csv` under
`/tmp/pepsy-4x4-scalar-untimed.vZ8NDa/`.

`include_contraction_terms=True` now exposes those details in
`DmtOptimizer.plan_gate_batches()` and `BudgetedDmtOptimizer.plan_step()`.
Use fit scope to include the scalar RDM terms in the batch limits. The
paths stored in each accepted batch carry the estimates used by the budget,
including log₁₀ FLOPs and log₂ peak live tensor bytes. A tight FLOP limit
split the test gate stream with and without the term records, and the saved
paths reproduced their reported estimates without evaluating the networks.
The 4×4 class API check used limits of 10 log₁₀ FLOPs and 25 log₂ peak bytes.
It saved one 32-gate batch with 51 terms, log₁₀ FLOPs 9.5340, and log₂ peak
bytes 21.8119 in `budget-plan.json` alongside the probe artifacts.
The 81 DMT tests and 57 public API and layout checks passed. A scalar density
MPO estimate with an observable also matched the per-term sum and peak to
the batch totals. Ruff and Git whitespace checks passed.

The Optuna 4×4 budget run used `combo-64` and 256 trials per uncached layout
across all 50 searched scalar networks. A fresh cache-only planner reproduced
the one 32-gate batch with log₁₀ FLOPs 9.5129 and log₂ peak bytes 21.7022.
Comparing those paths to the CMA-ES paths selected 38 Optuna trees and nine
CMA-ES trees, with three ties among searched layouts. The candidate norm
kept its fixed chain path. The combined cache reproduced log₁₀ FLOPs 9.5087
and log₂ peak bytes 21.7022. Both caches were verified through fresh planners
under the normal Pepsy cache root in `optuna-parallel-256` and
`cmaes-optuna-256`. The plans and `comparison.json` are under
`/tmp/pepsy-4x4-optuna-budget.TrRyvq/`.

Both path libraries now have regression coverage for the best trial score,
disk path reuse for closed scalar terms, and budget-aware overlap recovery
with scalar RDM costs included. All 83 DMT tests passed after those additions.

`DmtOptimizer` now simplifies diagonal gate factors in closed scalar
networks and removes local gates from the terminal commuting block when
computing target purities. The 4×4 Optuna plan retains 12 gates per target
purity and 24 per cross trace. The fresh cache-only planner reproduced the
32-gate plan under limits of 10 log₁₀ FLOPs and 25 log₂ peak bytes.
Estimated work fell from 9.5087 to 8.9111 log₁₀ FLOPs, with 21.5978 log₂
peak bytes. The plan is `/tmp/pepsy-4x4-compact-zz.S6qJKU/optuna-budget.json`.
[Diagonal contraction evidence](../docs/development/notes/2026-12-17-dmt-commuting-zz.md)

The DMT and Ising light-cone cases passed across the suite and the focused
replay rerun. The 21 scalar and batched replica regression cases passed.
A Torch L-BFGS smoke fit evaluated the closed diagonal gate networks.

The diagonal reduction now calls Quimb `full_simplify` with `seq="D"` on
fixed gate support networks. The 4×4 verification reproduced all 51 paths
and costs in the existing Optuna plan. It simplified 34 layouts cold and
reused all 34 in a fresh planner. The native-simplification plan is
`/tmp/pepsy-4x4-quimb-full-simplify.q654T1/optuna-budget.json`.

Two successive complex128 JAX L-BFGS fits on the RTX A5000 used the same
4×4 optimizer instance, the saved one-batch plan, and two iterations per
fit. The first fit took 566.6 s and started 84 additional runtime layout
searches. Shape-only prewarming populated the remaining environment and
scalar paths while it ran. XLA spent 96.7 s compiling the line-search
executable. The second fit took 12.4 s, started zero path searches, reused
both target and loss layouts, and hit the compiled L-BFGS program cache.
Both fits reused the saved overlap path. The measurements are in
`/tmp/pepsy-4x4-jax-reuse.Pkblx6/fits.json`.

The diagonal reduction now merges the known equal axes directly and keeps
the topology cache. The cache-only 4×4 Optuna planner reproduced all 51 term
paths and costs. XLA compiled the complex128 value-and-gradient executable
in 32.9 s and the L-BFGS line-search executable in 94.5 s on the RTX A5000.
After loading those executables, the second χ=8 fit reused the loss and
target layouts. Its two L-BFGS iterations took 0.334 s including solver
setup and initial gradient evaluation, of which 0.160 s was the compiled
line-search chunk. The full warm fit took 5.505 s with zero new contraction
searches. Results are in `/tmp/pepsy-4x4-lbfgs-warm.hTocwd/fits.json`.

The scalar fit now shares the input MPS norm across the cross and purity
cones and reuses diagonal gate factor arrays within each batch. On the RTX
A5000, with complex128, cache-only Optuna and two JAX L-BFGS iterations per
fit, the third χ=8, ℓ=3 fit fell from 4.14 s to 1.97 s. Gate factors fell from
1.66 s to 0.44 s and exterior sweeps from 1.17 s to 0.27 s. L-BFGS took 0.28 s
in both profiles. The loss agreed within 4.3e-15 over the three fits. JAX's
process allocator peak fell from 29.42 to 29.01 log₂ bytes. The baseline
profile is `/tmp/pepsy-dmt-4x4-profile.7kdhl8/profile.json` and the updated
profile is `/tmp/pepsy-dmt-4x4-profile-optimized.PemB43/profile.json`.

The 4×4 runner accepts χ=8 or 16 and two periodic stride-one patch covers.
For ℓ=3 the sixteen 3×3 patches cover 96 connected triples. For ℓ=4 the eight
3×4 and 4×3 patches cover 280 connected quadruples. All four layouts had
singleton candidate-purity and cross-trace groups under the existing `vmap`
layout match, so the traced graphs use the individual contraction paths.
All four CPU-only CLI runs reproduced the respective cache-only Optuna plans
and accepted 32 gates in one batch. The 256-trial trees and cost breakdowns
are in `/tmp/pepsy-4x4-chi8-chi16-budget.DbNacm`. Rebuilding all 156 trees
from their exported orders reproduced their FLOP and memory estimates.
The shape-only runtime check also found every environment and closed trace
path in the Optuna cache. The 85 DMT optimizer tests passed with the extended
test selection.

The χ=16 GPU smoke checks ran with zero optimizer iterations and cache-only
Optuna paths. The ℓ=4 objective evaluated on the RTX A5000 in 38.61 s from
a fresh process. The ℓ=3 objective took 48.40 s in the same process. JAX
recorded a process allocator peak of 31.23 log₂ bytes over both runs. The
per-configuration results are in
`/tmp/pepsy-4x4-chi8-chi16-budget.DbNacm/gpu-smoke.json`.

The χ=8, ℓ=3 trust-Krylov probe used the cached 32-gate plan, complex128,
and the same RX-rotated product seed as the L-BFGS profile. SciPy ran 10
outer iterations with 11 value-and-gradient calls and 150 JAX Hessian-vector
products on the RTX A5000. The initial loss for that seed was 1.529993 and
the accepted loss at iteration 10 was 0.023608. XLA compiled the gradient
in 20.81 s and the Hessian-vector executable in 54.83 s and stored both in
the persistent cache. Iterations 2–10 took 16.59 s. The summary writer raised
after the solve due to a duplicate field. The reconstructed report retains
the iteration measurements in `/tmp/pepsy-4x4-trust-krylov.mp5THz/results.json`.

The 4×4 runner now defaults to 22 Strang periods, χ=8, ℓ=3, scalar RDMs,
and one cached Optuna batch of all 32 ZZ gates per period. The objective
weights are 0.99 global and 0.01 RDM. SciPy Trust-Krylov uses JAX CUDA
derivatives and a cap of 20 outer iterations per fit. The CPU preflight
reproduced all 51 term paths with the new defaults. The run outputs are in
`../pepsy_examples/DMT/store/trust_krylov_4x4_chi8_22.LE2mVg`.

All 22 periods completed on the RTX A5000, with 440 outer iterations, 462
value-and-gradient calls and 7,660 Hessian-vector products. Iterations in
periods 2–22 averaged 2.13 s of solver time. The 22 periods took 1,303.17 s,
including the first period's preparation and JIT compilation. The latter
took 36.14 s for value and gradient and 84.67 s for Hessian-vector products.
All later periods reused both layouts. The final trajectory fidelity at
$t|J|=5.5$ was 0.348205 and the final batch fidelity was 0.954268. All 22
checkpoints matched the fixed bond profile `[2, 4, 8 × 11, 4, 2]` and the
mixed-canonical center at zero-based site 8. The maximum isometry or center
norm error was 1.33e-15. The budget and JAX process peaks were 21.5978 and
29.1849 log₂ bytes, respectively. The run directory includes the trajectory,
plot, solver counts, 22 checkpoints, and verified `summary.json`.
`trajectory.csv` records both DMT and exact Strang values of the first and
second moments of $M_Z$ and $M_X$, energy per site, and squared norm for
every period. At $t|J|=5.5$, the DMT and exact values were 0.719359 and
0.518475 for $\langle M_Z^2\rangle$, 0.807199 and 0.477108 for
$\langle M_Z\rangle$, 0.293423 and 0.233693 for $\langle M_X^2\rangle$,
and −0.489459 and −0.355682 for $\langle M_X\rangle$.

The [Trust-Krylov notebook](../../pepsy_examples/DMT/strang_trust_krylov_4x4.ipynb)
plots the four saved moments against exact Strang, followed by the RDM, batch,
and full-trajectory errors. Its diagnostic table records that both fit errors
decreased from the seed in every period and every solve reached the cap.
All seven figures rendered in the executed copy under
`/tmp/pepsy_examples_executed/trust_krylov_4x4.wbqM28`.

Independent closed-swap contractions rebuilt the sliding-window RDM errors
from all 22 checkpoint pairs within 1.61e-15. Every window's error rose from
period 1 to period 2. The corresponding mean three-site error was 0.001886
then 0.013868. The χ=8 Schmidt bound on unavoidable global infidelity across
the middle bond rose from 0.003976 to 0.056910. The two audits are under
`../pepsy_examples/DMT/store/trust_krylov_4x4_chi8_22.LE2mVg`.

The `--regions connected --ell 3` option selects all 96 triples and keeps
the full 32-gate batch. Optuna cached 577 new layout paths for the connected
run. Each of the 291 budget trees reproduced its saved cost. The full plan
uses 8.3876 log₁₀ FLOPs and 18.8677 log₂ peak live tensor bytes. The matched
trajectory runs in `../pepsy_examples/DMT/store/trust_krylov_4x4_chi8_connected3_22.hj4dh7`.

The connected run finished all 22 periods and 440 outer iterations. The
common connected-triple mean errors were 0.005544 and 0.005210 for connected
and sliding fits, and the respective period-2 peaks were 0.014388 and
0.013868. Final fidelity to exact Strang was 0.348455 and 0.348205. The
connected run spent 2.54 s per warm outer iteration and 34 min 47 s in all
periods. It reused the compiled loss and target layouts on all 21 follow-up
periods. The canonical profile held to 1.33e-15 across every checkpoint.
The comparison CSV, summary and plot are in the connected run directory.
The notebook in `DMT/` displays both complete trajectories and the common
three-site error readout.
