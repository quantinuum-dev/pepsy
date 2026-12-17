# 2026-12-16 — DMT gate batch planning

The `develop` working tree at `292bb88` adds
[`DmtOptimizer.plan_gate_batches`](../docs/api/optimizers/dmt.md#contraction-budget-batching).
The public method uses the exact replay cost planner at the fixed MPS or
density-MPO bond profile. It reports gate indices and contraction-tree
costs and preserves the live state and replay carry. The budgeted subclass
sorts commuting diagonal blocks by chain span and backs off expensive
batches. A NumPy preflight keeps gate factoring and planning on CPU.

The [5×6 joint fit runner](../../pepsy_examples/DMT/strang_joint_5x6.py)
uses periodic 3×3 patching or connected triples at χ=16. Both geometries use
the archived ZZ order and a shared disk cache for the requested Cotengra
search. The 520-iteration cap applies to one Strang period and is divided
across the planned fits. Both the class and runner support `auto-hq`.
The assessment uses contraction planning only.

The sampled 10-gate row batch moved from 84.6 to 80.5 GFLOPs after
reordering. For the sampled three-gate column batch, reordering raised the
estimated tensor peak from 129 to 193 MiB. An entire six-gate column in
archive order came to 957 GFLOPs and 577 MiB with 3×3 patching.
The full connected-triple preflight covered all 60 ZZ gates in eight
batches. Its largest batch was 4.09 GFLOPs and 12.25 MiB.
Each batch now carries `log10_flops` and `log2_peak_memory_bytes`, with
both maxima also available directly in the plan report.
`BudgetedDmtOptimizer.plan_step` accepts the state, bond cap, gates and
log10 FLOP budget and returns the resolved gate batches in application order.

At χ=16, all 60 ZZ gates remain unplanned under log10 FLOPs 8 and log2 peak
bytes 25. The 3×3 candidate-only estimate is (10.283, 25.048). The first
connected-triple gate is (9.362, 23.050). With cached paths the two checks
took about 0.17 s and 0.62 s. The planner now rejects the shared candidate
cost early, stops dense multi-gate probes when their partial cost is over
budget, and uses the previous accepted width to seed the next batch.

The one-step gate budget now counts the layered overlap and candidate norm.
The unitary target reuses the input norm. Pass `cost_scope="fit"` to include
the RDM setup and scalar loss contractions. With the requested uncached
CMA-ES settings, a six-gate 5×6 column had 30.3 million overlap FLOPs and
3.75 billion connected-triple target RDM FLOPs. Scalar gate targets now
share traced environments by backward light cone. A three-gate 3×3 fit
estimate fell from 167 to 104 GFLOPs and from 129 to 48 MiB of peak tensors
with the same retained contraction-path cache.

The lattice order separates physical orientations and periodic seams,
prefers gates close in the MPS with overlapping RDM footprints, and caches
that topology independently of χ. Large gate-only streams screen candidate
orders with greedy paths and validate the selected batches with the
configured search. The 8×8 preflights used four-site coverage and 4×4
sliding patches with both open and periodic boundaries.

The final gate preflight compares the configured overlap path with a greedy
path and uses a greedy chain norm. The selected overlap path is reported
per batch. This handles an uncached CMA-ES search that overestimated even
the candidate norm. Under log10 FLOPs 8 and log2 peak bytes 25, the measured
8×8 plans were 10 batches for periodic χ=8, 17 for periodic χ=16, and nine
for open χ=16. First-call wall times were 2.28, 4.15, and 3.53 s, with
in-memory repeats of 1.73, 2.49, and 1.76 s. The full-order periodic χ=8
comparison before screening took 125 s cold. These are planning timings.

The DMT optimizer and patching suites passed 118 tests. The selected
light-cone and density-target cases passed 69 tests with one skipped.
All 57 public API
and package layout tests passed in a temporary environment with the checkout
on its site path. Ruff and `git diff --check` passed. Changes are uncommitted.

The subsequent path review made the configured optimizer authoritative
for final estimates. DMT defaults to disk-cached CMA-ES. The greedy
pass still screens large gate orders. The 8×8 timings above predate
this change. The `auto-hq` preset remains an option and uses Cotengra's
in-process hyper-optimization cache by default.

`plan_step(plan_path=...)` saves estimates, light-cone counts and unsliced
overlap paths. Whole-batch fits reuse a stored path when the ordered
contraction layout matches. The 5×6 runner keeps one period's layout
cache, including JAX-compiled SciPy value and gradient callbacks. It
checks the replay's RDM cone counts against the plan. Small CPU tests
reopened a CMA-ES cache in cache-only mode and replayed five scalar
patched batch layouts twice with fresh state data.
The MPO estimate uses one Hermitian-coordinate core per candidate site
and retains the lazy basis layers on the exact target.

This review ran 121 DMT optimizer and patching checks and 19 selected
density-fit checks. Verification used small CPU cases.

The class API now accepts the canonical center, OneDMap, connected
region size and periodicity alongside a sliding patch cover. Batch
planning probes widths between an affordable batch and an over-budget
one. Order selection prefers fewer feasible fits, with estimated
contraction cost breaking ties. Plans identify the queued stream and
record each RDM patch and its surviving original gate indices.
`BudgetedDmtOptimizer.run_plan` checks the plan against the live
optimizer, executes the exact batch fits, and retains their JAX layouts
for repeated steps. This review changes Pepsy only. All 124 DMT optimizer
and patching tests passed, including JSON replay and two passes over
five JAX batch layouts.

The pre-push review corrected the shape-only MPO candidate to preserve
the input backend when fusing the physical axes. The dense and scalar
MPO planning regressions now cover both NumPy and Torch.

A follow-up [planner audit](../docs/development/notes/2026-12-16-dmt-planner-audit.md)
compared 240 small partitions to an exhaustive oracle, checked the
reported paths and light cones independently, and recorded cold and warm
preflights through 100 sites. It uses a fixed chain path for the
candidate norm, keeps the complete automatic search in the plan cache,
and adds an exact partition search and budget-failure diagnostics.

A bounded CMA-ES retry now ranks feasible layered overlap trees before
the remaining over-budget candidates. It uses residual batch allowances
after the other estimated contractions, preserves the ordinary path
cache, and saves the chosen path for replay. The previous 112-gate 8×8
fixed-order stress case now fits both limits with the retry enabled.
