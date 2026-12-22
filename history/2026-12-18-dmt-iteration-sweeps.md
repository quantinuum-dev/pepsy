# 2026-12-18 — DMT iteration terms and sequential sweeps

Pepsy `develop` at `75d4b83` has working-tree changes for opt-in iteration
diagnostics on unconstrained JAX Trust-Krylov fits. The solver returns the
components as auxiliary data from its objective evaluation. The trace uses
the retained iterate after each outer step, including repeats after a trial
is rejected. A configured term remains measured at zero weight.
[DMT API](../docs/api/optimizers/dmt.md)

The sibling [4×4 sweep runner](../../pepsy_examples/DMT/strang_budget_4x4_sweep.py)
uses direct MPS for period 1 and one full ZZ batch with at most 30 Trust-Krylov
iterations per remaining period. It writes a manifest and per-case iteration
CSV. The energy observable is rotated into the fit frame before the closing
RX layer. [Launch instructions](../../pepsy_examples/DMT/STRANG_BUDGET_4X4.md#sequential-trust-krylov-weight-sweep)

The Optuna preflights retained one 32-gate batch at $(\chi,\ell)=(8,3)$
and $(16,4)$ with the energy MPO. Both needed about 77 MiB of planned live
tensor storage, above the old 32 MiB limit. The sweep uses a 256 MiB limit.
The full-batch planner checks the required batch directly.

Two χ=2, ℓ=2 GPU cases completed serially under `nohup`, with one direct
period and one Trust-Krylov iteration each. All three errors agreed with
dense readout at the seed and retained iterate in the first case. The second
case measured the MPO error with zero MPO weight. The manifest and CSVs
are under `/tmp/pepsy-dmt-sweep-smoke.wYz7Kr`.

The DMT optimizer, JAX gradient solver, and density-fit target selection
passed 306 CPU tests with three skips. Ruff and Git whitespace checks
passed in both checkouts. At this stage the production sweep was ready
to launch. [Completed trajectories](2026-12-22-patch-and-dmt-sync.md)
