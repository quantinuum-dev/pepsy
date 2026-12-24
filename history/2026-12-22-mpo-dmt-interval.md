# 2026-12-22 — Default ordinary MPO DMT to joint interval replay

Scope covered the default change, stopping the old 98-spin run, timing
both updates sequentially and checking CuPy, precision, SVD drivers,
connected patches and sliding rectangular windows.

- Pepsy branch `develop` started at `1ec19c52`.
- The sibling examples checkout on `main` started at `da422f81` with local edits.
- Changes remain unstaged and uncommitted. Nothing was published.

## Changes and findings

[DMT replay](../src/pepsy/optimizers/mpo/dmt.py) now applies eligible
diagonal gates through a joint interval even on a cold first call. A late
retry starts from the committed state. The [API guide](../docs/api/optimizers/mpo.md#dmt-gate-stream-replay)
describes explicit canonical and full schedules. Updated the examples DMT
runner, metadata checks and guide while preserving its split-side option.
Added dense CuPy interval dispatch and deferred large-window planning
in the shared DMT workspace. The runner exposes dtype, backend, Torch
CUDA driver, cutoff and window options. Torch complex128 gesvd was
fastest among the tested joint updates at 64. The same 98-spin checkpoint
failed the complex64 density trace guard on both GPU backends.

The requested stop left the original step 12 checkpoint intact at t = 0.60.
The incomplete next step was discarded. No restart. The [timing and compatibility note](../docs/development/notes/2026-12-22-mpo-dmt-interval.md)
records 148.80 s joint and 199.09 s split. Both outputs failed one-site
positivity checks. Collective Z² was already negative at step 5. Recheck
those observables on fresh trajectories before relying on late-time data.

## Focused validation on 2026-12-22

- Replay, cost, preservation, prepared observables, public API and layout
  returned 228 passes, two CuPy skips and one isolated import failure.
  Both CuPy cases passed with CUDA. All 21 layout checks passed in the
  Pepsy environment, where isolated Python can import the package.
- Public intervals, observable protection, refinement, MPO DMT, optimization
  and 14 overlapping [replay cases](../tests/test_mpo_dmt_replay.py)
  returned 367 passes, a missing Quimb sandwich skip and a failure in
  `test_torch_trace_gradient_through_actual_compression`. The same failure
  reproduced on the untouched baseline. Both cases and all 14 replay cases
  passed with Quimb 1.16.0 and Autoray 0.11.0 on a temporary import path.
- The examples DMT and horizontal sweep suites passed all 21 cases. Separate
  14-spin runs checked both methods against exact evolution. Pepsy Ruff,
  skill validation, changed examples Python files and both diff checks passed.
  Broader examples Ruff retained six unrelated E731/E402 findings in
  effective correlations and roughening tests. No full repository suite ran.
- Follow-up window scaling, lattice and focused replay checks passed 133
  cases with one CUDA skip. All five CuPy and replay cases selected with
  the GPU enabled passed. Standalone probes exercised both precisions,
  two-sided and split transfers, full window protection, connected
  four-site regions and the explicit zero-cutoff case at 256. The expanded
  examples DMT and horizontal sweep selection passed all 34 cases with
  CUDA enabled, including native CuPy and saved dtype checks.
