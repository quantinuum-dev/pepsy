# 29 December 2026 — Periodic gate queue and PEPO comparison

Investigated the 4×4 periodic quench and compared gate updates to a
single PEPO. The branch is `codex/peps-patch-compression` and its
baseline is `3bb39e41`. The user requested a commit and push to the
feature branch. This entry accompanies the queue fix.

## What changed

The [patch optimizer](../src/pepsy/optimizers/peps/_patch_update.py)
checks direct adjacency on the state. Only this path skips the
coordinate-based [strip check](../src/pepsy/optimizers/peps/_strip_batch.py).
See the [API guide](../docs/api/optimizers/peps.md#simultaneous-patch-compression)
and [measurements](../docs/development/notes/2026-12-29-patch-bonds.md#queued-gates-across-a-periodic-boundary).
The full PEPO and fitting algorithms are unchanged.

## Checks and limits

Both [periodic regressions](../tests/test_peps_patch_update.py) raised
on the baseline and passed after the fix. The complete queued layer
matched the PEPO fidelity through the first truncation at D = 4.
The patch and strip suites with Quimb 1.16 had 42 passes and 19 skips
for optional backends. The Quimb 1.15 environment had 57 passes and
four failures also reproduced on the baseline. Both JAX comparisons
passed with x64 enabled. The NumPy and Torch strip tests requested
the unavailable `sdc` method. No full-suite claim.

Period-five compression still loses fidelity. On the same incoming state,
independent exact environments improve the simultaneous step fidelity
from 0.00578 to 0.64891. A reliable joint truncation remains open.

## Sequential benchmark

Commit `ebeecd90` contains the gate-queue fix. The follow-up on the same
branch adds [reproducible checks](../tools/peps_pbc/README.md) and the
[recorded comparison](../docs/development/notes/2026-12-29-peps-pbc/README.md).
Mixed windows improved all eight sampled single-gate fidelities. The
six-period results still depend strongly on the cover and gauge schedule.
The benchmark reran the seam check and reproduced the saved exact
environment for one bond. The summary, clipping table and plot reproduced
from the underlying trajectories. The analysis uses internal APIs and
does not change the optimizer defaults.
