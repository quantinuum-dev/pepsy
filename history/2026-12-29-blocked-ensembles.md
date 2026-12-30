# 2026-12-29 — Adaptive blocked MPS and batched replay

Branch `develop` at `42efbd4b`. This extends the earlier [direct
compression work](2026-12-29-star-compression.md). Changes remain
unstaged and uncommitted. No push. Concurrent DMT, BP and PEPS work
in this checkout was left alone.

[BlockedMpsSimulator](../docs/api/optimizers/blocked_mps.md) can select
a weighted order, expand ranks independently by measured loss and
batch independent Torch streams through the MPS optimizer. The
[new runner](../examples/ccs_mps_ensemble.py) resumes saved cases
and scores the correct Table III subsets. [Measurements and source
coverage](../docs/development/notes/2026-12-29-blocked-ensembles.md)
document the 2 ns cylinder and a synchronized two-instance GPU probe.
The weighted rank-128 experiment with working rank 16 and tolerance
1e-6 gave 8.828% pair error in 416.94 s for seed zero. This choice
was tuned on that seed and remains opt-in.

Checked 45 saved cylinder predictions across two rank-32 settings
and one rank-128 setting, and all 100 earlier OC-CCS predictions.
The ignored `store/ccs-ensembles-20261229/blocked-ensembles.zip`
contains the inputs, predictions, measurements and scoring instructions.
King and t-VMC archive downloads both returned 403. The means against
the published high-rank references and the four remaining blocked
ensembles are unverified. Internal rank differences are separate.

The final focused CCS, MPS and gate-stream selection passed 1,317
tests with one skip. The base environment passed 224 nonoptional
checks. The smoke suite passed 116 tests. The separate MPS backend and
sampler run had 158 passes, one skip and the ten [previously reproduced
failures](2026-12-29-star-compression.md). The full repository suite
was not run. Ruff, skill validation, catalog and whitespace checks passed.
