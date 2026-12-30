# 2026-12-29 — Blocked MPS annealing and CUDA phase scaling

On `develop` at `42efbd4b`, added [blocked MPS-CCS](../docs/api/optimizers/blocked_mps.md)
and optimized the OC-CCS CUDA path. This work is unstaged and uncommitted.
The earlier OC-CCS commits are on the remote. Separate DMT edits were
present before this work and remain intact.

[BlockedMpsSimulator](../src/pepsy/optimizers/ccs/blocked.py) sends local
gates and star MPOs to `MpsOptimizer` in direct mode. Optional native
Symmray Z2 legs preserve spin reversal. [Regression tests](../tests/test_ccs_blocked_mps.py)
cover missing physical sectors after truncation, statevector comparisons,
star order and real-time readouts. The [CUDA tests](../tests/test_ccs_cuda.py)
compare fused scaling with explicitly materialized phases.

The [validation record](../docs/development/notes/2026-12-29-blocked-mps.md)
reports a 1.46× OC-CCS speedup on the 7 ns cylinder and the seed-zero
2 ns MPS comparison. The parity-resolved calculation is slower than the
paper's reported timing. Exact author block orders and the full MPS
reference archive remain unavailable. No ensemble claim follows from
one seed.

An isolated export passed 708 focused CCS, MPS and gate-stream tests,
including Torch CPU and CUDA. The base environment passed 206 CCS checks
with optional tests deselected. The working tree passed 83 API, layout and
import checks, 116 smoke tests, Ruff, skill and link checks. The full
repository suite was not run. Local benchmark matrices and timings are
in the ignored `store/ccs-blocked-20261229/ccs-results.zip`.
