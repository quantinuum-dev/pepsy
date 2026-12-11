# 2026-12-11 — Adaptive and scalar defaults for DensityFit gates

- Scope — Use adaptive batching and closed tensor-network patch contractions for ordinary full gate lists.
- Branch and baseline — `develop` at `bbf5d7b` with the gate API and scalar contraction changes in the working tree.
- Commit status — Working tree.

[`DensityFit.run`](../docs/api/fitting/local.md#adaptive-gate-batches) now
selects adaptive batching for a full gate list. It keeps the longest
accepted prefix under a local fidelity floor of 0.999995 and a batch
infidelity budget of $5\times10^{-6}$. Whole-block fitting is explicit.
`reference_rdms=False` keeps the circuit light-cone targets available for
a single fit.

The default patch loss uses closed replica contractions for gradient fits
with shared MPS references. The default Cotengra optimizer planned the
patch contractions on an open 2×3 Ising example with 19 gates. Adaptive
replay used batches of 12 and 7 gates. Both reported fidelity 1 at the
working precision. The fit used 48 closed patch contractions and returned
a normalized bond-one MPS. The exact local target example also ran for
three periods with its explicit target settings.

The expanded CPU selection passed 159 tests with 11 CUDA skips and one
scalar MPO error-message mismatch. The current-tree retest passed all 16
selected cases, including that error-message check, both closed gate
modes, and the cumulative fidelity split. Seven scalar and planner tests,
Ruff, the skill validators, and the Git whitespace check passed.
