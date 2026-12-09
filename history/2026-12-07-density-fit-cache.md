# 2026-12-07 — DensityFit readout reuse

- Scope — reduce repeated contraction overhead and test a stronger patch
  density and observable objective.
- Branch and baseline — `develop`, `2137d687`. Working-tree edits.

DensityFit now caches JAX target and candidate readouts for repeated tensor
layouts. Fresh MPO arrays, patch targets and nonzero weights enter the
compiled programs as data. The multi-step dense comparison changes both the
MPO and the weights and checks the reused readout against direct results.

The [benchmark record](../docs/development/notes/2026-12-07-density-fit.md#cached-readouts-and-strong-observable-weights)
has timing and exact-reference errors. The focused fit, solver, and
contraction selection passed 130 tests. Ruff and whitespace checks passed.

The follow-up adds bounded patch error and fixed or post-step MPO expectation
constraints. It checks all bounds before returning a state and recovers
fidelity along the path toward ordinary FIT. The [matched Ising benchmark](../docs/development/notes/2026-12-07-density-fit.md#same-circuit-comparison-with-patchwork)
runs the official Julia code against both fits and a dense reference. The
four-qubit full-cover check matched the dense readouts to floating-point
accuracy. The expanded focused suite passed 246 tests, including JAX and
Torch constraint coverage. Changes remain in the working tree.
