# 2026-12-12 — DMT paper audit

- Scope covered correctness, numerical stability, and optimality against
  White et al. and Anand et al. Validation used CPU only.
- Baseline `develop` at `372d745`. The expectation-target fix and
  the audit record are in the working tree.
- Fixed implicit expectation penalties and bounds so an MPO evolution
  step evaluates them on the evolved operator even with a separate global
  fit reference. Added weighted and hard-bound regression cases.
- Dense CPU probes confirmed strict protection of the mapped triples in
  both complex precisions. A 42-gate replay also passed the per-update
  checks. Its final errors illustrate why an exact truncation check does
  not replace trajectory convergence.
- The final optimizer, fitting and refinement selection passed 63 tests.
  The separate stability and region-contraction selection passed 51.
  Ruff, Git whitespace, and the local Markdown link checks passed.
- The incompatible-border counterexample verifies a feasible rank-three
  completion that the baseline optimized route rejected with a reported
  required budget of four.

## Implementation follow-up

- `truncation="optimized"` now uses the projected SVD for resolved
  fixed-border problems. The rank-three fixture succeeds, and rank two
  reports a required budget of three. Across 466 feasible complex cases,
  the largest Frobenius error difference from the dense oracle was
  `1.66e-13`.
- A 3×3 lattice replay exposed a precision failure after QR. The optimizer
  now verifies canonicalized candidates before they can replace the best
  feasible factors. A regression injects the QR failure and checks that
  the validated paper seed is retained.
- The CPU Heisenberg study completed all 24 cases with strict per-gate
  checks. On 3×3 at bond cap 24 and timestep 0.15, optimized lattice
  splits reduced the spin and current errors against the uncompressed
  circuit from `3.02e-4` and `4.91e-4` to `5.46e-5` and `8.03e-5`.
- The follow-up is in the working tree. The audit records the parameters,
  timestep and size comparisons, and one-cut timings.
- The CPU regression selection passed 200 tests with one CuPy case
  deselected. The separate Figure 2 and expectation-reference selection
  passed nine tests. Ruff, Git whitespace, the skill validators, and the
  local Markdown link check passed.

[Numerical evidence and paper comparison](../docs/development/notes/2026-12-12-dmt-paper-audit.md)
