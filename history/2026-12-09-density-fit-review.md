# 2026-12-09 — DensityFit correctness review

- Scope — review and reorganize DensityFit within Pepsy.
- Branch and baseline — `develop`, `a4d302e`.
- Commit status — working-tree edits.

The class now has a separate candidate initializer. A private objective
module owns the shared readouts and loss functions, and the refinement
module owns both recovery searches. The review fixes MPO seed scale
dependence, site-tag collisions, local-target normalization errors, and
SciPy Hessian callback dtypes. Weighted observables can also drive
refinement with global agreement disabled.

See the [review and upstream audit](../docs/development/notes/2026-12-09-density-fit-review.md)
and [DensityFit guide](../docs/api/fitting/local.md#densityfit-for-pure-mps-and-density-mpos).

## Validation

- The starting selection produced four JAX refinement failures from the
  SciPy `int8` Hessian probe, with 150 passes and one skip.
- The post-change DensityFit, independent targets, backend and Ising
  light-cone, public API, and package-layout selection passed 166 cases.
  Its one skip was the nondefault-device check. Two alias deprecations
  and one existing SciPy trust-region runtime warning remained.
- The final-code regression selection passed 11 cases, including the eight
  added cases and existing MPS and density-MPO refinement checks.
- The three-step [2D NumPy example](../examples/density_fit_2d_targets.py)
  completed at bond cap two.
- The nondefault JAX device check passed with two logical CPU devices.
- Ruff, local documentation links, and Git whitespace checks passed.

Validation covered the above CPU paths. The full suite and GPU execution
were outside this review.
