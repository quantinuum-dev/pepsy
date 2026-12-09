# 2026-12-09 — DensityFit 2D patches and constraints

- Scope — review exact 2D RDMs, one-site fitting, and constraint handling.
- Branch and baseline — `develop` at `a4d302e`, with existing local edits.
- Commit status — working-tree edits.

Supplied RDMs now stay on their array backend through validation and basis
conversion. One-site sweeps reuse layers across overlapping patch windows.
Feasible fits can refine global and observable agreement under explicit
bounds. An interpolation fallback recovers feasible improvements after
short trust-region solves with infeasible trial points.

The [review note](../docs/development/notes/2026-12-09-density-fit-2d-constraints.md)
records the 4×4 dense comparison, timing, and upstream compatibility.
The DensityFit, light-cone, public API, package layout, and FIT kernel
selection passed 279 tests with one skip. Its skipped nondefault JAX
device case passed separately with two logical CPU devices. Small JAX and
Torch CUDA probes passed. The NumPy 2D example finished three steps at bond
cap two. Ruff, local links, and Git whitespace checks passed. Validation
covered these focused selections. The full repository suite was outside
this run.
