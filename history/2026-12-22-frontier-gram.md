# 2026-12-22 — Gram pruning and weight redistribution

- Scope was to test contraction-based pruning and scalar redistribution on
  the [branching sparse MPS](2026-12-22-frontier-branching.md).
- Branch `develop` at `c750c012` with earlier uncommitted experiments.
  All new work remains local and unstaged.

[Gram contractions](../examples/sparse_frontier/gram.py) now support
independent ranking and coordinate refitting with a configurable candidate
pool in [SparsePathPlan](../examples/sparse_frontier/sparse_paths.py).
The magnitude default remains unchanged. The package API is unchanged.

The [study](../docs/development/notes/2026-12-22-frontier-gram.md) records
204 sweeps and 324 isolated cuts. The combined method improved the local
objective and increased final relative RMSE in all six comparisons.
A reverse environment estimate is a possible follow-up, untested here.

All 82 focused example tests passed, including
[dense checks](../examples/sparse_frontier/test_gram.py). Ruff passed for
`src`, `tests` and the example. The package-wide suite was not run.
Raw CSVs are in the ignored local results directory.
