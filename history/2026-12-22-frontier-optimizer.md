# 2026-12-22 — Vectorized K-state Frontier optimizer

- Scope was to implement the [Quimb adapter](2026-12-22-frontier-contraction-probes.md)
  and vectorize the [existing sweep](2026-12-22-patch-frontier.md).
- Branch `develop` at `991beb6b`.
- All changes remain local, unstaged and uncommitted. No push.

## Changes

[FrontierOptimizer](../src/pepsy/boundary/frontier_optimizer.py) caches
Cotengra plans and supplies a custom contractor on a linear tree. Explicit
patches share the [kernels](../src/pepsy/boundary/_frontier_kernels.py).
These gather incoming values via implicit delta factors, contract distinct
assignments in a batch and merge states before projecting. Scaling before
lookahead restored the four paired power-of-two comparisons. The original
[dictionary sweep](../tests/_frontier_reference.py) is a test reference.

## Checks

- 151 focused tests passed, including the [adapter tests](../tests/test_frontier_optimizer.py).
  Separate smoke run passed 114 tests. Both runs had two existing alias warnings.
  Ruff, whitespace and documentation link checks passed.
- 180 random unpruned contractions agreed with exact values. The pruned
  deterministic variants matched the reference. 1,000 seeded sampling checks
  agreed on binary-weight cases including ties and extreme log ranges.
- Executed both [API examples](../docs/api/boundary/sweeps.md#sparse-frontier-sweeps-experimental).
  [Timings and error checks](../docs/development/notes/2026-12-22-patch-frontier.md#vectorized-engine-and-quimb-adapter)
  include exact, boundary MPS and BP baselines. On the four-slice quantum
  example increasing K from 64 to 256 reduced relative RMSE from 11.89% to 3.36%.

## Limits

The custom optimizer targets closed nonnegative NumPy networks. Cotengra
bypasses it for one or two operands. K limits retained states, and dense
patch workspace may be larger. Ranking and sampling are discrete. GPU and
autodiff remain open. A useful next comparison would measure how automatic
patch grouping changes runtime and variance at a fixed budget.
