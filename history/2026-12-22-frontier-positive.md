# 2026-12-22 — Positive scalar and PEPS norm benchmark

- Branch `develop`, baseline `c750c012`, on top of the local
  [Gram study](2026-12-22-frontier-gram.md). All changes remain unstaged.
- Added a [paired benchmark](../examples/sparse_frontier/positive_bench.py),
  offline report template and [tests](../examples/sparse_frontier/test_positive_bench.py).
  Reused the sparse and dense implementations unchanged.

The [results](../docs/development/notes/2026-12-22-frontier-positive.md)
cover 1200 evaluations, 48 positive grids and 25 configurations. Fused
4×4 norm references agreed with direct amplitude checks. Higher K was
more cost effective than sparse branching on these small grids when
comparing 4096 complete assignments against 1024 patterns. Dense MPS and
exact contraction were faster at high accuracy. Larger cuts remain untested.

The standalone runner warms lazy dispatch before loop corrections and
materializes lazy wavefunctions for the independent norm check. 86 example
tests passed. Ruff passed on src, tests and the example. The package-wide
suite was not run. CSVs and the interactive page stay in ignored results.
