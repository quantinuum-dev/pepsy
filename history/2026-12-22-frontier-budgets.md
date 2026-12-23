# 2026-12-22 — Independent K and χ in sparse Frontier

- Scope was to add SVD-free state pruning and run the requested 4 × 6
  grid on the [published prototype](2026-12-22-frontier-publication.md).
- Branch `develop` at `c750c012`. Local edits only. No staging or push.

The [sparse sweep](../examples/sparse_frontier/sparse_paths.py) caps
shared suffixes after top-K selection. Absolute path environments protect
idle and aggregate opposite signs without cancellation. The new cap is
optional. Uncapped sweeps preserve prior behavior.

The [study](../docs/development/notes/2026-12-22-frontier-budgets.md)
includes 612 measurements on 17 positive grids, with the same order for
all three boundary representations. All 408 sparse runs had zero unresolved
beam flags. On a width-seven D = 3 cut, χ = 8 allowed only 89 retained
patterns. At K = 256, χ = 32 improved on complete assignments in 14/17
cases at higher cost. Dense MPS remained competitive in time and accuracy.
Test a more expressive shared-state basis before raising K on narrow bonds.

All 43 focused example tests passed, including independent matrix scoring
and cache checks. Ruff passed on src, tests and the example. The full
package suite was not run. Memory is traced on one sample per shape.
Generated reports and raw CSVs remain under the ignored results directory.
