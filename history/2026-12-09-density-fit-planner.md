# 2026-12-09 — DensityFit contraction planner defaults

- Scope — use standard search settings and a persistent cache for DensityFit.
- Branch and baseline — `develop` at `45d5f9b`.
- Commit status — working-tree edits.

DensityFit now passes only the cache directory to the builder. It inherits
`parallel="auto"`, `max_repeats=256`, and `max_time="rate:7e8"`. See the
[planner audit](../docs/development/notes/2026-12-09-density-fit-planner.md).

The earlier explicit parallel configuration passed 74 DensityFit and
independent-target tests and a cold/warm cache probe.

After switching to inherited defaults, all 74 tests passed again with two
Cotengra workers. The effective search options matched a bare builder call.
A fresh process reused the persisted path with fresh search disabled. Ruff,
local documentation links, and Git whitespace checks passed.
