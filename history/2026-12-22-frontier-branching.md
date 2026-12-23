# 2026-12-22 — Branching sparse Frontier

- Scope was to add an independent outgoing transition cap to the
  [K and χ prototype](2026-12-22-frontier-budgets.md) and test it.
- Branch `develop` at `c750c012`, on top of the uncommitted budget
  experiment. All changes local. No staging or push.

The [compiler](../examples/sparse_frontier/branching.py) shares prefixes
and suffixes with one weighted edge per connected interval. The b cap
counts every row, including idle. Incremental updates now carry unresolved
prefixes through to the deterministic suffix region. The default keeps the
earlier deterministic sweep.

The [study](../docs/development/notes/2026-12-22-frontier-branching.md)
covers 823 runs. All 624 branching runs used nonidle branching rows.
A full seven-leg D = 3 cut fit in 27 states versus 729 previously.
The smaller state count had a modest impact on traced memory and added
runtime. At K = 1024, χ = 32, b = 96, accuracy improved on 12 of 12
squares but only one of five cubes. The insertion rule also changed, so
these are whole-algorithm comparisons.

All 63 focused example tests and Ruff on src, tests and the example
passed. The package-wide suite was not run. Results and HTML stay local
under the ignored results directory. A follow-up could compare the two
state layouts with identical candidate selection and a fixed number of
retained transitions.
