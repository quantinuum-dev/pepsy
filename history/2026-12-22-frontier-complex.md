# 2026-12-22 — Complex Frontier benchmark

- Branch `develop`, baseline `c750c012`, on top of the local
  [positive benchmark](2026-12-22-frontier-positive.md). Changes are
  unstaged. No commit or push.
- Added complex dual BP frames, phase-preserving K-state and MPS sweeps,
  optional reference pivoting and an explicit loop sum through eight edges.
  Gram refitting remains real-only. No package API change.

The [paired study](../docs/development/notes/2026-12-22-frontier-complex.md)
contains 1,140 estimates across 48 grids. The 12 centered Gaussian flat
networks failed BP at 1,000 iterations. These use original-basis K-state
and pivoted sparse MPS. No loop estimate was reported without convergence.
All double-layer references passed the independent wavefunction check.
The [runner](../examples/sparse_frontier/complex_bench.py) writes CSVs
and an offline page in the ignored results directory.

All 94 focused tests passed, including [complex checks](../examples/sparse_frontier/test_complex_bench.py).
Ruff passed on src, tests and the example. The package-wide suite and
larger complex cuts remain untested.
