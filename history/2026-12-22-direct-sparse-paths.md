# 2026-12-22 — Direct sparse BP path sweep

- Scope was to remove full-boundary enumeration from the [interval
  prototype](2026-12-22-frontier-sparse-paths.md).
- Branch `develop` at `991beb6b`. Previous local changes preserved. No Pepsy
  library edits, staging, commit or push in this experiment.
- Standalone implementation, checks, saved orders and reproductions are
  under `prac/decoding/frontier_ising/sparse_paths*` and `test_sparse_paths.py`.

Sparse CSR cores share identical tails. A local site update fuses only
the changed window. Zero-symbol environments allow subtraction of shorter
products during prefix traversal. Bounds and a finite beam control work.
A report flags beam drops that could change the final local selection.

All 14 focused tests and scratch Ruff passed. All 336 results across 108
small networks reproduced the enumerating sweep within 1.2e-14 relative
to the exact scalar. The 42-bond strip also has an exact reference in
the transverse direction. Three 24×24 D = 3 networks at K = 512 gave
0.00384% relative RMS difference against boundary MPS χ = 64. Median
BP plus sweep time was 2.42 s, versus 0.58 s for the MPS reference.
The wide reference is approximate. No unresolved local top-K flags
appeared in the reported experiments. The method is still restricted
to positive pairwise grids, small windows and nonzero vacuum scales.
Rebuilding the full sparse chain per site remains expensive.
No package-wide test run for this external prototype.
