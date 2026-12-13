# 2026-12-12 — Default lattice DMT and periodic square check

- Explicit region inventories now select optimized truncation across the
  ordinary MPO, Pauli and protected density-fit initialization paths.
  Implicit chain triples select the paper split. A replay cache test
  confirms that explicit and automatic optimized calls share the fast path.
- `square_lattice_dmt_regions(..., periodic=True)` enumerates wraparound
  plaquettes and triples. The 4×4 regression checks the triple inventory
  independently from wrapped edge adjacency.
- The CPU Torch Heisenberg audit checked each split on all 96 connected
  triples, with four threads and strict constraints. The default cap 64
  run completed 239 splits. At the same cap `min_cover` lowered the
  aggregate split cost from `9.15e-5` to `7.62e-5`. `min_cover` also
  completed at cap 50. All selectors reached a reported protected budget
  of 50 at cap 48. The per-split CSV covers all 1,468 successful splits.
- The focused lattice, refinement and example selection passed 106 tests.
  The constraints selection passed 29 with one skip. The public API and
  package layout selection passed 57. Two paper-budget fixtures now explicitly
  select the paper rule so their intended test conditions are preserved.
- Changes are in the working tree. Raw benchmark data is under `/tmp`.

[Setup, cost definitions and results](../docs/development/notes/2026-12-12-dmt-periodic-square.md)
