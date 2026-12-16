# 2026-12-13 — Connected DMT regions

- On `develop` at `be1b214`, `MpoOptimizer.dmt_lattice_regions` now selects connected regions by `ell`. `DmtOptimizer` accepts the same size with a square-lattice mapper. Both paths use the `ClusterLattice` connected-subgraph inventory. These changes are in the working tree.
- The example runner uses `--ell` and records both transverse moments. The 5×6 periodic `ell=3` inventory has 180 triples, including 60 straight triples. The `ell=4` inventory has 570 connected supports.
- Three focused geometry and optimizer regressions passed. The public API, package layout, and DmtOptimizer suite passed 94 tests. The seven DMT example tests passed. Ruff and `git diff --check` passed.
- The [20-period example repeat](../../pepsy_examples/DMT/store/dmt_5x6_pbc_ell3_chi128_cpu12_dt025_s20.For7x6/run.log) launched at χ=128 on 12 Torch CPU threads. The detached worker records exact Strang comparisons, per-gate diagnostics, and period checkpoints.
