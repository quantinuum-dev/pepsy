# 2026-12-08 — Ising light cones for DensityFit

- Scope — exact circuit RDM targets for density MPO fitting, constrained
  larger-patch refinement, and the matched torus experiment.
- Branch and baseline — `develop`, `2137d687`.
- Commit status — working-tree edits.

`IsingLightCone` compiles the commuting Ising layer on the supplied physical
graph. DensityFit accepts a mapping of short and refinement RDM targets.
`patchwork_ising_2d.py` uses gate replay only to seed the light-cone fit. The
benchmark uses all 280 connected four-site and 784 connected five-site patches
at a density-MPO bond cap of 16.

The [implementation note](../docs/development/notes/2026-12-08-ising-lightcone.md)
records the exact mixed-state references and backend checks. The fit enforces
Hermiticity and trace normalization and can return negative eigenvalues.

The 20-step benchmark completed with three accepted five-site refinements and
held the four-site bound at every step. Its RMS RDM error at $t|J|=5$ was 0.5123,
compared with 1.7473 for the replay-target MPO. Its energy per site was
$-0.6245$, compared with $-1.8969$ for the exact circuit. The fitted first-step
MPO had negative four-site eigenvalues despite roundoff-level target error.
The notebook reads `benchmark_mps16_lightcone_20steps.jsonl`.

86 focused light-cone, DensityFit, public API, and package-layout tests passed.
Ruff and Git whitespace checks passed.
