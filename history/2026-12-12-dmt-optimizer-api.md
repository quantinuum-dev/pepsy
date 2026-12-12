# 2026-12-12 — Stateful DmtOptimizer API

Branch `develop` started at `80cd5ac` with the exact and compressed gate
policies in the working tree. The API migration is in the working tree.

`DmtOptimizer(p, gates, chi=..., mode=...)` shares the MPS gate-stream parser
and owns the live state, queue, and run diagnostics. Numeric gate supports
can use lattice coordinates. Exact and compressed batching use the same
fit engine under `pepsy.optimizers.dmt`. The stateless `DensityFit` import
and calls remain available. [DmtOptimizer API](../docs/api/optimizers/dmt.md).

The former DensityFit skill moved to `dmt-optimizer`. The catalog, upload
manifest, router, migration guide, and adaptive Ising example now use the
new API. [DmtOptimizer skill](../.github/skills/dmt-optimizer/SKILL.md).

The focused gate and fit selection passed 78 tests, including stateful
unitary replay against dense evolution, adjoint batching, failure recovery,
and the legacy fit. TDVP passed 10 tests, and public API and package layout
passed 57 tests. A four-site CPU JAX run of the adaptive Ising example
completed its exact RDM audit. Skill validation, local Markdown links,
Ruff, and the Git whitespace check passed.
