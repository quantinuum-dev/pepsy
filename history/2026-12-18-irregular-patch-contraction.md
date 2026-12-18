# 2026-12-18 — Connected patches on irregular graphs

- Scope — region discovery, scalar contraction reuse, and bounded region
  planning on irregular tensor networks with about 1,000 tensors.
- Baseline — `develop` at `d201620`.

Connected-region plans validate shared-index incidence and tensor IDs at
execution. Relabeling bonds preserves the cover. Discovery builds neighbors
on demand, so the enumeration cap can stop a large shared index before all
adjacent pairs are stored. The scalar region-family cap includes intersections
and singletons and runs before the BP solve. See the [patch API](../docs/api/boundary/sweeps.md).

Scalar BP reuses preset Cotengra trees across matching ordered connectivity
and shapes, and keeps geometry cached when bond dimensions change. NumPy
also reuses contractions of a site's cut legs within one call, with a bounded
cache of current tensors and messages. The implementation
uses the existing Cotengra tree and Quimb tensor reduction interfaces. See the
[Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html) and
[Cotengra contraction documentation](https://cotengra.readthedocs.io/en/latest/contraction.html).

## Validation

- NumPy float64 CPU, Quimb 1.16.0, Cotengra 0.8.4, Autoray 0.11.0, and
  Symmray 0.5.0. A seeded graph with 1,000 tensors and 1,500 pairwise bonds
  had 16,417 connected supports through $L=4$ and 15,779 weighted terms.
  With uniform boundaries, cold and warm runs took about 20.2 and 15.4 s
  before the change and 9.2 and 8.1 s after. The tree count fell from
  15,377 to 35. The before/after values and a 1% site rescaling agreed.
- A different seeded 1,000-tensor graph built from a random tree plus 501
  bonds had maximum degree 10. The scalar BP expansion through $L=3$
  converged in two message sweeps and matched an analytic factorized
  reference to relative error $6.51\times10^{-14}$.
- Focused patch, BP, and API checks passed with 182 passes and 22 skips.
  Quimb 1.15.0 with CPU Torch and JAX passed 41 patch tests with 18
  Symmray skips. The smoke profile passed 114 tests. Ruff and `git diff --check`
  passed. The broader suite was run in ten shards with fail-fast enabled.
  Each shard's first failure reproduced on `d201620` in the same environment.

Benchmarks are synthetic. Dense connectivity can still exhaust the region
budget at small $L$. Exact and CMI sweeps remain subject to their cut sizes.
