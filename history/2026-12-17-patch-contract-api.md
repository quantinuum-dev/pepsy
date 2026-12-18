# 2026-12-17 — Patch contraction API

- Scope: reusable ordered and connected patch schedules, boundary selection, independent contraction jobs, and aligned batches. The syndrome-specific workflow lives in Tensy.
- Baseline is `develop` at `9ab0b0d`.

`PatchContract` caches geometry and Cotengra paths. Exact and conditional sweeps absorb each tensor at its first schedule occurrence and carry the requested outputs to the end. The BP option delegates scalar inclusion–exclusion to the existing `loop_cluster_expand` path. Scalar BP regions and CMI marginal requests can execute concurrently after path planning. A matching exact batch carries a shared leading index, with native Torch gradients and external Torch `vmap` covered by a regression test.

Conditional boundaries use two overlapping marginals. Candidate covers are scored by the largest cross-group pairwise CMI given the shared indices. Optional support factors can impose external parity constraints while preserving the selected shared marginal. Geometry and paths are cached independently of the numeric boundaries. Frontier planning updates incidence counts when tensors are absorbed. The scalar BP region cache includes arbitrary-order intersections, including those that are invisible in a pairwise-only pass.

The patch, BP region and relay, PEPS reference, public API, and package layout suites passed 96 tests with eight optional skips in the primary Python environment. The six patch tests also passed in the shared environment with Torch gradients, native `vmap`, and legacy Quimb dispatch. Quimb 1.16.0 and 1.15.0 were exercised, with a fallback to explicit boundary vectors for legacy constant tracing. Both Quimb routes use the same scalar cluster formula.

[Patch API](../docs/api/boundary/sweeps.md#patch-contractions) and [Tensy adapter handoff](../../tensy/history/2026-12-17-syndrome-patch-selector.md).
