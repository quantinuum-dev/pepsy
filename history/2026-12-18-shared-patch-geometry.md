# 2026-12-18 — Shared patch geometry

- Scope — one bounded geometry cache for connected supports and sliding
  windows across independently built patch plans.
- Baseline — `develop` at `b1c46f8`.

Both factories use the same geometry engine. Connected-region discovery
retains complete size levels and extends the largest cached prefix. Sliding
windows retain weighted graph orders, translated supports, and coverage proofs.
The cache keys use tensor positions and store no tensors. Graph order includes
shared bond dimensions in its key. Coverage includes graph incidence and
tracks the support counts needed to enforce a discovery cap after eviction.
See the [patch API](../docs/api/boundary/sweeps.md#reusing-patch-geometry-across-plans).

On the [1,000-tensor, 1,500-bond fixture](2026-12-18-irregular-patch-contraction.md),
five CPU build pairs gave the median times below. Each warm build used a fresh
network with relabeled bonds and tensor IDs. An uncached build on that network
produced the same supports. Timings measure geometry and plan construction.

| Build | Patches | Cold | Warm with ID remap |
| --- | ---: | ---: | ---: |
| Connected through $L=4$ | 16,417 | 33.1 ms | 13.9 ms |
| Four-tensor sliding windows | 997 | 98.8 ms | 5.2 ms |

Concurrent requests at $L=2,4,3,4$ returned 2,500, 16,417, 5,975, and 16,417
supports with one retained region-family entry. Regressions verify remapping,
numeric refresh, coverage after rewiring, dimension-sensitive graph ordering,
and cache eviction. The focused patch, BP, and API selection passed 187 tests
with 25 skips. The Torch and JAX CPU environment passed 49 PatchContract tests
with 18 Symmray skips. Ruff and `git diff --check` passed.
