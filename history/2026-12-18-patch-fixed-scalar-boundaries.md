# 2026-12-18 — Uniform and one-update patch boundaries

- Scope — expose both fixed scalar boundary choices from the single-layer
  benchmark in `PatchContract`.
- Branch and baseline — `develop` at `2c0c1a6`. Changes are uncommitted.

Pass `boundary="uniform"` or `boundary="bp-one-step"` to either patch
factory or to the constructor and call `contract(flat_tn)`. Uniform
initializes every direction with an all-ones vector. One-step performs a
single undamped parallel Quimb D1BP update from that initialization and
freezes the result. A bond keeps its uniform messages when the updated pair
cannot be normalized. Both modes reuse the scalar region product, reports,
and contraction caches. They accept dense closed pairwise tensor networks.
See the [patch API guide](../docs/api/boundary/sweeps.md).

The new calls reproduced 90 frozen-message comparisons from the open 6×6
single-layer benchmark at bond dimensions 2 and 3. The focused regressions
also cover changed tensor values, cache reuse, report parity, and a signed
network with a singular one-update closure.

- Quimb 1.16.0, Symmray 0.5.0, Autoray 0.11.0, and Cotengra 0.8.4.
  Patch, BP cluster patch, public API, and layout selection passed 105
  tests with 17 skips.
- Quimb 1.15.0 with CPU Torch and JAX. The patch suite passed 31 tests with
  18 skips. Both new modes matched the explicit-message route and used
  mapped region batches on both backends.
- Ruff and `git diff --check` passed.
