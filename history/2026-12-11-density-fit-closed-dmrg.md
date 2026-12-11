# 2026-12-11 — Closed patch contractions in DensityFit DMRG

- Scope covered the one-site DMRG scalar objective and Torch and JAX
  L-BFGS cost evaluation.
- Branch `develop` at baseline `bbf5d7b`. Changes are in the working tree.

## What changed

- Opt into closed patch contractions automatically for pure-MPS DMRG with
  an evolution MPO or a shared MPS reference and no RDM warm-up.
- Use the moving sweep boundaries for each candidate patch. Open the
  active bra core for the gradient and close all patch indices for the
  local trial loss. Keep target purities in the full sweep acceptance cost.
- Compare a Torch `vmap` prototype with an explicit Cotengra batch axis.
  Keep the explicit axis on Torch, use `jax.vmap` on JAX, and share the
  Torch closure trace with unconstrained fit diagnostics.

## Validation

- Scalar and dense paths agree on gate batches, including full patch
  support. The test guards against dense RDM readout in scalar mode.
- The 2×3 Ising gate smoke test used the default Cotengra planner, took two
  adaptive batches, and lowered weighted loss in both.
- [DMRG and 4×4 benchmark details](../docs/development/notes/2026-12-11-density-fit-dmrg-batched-closures.md)
  include matched value and gradient checks. JAX timings are a single
  CPU trial. Torch timings aggregate three alternating CPU trials.
- The DensityFit and gradient solver regression suites passed all 139 tests.
  The target, TDVP, public API, and layout suites had 160 passes and 11 skips.
  Ruff, the skill catalog, and `git diff --check` passed.

## Follow-up on the batching default

- Native `torch.vmap` and `jax.vmap` now batch matching Cotengra contraction
  trees on every device. The Torch loss trace evaluates each mapped
  contraction as a single node. Sliced trees keep their scalar paths.
- The post-change CPU selections had 43 passes and four skips. Value and
  gradient checks exercised eager Torch, traced Torch, and JIT-compiled
  JAX. Both native L-BFGS smoke fits called `vmap` and lowered the loss.
