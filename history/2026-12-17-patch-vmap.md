# 2026-12-17 — Native patch batches and JAX compilation caching

- Scope covers native batches of exact sweep inputs and BP region contractions in `PatchContract`.
- Branch `develop` starts from `3ad437e` with the sliding-window and reporting changes in the working tree. The batching changes are also in the working tree.

## Implementation

- Exact network batches map each sweep step over `batch_size` lanes. BP groups compatible independent regions by ordered connectivity and array metadata, then restores the region order for the weighted reduction.
- Cached Cotengra trees and native `vmap` functions accept fresh operands on each call. JAX wraps the kernels in `jit` and reuses compiled specializations for recurring input shapes and dtypes. Sliced contractions execute per lane. See the [API guide](../docs/api/boundary/sweeps.md).
- The [Cotengra expression API](https://cotengra.readthedocs.io/en/latest/autoapi/cotengra/interface/index.html#cotengra.interface.array_contract_expression) retains the supplied tree's slicing, and the [JAX `jit` API](https://docs.jax.dev/en/latest/_autosummary/jax.jit.html) supports reuse through a stable function object. The dense routes were tested with Quimb 1.15.0, Cotengra 0.8.5.dev2, Autoray 0.8.4, Torch 2.14.1, and JAX 0.11.2. The Pepsy environment uses Quimb 1.16.0, Cotengra 0.8.4, and Autoray 0.11.0.

## Validation

- The Pepsy BP, patch, boundary, and public API checks passed 288 tests with 40 skips. The Torch/JAX CPU environment passed all 32 selected patch and BP cluster tests, including gradients, a changed-input JIT replay, and sliced-tree dispatch. Ruff and `git diff --check` passed.
- On a positive 4×4×4 open scalar network at bond dimension 2, JAX grouped 27 region contractions into 8 dispatches with `batch_size=8`. A rerun with a changed tensor reused 7 mapped kernels and 8 contraction plans.
