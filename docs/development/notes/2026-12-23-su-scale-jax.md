# SU scaling, fusion and compiled sweeps on 2026-12-23

[Batched SU](../../api/bp.md#simple-update-schedules) now keeps scale
through the reduced split and [patch contraction](../../api/boundary/sweeps.md#simple-update-boundaries).
This extends the [original SU boundary work](2026-12-23-su-patch-boundaries.md).

## Dependency checks

Rechecked the [upstream references and environment versions](2026-12-23-patch-contraction-fixes.md#dependency-checks)
for Quimb, Cotengra, Autoray and Symmray. The combined Python 3.12 test
environment points to this checkout, Quimb 1.16.0, Cotengra 0.8.4, Autoray
0.11.0 and Symmray 0.5.0 with Torch 2.14.1+cu126 and JAX 0.11.2.

- **Adopt** Quimb's [multibond fusion](https://quimb.readthedocs.io/en/latest/autoapi/quimb/tensor/tensor_core/index.html#quimb.tensor.tensor_core.TensorNetwork.fuse_multibonds)
  before coloring. Checked `get_multibonds`, `fuse_multibonds_` and
  `tensor_multifuse` on Quimb 1.15.0 and 1.16.0. A partial warm start
  supplies missing identity vectors in the existing weight dtype.
  Constructing them like a complex Torch site made the real maximum
  operation fail.
- **Adopt** [JAX scan](https://docs.jax.dev/en/latest/_autosummary/jax.lax.scan.html)
  after the weight keys and shapes stabilize. The compiled function
  receives arrays and weights on every call. Convergence freezes the
  remaining steps with a conditional, retaining reverse-mode gradients.
- **Adopt** the [Cotengra tree APIs](https://cotengra.readthedocs.io/en/latest/autoapi/cotengra/core/index.html)
  for contraction and slicing. Checked `contract_core`, `get_contractor`
  and `slice_arrays` on 0.8.4 and 0.8.5.dev2+g6d7f7578b.
  NumPy uses native exponent stripping with zero checks.
- **Compatibility shim** for dense Torch and JAX scaled trees.
  Cotengra converts peaks to Python floats when checking for zero.
  Supply zero-safe einsum and tensordot functions at call time to keep
  peaks on device during vectorization and tracing. Trees retain no live
  arrays. Explicit custom contraction options go to Quimb after input
  rescaling.
- **Defer** block-sparse batching and changes to the optimizer.
  Sequential SU remains the default. BP checks, Relay, damping, DIIS and
  progress reporting retain the eager loop.

## Numerical evidence

Start each square with NumPy `default_rng(374)` and
`TN2D_from_fill_fn` drawing `uniform(.3, 1., shape)` at bond dimension
two. Set the input exponent to 4.5 and run four batched sweeps with
`equalize_norms=True`. Both full regions previously returned zero.
The scale of the dressed tensors had already underflowed before the
global exponent was applied. The new path scales inputs before the
first pair and carries local powers through signed region counts.

| Square | Core exponent | Direct contraction | Full-window relative error |
| --- | ---: | ---: | ---: |
| 5×5 | 458.95 | 7.091725134482697e11 | 4.0e-13 |
| 6×6 | 644.84 | 3.1099516019375005e15 | 2.9e-13 |

The 5×5 test adds another 500 to the core exponent and checks the
stripped result. Separate tests cover a zero lane, sliced trees,
compensating site scales, complex Torch warm starts, gradients and
changing thin ranks. Small windows remain approximate.

## JAX CPU timing

One float32 example used a 2×3 grid with bond dimension two, seed 97
and uniform entries in $[0.1,1)$. Eight batched sweeps used equalization,
zero tolerance and one BLAS thread. The comparison forced the eager
loop with `bp_check_every=10`, beyond the sweep budget, so neither run
performed a BP iteration. Block on the core arrays, weights and exponent.
Across five warm calls, median elapsed time was 1.88 ms compiled and
165 ms eager. The first compiled call took 1.42 s. The largest absolute
weight difference was $6.0\times10^{-8}$. The trace including a 2×2
window contained one scan and no host callbacks. These timings cover
gauging on a shared CPU and do not establish a general speedup.

## Validation

The broader selection passed 697 tests across patches, frontier,
sliding PNE, BP, backends, public API and package layout. It included
Torch CPU and CUDA, JAX CPU and native Symmray regressions. JAX GPU was
not tested. Final review covered explicit contraction options and
restricted fusion to the requested neighborhood for local sweeps.
After those changes the same 48 focused tests passed on both Quimb
1.15.0 and 1.16.0. This selection overlaps the broader run. Ruff,
`git diff --check` and the new journal and note link checks passed.

The repository run in the native symmetry environment stopped after
426 passes and 329 skips at
`test_density_fit_default_contraction_planner_uses_parallel_disk_cache`.
The [same assertion failed before these changes](2026-12-23-patch-contraction-fixes.md#suite-results-and-limits).
The planner supplies `optlib="cmaes"` and the expected call omits it.

## Pre-push review

An all-zero warm-start gauge remained zero after relative regularization.
Use an identity for that spectator when dressing and undoing a split.
The active bond still carries its original weight. For a zero overlap
with a linear count, keep the value and its representable derivative
scale in the product. The real and complex Torch tests use orthogonal
vectors, check the gradient against the second vector times ten and
verify a zero result even at exponent 500.

The 51 focused checks passed on Quimb 1.15.0 after these fixes.
An isolated export of the staged code passed all 180 tests in
`test_patch_contract.py`, `test_bp_local_gauges.py`,
`test_bp_cluster_patches.py` and `test_bp_peps_norm_reference.py` with
Quimb 1.16.0. Ruff and the Git whitespace checks passed.
