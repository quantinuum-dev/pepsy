# Batched DensityFit contractions for L-BFGS

Group only closed replica networks with matching tensor order, index
connectivity, and operand shapes. Each group uses the scalar Cotengra tree
for its layout. The current default applies native `vmap` to the contraction
expression on Torch and JAX. The benchmark also measures an explicit
leading batch index. Uniform operands stay unstacked. Each batch
is bounded by the input-stack size and planned workspace. Sliced paths
stay scalar. No patch RDM is materialized.

Torch reuses one traced graph for a weighted loss and its diagnostics. Its
finite-gradient check synchronizes once per accelerator. Either the
relative loss change or the native gradient check can stop the fit.
DensityFit defaults to `n_steps=500`, `ftol=1e-12`, and `gtol=1e-9`.
Native `n_steps` counts outer iterations. In
[Torch L-BFGS](https://docs.pytorch.org/docs/2.14/generated/torch.optim.LBFGS.html),
`solver_options["max_iter"]` controls the inner iterations.

## Measurements

The grid and evolution MPO construction follow the [earlier grid study](2026-12-11-density-fit-scalar-grids.md).
These runs use complex128, MPS rank cap 4, MPO rank cap 2, and the same
greedy Cotengra paths across modes. The GPU is an RTX A5000. Warm timings
are median wall-clock times over three synchronized value-and-gradient calls.

| Backend | Grid, patch size, supports | Scalar loop (s) | Native `vmap` (s) | Explicit batch index (s) |
| --- | --- | ---: | ---: | ---: |
| Torch CUDA | 6×6, 3, 148 | 0.5734 | 0.7100 | 0.3990 |
| Torch CPU | 6×6, 4, 381 | 1.1991 | 1.8360 | 1.0137 |
| JAX CPU | 5×5, 3, 48 | 0.0162 | 0.0237 | 0.0260 |
| JAX CUDA | 6×6, 3, 48 | 0.1135 | 0.0823 | 0.0817 |

On the JAX CPU case, first compile plus evaluation took 26.67 s for the
scalar loop, 17.24 s with `vmap`, and 18.79 s with an explicit batch index.
Losses and gradients agreed to roundoff across all three methods.
On JAX CUDA, first compile plus evaluation took 72.37 s for the scalar
loop, 64.64 s with `vmap`, and 39.68 s with an explicit batch index.

The end-to-end 6×6 CUDA Torch run used all 148 three-site supports, two
outer steps, `lr=.2`, `max_iter=4`, and a strong-Wolfe line search. The explicit
batch index reduced wall time from 11.13 s to 6.72 s at 13 objective calls in both runs.
The final weighted loss was 0.0300212618 in both runs.

A follow-up Torch CUDA run used the native `vmap` default on the same 148
supports and solver settings. The scalar loop took 11.69 s and `vmap` took
12.62 s, with 13 objective evaluations and the same final loss in both
runs. These timings include tracing and diagnostics.

The end-to-end 5×5 JAX CPU fit used 12 three-site supports and two outer
steps, with `lr=1` and `scan_steps=2`. Wall time including compilation was
54.96 s for the scalar loop and 29.71 s with `vmap`. Both runs made four
objective calls and reached weighted loss 0.0483899604.
