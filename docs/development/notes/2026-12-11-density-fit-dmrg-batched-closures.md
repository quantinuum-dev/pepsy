# Closed DMRG patches and batched L-BFGS closures

Pure MPS fits with an evolution MPO or shared MPS reference use closed patch
contractions by default. In one-site DMRG, the moving norm environments
provide the patch exteriors. The trial loss closes the physical indices and
the derivative opens only the active bra core. If $p$ and $c$ are the open
bra contractions for candidate purity and the cross trace, the patch
Wirtinger gradient is $2(p-c)$. Closing the open core against the candidate
recovers the local value up to the fixed target purity. The full objective
used to accept or reject each sweep includes that purity.

The gate regression compares whole-block and adaptive runs with dense
patch fits and rejects any attempt to form circuit or sweep RDMs on the
scalar path. It checks initial and final weighted loss, patch error, and
reference fidelity. The layered-MPO checks compare the reported costs with
state-vector partial traces, including the case with a separate capped
global reference.
On JAX CPU, a five-site rank-2 fit to a layered MPO with a separate
rank-3 overlap target matched the dense sweep history and final state to
$2\times10^{-12}$ while preserving JAX arrays.

A 2×3 Ising smoke test used the default cached Cotengra planner and direct
replay at reference cap 3. The DMRG fit with cap 2 consumed all 19 gates in two
adaptive batches. The weighted losses fell from 0.26952 to 0.03024 and
from 0.21974 to 0.02873 over two directional sweeps per batch.

## CPU benchmark

Use a snake-ordered 4×4 Ising step with 24 nearest-neighbor edge patches
and complex128 tensors. Start from a right-canonical random MPS of bond
rank 2 with seed 47. Replay an on-site X half rotation of angle parameter
0.175, ZZ phases with angle parameter 0.25, and the second X half rotation
into a shared reference of rank at most 3. Use direct replay, a rank-2
previous-state fit seed, weights 0.7 for global overlap and 2 for patch
error, and two L-BFGS outer steps.

Use the same greedy Cotengra planner in every run to isolate solver and
contraction overhead. Cold evaluation includes trace or JIT compilation
and the first value-and-gradient call. Warm evaluation is the median of
seven more calls. Fit time includes target preparation, optimizer steps,
and loss diagnostics. Torch results are medians of three alternating
trials with `lr=.4`, `max_iter=3`, and strong Wolfe line search. For JAX,
use `lr=.4`, two scan steps, and at most six line-search trials.

| Backend and contraction | Cold value + gradient | Warm value + gradient | Two-step fit |
| --- | ---: | ---: | ---: |
| Torch, patch loop | 96.2 ms | 43.9 ms | 456.6 ms |
| Torch, `vmap` | 82.8 ms | 37.6 ms | 410.7 ms |
| Torch, explicit batch axis | 82.8 ms | 34.9 ms | 376.8 ms |
| JAX, patch loop | 7.17 s | 2.55 ms | 36.00 s |
| JAX, `vmap` | 6.61 s | 1.55 ms | 30.14 s |

The explicit batch axis cuts warm Torch evaluation time by 20% and total
fit time by 17% for this case. Both batched Torch variants agree with the
loop in value and complex gradients to $2\times10^{-12}$. The final loss
is 0.499274376081527 to the shown precision. The Torch loop baseline
also reuses the contraction trace for unconstrained fit diagnostics.
JAX `vmap` cuts warm evaluation time by 39% and total fit time by 16% in
this case. Value and gradient agree to $2\times10^{-12}$, and the final
loss is 0.682062270758160 in both runs. The JAX pair is a single trial.
With larger patches the warm speedup can vary, as measured in the
[layered MPO benchmarks](2026-12-11-density-fit-batched-lbfgs.md).

## Integration

The production path groups only replica networks with matching index
connectivity and operand shapes. It uses `torch.vmap` and `jax.vmap` by
default. The Torch loss trace calls the mapped contraction on backend
tensors during each closure. Sliced Cotengra trees retain their original
execution path. Batch size is bounded using the input stack and the tree's
estimated peak size.

Validation used Quimb 1.15.0, Autoray 0.8.4, Cotengra
0.8.5.dev2+g6d7f7578b, Torch 2.14.1+cu126, JAX 0.11.2, and Optax 0.2.8.
Timings are CPU measurements for this bond profile and patch layout.
