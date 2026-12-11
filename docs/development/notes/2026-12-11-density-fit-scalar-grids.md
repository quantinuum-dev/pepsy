# Scalar DensityFit on 5×5 and 6×6 grids

`rdm_loss="auto"` selects scalar patch losses for MPS gradient fits with an
evolution MPO, evolution-derived targets, and no RDM warm-up. The Torch
L-BFGS path traces Cotengra's chosen operations once per fit. It shares
candidate-dependent intermediates within a closure and folds fixed target
operations once. The forward operations still run on Torch and use its
autodiff. The target MPS and evolution MPO stay separate, and every patch
term has scalar output. The earlier [chain measurements](2026-12-11-density-fit-scalar-patches.md)
show the fixed-rank cost as patch span increases.

The trace adopts [Autoray's shared intermediates and constant folding](https://autoray.readthedocs.io/en/latest/lazy_computation.html)
with the installed Autoray 0.8.4 and Cotengra 0.8.5.dev2. The disk planner
uses [Cotengra path reuse](https://cotengra.readthedocs.io/en/latest/autoapi/cotengra/reusable/index.html).

## Setup

Use open square nearest-neighbor graphs in snake MPS order. Start the Ising
diagonal amplitudes in the product $|+\rangle$ MPS, apply each distinct ZZ
phase gate at $J\Delta t=0.07$ in sorted chain-edge order, and cap the
amplitude MPS rank after each gate. Turn its physical legs into diagonal
operator entries and multiply by the on-site X half rotations at field
$1.05$. This is an approximate MPO for the full 2D step. The fit targets
are exact for the supplied MPO. The input is a seed-52 complex128 random
MPS. The comparison uses a normalized right-canonical previous-state seed,
MPS bond cap 4 and evolution MPO cap 2. The global, RDM, and central Z
observable weights are $0.7$, $2$, and $0.3$.

Use two Torch L-BFGS outer steps with `lr=.2`, `max_iter=4`, and
`line_search_fn="strong_wolfe"`. The paired timings use the same greedy
Cotengra planner for both implementations to compare the contraction and
solver cost. The default planner still searches 256 trials in parallel on a
disk-cache miss. The measurements include target setup, trace preparation
where applicable, both optimization steps, and diagnostics. Torch and
BLAS CPU threads were limited to one. The GPU was an RTX A5000.

## Paired CPU timings

Use all connected patches at $\ell=2,3,4$ and sample 64 patches uniformly
from the ordered support list at $\ell=6$. Span is the longest MPS chain
interval represented in the fit. Eager and traced paths reached the same
loss to numerical precision.

| Grid | $\ell$ | Patches used / available | Max span | Eager (s) | Traced (s) | Final loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5×5 | 2 | 40 / 40 | 10 | 4.51 | 1.55 | 0.02813 |
| 5×5 | 3 | 94 / 94 | 11 | 11.31 | 4.17 | 0.02917 |
| 5×5 | 4 | 228 / 228 | 20 | 36.79 | 11.64 | 0.02972 |
| 5×5 | 6 | 64 / 1,436 | 22 | 15.85 | 6.78 | 0.03001 |
| 6×6 | 2 | 60 / 60 | 12 | 5.66 | 2.42 | 0.02937 |
| 6×6 | 3 | 148 / 148 | 13 | 19.98 | 6.90 | 0.03002 |
| 6×6 | 4 | 381 / 381 | 24 | 70.59 | 22.61 | 0.03028 |
| 6×6 | 6 | 64 / 2,816 | 26 | 20.18 | 9.69 | 0.03032 |

## CUDA timings

Each run used 32 patches sampled uniformly from the specified support list.
The peak is Torch's maximum allocated device memory for the traced run.
Eager and traced final losses agreed within $2\times10^{-15}$.

| Grid | $\ell$ | Max span | Eager (s) | Traced (s) | Traced peak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5×5 | 2 | 10 | 6.20 | 2.94 | 19.0 |
| 5×5 | 4 | 12 | 7.60 | 3.88 | 27.4 |
| 5×5 | 6 | 20 | 9.46 | 3.64 | 96.5 |
| 6×6 | 2 | 12 | 5.80 | 3.76 | 19.2 |
| 6×6 | 4 | 24 | 9.99 | 5.23 | 54.6 |
| 6×6 | 6 | 26 | 12.50 | 6.80 | 176.7 |

With the default 256-trial parallel search, a cold 5×5 CUDA fit using
eight three-site patches took 154.27 s. Repeating with a fresh fitter and
the same disk cache took 2.83 s and reached the same loss. A 6×6 fit with
three three-site patches and a cache seeded with 5×5 paths took 102.77 s
on the first run and 2.42 s on the repeat, with the same final loss.
Path search can dominate the first fit. Torch tracing targets the repeated
solver work. The full CPU and sampled CUDA width sweeps use the greedy
planner timings above.

## Conditioning and virtual rank

In a 12-patch 6×6 test at $\ell=3$, the raw input seed's loss stayed at
0.18838 for `lr` in `{.2, 1.}` and `max_iter` in `{2, 4}`. A normalized
right-canonical copy had the same initial loss and reduced it with all
four settings. With `lr=1` and `max_iter=4` it reached 0.01717. Both gauges
describe the same MPS. DensityFit uses the caller's chosen seed policy.

A four-patch 6×6 CPU check at MPS cap 8 and MPO cap 4 took 1.88 s for
$\ell=3$ and 6.99 s for $\ell=6$. The eight-layer target-purity frontier can
grow as $(\chi\kappa)^4$. Width alone cannot predict cost, and exhaustive
connected patch enumeration can grow rapidly with $\ell$.
