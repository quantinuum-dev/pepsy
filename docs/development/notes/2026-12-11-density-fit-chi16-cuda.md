# 4×4 DensityFit trajectory at MPS bond cap 16

`local_slack=0.05` sets the global refinement bound to $1.05 E_{\rm RDM}^{(1)}$
at each step. $E_{\rm RDM}^{(1)}$ is the first-stage mean squared Frobenius
error over the selected patches. It sets an aggregate bound. Individual
patch errors and cumulative errors can evolve independently of that bound.

## Setup

Use the same open square, snake order, and bond-two approximation of the
Ising MPO as in the [single-step benchmark](2026-12-11-density-fit-mma-refinement.md).
The step size is $\Delta t=0.07$, with all 52 connected three-site patches.
Start from a normalized seed-52 complex128 random MPS at bond cap 16. Use the
previous state as the seed at every step. A single fitter handles each
trajectory and retains its compiled loss layout. The default Cotengra
planner searches up to 256 trials on a miss and caches the trees on disk.

Run native JAX L-BFGS on an RTX A5000 with `lr=0.5`, up to 24 iterations per
step, and up to 60 NLopt MMA objective evaluations for global refinement.
The RDM-only control uses the same setup with `refine_steps=0`. Both use the
same initial MPS and supplied evolution MPO.

Use JAX 0.11.2 with 64-bit precision, its persistent compilation cache, and
eight workers for Cotengra's path search. The initial search pass populated
part of the Cotengra cache before the timed runs.

Independently apply the supplied MPO in dense form to each current fitted
state and to a separate reference evolved from the shared initial state.
The first reference measures per-step infidelity and the actual mean RDM
error under the bound. The second measures cumulative infidelity and mean
RDM error. These references measure the compression trajectory for the
supplied bond-two MPO.

## Results

MMA improved the global objective in all 20 steps. The median per-step
infidelity went from 0.05068 at the RDM-only seed to 0.007968 after MMA.
The largest increase in mean RDM error relative to the RDM-only seed was
0.58% at step 19. Every returned state met the 5% bound, retained bond
dimension 16, and passed the dense checks for normalization, infidelity,
and mean RDM error.

The first MMA step took 126.45 s with remaining path search and XLA
compilation. The median of the other 19 steps was 4.25 s, with the cached
loss layout reused in all 19 cases. The peak JAX allocator usage was
130 MiB. The RDM-only fitter also loaded the L-BFGS executables from the
JAX persistent cache. Its median warm step took 0.83 s.

| Time | Cumulative infidelity, RDM only | Cumulative infidelity, MMA | Cumulative mean RDM error, RDM only | Cumulative mean RDM error, MMA |
| ---: | ---: | ---: | ---: | ---: |
| 0.35 | 0.660935 | 0.088261 | 0.00071919 | 0.00017540 |
| 0.70 | 0.944541 | 0.269155 | 0.00346981 | 0.00067585 |
| 1.05 | 0.989642 | 0.463313 | 0.00613680 | 0.00139116 |
| 1.40 | 0.998790 | 0.638541 | 0.00821888 | 0.00206659 |

At $t=1.40$, MMA retained fidelity 0.36146 to the dense trajectory. The
RDM-only control retained fidelity 0.00121. A tight per-step patch bound
still permitted substantial trajectory drift at bond cap 16 with the
tested solver budgets.
