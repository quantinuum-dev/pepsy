# Joint RDM and overlap sweeps for DensityFit

**Adopt** the existing mixed-canonical patch environments for one-site pure
MPS updates. Add a cached bra-reference overlap on each side of the center.
Both a capped MPS reference and a layered MPO action supply the same local
overlap through the tensor network. The optimizer steps in the tangent
space of the unit-norm center and checks the full weighted loss after each
pass. A rejected pass can be retried with smaller steps.
[DensityFit API](../../api/fitting/local.md#joint-dmrg-style-sweeps) ·
[Quimb overlap construction](https://quimb.readthedocs.io/en/latest/autoapi/quimb/tensor/tensor_core/index.html)

Dense checks evaluate the overlap through both sweep directions and compare
the final losses with independent circuit and MPO contractions. A one-site
fixture with competing RDM and overlap targets checks that the relative
weights change the selected solution. Torch CPU and CuPy CUDA smoke checks
retain their array backend and reduce the loss for gate and MPO inputs.

The 8×8 JAX CUDA comparison reuses the archived entangled input, cap-16
FIT seed and cap-32 global reference from the optimizer comparison. The
global and RDM weights are 1 and 16. Both use the checkpointed batched RDM
reader for evaluating the complete objective. Solve time excludes exact
target generation.

| Patch size | Patches | Seed loss | DMRG loss | DMRG seconds | Archived L-BFGS-B loss | Archived L-BFGS-B seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 384 | 0.61895 | 0.52564 | 110.9 | 0.51121 | 32.2 |
| 4 | 1216 | 0.72324 | 0.59141 | 356.1 | 0.57680 | 111.6 |

The three-site run kept one accepted pass after the reverse pass exhausted
its retries. Both passes were accepted for four sites. The L-BFGS-B runs
used eight iterations. These are wall times at different work budgets.

## Cached windows, batched contractions, and density MPOs

The CPU profile spent 6.6 s of a 14.8 s profiled sweep constructing patch
halves. The revised sweeps reuse partial windows across centers through a
bounded cache. They group shape-compatible patches at each center and reuse
Cotengra expressions for residual and gradient contractions. Full-loss
checks reuse the partial windows too when using the standard readout.

A single warmed NumPy sweep on a 6×6, bond-8 fixture with 684 four-site
patches took 2.84–2.91 s, down from 4.79 s. Both versions returned a loss of
`1.4383904874261004`. The 8×8 JAX CUDA rerun used the same saved states,
targets, weights, and two-pass budget. Both patch sizes reproduced the
previous loss and sweep decision to numerical precision.

| Patch size | Original DMRG seconds | Cached and batched seconds | Final loss |
| --- | ---: | ---: | ---: |
| 3 | 110.9 | 65.9 | 0.52564 |
| 4 | 356.1 | 180.8 | 0.59141 |

For a density MPO, the canonical center uses real Hermitian coefficients
and an affine unit-trace constraint. The local RDM maps are linear and the
global Hilbert–Schmidt term is quadratic in the center. The update minimizes
that joint quadratic along the trace-preserving projected gradient. The
same full-loss rollback check guards each pass. Dense tests cover layered
conjugation and a separate global MPO reference, and CUDA checks cover CuPy,
JAX, and Torch inputs.
