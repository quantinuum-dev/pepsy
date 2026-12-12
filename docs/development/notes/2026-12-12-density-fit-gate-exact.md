# Exact gate targets in DensityFit

`gate-exact` uses a layered target for the overlap and implicit MPO
expectations. Cotengra plans those contractions and each patch's separate
backward light cone. A diagonal gate transfers only diagonal dependence to
new sites. Earlier diagonal gates confined to that dependence cancel until
an overlapping nondiagonal gate can introduce off-diagonal dependence.

## Verification

A CPU check used a normalized complex128 bond-two MPS on a 4×4 open
square lattice in snake order, with seed 52 and Cotengra's greedy planner.
The 56-gate circuit applied onsite rotations, one RZZ layer and the same
onsite rotations. For the 52 connected three-site patches, the median cone
size fell from 32 gates under support-only propagation to 19 with diagonal
cancellation. The largest cone fell from 43 to 23 gates. The largest RDM
entry error against dense circuit evolution was $7.8\times10^{-16}$.
Using the same circuit, the exact global fidelity from a fit with the
previous-state seed and no optimizer iterations agreed with the dense
overlap within $2.2\times10^{-15}$.

On a four-site MPS at bond two, CPU JAX and Torch L-BFGS each ran two
consecutive exact gate fits with different gate angles and fixed candidate
layouts. Reported fidelity and patch error matched the dense reference
calculation within $2\times10^{-12}$ on both backends.
CuPy kept the exact fit on the GPU and matched the dense losses for a
four-site circuit with nonconsecutive two- and three-site gates.

## Upstream support

**Adopt** Quimb's lazy spatial split with register tags for two-site gates
and its tensor-network gate attachment for wider QR-factored operators.
The on-device diagonal check uses Autoray dispatch. The existing Cotengra
planner continues to plan exact contractions. DensityFit's dense, bosonic
qubit input contract leaves Symmray outside this path.
[Quimb gate modes](https://quimb.readthedocs.io/en/latest/autoapi/quimb/tensor/tn1d/core/index.html#quimb.tensor.tn1d.core.gate_TN_1D),
[Quimb gate attachment](https://quimb.readthedocs.io/en/latest/autoapi/quimb/tensor/tensor_core/index.html#quimb.tensor.tensor_core.TensorNetwork.gate_inds_with_tn),
[Autoray](https://github.com/jcmgray/autoray),
[Cotengra](https://cotengra.readthedocs.io/en/latest/),
[Symmray array contracts](https://symmray.readthedocs.io/en/latest/abelian_arrays.html).

Installed versions were Quimb `1.15.0`, Autoray `0.8.4`, Cotengra
`0.8.5.dev2+g6d7f7578b` and Symmray `0.5.1.dev5+g2105c828f`.
