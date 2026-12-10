# DensityFit mapped gate workflow

`DensityFit(mapper=...)` resolves a `OneDMap` once. It translates coordinates
for gates, patches, refinement patches, and supplied RDM keys. Integer
labels already denote chain positions. The map also supplies the ordering
of sites for connected lattice patches.

**Adopt** the existing exact `CircuitLightCone` readout to prepare local
targets from unitary gate lists. Reuse one validated gate snapshot for the
light cone and the optional independent `build_mps_reference` replay. Replay
runs on the input backend before the solver converts NumPy inputs to JAX.
The MPO route keeps the existing exact layered target for local readouts.
`reference_max_bond` requests an independent compression cap for an MPS input.
[Fitting API](../../api/fitting/local.md#independent-local-rdms-and-global-mps-reference)

The environment used Quimb 1.15.0, Autoray 0.8.4, Cotengra 0.8.4,
Cotengrust 0.2.1, Symmray 0.5.1.dev5+g2105c828f, JAX 0.11.2, and Torch
2.14.1+cu126. The installed Quimb gate and lazy MPO application APIs
support the reused routes. The light cone keeps its dense qubit MPS contract.
[Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html) ·
[Autoray](https://github.com/jcmgray/autoray) ·
[Cotengra](https://cotengra.readthedocs.io/en/latest/) ·
[Cotengra changelog](https://cotengra.readthedocs.io/en/latest/changelog.html) ·
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html) ·
[Symmray](https://github.com/jcmgray/symmray)

## Device check

A four-qubit mapped gate with a complex phase preserved the CUDA device
and complex64 output. Torch matched the dense result. On JAX CUDA, a real
float32 input produced RDM error $4.56\times10^{-8}$ and reported fidelity
0.999787 under default matmul precision, in both the automatic and manual
target workflows. At `jax.default_matmul_precision("highest")` both
reported zero RDM error and unit fidelity.
