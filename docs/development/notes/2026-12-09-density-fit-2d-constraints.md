# DensityFit 2D RDM and constraint review

The 2D workflow assigns physical patches to the chain order and contracts
exact local targets separately from the capped global reference.
[DensityFit API](../../api/fitting/local.md#independent-local-rdms-and-global-mps-reference)

- **RDM preparation.** Group supplied panels by backend, device, dtype, and
  local dimensions. Validate on their input device and transfer compact
  flags. Convert density-MPO coordinates using the same bases as the state.
- **One-site warm-up.** Reuse ket/bra layers across overlapping windows at
  the current site and sweep the owned seed directly. The update uses
  incident patches. A full-panel check rolls back an uphill sweep.
- **Explicit bounds.** The feasibility objective reads only constrained
  quantities. From a feasible seed, matrix-free `trust-constr` improves
  the weighted global and soft-observable objective. If better trials
  exceed a bound, check the segment back to the seed for a feasible
  improvement. The result is checked against the original bounds.

The fixed-rank problem is nonconvex. Feasibility search can fail, and density
MPO compression can yield negative eigenvalues.

## Dense and performance checks

For a periodic 4×4 square graph, a NumPy complex128 MPS with bond dimension
eight and seed 11, and $(x,zz)=(0.23,-0.31)$, all 280 connected four-site
Ising RDMs matched independent dense evolution and partial traces within
$1.3\times10^{-15}$. With greedy paths, the warmed median of three CPU
readouts was 0.387 s for the working-tree diagonal-phase implementation
and 16.906 s for the committed gate-based implementation at `a4d302e`.
This comparison holds the planner choice fixed. The current trees estimated
1.65 GFLOPs and 6.02 MiB peak live tensors for that fixture.
Exhaustive subset enumeration agreed with the lattice patch enumerator at
widths one through four on both an open 2×3 and a periodic 4×4 graph.

The new constrained regression uses two nonconsecutive 2D edge RDMs and
two expectation bounds, including a complex expectation. JAX and Torch
improve a feasible seed, and dense calculations reproduce the reported
errors. Separate NumPy and Torch probes reproduce ordered density-MPO
RDM errors on local dimensions $(2,3,2)$.
Small CUDA probes also passed for both JAX and Torch, with bounded MPS
fidelity 0.677882 and density-MPO patch error 0.0267193 on the two fixtures.
The fitted arrays stayed on CUDA. A separate JAX test passed on the second
of two logical CPU devices.

## Upstream compatibility

**Adopt** the installed Quimb 1.15.0 QR canonicalization and contractions,
Autoray 0.8.4 batched array dispatch, and SciPy 1.17.1 `NonlinearConstraint`
and `LinearOperator` for matrix-free refinement. Verify exact circuit
contractions with Cotengra 0.8.4 and Cotengrust 0.2.1. The checks used JAX
0.11.2 and Torch 2.14.1+cu126 on CPU.
**Defer** native Symmray support. Installed Symmray was
0.5.1.dev5+g2105c828f.
[Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html) ·
[Autoray](https://github.com/jcmgray/autoray) ·
[Cotengra](https://cotengra.readthedocs.io/en/latest/) ·
[Cotengra changelog](https://cotengra.readthedocs.io/en/latest/changelog.html) ·
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html) ·
[Symmray](https://github.com/jcmgray/symmray)
