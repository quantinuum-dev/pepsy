# Deterministic real-time TDVP for finite PEPS

**Status.** The experimental [PepsTDVP driver](../../api/optimizers/peps.md#deterministic-real-time-tdvp)
supports dense open-boundary states and local terms. The
[XXZ example](../../../examples/peps_tdvp_xxz.py) exercises the package
driver. For NumPy input, the default is explicit Torch tangent and adjoint
contractions when PyTorch is available. JAX autodiff remains a reference.
Optional diagonal bond balancing precedes each velocity solve.
Factored physical columns and projection of virtual-bond gauge directions
are proposed.

## TFIM benchmark for subsequent changes

Use the [seeded $4\times4$ open-square quench](../../../examples/peps_tdvp_tfim.py)
at $D=4$, with $J=1$ and $h=4\to1.5$. Keep the same initial PEPS and exact
16-spin reference. The frozen-ket route at boundary cap $\chi_{\mathrm b}=32$
uses rank five per half and a column cap of 25.

Compare the normalized fidelity, transverse magnetization, nearest-neighbor
$ZZ$ correlation, and energy drift at shared checkpoints. Track both
linear-solve residuals, raw norm, and solve time separately. When testing
an accuracy change, vary the time step, boundary rank, or ridge one at a time.
Use the same device and backend when comparing contraction costs.

The [measured checkpoints](../../../history/2026-12-10-peps-tdvp-tfim-baseline.md)
provide a shared $t=0.4$ target and a longer JAX trajectory. A first
accuracy comparison can halve $\Delta t$ at cap 32, then increase the
boundary cap at fixed $\Delta t$ to measure the two effects independently.

## Reuse in Pepsy

| Existing path | TDVP role |
| --- | --- |
| [PEPS energy optimizer](../../api/optimizers/energy.md) | Keep local-term input and batched boundary readout. Use its ordinary energy contraction as an independent check of the evolved PEPS. |
| [PEPS sweep optimizer](../../api/optimizers/peps.md) | Reuse directional traversal, environment ownership and rebuild rules for a contraction implementation. Reuse local norm blocks for a preconditioner after checking their positivity. |
| [`CompBdy` and FIT/DMRG](../../api/boundary/sweeps.md) | Keep variational boundary fitting as a candidate environment builder and independent norm check. The `dmrg2` mode uses two-site warm-up and one-site refinement on a boundary MPS. |
| [Symmetric Hamiltonian DMRG](../../api/optimizers/sym_dmrg.md) | Follow its effective matvec and physical residual checks. Its local eigensolve solves a Hamiltonian ground-state problem. |

Global fidelity fitting and strip ALS are useful both for state preparation
and for contraction and solver patterns. TDVP advances all tensor velocities
from one common tangent problem. A full strip sweep which changes tensors
during its solves would define a different integrator.

## Metric and force

For a PEPS tensor vector $A$, build the two boundary compression maps at $A$
and hold them fixed during one right-hand-side evaluation. The prototype
sweeps from both open ends and compresses the ket on each side to rank
$\lfloor\sqrt{\chi_{\rm boundary}}\rfloor$. The corresponding purified norm
boundary has bond cap $\chi_{\rm boundary}$ for the square ranks used here.
This keeps the approximate norm a Gram form. Contracting only the incoming
rows and keeping their physical indices yields an MPS of physical columns.

Let $J$ be the derivative of that approximate ket, $n=\langle\psi|\psi\rangle$,
and $P_\perp=I-|\psi\rangle\langle\psi|/n$. The prototype solves

$$
\bigl({\color{blue}J^\dagger P_\perp J/n}+\lambda I\bigr)B
=-i\,{\color{red}J^\dagger(H-E)\psi/n}.
$$

Compute the blue metric action with a ket JVP and bra pullback of a mixed
overlap. Compute the red force from shared prefix and suffix contractions of
the mixed local-term energy. Neither solve builds a dense parameter metric.
The example rebuilds compression at each explicit-midpoint stage and warm
starts CG. The ridge controls poorly resolved directions. Frozen boundary
maps can also introduce gauge dependence, so report the unshifted residual
alongside the residual of the solved system.

## Implementation sequence

1. Keep the example as a reference for dense OBC states. On $2\times3$,
   compare the metric action, force and projected physical velocity with
   exact contractions. On $4\times4$, use $D=4$ and $\chi_{\rm boundary}=16$
   and compare Heisenberg/XXZ trajectories with exact 16-spin evolution,
   measuring fidelity, energy drift, staggered magnetization and both
   residuals. Compare the Pepsy energy and DMRG norm readouts with the exact
   final PEPS readout independently of the velocity.
2. Move only the contraction and derivative operations that reproduce this
   reference into the owning boundary subsystem. Retain separate bra and
   ket inputs, share static contraction plans, and rebuild numeric projector
   maps after each changed state. Expose the prepared metric action to the
   optimizer. Use a gauge-aware basis or project out virtual-bond null
   directions, and test under deliberate bond gauge transformations.
3. Use site or strip norm blocks as preconditioners for the coupled solve.
   Compare total right-hand-side time and iterations against the current
   warm-started solver at the same unshifted residual. Preserve the common
   normalization and verify the full metric action against the reference.
4. Eliminate the exponential physical-column dimension by keeping the
   column's physical legs factored and contracting operator insertions into
   that column. Audit a one-sided versus two-sided sweep and raise boundary
   rank and reduce the integration step independently. Broaden the experimental
   driver's scope once these checks establish the supported routes and controls.

The existing scalar DMRG/FIT boundary can provide numerical targets and
candidate environments. Applying independent double-layer truncations to
mixed overlaps does not, by itself, preserve the positive metric required by
CG. A scalable replacement needs a Gram-preserving construction or explicit
spectral and residual checks that establish which projected system it solves.

## Direct compression and DMRG sweeps

Pepsy's `contract_layered(method="dmrg")` selects the `CompBdy` driver.
`fit_mode` selects compression within that driver. JAX mixed derivatives of
one scalar overlap matched finite differences with `fit_mode="direct"`,
`"eff"` and `"dmrg2"` on a $3\times3$ OBC probe with fixed sweeps and
`preserve_backend=True`. This tests derivative propagation through those
contractions. Metric positivity and derivatives near changes in the retained
rank require separate checks before using a fit mode inside a TDVP solve.

A DMRG-style velocity sweep is a separate choice. Hold $A$ and the boundary
maps fixed and update site or strip blocks of $B$ in

$$
({\color{blue}S_{ii}}+\lambda I) B_i
= -i g_i - {\color{red}\sum_{j\ne i} S_{ij}B_j}.
$$

The red term keeps the other velocities coupled to the active block. Check
the global residual after each pass, or use a symmetric pass as a candidate
preconditioner. A $2\times3$ probe reduced the residual with local sweeps, while
plain CG reached the target in fewer iterations than sweep-preconditioned
CG for that fixture. Updating $A_i$ during the sweep would require a separate
time-integration derivation.

## Unitary circuit replay

For a gate $U=\exp(-iK)$, evolve the normalized PEPS ray along the gate
parameter $s\in[0,1]$. At each integrator stage, use the gate generator as
the only Hamiltonian term and solve

$$
{\color{blue}S(A)}\,\frac{dA}{ds}=-i\,{\color{red}g_K(A)}.
$$

If the user supplies a gate duration separately, include it in $K$ or use the
physical time as the integration variable. Use the known generator when the
gate exposes one. A different Hermitian logarithm can define a different
projected path at fixed bond dimension. Although the force has gate-local
support in the Hamiltonian, the coupled metric can update remote tensors.

A velocity sweep keeps $A$ fixed within each substep's linear solve and
commits the integrator update after the solve. Cache the fixed site norm
blocks and update the accumulated tangent contraction after each local
velocity change. Benchmark total solve cost alongside the global residual.
Existing one-site gates can
be contracted into their site tensors exactly. For an entangling gate, check
whether the starting tangent space can represent the kick. An exact product
state can lose the first-order entangling direction in a one-site tangent
solve. Include a two-site or bond-expansion route before testing such a
start with fixed-bond evolution.
