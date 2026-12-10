# Deterministic real-time TDVP for finite PEPS

**Implemented.** The experimental `PepsTDVP` driver advances
fixed-bond dense open-boundary PEPS under Hermitian one-site and
nearest-neighbor terms. It uses explicit Torch contractions by default for
NumPy input when PyTorch is available, with JAX as the autodiff reference.
The dense $2\times3$ velocity and midpoint tests, truncated Torch/JAX
comparisons, and equivalent-gauge tests cover the current numerical path.
[PEPS TDVP API](../../api/optimizers/peps.md#deterministic-real-time-tdvp).

## Metric and force

Let $A$ be the current site tensors and $|\phi(A)\rangle$ the compressed ket.
Build the two boundary maps at $A$ and hold them fixed during the solve. Let
$\mathcal J_A$ denote the derivative of this frozen-map ket. Write
$n=\langle\phi|\phi\rangle$, $E=\langle\phi|H|\phi\rangle/n$, and
$P_\perp=I-|\phi\rangle\langle\phi|/n$. The velocity fit projects the
Schrödinger direction onto the tangent space of the compressed PEPS ray.

$$
\begin{aligned}
\mathcal L(B^{\mathrm{vec}})
  &= \frac{\bigl\|P_\perp\bigl(\mathcal J_A B^{\mathrm{vec}}+
        iH|\phi\rangle\bigr)\bigr\|^2}{n}
      +\lambda\|B^{\mathrm{vec}}\|^2,\\
\bigl({\color{blue}S}+\lambda I\bigr) B^{\mathrm{vec}}
  &= -i\,{\color{red}g},\\
{\color{blue}S}
  &=\frac{\mathcal J_A^\dagger P_\perp\mathcal J_A}{n},&
{\color{red}g}
  &=\frac{\mathcal J_A^\dagger (H-E)|\phi\rangle}{n}.
\end{aligned}
$$

The driver computes $g$ once per stage from local operator insertions and
reuses prefix and suffix environments. The diagonal shift $\lambda$ scales
the input ridge by the metric response to the right-hand side. For each CG
trial $U^{\mathrm{vec}}$,
the ket forward sweep propagates the sum of single-tensor insertions
$A_i\mapsto U_i$. At an absorbed row $k$, with row map $W_k$ and incoming
boundary $C_{k-1}$, the tangent $\delta C_k$ follows the product rule.

$$
\delta C_k
  = {\color{blue}W_k\,\delta C_{k-1}}
     + {\color{red}(\delta W_k)\,C_{k-1}}.
$$

The maps that compress the ordinary ket boundary also compress its tangent
at that stage. A reverse contraction opens the bra tensor indices and
applies $\mathcal J_A^\dagger$. The shared ket construction supplies the
Gram form of $S$ and couples the velocity blocks across sites. Torch runs
these forward and adjoint contractions without autograd. JAX provides the
same actions by differentiating the network with the maps fixed.

The driver can balance virtual bonds before each solve by diagonal
rescaling or full bond-Gram matching. It applies the same coordinate change
to the warm start and transports the fitted velocity back to the integration
coordinates. Explicit midpoint builds new maps and solves again at the trial
midpoint. Torch can precondition the coupled solve with a low-rank Nyström
sketch of $S$ at the same diagonal shift.

$$
A_{1/2}=A+\frac{\Delta t}{2}B(A),\qquad
A_{\mathrm{next}}=A+\Delta t\, B(A_{1/2}).
$$

For full Gram balancing, reshape the site tensors on a bond as matrices
$A_i$ and $A_j$ with the bond on the right and left, respectively. Set
$L=A_i^\dagger A_i$ and $R=A_j A_j^\dagger$. For positive definite Grams,
the bond gauge gives equal Grams on both sides.

$$
{\color{blue}X}=L^{-1/2}(L^{1/2}RL^{1/2})^{1/4},\qquad
(A_i,A_j)\longmapsto(A_i{\color{blue}X},{\color{blue}X^{-1}}A_j).
$$

The sketch applies $S$ to the columns of a thin orthonormal matrix $W$.
With $Y=SW$, the Nyström approximation uses $Y(W^\dagger Y)^{-1}Y^\dagger$
with an eigenvalue floor in the small Gram inverse. The preconditioner
damps the large modes of this approximation. CG still solves
$({\color{blue}S}+\lambda I)B^{\mathrm{vec}}=-i{\color{red}g}$.

Each half retains $r=\lfloor\sqrt{\chi_{\mathrm b}}\rfloor$ ket states and the
merged column bond has cap $r^2$. The physical legs in a column are currently
fused, giving physical dimension $d^{L_{\mathrm{row}}}$ for uniform local
dimension $d$ and $L_{\mathrm{row}}$ rows.

## TFIM benchmark for subsequent changes

Use the seeded $4\times4$ open-square quench at $D=4$, with $J=1$ and
$h=4\to1.5$. Keep the same initial PEPS and exact 16-spin reference.
[TFIM benchmark](../../../examples/peps_tdvp_tfim.py).

The time study measured these fidelities at $\Delta t=0.02$.
[Boundary-cap measurements](../../../history/2026-12-10-peps-tdvp-tfim-refinement.md#higher-boundary-caps-over-time).

| Requested cap | Merged cap | Fidelity at $t=0.4$ | Fidelity at $t=1.2$ |
| ---: | ---: | ---: | ---: |
| 32 | 25 | 0.95578 | 0.12843 |
| 46 | 36 | 0.97047 | 0.25570 |
| 56 | 49 | 0.98157 | 0.37113 |

Caps 46 and 56 were run on JAX CUDA. Cap 32 is the earlier CPU baseline.
At cap 56 the maximum shifted CG residual stayed below $10^{-7}$, and
the projected physical velocity error reached $51.5\%$ at $t=1.2$.
The current route works well on this short-time quench and loses
substantial state fidelity at late times.

Compare the normalized fidelity, transverse magnetization, nearest-neighbor
$ZZ$ correlation, and energy drift at shared checkpoints. Track both
linear-solve residuals, raw norm, and solve time separately. When testing
an accuracy change, vary the time step, boundary rank, or ridge one at a time.
Use the same device and backend when comparing contraction costs.

Use `--velocity-error` to compare the full PEPS tangent with the exact
phase-projected Schrödinger velocity at the current state. This measures the
physical direction. The shifted CG residual measures convergence of the
compressed linear system. Retain both alongside trajectory fidelity.
[Refinement benchmark](../../../history/2026-12-10-peps-tdvp-tfim-refinement.md).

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

## Implementation sequence

The fixed-cap TFIM audit identifies three stability gaps. A horizontal
virtual-bond gauge direction has zero full PEPS tangent to roundoff and
nonzero norm in the compressed metric. Smaller ridge takes substantially
more CG work and can worsen the full physical velocity despite reducing
the compressed residual. The full PEPS norm drifts along the fitted
velocity. [Fixed-cap stability audit](../../../history/2026-12-10-peps-tdvp-stability-audit.md).

1. **Instrument the fixed-cap solve.** Torch reports CG iterations, metric
   actions, actual shift, and both residuals. Profile mode measures
   boundary, force, metric, and preconditioner setup time and probes central
   bond gauge directions. Check the force against a directional finite
   difference of the energy with maps frozen,
   $D E[U]=2\operatorname{Re}(U^\dagger g)$.
2. **Reduce gauge dependence and CG work.** Full Gram balancing reduces
   sensitivity to mixed virtual gauges. On the cap-56 fixture, it improves
   fidelity through intermediate times and has higher physical velocity
   error than diagonal balancing at $t=1.2$. The rank-96 Torch metric sketch
   reduces total matvecs on CPU and CUDA in warm-started midpoint solves.
   It is the default for large, weakly shifted Torch solves. Exact site
   blocks increased CG work on this fixture.
   Compare $S$, $g$, and the projected physical velocity under equivalent
   virtual-bond gauges to assess further changes to the compression. Gauge
   projection solves $Q^\dagger(S+\lambda I)Qy=-iQ^\dagger g$ and recovers
   $B^{\mathrm{vec}}=Qy$, where $Q$ spans the complement of the gauge
   directions in balanced coordinates. The dense projection increased
   physical velocity error and time in the initial snapshot. Use it as a
   diagnostic when refining the contraction.
3. **Measure integration error at fixed cap.** Exact-norm retraction
   restored the amplitude with negligible change in normalized fidelity
   on the short quench. Step doubling measures the phase-invariant
   normalized distance between one midpoint step and two half steps.
   Track that distance alongside the physical velocity error before
   introducing a controller.
4. **Factor the physical columns.** Keep physical legs separate and
   contract local operator insertions without materializing fused columns.
   Preserve the shared ket Gram construction. Compare force, metric action,
   and projected velocity with the current route on exact and truncated
   small lattices. Use the same TFIM trajectory to check agreement and
   resource savings before extending lattice height.
5. **Isolate the remaining accuracy limits.** Compare caps 56 and 64 at
   fixed step size, and vary the step size at fixed cap. If errors plateau
   across rank and step size, vary $D$ separately to measure the fixed-bond
   limitation.

[Fixed-cap implementation and measurements](../../../history/2026-12-10-peps-tdvp-stability-implementation.md).

The existing scalar DMRG/FIT boundary can provide numerical targets and
candidate environments. A replacement for the TDVP metric needs a
Gram-preserving construction or spectral and residual checks that establish
the projected system being solved.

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
