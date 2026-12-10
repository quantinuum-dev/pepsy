# DensityFit cost for one evolution step

The cost depends on the input representation, selected patches and contraction
paths, and the solver's actual evaluations. Let $N$ be the number of qubits,
$\chi$ the input and output MPS bond cap, $\kappa$ the evolution-MPO bond cap,
and $r=\chi'$ the optional compressed global-reference cap. The gate list or
MPO is assumed to be available at the start of the step. On an $L\times L$
lattice, $N=L^2$.
[DensityFit API](../../api/fitting/local.md#densityfit-for-pure-mps-and-density-mpos)

## Shared patch contractions on the 5×5 Ising quench

On 2026-12-10, the RTX A5000 JAX cache at $\chi=16$ recorded 50 s
for the gradient compile with 150 three-site patches and 533 s with
475 four-site patches. Tracing the four-site gradient with JAX 0.11.2
produced about 99,000 StableHLO operations.

The existing shared MPS readout reused partial left and right windows,
reducing that graph to about 45,000 operations on the same saved seed.
With four CPU cores, its gradient compiled in 163 s. The original CPU
compile was stopped after 304 s. The RDM readouts agreed within
$3.2\times10^{-15}$ and three finite-difference directional derivatives
agreed within $2.1\times10^{-11}$ in absolute value. The shared option's
CUDA compile and warm fit times remain to be measured.

Full-chain MPS fits use this shared readout by default. Each objective
evaluation uses fresh tensors and normalized RDMs.
[DensityFit API](../../api/fitting/local.md#densityfit-for-pure-mps-and-density-mpos)

## Exact targets and repeated fit cost

Let $A$ denote a patch, $\ell_A=|A|$ its width in sites, and $w_A$ the length
of its interval in the MPS chain. Use

$$
Q=N+\sum_A w_A {\color{purple}4^{\ell_A}}.
$$

These are costs of valid streaming paths with qubit physical dimensions.
The selected Cotengra tree can have different arithmetic and peak storage.
The peak frontier below is per contraction and excludes saved targets and
solver intermediates.

| Operation | Streaming arithmetic | Frontier in elements |
| --- | --- | --- |
| Candidate MPS norm and RDMs | $O(Q\chi^3)$ | $O(4^{\ell_{\max}}\chi^2)$ |
| Exact layered MPO target norm and RDMs | $O(Q\chi^2\kappa^2(\chi+\kappa))$ | $O(4^{\ell_{\max}}\chi^2\kappa^2)$ |
| Global overlap with the layered MPO action | $O(N\chi^2\kappa(2\chi+\kappa))$ | $O(\chi^2\kappa)$ |
| Global overlap with a capped MPS reference | $O(N\chi r(\chi+r))$ | $O(\chi r)$ |

The MPO target norm has two MPS and two MPO virtual legs on a cut. Its
streaming contraction applies one MPS or MPO core at a time. The global
overlap instead has two MPS legs and one MPO leg. Prefix and suffix caching
can retain these frontiers at multiple chain positions. Weighted MPO
observables add their own three-layer contractions. The uncapped MPO route
keeps the exact local target layered. Supplying a capped global reference
changes the repeated overlap while retaining the uncompressed local MPO
targets. A density-MPO input has a separate $W\rho W^\dagger$ route with
effective unfactored bond cap $\chi_\rho\kappa^2$.
[RDM and objective implementation](../../../src/pepsy/fitting/_density_objective.py)

For a fixed layout, a weighted autodiff fit has the cost decomposition

$$
T_{\rm step} = T_{\rm paths+compile}+T_{\rm target}+T_{\rm reference}
 +T_{\rm seed+warmup}
 +{\color{blue}n_{vg}t_{vg}+n_Ht_H}+T_{\rm diagnostics}.
$$

$n_{vg}$ counts paired value and gradient calls and $n_H$ counts Hessian-vector
products. `n_steps` limits outer iterations for the default `trust-ncg`.
`max_hessian_products` separately caps its inner products. Each derivative
call contracts the candidate RDM and active global networks. A local-first
or explicit-constraint refinement adds its own objective and constraint
evaluations. Matrix-free trust-NCG reuses work arrays across iterations.
Peak memory includes saved panels, solver vectors, contraction intermediates,
and the autodiff tape or XLA workspace. Each saved qubit RDM contains
$4^{\ell_A}$ complex entries. Solver history adds a scalar per recorded
iteration. The host iterate and derivatives scale with the number of real
parameters, $O(N\chi^2)$ at fixed physical dimension.
[Solver implementation](../../../src/pepsy/solvers/gradient.py) ·
[SciPy trust-NCG](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-trustncg.html)

For example, a fully saturated cut at $\chi=16$ and $\kappa=128$ carries
$(16\times128)^2$ elements in one exact-target norm frontier, or 64 MiB
in complex128. A candidate overlap with $r=32$ carries $16\times32$
elements per frontier, or 8 KiB. The 280 four-site targets together store
1.09 MiB of panels. These are individual allocations within the step.

With `solver="dmrg"`, `n_steps` counts directional one-site sweeps. Each
attempt visits $\sum_A\ell_A$ patch memberships across the centers. The
site updates use cached patch halves and an optional overlap environment.
The solver checks the full objective after each attempted sweep and can
retry with smaller steps. Its history counts accepted sweeps, so use attempted
sweeps and local contractions when comparing its cost to autodiff iterations.
[Joint-sweep implementation](../../../src/pepsy/fitting/_density_dmrg.py)

## Ising gate targets

For $H=h\sum_i X_i+J\sum_{(i,j)\in E}Z_iZ_j$, use a signed half rotation
$a=h\Delta t/2$ and interaction angle $b=J\Delta t$:

$$
U_{\Delta t}=R(a)^{\otimes N}\prod_{(i,j)\in E}e^{-ibZ_iZ_j}R(a)^{\otimes N},
\qquad R(a)=e^{-iaX}.
$$

For a patch $A$, ZZ gates with both endpoints outside $A$ commute through
the ZZ layer and cancel under the partial trace. Crossing edge $(i,j)$
contributes $e^{-ib(z_{u_i}-z_{v_i})z_{s_j}}$ to panel entry $(u,v)$, where
$s_j$ is shared by the traced ket and bra. Internal phases multiply the
open panel and the last rotations act only on $A$. This gives exact RDMs
for the Strang step. The time discretization and the bond-capped fit give
separate approximation errors.

For fixed open ket and bra labels, the crossing factors form a product of
onsite weights on the traced spins. A serial reference algorithm therefore
costs $O(P_\ell 4^\ell N\chi^3)$ for $P_\ell$ equal-width patches. The implemented
diagonal cone contracts all open labels with a Cotengra tree and also applies
two dense panel rotations per patch, $O(P_\ell 8^\ell)$ arithmetic outside
the tree estimate. The tree peak and the total storage of the returned panels
describe different allocations. Gate-local target preparation is independent
of $r$. `gates=` alone selects the general `CircuitLightCone`. Pass panels
from a reusable `IsingLightCone` as `rdm_targets` to use the diagonal route.
[Ising implementation](../../../src/pepsy/operators/ising_lightcone.py) ·
[Cotengra tree metrics](https://cotengra.readthedocs.io/en/latest/autoapi/cotengra/core/index.html)

The optional MPS reference replays the gates at cap $r$. A one-site FIT
pass for a two-qubit gate has conventional chain arithmetic $O(w_g r^3)$,
where $w_g$ is the gate window length. Sum that cost over gates and passes,
and include initialization and canonical-center moves. The replayed MPS
stores $O(Nr^2)$ elements. A higher cap can improve the reference and raises
the potential replay, seed compression, and repeated overlap costs. For an
exact evolution MPO built from ZZ factors, each edge crossing a chain cut
contributes a factor of at most two to the operator Schmidt rank. The layout
therefore affects both gate spans and exact MPO rank.
[Reference replay](../../../src/pepsy/optimizers/mps/reference.py)

## One-step checks

A 4×4 periodic Hilbert fixture used NumPy complex128, angles $(0.23,-0.31)$,
seed 11, and a greedy exact tree. Times are warmed medians of three CPU
readouts. Peak columns report the largest estimated live tensor storage
of a single contraction. They omit other panels and backend workspace.

| $\chi$ | $\ell$ | Patches | Time (s) | Tree FLOPs | Peak MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 2 | 32 | 0.021 | $3.12\times10^6$ | 0.053 |
| 4 | 3 | 96 | 0.068 | $2.46\times10^7$ | 0.344 |
| 4 | 4 | 280 | 0.231 | $2.23\times10^8$ | 1.27 |
| 8 | 2 | 32 | 0.024 | $2.04\times10^7$ | 0.339 |
| 8 | 3 | 96 | 0.090 | $1.76\times10^8$ | 1.27 |
| 8 | 4 | 280 | 0.369 | $1.62\times10^9$ | 2.56 |

All 816 panels agreed with direct state-vector evolution and partial traces
to $1.5\times10^{-15}$ per entry. On a periodic-row 2×3 fixture, both generic
and diagonal cones matched dense forward and adjoint evolution to
$2.3\times10^{-16}$, including a reversed patch order.

For a second 2×3 Hilbert fixture with $\chi=2$, $\ell=2$, nine patches, and
complex128, the exact Strang MPO had $\kappa=8$. The gate fit used diagonal
RDM targets and a cap-four reference. Both routes started from the same
previous-state seed and used JAX CPU trust-NCG with a 32-HVP budget.
Each total is the warmed median of three complete steps with fixed input.

| Outer budget | Value/gradient calls | HVPs | MPO total (ms) | Gate total (ms) | MPO loss | Gate loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 3.8 | 64.0 | 1.39324 | 1.39926 |
| 1 | 2 | 2 | 11.4 | 72.2 | 1.28347 | 1.28944 |
| 3 | 4 | 7 | 20.9 | 80.6 | 1.11560 | 1.12405 |
| 6 | 7 | 15 | 20.7 | 97.3 | 0.86155 | 0.86883 |

The MPO and gate loss columns use different global references. The final
two-site RDM errors were 0.20988 and 0.21129. Fidelities to the same dense
Strang result were 0.34833 and 0.34634. This deliberately entangled fixture
illustrates the output cap's effect. Separate gate reference fidelities to
the exact Strang target were 0.87556, 0.98908, and 1.00000 at caps 2, 4, and
8. The small step timings include reference replay and exclude earlier
construction of the exact MPO. The timings characterize this CPU fixture.

The focused gate, Ising, and joint-sweep selection passed 34 tests. Production
throughput and process peak memory still require measurement at the intended
lattice size, backend, and tolerances. See the [archived lattice scaling](2026-12-09-light-cone-contractions.md#periodic-lattice-scaling)
and [long-trajectory solver record](../../../history/2026-12-09-density-fit-trust-region.md#gpu-benchmark)
for the scope of the larger measurements.

## Path-order cross-check

A separate 2×3 Hilbert fixture used a complex128 random MPS at cap three
and four ordered patches, including both $(5,0)$ and $(0,5)$. Greedy and
the standalone light-cone defaults agreed with dense forward RDMs within
$1.7\times10^{-16}$ per entry. The same fixture checked the layered MPO
loss with greedy and DensityFit's default planner. Both agreed with the
dense loss within $4.2\times10^{-16}$.

| Cone | Greedy FLOPs | Default FLOPs | Greedy peak bytes | Default peak bytes |
| --- | ---: | ---: | ---: | ---: |
| Generic | 103,188 | 92,760 | 8,896 | 8,768 |
| Diagonal Ising | 29,748 | 20,024 | 6,688 | 6,272 |

The results exercise different contraction paths with the same ordered
outputs. The tree estimates describe this fixture and its planner settings.
