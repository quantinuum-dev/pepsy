# Fermionic density truncation, 2026-12-30

The [experimental API](../../api/operators/mpo_dmt.md#paired-density-truncation)
compares a native charge-resolved MPO with real Majorana coefficients.
Both use the [same block sweep](../../../src/pepsy/operators/_symmetric_dmt.py)
and one total rank cap per cut.

## Protected split

Assume a neutral Hermitian density with resolved nonzero trace and isometric
exterior bases. In the neutral canonical block let $a,b$ be the trace vectors.
Write $A=(M b)(a^\dagger M)/(a^\dagger M b)$ and $C=M-A$. Then
$a^\dagger C=0$ and $Cb=0$. Other charges have $A=0$. Both half-chain
marginals cost one rank in total for singleton protection.

For a crossing pair, keep the full left endpoint panel. Let $E$ contain
the independent protected left columns orthogonal to the trace, and let
$P_L,P_R$ project onto the full protected sides. Only the neutral trace
is needed on the right. In each sector the reconstruction is

$$
\widetilde M =
{\color{blue}A+E(E^\dagger C)}
+{\color{purple}\mathcal T[(I-P_L)C(I-P_R)]}.
$$

The first term costs $1+\mathrm{rank}(E)$ in the neutral sector and
$\mathrm{rank}(E)$ elsewhere, bounded by the available Schmidt dimension.
The right projector suppresses numerical leakage. A QR of the combined
thin factors moves the center without another lossy truncation.

The adjoint maps a charge to its inverse. On an even fermionic cut the
odd-odd exchange sign can be absorbed into one side of this antiunitary
action. The protected panels are closed under the adjoint. In exact
arithmetic the free singular subspaces therefore map to subspaces with
the same singular value. A complete spectral projection commutes with this
action. A partial projection inside a degenerate subspace can break it.

The paired allocator sorts the free spectrum across sectors in common
units. Within the cap and cutoff it takes the longest prefix containing
equal numbers of free directions at $q$ and $-q$ across each distinct
inverse pair. The rule uses Symmray's `symmetry.sign(charge, True)`.
An already fitting uncut spectrum passes through. Adjacent gaps up to
$64\,\epsilon\max(m,n)\max_q\sigma_1(M_q)$ count as ties for an
$m\times n$ center. This rule can discard unrelated directions or miss
partners separated by roundoff. It can underfill the cap. It gives no
positivity bound and does not symmetrize an already asymmetric input.
The paired policy is opt-in. The two standard splits are checked below.

## Real representation

For an ordered string of $k$ Majoranas the phase $i^{\lfloor k/2\rfloor}$
cancels the sign from adjoint reversal. On joining adjacent strings of
parities $p,q$, the phase ratio is $i^{pq}$. An odd right factor also
carries a left parity string in the local Fock matrix. Exchanging two
whole strings multiplies their coefficients by $(-1)^{pq}$.
The [adapter](../../../src/pepsy/operators/majorana_mpo.py) implements
these rules in ordinary Symmray parity arrays. Native graded MPOs use
Symmray's own exchange rules.

The transfer $T_{ab}=\mathrm{Tr}(B_a G B_b G^\dagger)$ is real in the
orthonormal Hermitian basis. Only the one- or two-site gate, observable
and local readout are expanded. The adapter checks the imaginary residual
before storing real transfer blocks. Exact QR swaps restore chain order
before any protected split. An empty odd sector can disappear during
contraction. The trace normalization uses the full basis dimension and
the adapter restores the complete local label map after compression.

## Small checks

The [fermion regressions](../../../tests/test_mpo_fermion_dmt.py) include
lossy and exact cuts, reversed complex hopping, charge packing, spinless
and spinful examples. In the three-site replay the exact pair value
$-0.04267375$ vanished at $\chi=6$ with singleton protection. In a
separate four-site replay, protecting $(0,3)$ at $\chi=18$ retained
$0.10209560$ to within $10^{-12}$ while the global Hilbert–Schmidt
distance was $0.684$.

The three-site replay at $\chi=16$ produced bonds $(16,16)$. These are
sums of the final NumPy blocks' `nbytes` only. They exclude metadata,
bases, transfers, workspace and peak memory.

| Input | Native complex128 sectors on bond 0 | Native bytes | Real float64 sectors on bond 0 | Real bytes |
| --- | ---: | ---: | ---: | ---: |
| U1U1 | 9 | 7,552 | 4 | 9,216 |
| U1 | 5 | 17,024 | 2 | 18,432 |
| Z2Z2 | 4 | 18,432 | 4 | 9,216 |
| Z2 | 2 | 36,864 | 2 | 18,432 |

Storage depends on which blocks are occupied. No speed or large-system
convergence claim follows from these counts.

## Review of longer Hubbard replays

On the 4×4 one-hole quench at $Jt=1.2$, $U/J=8$, three symmetric
steps, $\chi=6$ and one-site protection, the original numerical gap
test alone separated two opposite-charge directions at gate 42, cut 4
(zero based). Their singular values differed by about $9\times10^{-13}$,
above the local tolerance of $1.67\times10^{-13}$. Enforcing inverse
charge counts reduced the largest imaginary local moment from
$1.94\times10^{-3}$ to $2.51\times10^{-11}$. The final staggered spin
was $0.271628$ against $0.609219$ in the full sector. The new check
addresses a numerical failure without solving the truncation error.

At $Jt=0.3$ on 2×2, $\chi=6$, the real parity MPO and native number
MPO made different decisions at gate 9, cut 1. Two almost equal
directions in a single parity block were separated by $3.53\times10^{-11}$,
above the tie threshold. The native inverse-charge rule kept four free
directions and the real route kept five. Results at a fixed lossy cap
can therefore differ between bases. For the 2×2 quench at $Jt=1.2$,
the complete density at $\chi=64$ with site protection agreed with
independent Fock evolution within $1.4\times10^{-14}$ in Frobenius norm.
At $\chi=32$ the smallest eigenvalue of the Hermitian part was $-0.0391$
with site protection and $-0.0977$ with all four edges protected.

The [observable checks](#hermiticity-and-observable-protection) below
use selected hopping and pair observables on the same quench.

## Checking the two standard splits

The earlier allocation reserved the paper border for both methods before
running the optimized solver separately in each charge. On a single
spinful hop of angle 0.23 starting in $|\uparrow,0\rangle$, this rejected
a feasible $\chi=1$ cut. At $\chi=3$ the native density error was 0.221974
instead of 0.098545. The [native allocator](../../../src/pepsy/operators/_symmetric_dmt.py)
now uses the [spin solver's Schur projections](../../../src/pepsy/operators/_dmt_refine.py)
before distributing free rank. The four symmetry choices give the
same errors as the connected SVD at $\chi=1,2,3,4$.

For each resolved sector, let $Q_L,Q_R$ span the constraints, $F=Q_L^\dagger M$,
$G=M Q_R$ and $P=F Q_R$. The minimum protected cost is

$$
{\color{blue}r}=\operatorname{rank}(F)+\operatorname{rank}(G)
-{\color{purple}\operatorname{rank}(P)}.
$$

After subtracting $G P^+ F$, the solver fits the remaining fixed rows
and columns. Only the doubly projected residual contributes free singular
values to the global comparison. With a resolved trace as the only
constraint, the protected cost is one and the residual is the connected
density. The paper split reserves two directions in this case.

In a multidimensional pivot, division by a small singular value can mix
the protected directions. The shared solver now restores the known
projections of the pivot factors before multiplying them. On the third
gate of the plaquette this avoided a relative three-site defect of
$1.52\times10^{-13}$ at $\chi=32$. The guard remains $1.14\times10^{-13}$.
Separately, the difference MPO now uses common sector offsets at both
endpoints even if a contraction removed a charge at just one end.

### Independent checks

The [permanent regressions](../../../tests/test_mpo_fermion_dmt.py)
include lossy four-site comparisons with Pauli DMT and a test of the
one-sided charge removal. Additional CPU checks used the following setup.

- Four sites with alternating occupations, hopping on $(1,2),(0,3),(1,0),
  (2,3),(0,2),(1,3)$ at times 0.32, 0.44, 0.12, 0.49, 0.27, 0.63.
  The spinful case alternates up and down and adds $U=2$ interaction
  gates after hops two and three at sites 0 and 2 for times 0.15 and 0.23.
  Only the middle cut can lose rank. The checks covered sites, chain
  pairs and chain triples with zero cutoff. Physical matrix units give
  the row and column constraints independently of the native tensors.
- In 48 Pauli comparisons and 102 ordinary dense comparisons, all 16
  budget rejections agreed. For the other 134 cases both compression
  errors matched the corresponding dense SVD tail within $10^{-12}$.
  At a tie the retained matrices can differ. The counts include some
  spinless inputs checked in both bases.
- On the 36-gate one-hole 2×2 quench with $U/J=8$ and $Jt=1.2$, ten
  runs checked 1,080 cuts. Each post-gate target matched explicit Fock
  evolution of the preceding approximate density within $3\times10^{-15}$
  in Frobenius norm. Both half-chain marginals survived each cut within
  $1.3\times10^{-14}$. The reported losses agreed with measured losses
  within $3\times10^{-15}$. For the 864 cuts protecting single sites,
  the connected SVD tail at the allocated rank also agreed within
  $3\times10^{-15}$. The two edge-protected runs have additional
  constraints and were excluded from that tail check.
- A complete charge block that already fits can give a smaller error than
  the dense paper construction. On the two-site spinless hop of angle
  0.23 at $\chi=2$, native `protected-svd` keeps the entire neutral
  block and has error 0.313919. The Pauli split keeps the disconnected
  term with error 0.329023. Both retain the requested one-site marginals.

These are local checks of known targets. In the $\chi=6$ plaquette run
the optimized split already loses 0.08618 on the first hopping gate.
The third gate breaks Hermiticity when the cap separates adjoint
directions. The paired policy retains complete groups at the expense
of a possible reduction in rank. No tested policy guarantees positivity.

## Hermiticity and observable protection

The new `paired-optimized` option uses the same protected Schur border.
For free spectra $s_{q,j}$, a discrete optimization chooses sector
prefixes of length $k_q$ to maximize

$$
{\color{blue}\sum_q\sum_{j=1}^{k_q}s_{q,j}^2},\qquad
k_q=k_{-q},\qquad {\color{purple}\sum_q(r_q+k_q)\le\chi}.
$$

The admissible prefixes obey the cutoff and keep a numerical tie within
a sector intact. The objective describes the allocation before refinement.
The sweep then constructs the adjoint by swapping the physical legs,
conjugating and reversing virtual charges. One parity flip per graded
bond accounts for restoring the virtual orientations. A direct-sum
difference measures the full output defect without dense conversion.
This catches asymmetric projections and roundoff even when the ranks
balance. On failure after truncation the solver retries once from the
original target. It widens the within-sector gap test to at least
$\epsilon^{1/4}$ times the largest free score at the cut. This heuristic
reduces sensitivity to near-degenerate subspaces. Both attempts use
the same $\sqrt{\epsilon}$ relative acceptance threshold and rank cap.

On the generated periodic 2×2 Etienne preparation with total U1 charge,
two singular values near 0.00557 differed by $8.04\times10^{-11}$.
Splitting them at $\chi=64$ amplified an adjoint defect below $10^{-14}$
to $1.08\times10^{-9}$. Four gates later the defect reached
$3.06\times10^{-8}$ and failed the check. One retry reduced the maximum
accepted defect over the replay to $2.28\times10^{-9}$. The final
staggered pair sum was $-0.071509$ against $-0.086011$ in exact MPS.
At $\chi=256$ all six pairs agreed within $1.1\times10^{-15}$.

For a retained factorization $X_qY_q$ with $X_q$ isometric, scalar
protection adds a correction $D_q$ to $Y_q$. It preserves protected
maps $L_q,R_q$ by imposing $L_q^\dagger X_qD_q=0$ and $D_qR_q=0$.
For each observable the graded trace environments give a gradient $G_q$.
The projected least-norm system is

$$
\sum_q \langle G_q,{\color{blue}X_qD_q}\rangle_F
= \sum_q\langle G_q,{\color{purple}M_q-X_qY_q}\rangle_F.
$$

The right side includes discarded sectors. A missing direction on the
left can make the fixed-isometry system infeasible. Duplicate equations
are allowed. Powers of two balance the individual virtual channels of
the observable before building environments. The tests include
reciprocal gauges of $10^{260}$ and $10^{-260}$.

At $Jt=1.2$ on 2×2, one-site protection at $\chi=32$ gave a spin error
of 0.00135 and a worst pair error of 0.000831. Adding four edge currents
and four pair transfers as scalar constraints gave 0.00102 and 0.0107,
respectively. The largest per-step observable defect was below $10^{-15}$.
The same scalar constraints failed at $\chi=16$ and the solver raised.
With $\chi=64$, all 65,536 density entries in the site-only replay
matched independent Fock evolution within $10^{-12}$.

### First loss in the 4×4 circuit

The first four hops are $(12,13),(1,2),(14,15),(0,4)$ in the open
one-hole square with site order $4x+y$, $U/J=8$, $Jt=1.2$ and three
symmetric steps. Each hop acts on an opposite-spin pair. At gate four
the cut after site 1 crosses two independent hops. Each of the four
spin modes has Schmidt values $|\cos(0.2)|,|\sin(0.2)|$. The density
contains both ket and bra factors, giving $2^8=256$ nonzero singular
values. Internal hops and fermionic exchange signs leave this spectrum
unchanged. Its tail norm bounds the error of **any** rank-limited MPO
at this cut. This bound concerns one density, not the final spin.

| Gate (one based) | $\chi$ | Unconstrained lower bound | Measured density error |
| --- | ---: | ---: | ---: |
| 1 | 6 | 0.086169 | 0.086180 |
| 4 | 16 | 0.169285 | 0.176373 |
| 4 | 32 | 0.095300 | 0.107388 |
| 4 | 64 | 0.040092 | 0.041857 |
| 4 | 256 | 0 | below $10^{-12}$ |

With site protection over 192 gates, the new split gave $M_s=0.293262$
at $\chi=6$ and $0.309455$ at $\chi=16$ against $0.609219$ in the full
sector. The largest absolute adjoint defects were $7.95\times10^{-12}$
or less and $5.26\times10^{-13}$ or less, respectively. Hermiticity and
accurate single-step marginals do not establish converged dynamics.

## Orbital cuts and drift

For a neutral density, the possible charges of a retained site are the
differences of ket and bra charges. Sum these sets separately on each side
of a crossing region, intersect them, then take the union over crossing
regions. Inversion leaves each difference set invariant. The result
contains every block needed for the marginal at either bond orientation.
Keep the trace and apply explicit observable constraints independently.
For adjacent up and down modes with separate conserved numbers, the
intersection is just zero. Both same-spin hopping directions still
contribute when they are allowed on both sides.

Before this filter, at update 10 of the 4×4 orbital circuit at $\chi=32$
the two blocks of charge $(\pm1,0)$ each had two retained directions.
The unnecessary protected rows selected different subspaces and the
adjoint defect reached $2.78\times10^{-8}$. Replaying the saved target
with the filter gave $2.08\times10^{-14}$. A later sweep could still
amplify accumulated drift. The [bounded correction](../../api/operators/mpo_dmt.md#paired-density-truncation)
keeps the initial acceptance test and checks the full original protected
data again when projecting an accepted candidate. A two-site test injects
a small complex hopping error. With site protection the defect fell from
$3.14\times10^{-10}$ to below $10^{-13}$. With the affected hopping
protected the correction was rejected, as required.

The [adaptive selector](../../api/operators/dmt_protection.md#symmray-observables)
tests each expectation separately. In a four-site lossy regression the
two opposite spin currents cancel in their sum. Protecting them
separately preserves the occupations after the next hop. The test also
checks a nonzero pair transfer on U1, U1U1, Z2 and Z2Z2 blocks.

### Larger caps on the 4×4 square

For spinful sites at $\chi=24$, input order and `paired-optimized`, the
first 64, 128 and 192 logical gates give the following checkpoints.
The full sector has 7 up and 8 down fermions. The density trace stayed
within $10^{-12}$ of one at the final checkpoint.

| $Jt$ | Exact $M_s$ | DMT $M_s$ | Exact $\bar D$ | DMT $\bar D$ |
| ---: | ---: | ---: | ---: | ---: |
| 0.4 | 0.795977 | 0.723850 | 0.019715 | 0.054510 |
| 0.8 | 0.654535 | 0.484885 | 0.027300 | 0.106355 |
| 1.2 | 0.609219 | 0.328700 | 0.016759 | 0.135042 |

Runs at 32 and 48 stopped at gates 45 and 59 because their adjoint
defects exceeded the relative threshold even after retry. At gate 16,
the absolute spin errors at 24, 64 and 128 were 0.000357, 0.000297
and 0.000117. This early improvement cannot establish convergence at
gate 192. These spinful runs set the step to the literal `0.4`. The
smaller-cap table and orbital runs use `1.2/3`. The full-sector spin
changes by about $10^{-15}$, while a lossy rank decision can change
substantially near a tie.

Rerunning the spinful controls with `0.4` at 6 and 16 gave final spin
0.293262 and 0.309224. The 64 and 128 processes were interrupted after
gates 55 and 20 respectively. No full 192-gate result is available
for either cap in this representation.

With two adjacent spin orbitals per site and joint on-site protection,
each logical spinful hop becomes two commuting gates separated by a
compression. With `paired-stabilized` in input order the full 336
updates gave $M_s=0.360329,0.365403,0.382615,0.425981$ at caps
24, 32, 64 and 128. Snake order gave 0.388462 and 0.424858 at 64 and
128. Even at 128 in input order $\bar D=0.101108$, compared with
0.016759 in the full sector. These are large physical errors despite
adjoint defects below $6.2\times10^{-13}$ in every completed run in
this series. The corresponding orbital runs with `paired-optimized`
at 64 and 128 failed the check in both orders.

In the spinful representation at 16, protecting currents and pair
transfer on the immediately following hopping edge preserved all 429
scheduled expectations within $5.56\times10^{-15}$. Final spin was
0.308047. One-step preservation cannot recreate an expectation that
was degraded earlier in the trajectory.

## XY spin control

We compared spin and fermion descriptions of an open chain with three
particles on six sites and gates generated by $(XX+YY)/2$. The two
descriptions use identical ordered nearest-neighbor hops. Dense complex
and real Pauli MPOs serve as controls without explicit number symmetry.

At one cut, fixing both half-density operators fixes $Mb$ and
$a^\dagger M$, where $a,b$ are the two trace directions. Subtract
their shared rank-one term $A$ as above. Row and column elimination
gives $\mathrm{rank}(M)=1+\mathrm{rank}(M-A)$. The connected part has
zero trace on both sides. With this border the best Frobenius error
at an assigned sector rank is its connected SVD tail. Hermiticity
requires the same rank in sectors $q$ and $-q$. This calculation only
concerns a single cut with that border.

For a tied neutral left singular space $U$, define
$J_{ij}=\overline{\mathrm{Tr}(L_i L_j)}$ in the isometric left
operator basis $L_i$. A graded double layer gives $J$ on the virtual
bond. With $T=U^\dagger J\bar U$, Hermitian directions obey
$T\bar v=v$. The real block matrix with rows
$(\Re T,\Im T)$ and $(\Im T,-\Re T)$ has the corresponding
eigenvectors at eigenvalue one. To choose a real subspace reproducibly,
project local matrix elements of the last site and then of the adjacent
pair. Check the resulting adjoint action, both borders, trace and
attained SVD tail before accepting it. If any check fails, the original
whole-group allocation remains available. At equal scores across
charges, the neutral sector gets precedence within a roundoff tolerance
of 512 units in the last place bounded by the spectral tie threshold.
The rank cap and cutoff eligibility are unchanged.

The [four-site test](../../../tests/test_mpo_dmt_xy.py) enumerates every
paired U1 rank allocation for the central cut. Outer cuts fit exactly
for all tested caps. The new selection achieved the constrained minimum
to $10^{-12}$ at every cap from 4 to 16. At 5 the error fell from
0.698717 to 0.668205. Taking an unpaired direction would have reached
0.653765 with an adjoint defect of 0.367984. There is no corresponding
guarantee for later gates, larger protected panels, positivity, or
all charge degeneracies.

On six sites at $\chi=8$, protecting contiguous triples gave spin
−0.159261 against exact −0.159282. The U1 paired result commuted with
total number, yet $\|\rho-P_3\rho P_3\|_F=0.379055$, where $P_3$
projects onto the three-particle sector. Its smallest eigenvalue was
−0.240026. Neutral transfer enforces a block diagonal density. Several
particle-number blocks may have support. Preserving the mean number
and commutation relation does not enforce a single occupied sector.

## Upstream review

**Adopt** the installed Quimb 1.16.0 QR split, right canonicalization and
MPS gate split, Autoray 0.11.0 backend identification and Symmray 0.5.0
block construction, phase synchronization, phase flips and index copies.
Checked the [Quimb changes](https://quimb.readthedocs.io/en/latest/changelog.html),
[Autoray source](https://github.com/jcmgray/autoray),
[Cotengra documentation](https://cotengra.readthedocs.io/en/latest/) and
[changes](https://cotengra.readthedocs.io/en/latest/changelog.html),
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html),
[graded conventions](https://symmray.readthedocs.io/en/latest/fermionic_arrays.html)
and [source](https://github.com/jcmgray/symmray). The documentation landing
page was unavailable through the browser. Tested with Cotengra 0.8.4,
NumPy 2.5.5 and SciPy 1.18.1. No dependency patches or changes.

**Prototype** both density representations on CPU NumPy. **Defer**
accelerator blocks, direct import of arbitrary complex MPOs into the real
representation and performance tuning.
