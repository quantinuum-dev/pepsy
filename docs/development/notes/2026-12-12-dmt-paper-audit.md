# CPU audit of chain and lattice DMT

The audit compares Pepsy at `372d745` with White et al.'s density-matrix
truncation and Anand et al.'s lattice truncation in the Heisenberg picture.

- White et al. protect the trace and both cut-extended half-chain marginals.
  The default density kernel subtracts the disconnected contribution and
  truncates the free connected block. This gives the contiguous three-site
  guarantee after a chain sweep. [White et al., Section III and Appendix B](https://arxiv.org/pdf/1707.01506#page=6)
- Anand et al. preserve the single-site Pauli operators at the cut boundary
  on both sides, including identity. This covers every connected three-site
  path for nearest-neighbour interactions. Use the raw free block with
  `variant="operator"` for their traceless Heisenberg operators. The existing
  `square_lattice_dmt_regions(..., kind="triples")` covers the same requested
  reduced operators on open squares. At widths 3, 4, 8 and 11 in snake-row-major
  order, Pepsy's peak physical protection counts were 20, 26, 50 and 68,
  matching the paper's frontier formula. At width 11 the plaquette inventory
  used 125 directions and omitted straight triples. These are physical
  string counts before numerical rank compression. [Anand et al., Appendix A](https://arxiv.org/pdf/2610.40776#page=10)
- The `DmtOptimizer` protected initializer is a density MPO seed. Its
  variational objective and fidelity-gated replay have their own accuracy
  criteria. For the paper's Heisenberg operators, use the protected sweep
  or gate replay in operator mode. Pepsy's gate replay and the paper's TDVP
  with Krylov expansion use different time integrators.

## Corrected expectation targets

An MPO evolution step and an independent global reference could cause
`DmtOptimizer` to read implicit density-MPO expectation targets from the
global reference. Hard bounds with implicit references had the same
problem. On a one-site `X` step from $|0\rangle\langle0|$, the protected
seed was $|1\rangle\langle1|$ but the automatic $Z$ penalty was approximately
four. The fit now evaluates both implicit penalties and implicit hard bounds
on the evolved target. The separately supplied global reference still
sets the Hilbert–Schmidt loss. The regression checks both objectives.

## CPU checks against dense targets

For the static check, build a complex Gaussian 64×64 matrix with NumPy
seed 42, add its adjoint, subtract its trace component, and normalize its
Hilbert–Schmidt norm. Compress in operator mode with zero cutoff and
$\chi=24$ on a 3×2 snake-row-major grid. The table gives the largest
absolute Frobenius error of the ten connected-triple reduced operators.

| Precision | Chain DMT | Lattice DMT | Lattice DMT with optimized splits |
| --- | ---: | ---: | ---: |
| complex128 | 0.182355 | $1.60\times10^{-15}$ | $2.26\times10^{-15}$ |
| complex64 | 0.182355 | $5.18\times10^{-7}$ | $1.21\times10^{-6}$ |

At complex128 the lattice Hilbert–Schmidt error was 0.744358 with paper splits
and 0.562608 with optimized splits. Both used the same cap and passed strict
verification. The extra accuracy in the full operator coincided with a
slightly greater error in the protected quantities at complex64.

For replay, start from $Z$ at $(1,0)$ and apply six passes through the seven
open-grid edges, in coordinate order with the positive $x$ edge first.
Use $U=\exp[i(0.3)(XX+YY+ZZ)/4]$, the same chain order, `complex128`,
and $\chi=24$. Both paths passed all 42 reported strict checks and
truncated on 16 updates. The final magnetization overlap drift was below
$7\times10^{-15}$ in both runs. The largest final triple discrepancy
against the untruncated gate sequence, after dividing each partial trace
by the exterior dimension, was 0.0931 for chain DMT and 0.1766 for lattice
DMT in this small fixture. At $\chi=16$, strict lattice replay rejected a
bond with a conservative protected budget of 20.

These checks support the local truncation contract. Finite-time agreement
needs direct references and convergence with respect to rank, time step,
and physical size. The paper also measures spatial symmetry and current
profiles, which can expose errors invisible to total magnetization.
[Anand et al., Figure 1 and Supplemental Material](https://arxiv.org/pdf/2610.40776)

## One-cut optimality

The paper SVD is optimal for its chosen residual, protected spaces, and
retained rank. Pepsy's baseline optimized route also solved
well-conditioned, compatible Schur borders at zero cutoff. Across a
sweep each cut sees a different target, so the fixed-border optimum
provides a per-cut guarantee.

An exact rank calculation extends the compatible-border result. Write the
fixed border as $(A,B,C)$ with free block $X$. Set
$B_0=(I-AA^+)B$, $C_0=C(I-A^+A)$, and $S=CA^+B$. Define $P_C$ and $P_B$
as the orthogonal projectors onto the complements of the column space of
$C_0$ and the row space of $B_0$, respectively. The rank is

$$
\operatorname{rank}\begin{pmatrix}A&B\\C&X\end{pmatrix}
= r_{\min}+\operatorname{rank}\!\left(P_C(X-S)P_B\right),
\qquad
r_{\min}=\operatorname{rank}A+\operatorname{rank}B_0+\operatorname{rank}C_0 .
$$

Eliminating the resolved singular block of $A$ leaves the off-diagonal
pivots $B_0,C_0$. Eliminating those pivots leaves exactly the projected
free block in the formula. In orthonormal coordinates, Frobenius distance
decomposes across projected and complementary blocks. At fixed protected
border, truncate only the projected free block to rank $\chi-r_{\min}$
and retain the other blocks of $X$. The CPU probe verified the rank identity
and the SVD tail error on 51 random complex borders and every feasible cap.

For a deterministic counterexample, take the diagonal $(1,0,0.2,0.5,0.3)$
and add entries $M_{1,2}=0.7$, $M_{2,1}=0.6$ using zero-based indices. Protect
the first two rows and columns. At $\chi=3$ the baseline optimized route
rejects the budget of four. Dropping only the final two diagonal entries
gives the rank-three optimum with squared error 0.34 and an unchanged
border.

## Generalized completion in Pepsy

The optimized route now uses this completion when the corner and
off-diagonal ranks are resolved. It keeps and checks canonical factors
after QR. If a Schur or alternating candidate fails that check, the best
previously verified factors remain available. This guards the feasible
paper seed even when an uncanonical factorization passes the initial
constraint check.

On the audit counterexample, the optimized path returns the rank-three
solution at $\chi=3$ and reports a required budget of three at $\chi=2$.
On 466 feasible one-cut cases across 51 complex borders, the production
result's largest Frobenius error difference from the independent
projected-block SVD was $1.66\times10^{-13}$. The probe used both
canonical sweep directions and caps from the resolved minimum through 11
for 12×12 matrices.

For a same-input timing probe, take a 64×64 complex Gaussian matrix with
seed 63, protect the first eight rows and columns, and set the corner
to four diagonal values $(12,9,8,7)$ followed by zeros. Use zero cutoff,
$\chi=26$, and one BLAS thread. The previous optimized path used eight
alternating sweeps with Frobenius error 44.675. The generalized completion
gave error 44.631 with zero alternating sweeps. The median over seven
calls was 23.9 ms before and 2.64 ms after. This measures one cut with
the paper seed already prepared.

## Lattice convergence benchmark

The [small-grid Heisenberg study](../../../examples/dmt_heisenberg_lattice.py)
compares continuous-time and untruncated Strang references with chain DMT,
lattice DMT, and optimized lattice DMT. It records spin and current
profiles, total spin, operator trace, and fourfold symmetry on odd
squares. `examples/dmt_lattice_fig2.py` also accepts
`--truncation optimized` for the interleaved-chain energy transport check.

The CPU study completed all 24 combinations of 3×2 and 3×3 grids, bond
caps 24 and 32, steps 0.3 and 0.15, and three truncation methods at
$t=0.6$. The strict per-gate checks stayed active. On the 3×3 grid at
$\chi=24$ and $\Delta t=0.15$, the largest spin-profile error against the
uncompressed circuit fell from $3.02\times10^{-4}$ with paper lattice
splits to $5.46\times10^{-5}$ with optimized splits. The largest current
error fell from $4.91\times10^{-4}$ to $8.03\times10^{-5}$. Raising the
optimized cap to 32 reduced those errors to $5.73\times10^{-6}$ and
$1.43\times10^{-5}$.

At this time, the exact 3×3 profile was fourfold symmetric to
$4.16\times10^{-17}$. Halving the timestep reduced the uncompressed
circuit's maximum rotation discrepancy from $1.58\times10^{-3}$ to
$3.94\times10^{-4}$. The exact center correlations were 0.7615 on 3×2
and 0.6962 on 3×3, so the size change is visible even without truncation.
The Figure 2 smoke run completed two steps on 5×2 at $\chi=16$ in
optimized mode, with no reported preservation failures.
At $\chi=64$ on 3×2, all three methods agreed with the same untruncated
circuit to $8.9\times10^{-16}$ for spin and $1.2\times10^{-16}$ for current.
The CPU regression selection passed 200 tests with one CuPy case deselected.

```bash
python examples/dmt_heisenberg_lattice.py --shape 3 2 --shape 3 3 \
    --chis 24 32 --dts .3 .15 --time .6 --output /tmp/dmt-heisenberg-lattice.json
```
