# 2026-12-10 — Circuit-gate TDVP and site velocity sweeps

The [TDVP plan](../docs/development/plans/peps_tdvp.md#unitary-circuit-replay)
now specifies unitary circuit replay with a piecewise gate generator. The
experiments reused the [XXZ prototype](../examples/peps_tdvp_xxz.py) on
`develop` at baseline `d1a7a2b`. This session adds plan and validation notes.

## Frozen velocity system

For an OBC $4\times4$ PEPS with $D=4$ and $\chi_{\rm boundary}=16$, use the
same Heisenberg-prepared initial state and a local vertical exchange gate
$U=\exp(-0.35i\,\mathbf S_i\cdot\mathbf S_j)$ on sites $(1,1)$ and $(2,1)$.
JAX supplied the metric action and gate force while the PEPS and compression
maps were fixed. For this diagnostic only, the complete 3,200-parameter
Hermitian metric was assembled to compare solvers. Its relative Hermiticity
defect was $4.23\times10^{-15}$.

| Symmetric site passes | Relative shifted residual | Relative projected velocity error vs. global JAX CG |
| ---: | ---: | ---: |
| 1 | $1.95\times10^{-2}$ | $3.30\times10^{-2}$ |
| 20 | $7.23\times10^{-3}$ | $7.76\times10^{-3}$ |
| 100 | $1.74\times10^{-3}$ | $8.13\times10^{-4}$ |
| 300 | $3.95\times10^{-4}$ | $2.79\times10^{-4}$ |

CG on the diagnostic metric took 161 iterations with relative tolerance
$10^{-7}$. A symmetric site pass used as a preconditioner reduced that to 81
iterations. The corresponding physical velocity agreed with the matrix-free
JAX result to $1.40\times10^{-7}$. These are iteration counts for one frozen
problem. A production velocity sweep still needs a cost comparison using
cached contractions and local norm blocks.

## Complete gate

Eight explicit-midpoint steps with the existing global matrix-free JAX
solver applied the complete exchange gate. The maximum shifted residual was
$9.54\times10^{-8}$. The endpoint infidelity against applying the exact
$4\times4$ gate matrix to the dense 16-spin state was $3.09\times10^{-5}$.
The infidelity for keeping the input state was $3.02\times10^{-2}$. Direct
partial-gate checks of the sweep-preconditioned velocity used Euler steps at
$\Delta s=0.04$ and $0.02$ and gave infidelities $1.95\times10^{-7}$ and
$3.11\times10^{-8}$.
