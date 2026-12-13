# Variational DMT with independent RDM bounds

The fit minimizes the global squared Hilbert–Schmidt error plus optional
squared MPO expectation errors. The existing constrained solver uses an
independent inequality for each protected RDM and retains its best
feasible iterate. The standalone operator API preserves the physical
input trace and rechecks each returned RDM in matrix-unit coordinates.

In the two-site CPU probe, use input
$\rho=1.5\lvert00\rangle\langle00\rvert+\lvert11\rangle\langle11\rvert$,
bond cap 1, both one-site RDMs, and Frobenius tolerance 0.2. Give $ZZ$
weight 3 and a fixed expectation of 1.6 in input-trace units. Joint
refinement reduced the global distance from 1.20000 to 1.14512 and the
expectation error from 1.50000 to 1.35515. Both local errors were
0.19968. A separate dense check covers the implicit input expectation,
and a fixture with RDM errors 0 and 0.08 distinguishes the per-patch
bound of 0.05 from a mean squared error of 0.04.

A CPU smoke test used a coherent GHZ density MPO on the 4×4 torus with
the rank-two dephased state as an explicit feasible seed. At bond cap 2,
all 16 periodic plaquettes had errors at most $2.20\times10^{-15}$.
The global Hilbert–Schmidt distance was $1/\sqrt{2}$ and the
$X^{\otimes16}$ expectation error was one. This fixture isolates the
global coherence loss while the local marginals agree.

The probes used four CPU threads with Torch 2.14.1 complex128,
SciPy 1.17.1, Quimb 1.15.0, Autoray 0.8.4, Cotengra
0.8.5.dev2+g6d7f7578b, Cotengrust 0.2.1 and Symmray
0.5.1.dev5+g2105c828f. The implementation reuses the existing
`trust-constr` refinement and Hermitian MPO coordinates.

[Variational compression API](../../api/optimizers/dmt.md#variational-density-mpo-compression)
