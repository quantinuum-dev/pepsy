# 2026-12-10 — PEPS TDVP stability at fixed rank

The [TFIM fixture](../examples/peps_tdvp_tfim.py) uses an open $4\times4$
PEPS, $D=4$, nominal boundary cap 56, effective column cap 49, and $h=1.5$
after preparation at $h=4$. The two input states are the seeded initial
PEPS and the same PEPS evolved to $t=0.2$ by JAX CUDA with
$\Delta t=0.02$ and ridge $10^{-4}$. For each snapshot, the diagnostic
builds the balanced Torch CPU boundary and force once, then compares cold
CG solves with the same frozen maps, eight balancing passes, and tolerance
$10^{-7}$.

## Velocity and solve diagnostics

The physical-error column measures the relative error of the projected
velocity against Schrödinger evolution at the same normalized full PEPS.
The norm rate is $\operatorname{Re}\langle\psi|\dot\psi\rangle/
\langle\psi|\psi\rangle$, with $\dot\psi=J_A B^{\mathrm{vec}}$ on the full PEPS.

| Time | Ridge | CG iterations | Physical velocity error | Full PEPS log-norm rate |
| ---: | ---: | ---: | ---: | ---: |
| 0.00 | $10^{-3}$ | 152 | 6.51% | $-0.455$ |
| 0.00 | $10^{-4}$ | 383 | 5.66% | $-0.844$ |
| 0.00 | $10^{-5}$ | 1,027 | 8.60% | $-1.313$ |
| 0.20 | $10^{-3}$ | 151 | 6.65% | $-9.030$ |
| 0.20 | $10^{-4}$ | 391 | 5.78% | $-9.813$ |

Ridge $10^{-5}$ reached the 1,000-iteration limit at both snapshots.
Rerunning the initial solve with a 2,500-iteration budget reached a shifted
residual of $7.24\times10^{-8}$. The unshifted residual decreased from
$5.01\times10^{-4}$ at ridge $10^{-4}$ to $7.36\times10^{-5}$, while the
physical velocity error rose from $5.66\%$ to $8.60\%$. Ridge $10^{-6}$
also reached the 1,000-iteration limit at both snapshots.

A horizontal virtual-bond gauge probe had full projected tangent norm
below $6\times10^{-16}$ at both snapshots. Its compressed metric norm
$\sqrt{U^\dagger S U}$ grew from $6.15\times10^{-4}$ at $t=0$ to
$9.90\times10^{-3}$ at $t=0.20$. A vertical probe across the two boundary
halves had compressed metric norm below $4\times10^{-17}$ at both
snapshots. The frozen truncation can lift gauge null directions, and the
effect depends on the bond.

At $t=0$, four unit-norm complex probes matched $2\operatorname{Re}(U^\dagger g)$
to the fixed-map energy difference with maximum absolute error
$1.22\times10^{-10}$ using central differences at step $10^{-4}$. The metric
quadratic forms of those probes were positive, between $0.0160$ and $0.0281$,
with maximum Hermitian defect $1.80\times10^{-17}$ across four probe pairs.

A scalar site-trace preconditioner estimated from two probes per site
increased the initial solve from 383 to 807 CG iterations at the same
diagonal shift. Setup took 0.58 s and CG took 14.70 s versus 7.10 s with
the unit preconditioner in that run. The relative difference between the
two projected physical velocities was $2.66\times10^{-6}$. This probe
uses one scalar per site.

## Gauge-projected solve

At $t=0$, a dense SVD of the 384 virtual-bond gauge generators in balanced
coordinates retained 375 independent directions at a relative singular-value
cutoff of $10^{-12}$. Those directions accounted for $52.4\%$ of the
compressed right-hand side norm. We applied the complementary projector to
both $S$ and $g$ and kept the same ridge $10^{-4}$, actual shift, and
$10^{-7}$ residual tolerance for a cold-start comparison.

| Solve | CG iterations | CG time | Physical velocity error | Full PEPS log-norm rate |
| --- | ---: | ---: | ---: | ---: |
| Ordinary CG | 386 | 5.47 s | 5.66% | $-0.844$ |
| Gauge-projected CG | 346 | 8.28 s | 5.93% | $-0.375$ |

Building the basis took 0.19 s. The projection reduced the norm rate in
this fit and increased both physical velocity error and total solve time.
Gauge projection needs a different implementation or a better compressed
metric before it is a viable default.

These measurements cover two snapshots. The CG comparisons use cold starts,
and the trajectory driver can use warm starts. The strong instantaneous
norm rate motivates a separate test of amplitude control on accepted steps.
The earlier cap-56 trajectory retained $3.49\times10^{-5}$ of its initial
raw norm at $t=1.2$. At cap 32, halving the time step increased fidelity
at $t=0.4$ by $5.51\times10^{-4}$. [Trajectory study](2026-12-10-peps-tdvp-tfim-refinement.md).

The [implementation sequence](../docs/development/plans/peps_tdvp.md#implementation-sequence)
records the proposed diagnostics, gauge projection, block preconditioning,
and integration controls.
