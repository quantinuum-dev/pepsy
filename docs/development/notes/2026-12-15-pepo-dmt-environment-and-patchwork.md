# Environment-weighted PEPO compression and Patchwork targets

Use a norm environment to score the compression and an exact single-layer map
to enforce the selected RDM. The five bond probes below support using the two
plaquettes around a bond as an initial environment, with the full environment
as the reference on small lattices. Patchwork was more effective as an
independent local readout than as a soft target in a single bond fit.

## The part of SNAP that transfers

SNAP evaluates the cost of snapping a circuit rotation after the remaining
angles respond. Its Hessian Schur complement predicts the compensated cost.
The method verifies each prediction by reoptimizing and checking the global
error. For PEPO compression, the candidate is an active bond rank and the
free variables are the two reduced factors. At fixed one factor, both the
norm residual and the RDM constraints are linear in the other factor.
This gives an exact quadratic subproblem. A joint linearization can screen
candidate ranks or sets of protected regions before the nonlinear fit.
The probes test the factor refits and an actual error budget for the soft
targets. The joint rank and region screen is proposed.
[SNAP, Sec. II B–C](https://arxiv.org/pdf/2612.06657#page=4)

Let $M$ be the exact post-gate pair in the QR/LQ reduced basis and $X=AB$ be
the compressed pair. The open double-layer environment $N$ supplies the norm.
Each single-layer map $F_W$ produces the unnormalized RDM on $W$. For soft
Patchwork targets $\widehat\rho_W$ with unit trace, the tested objective is

$$
\min_{\operatorname{rank}X\le D}
\frac{\|X- {\color{blue}M}\|_{N}^{2}}{\|M\|_{N}^{2}}
+ \frac{\beta}{|\mathcal S|}\sum_{W\in\mathcal S}
\left\|\frac{F_W(X)}{\tau}-{\color{purple}\widehat\rho_W}\right\|_F^2,
\qquad F_R(X)=F_R(M),
\qquad \tau=\operatorname{Tr}F_R(M).
$$

The hard triple $R$ also fixes the trace. $\mathcal S$ contains the other
connected triples holding both active sites. The half-sweep eliminates the
hard linear constraints through their SVD nullspace. The gate target and the
hard maps stay fixed during each fit. Matching both factors at a fixed rank
is nonconvex. A failed candidate has established only that the attempted fit
missed its budget.

## Single-bond tests

The input is the open-boundary $4\times4$ Ising quench with $J=1$, $h=0.7$,
$\Delta t=0.25$, and initial $|+\rangle^{\otimes16}$. At each listed time,
apply one additional ZZ gate at $((1,1),(1,2))$ and cap the active bond at
$D=4$. Every constrained fit protects the same L-shaped triple. All entries
are relative Hilbert–Schmidt errors against the exact additional gate on the
given incoming PEPO, evaluated using the full open environment. Each column
gets four constrained sweeps from the same feasible seed.

| Incoming snapshot | SU weights | Two plaquettes | Calibrated loop correction | Exact environment |
| --- | ---: | ---: | ---: | ---: |
| SU, $t=0.25$ | 0.003482 | 0.003482 | 0.003482 | 0.003482 |
| SU, $t=1$ | 0.15593 | 0.15620 | 0.15429 | 0.15385 |
| SU, $t=2.5$ | 0.08947 | 0.08888 | 0.08155 | 0.07992 |
| SU, $t=5$ | 0.02011 | 0.01819 | 0.02480 | 0.01149 |
| Rotating regional DMT, $t=5$ | 0.04544 | 0.04321 | 0.04313 | 0.04147 |

The exact reduced open environment has $16^4=65{,}536$ entries for the
central bond in these probes. Physical identities stay implicit. The
independent untruncated `gate_simple` check agreed with the reduced
single-layer prediction to $1.25\times10^{-15}$ in the initial lossy probe.

The six-site additive loop correction with the tested SU closure gave
zero target norm after PSD projection in all five probes. Dividing each
cluster term by its own target norm before the additive combination restored
a usable metric. This calibration is a heuristic, and at the plain-SU
$t=5$ snapshot its fit had a larger exact error than the two-plaquette fit.
The two-plaquette fit is the first inexpensive candidate. Its error also
exceeded the SU-weighted fit at $t=1$, so use the larger-environment check to
select or reject the update.
[Pepsy loop environments](../../api/bp.md#centered-six-site-gate-updates)

## What Patchwork contributed

The authors’ Julia code at `76e7478b0185927100c1669420b7f8a27ffb67b3`
replayed the same 20 gate periods. The error is the RMS Frobenius
distance across all 52 connected triples against the exact statevector.
PEPO readouts use trace normalization.

| Readout | $t=1$ | $t=2.5$ | $t=5$ |
| --- | ---: | ---: | ---: |
| PEPO simple update | 0.0731 | 0.3412 | 0.4374 |
| PEPO rotating regional DMT | 0.1191 | 0.2189 | 0.1967 |
| Patchwork, $\ell=4$, $k=3$ | 0.1601 | 0.0950 | 0.0566 |
| Patchwork, $\ell=6$, support truncation | 0.0566 | 0.0790 | 0.0520 |
| Patchwork, $\ell=6$, $k=3$ | 0.0445 | 0.0613 | 0.0461 |

The four- and six-site covers store 15,088 and 766,426 real Pauli coefficients.
The final PEPO stores 6,400 complex tensor entries plus the SU weights.
These counts exclude propagation or contraction workspaces.
[Patchwork Propagation](https://arxiv.org/abs/2612.06180)

The one-bond hybrid tested $\beta=0.01,0.1$. It accepted a candidate only
within a $5\%$ increase over the exact-metric refit’s relative Hilbert–Schmidt
error, with the same four extra sweeps in the refit control. On the protected
$t=5$ checkpoint, the accepted Patchwork target reduced the 52-triple RMS
error from $0.19680$ to $0.19654$, at a compression error of $0.04156$
versus $0.04141$. On the plain-SU $t=5$ checkpoint, the larger soft weight
reduced RMS from $0.43634$ to $0.43192$ and exceeded the compression budget.
The smaller weight stayed within budget with RMS $0.43609$. Exact
statevector targets on the same soft triples produced similarly small
changes, indicating limited leverage from one bond in these probes.

Across 884 triples and times from $t=1$ to $5$, disagreement between the
five- and six-site conditioned covers had Spearman correlation $0.601$
with six-site error. The lowest-disagreement quartile still contained
an error of $0.0713$. Cover agreement can screen patches and requires
calibration against exact data.

## Proposed implementation and acceptance tests

1. Start with SU and QR/LQ, enforce trace and one measured patch, then fit the
   reduced factors with the two-plaquette norm environment. Use exact norm
   checks on the 4×4 oracle. Treat calibrated loop environments as trials
   and compare their fitted pairs in the same reference metric.
2. Screen alternatives by predicted compensated error in the tangent
   space of the RDM constraint. Refit the best candidates and check both
   the regional residual and the actual norm budget. Log the resulting
   rank, accepted compression error, and fallback count.
3. Run Patchwork in parallel for local readouts. Test its optional soft
   targets at multi-bond checkpoint fits, with a trace-preserving hard map,
   a compression budget, and held-out triples. Validate first on the same
   20-period circuit and compare accuracy per unit of measured work.

The current numerical evidence covers all 20 Patchwork periods and five
single-bond PEPO comparisons. A propagated hybrid trajectory and the
compensated rank screen are still open.

## Reproduction

The [Julia driver](../../../examples/pepo_dmt_patchwork_4x4.jl) takes the
authors’ checkout and an output CSV. Run it in the pinned Patchwork
environment. The [Python driver](../../../examples/pepo_dmt_environment_probe.py)
takes that CSV, the final numeric [trajectory checkpoint](../../../examples/pepo_dmt_ising_4x4_trajectory.py),
and a destination JSON. Run from the Pepsy root with `PYTHONPATH=src`.
The Python drivers use the environment specified by the repository.
