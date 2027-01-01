# Adaptive protection and local BP on Ising PEPOs

[Adaptive protection](../../api/optimizers/pepo.md#adaptive-protection)
stabilized the four-step, $\chi=4$ trajectory. On the 4×4 square
at $\alpha=0.4$, weighted BP still had lower pair error in three of
the four comparisons. At $\chi=8$ and eight steps adaptive BP improved
both pair and trace errors.

## Failure and decision rule

In a fixed-border matrix with an invertible four-dimensional pivot $P$,
a rank-four completion has no free directions. Block elimination gives

$$
{\color{purple}A}=
\begin{pmatrix}P&B\\C&{\color{blue}CP^{-1}B}\end{pmatrix}.
$$

In the [strict run](2026-12-30-pepo-weighted.md#small-bond-cap), the
condition number of the pivot in orthonormal readout coordinates was
809 at zero-based gate 135. The local error was 16.3 times the weighted
SVD error at the same cap. The norm ratio was only 1.027. At gate 144
the condition number was about 49,284 and the norm ratio reached 853.
The largest frozen constraint defect remained below $6.1\times10^{-12}$.

Adaptive replay checks both ratios on the actual candidate. The
projected solve can keep the whole pair by dropping one border and
avoiding the pivot inverse. The next choices keep only the two identity
rows, then allow unconstrained weighted SVD. Protection is reconsidered
on every gate. The solver never adds a diagonal shift to a fixed pivot.
The [synthetic regression](../../../tests/test_pepo_protected.py)
forces a completion entry of 10 from a pivot of 0.001 and couplings
of 0.1. The projected candidate preserves the pair without norm growth.

## Reproduction

Run the [comparison](../../../examples/pepo_protected_ising_4x4.py)
from the repository root with an activated environment.

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python examples/pepo_protected_ising_4x4.py --chi 4 --steps 4 \
    --alpha .4 --iterations 20 --protection adaptive --bp-schedule local
```

The [original schedule and density metric](2026-12-30-pepo-weighted.md#reproduction)
are unchanged. RMS uses all 24 nearest-neighbor trace-normalized pair
densities against the exact statevector. Trace error is the maximum
absolute difference from one before normalization. The adaptive error
and norm ratio limits were 1.25 and 1.05. All BP solves at $\alpha=0.4$
met tolerance $10^{-8}$ with 20 iterations.

| $\chi$ | Steps | Weighted RMS | Adaptive RMS | Weighted trace error | Adaptive trace error | Pair / projected pair / trace / none |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 4 | 0.049473 | 0.050948 | 0.087630 | 0.089235 | 32 / 20 / 44 / 0 |
| 4 | 8 | 0.119817 | 0.133419 | 0.081994 | 0.100461 | 35 / 58 / 99 / 0 |
| 8 | 4 | 0.008304 | 0.008887 | 0.017619 | 0.014886 | 91 / 5 / 0 / 0 |
| 8 | 8 | 0.058885 | 0.057449 | 0.156640 | 0.089604 | 168 / 21 / 3 / 0 |

At $\chi=4$ and four steps strict pair BP gave RMS 15.45 and trace
error $3.30\times10^{10}$. Adaptive BP had maximum norm ratio 1.000067.
The RMS for SU with adaptive protection was 0.050587. Ordinary SU
produced nonfinite data after eight steps at this cap.

Tightening `--max-weighted-error-ratio` to 1.05 gave eight-step adaptive
BP RMS 0.121419 at $\chi=4$ and 0.061285 at $\chi=8$. The improvement
at the smaller cap did not transfer to the larger one.

## Weight sweep

The following RMS errors use adaptive BP. Repeat the command with
`--by-entropy` and the indicated weight, cap and step count. At weight
0.5 use `--iterations 60` for eight steps. With 20 iterations, 3 of 192
norm solves missed tolerance at $\chi=4$ and one at $\chi=8$. All met
tolerance on the longer budget. The weighted control missed 2 and 28
solves respectively at 20 iterations and converged with 60.

| $\chi$ | Steps | $\alpha=0.25$ | $\alpha=0.4$ | $\alpha=0.5$ |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 4 | 0.052440 | 0.050948 | 0.053328 |
| 4 | 8 | 0.111196 | 0.133419 | 0.112580 |
| 8 | 4 | 0.013150 | 0.008887 | 0.010570 |
| 8 | 8 | 0.104521 | 0.057449 | 0.051749 |

At eight steps, $\chi=8$ and $\alpha=0.5$, weighted BP gave RMS
0.049031 and trace error 0.111139. Adaptive BP gave trace error
0.033002. The preferred weight depends on the observable and time.

### Entanglement of a pair with the remaining lattice

`--by-entropy` groups bonds by the exact pair entropy
$S_2=-\log_2\operatorname{Tr}(\rho_{\rm pair}^2)$ rounded to nine
decimals. The reference state is pure. The table gives the weight
with lowest adaptive BP RMS in each group after eight steps, from
the same three weights at 60 iterations.

| $S_2$ in bits | Bonds | Best weight at $\chi=4$ | Best weight at $\chi=8$ |
| ---: | ---: | ---: | ---: |
| 1.70009 | 8 | 0.5 | 0.4 |
| 1.72220 | 8 | 0.5 | 0.5 |
| 1.78014 | 4 | 0.4 | 0.5 |
| 1.81627 | 4 | 0.25 | 0.5 |

Geometry and entropy vary together here. Each trajectory uses a single
weight throughout. These measurements do not validate an online rule
for changing the weight on an individual gate.

## Local scheduling

Set `--bp-schedule global` for the control. Elapsed times are single CPU
runs of `opt.run()` in seconds, excluding reference evolution and
readout. Counts include the final global verification. Both schedules
used identical gate order, weight 0.4 and 20 iterations.

| Lattice, cap, steps | Method | Global seconds | Local seconds | Global norm checks | Local norm checks |
| --- | --- | ---: | ---: | ---: | ---: |
| 4×4, 8, 8 | Weighted BP | 15.05 | 12.49 | 97,200 | 77,018 |
| 4×4, 8, 8 | Adaptive BP | 16.17 | 13.37 | 90,768 | 73,242 |
| 6×6, 4, 2 | Weighted BP | 12.65 | 8.30 | 123,120 | 79,112 |
| 6×6, 4, 2 | Adaptive BP | 14.00 | 9.54 | 123,720 | 79,488 |

Use `--size 6 --chi 4 --steps 2` for the 60-bond test. The commuting
ZZ layer expands a pair's backward light cone by at most one edge
per step. The benchmark evolves each induced subgraph exactly, with
at most 18 qubits for two steps. A 3×4 test checks this construction
against a full statevector. On 6×6, weighted BP gave RMS 0.005546 and
trace error 0.013382. Adaptive BP gave RMS 0.005367 and trace error
0.014890. Both schedules agreed in RMS to within $10^{-11}$ and all
solves converged. Local scheduling still builds Quimb's contraction
expressions for the full network after each change.

## Environment

The [CPU environments and upstream references](2026-12-30-pepo-weighted.md#environment-and-compatibility)
apply here. Measurements used Quimb 1.16.0. Focused tests also used
1.15.0. **Adopt** Quimb's D1BP and D2BP iteration and outgoing D2BP
message scheduling. **Compatibility shim** for D1BP source scheduling
uses the available sweep queue or the earlier tensor queue and falls
back to global solves when unavailable. **Defer** automatic weight
selection and loop-corrected environments. Frozen constraints and local
error bounds do not guarantee physical positivity or global accuracy.
