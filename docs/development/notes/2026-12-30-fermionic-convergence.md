# Long-time Hubbard checks, 2026-12-30

For this mirrored quench the eight-site MPS reaches the exact limit.
At 16 sites, averaging two block layouts at $\chi=512$ lowers the
distinct-pair error to **0.00876**. At 60 sites the MPS results still
vary strongly with rank. The width-18 sector runs below use scaled
storage on a single RTX A5000. The separate
[Appendix D check](2026-12-30-hubbard-perimeters.md) concerns a 6×6
square with a vacancy.

## Protocol

Use alternating down and up spins, $U/J=-2$, open ends and 30 steps of
$J\Delta t=0.2$. Pair errors use each distinct pair of physical modes
once. Spin means staggered spin per site with the initial signs.
The [earlier study](2026-12-30-fermionic-mps.md) gives the error formula,
full-sector controls and public reference. Keep these comparisons separate.

- At 8 and 16 sites the reference evolves the **same circuit** in the full
  fixed-number sector in double precision.
- At 60 sites the [public reference](https://github.com/quantum-advantage-tracker/quantum-advantage-tracker.github.io/issues/231)
  is continuous-time TDVP with $\chi=2048$. Differences include circuit
  and reference errors. Its last sample is at $Jt=5.8$.

## MPS rank and layout

The [rank sweep](../../api/optimizers/fermionic_blocks.md#check-bond-convergence)
uses fresh U1U1 runs. For eight sites in pairs and zero cutoff, sample
every fifth step. The pair RMS changes at $Jt=6$ for requested ranks
16, 64, 128, 256, 320 and 384 were 0.029156, 0.014735, 0.010486, 0 and 0.
The actual peak rank saturated at 256, the dimension of a four-site half.
The last trajectory agreed with the full sector to $4.28\times10^{-15}$
in every joint entry at the six samples.

On 16 sites use `cutoff=1e-14`. Layout A groups $(0,1),(2,3),\ldots$.
Layout B starts and ends with a singleton and shifts the intervening
pairs by one site. The mixture averages their raw moments with equal
weights. It costs two simulations. All errors are RMSEs. The full
window is steps 1–30, late is steps 25–30 and final is step 30.

| χ | A pairs | B pairs | Mixed pairs | A late | Mixed late | A final | Mixed final |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0.042891 | 0.057340 | 0.038240 | 0.043791 | 0.044119 | 0.041018 | 0.041143 |
| 64 | 0.034759 | 0.030626 | 0.024242 | 0.044164 | 0.035069 | 0.040775 | 0.033827 |
| 128 | 0.022877 | 0.027307 | 0.018565 | 0.034851 | 0.032045 | 0.033472 | 0.028746 |
| 256 | 0.015610 | 0.022161 | 0.013550 | 0.029729 | 0.023753 | 0.033179 | 0.020918 |
| 512 | 0.013507 | 0.013577 | 0.008759 | 0.028379 | 0.015768 | 0.036778 | 0.019470 |

At $\chi=512$, layout A and the mixture give staggered spin RMSEs
0.01930 and 0.01348. At $\chi=256$ the corresponding errors are
0.01633 and 0.02188. Averaging can hurt individual observables.
The final pair RMS difference between layouts at 512 is 0.04741.
Even the mixture changes by 0.01076 RMS at the final step from 256
to 512. Neither passes a $10^{-3}$ stability test. Some SVDs triggered
Quimb's fallback to the SciPy `gesvd` driver.

On 60 sites sample steps 26 and 30. The TDVP staggered spin at 5.2
is −0.056379. The rightmost column compares layout A with its preceding
rank at time 6. There is no TDVP datum there.

| χ | A spin at 5.2 | A spin at 6 | A pair RMSE at 5.2 | Mixed pair RMSE at 5.2 | A pair change at 6 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | −0.094258 | −0.014930 | 0.030298 | 0.028851 | — |
| 64 | 0.093433 | 0.073458 | 0.058451 | 0.056034 | 0.036901 |
| 128 | 0.113981 | 0.077516 | 0.066233 | 0.065820 | 0.011373 |
| 256 | 0.091760 | −0.050918 | 0.059680 | — | 0.052752 |

We tested the shifted 60-site layout through 128. Use the
[example sweep](../../api/optimizers/fermionic_blocks.md#check-bond-convergence)
with `read_steps=range(31)`, `lower_chis=[16, 64, 128, 256]` and
`chi=512` for the 16-site comparison. For individual layout errors
run each partition separately against the
[full-sector archive](2026-12-30-fermionic-mps.md#reproduction).

## Constrained overlap moments

For valid occupations $n$, project the raw covariance $C$ onto the
following intersection. Columns of $S$ select up and down modes,
$P=nn^\mathsf{T}$ and $J=X+P$.

$$
\min_X {\color{blue}\|X-C\|_F^2},\qquad
{\color{purple}X\succeq0,\quad XS=0},\qquad
J_{ii}=n_i,\quad
\max(0,n_i+n_j-1)\le J_{ij}\le\min(n_i,n_j).
$$

The [implementation](../../../src/pepsy/optimizers/ccs/_fermion_covariance.py)
uses Dykstra's residuals for the cone and the elementwise bounds.
For the cone, remove the two total-number directions, then project the
spectrum onto the nonnegative half-line. Deterministic modes have
zero covariance. See [Higham's discussion of nearest correlation matrices](https://nhigham.com/2013/02/13/the-nearest-correlation-matrix/)
for the related fixed-diagonal problem. The [API](../../api/optimizers/fermionic_ccs.md#constrain-the-overlap-covariance)
leaves raw results accessible and rejects invalid means. Width 8 on
16 sites first failed the mean bounds at step 25.

At 16 sites, raw and corrected pair RMSEs were 0.035948 and 0.035804
at width 10, 0.009035 and 0.009023 at width 12, and 0.004697 and
0.004693 at width 14. These changes are small relative to the effect
of increasing the width.

## Width 18 and the TDVP comparison

The [Table III scoring window](https://arxiv.org/pdf/2612.29058#page=20)
uses steps 1–26. The widths above 14 and projected columns are our
extensions. All 7,140 distinct mode pairs enter the two pair RMSEs.
$D$ denotes the spatial mean doublon probability. Each entry shows
**raw → projected**. Widths 14 and 16 use the earlier double-precision
trajectories. At width 18 the number after the slash counts complex
amplitudes sharing a scale.

| Width and storage | Joint RMSE | Covariance RMSE | $D$ RMSE |
| --- | ---: | ---: | ---: |
| 14 native | 0.006821 → 0.006651 | 0.004957 → 0.004722 | 0.003234 → 0.003525 |
| 16 native | 0.006294 → 0.006207 | 0.004103 → 0.003968 | 0.005558 → 0.006038 |
| 18 scaled FP16 / 32 | 0.005733 → 0.005688 | 0.003161 → 0.003079 | 0.006456 → 0.006823 |
| 18 scaled FP16 / 256 | 0.005729 → 0.005684 | 0.003161 → 0.003078 | 0.006457 → 0.006824 |
| 18 INT12 / 32 | 0.005726 → 0.005681 | 0.003161 → 0.003078 | 0.006460 → 0.006826 |
| 18 INT12 / 256 | 0.005733 → 0.005688 | 0.003160 → 0.003077 | 0.006460 → 0.006826 |

Projection helped the two pair metrics and hurt mean doublon accuracy.
It leaves spin densities unchanged. Over 31 samples including the input,
the most negative raw eigenvalues were −0.17712 and −0.14562 for widths
14 and 16 and between −0.09472 and −0.09468 at width 18. INT12 / 256
also produced a raw pair probability of $-4.27\times10^{-6}$.
Across all six projected trajectories, the minimum eigenvalue stayed
above $-3\times10^{-13}$ and the absolute spin-number variances stayed
below $8\times10^{-12}$. Every width-18 projection took at most ten
iterations. These consistency checks do not certify a physical global
state or bound its error.

## Quantization and memory

Each width-18 run combined 43 intervals of 18 sites and subtracted
42 interior intervals of 17 sites. Spin exchange reduced the plan to
two distinct circuits. A separate sum of saved scaled FP16 / 256
intervals reproduced the public solver within $1.4\times10^{-14}$
on all joint entries. Ket sizes below include scales. They exclude
temporary buffers, basis tables and the CuPy pool. Each time is one
shared-device run with all 31 readouts, including setup and any runtime
compilation, excluding projection and file I/O.

| Format | Width-18 ket, decimal GB | Width-18 seconds | Width-16 pair RMSE vs double | Width-16 max entry error |
| --- | ---: | ---: | ---: | ---: |
| Scaled FP16 / 32 | 9.751 | 219.1 | 1.335e-5 | 1.171e-4 |
| Scaled FP16 / 256 | 9.493 | 151.9 | 1.567e-5 | 1.357e-4 |
| INT12 / 32 | 7.387 | 236.6 | 4.497e-5 | 2.120e-4 |
| INT12 / 256 | 7.129 | 156.1 | 1.136e-4 | 6.978e-4 |

The storage comparison uses the same overlapping estimator at the same
width, over steps 1–30. Maximum entry errors include the diagonal.
See the [packing and rounding choices](2026-12-30-packed-sectors.md).
We did not benchmark CPU throughput at width 18 or reproduce the full
square fixed-parent study.

### Width-18 control without quantization

We also ran a separate uncompressed complex64 control. The 18.91 GB
ket fits on this device only with additional care over workspace. A
benchmark harness reused the native CUDA hopping kernel and overlap
placement code, applied uniform interaction phases in place using
determinant masks, and accumulated normalized double-precision moments
in 128-row slabs. This was a separate validation harness. The standard
native solver can allocate full phase and probability matrices.
At width 16 the harness agreed with double precision within
$1.12\times10^{-7}$ per entry. At width 18 the unnormalized ket norm
squared reached 1.00002234 at step 30.

| Format | Width-18 pair RMSE vs complex64 | Maximum absolute entry change |
| --- | ---: | ---: |
| Scaled FP16 / 32 | 1.627e-5 | 1.043e-4 |
| Scaled FP16 / 256 | 1.196e-5 | 7.901e-5 |
| INT12 / 32 | 7.640e-5 | 4.767e-4 |
| INT12 / 256 | 6.780e-5 | 4.908e-4 |

The uncompressed control had a raw minimum eigenvalue of −0.094724
and a pair RMSE of 0.005730 against TDVP through 5.2. The negative
eigenvalue persists without quantization. At 256 amplitudes per scale,
INT12 saved 24.9% of the scaled FP16 ket size and introduced about
5.7 times the pair RMS change relative to the same control. The
similar TDVP errors therefore hide a measurable storage difference.

To reproduce the packed runs, use the
[width-18 command](../../api/optimizers/fermionic_ccs.md#device-and-precision)
for each storage and scale block. Choose a distinct output name for
each. Score all archives together with `--include-raw`.
