# Wider Hubbard densities, 30 December 2026

Using [wider one-body densities](../../api/optimizers/fermionic_ccs.md#wider-one-body-densities)
cut the 16-site local spin RMSE by 52%. The final error across all
observables remained close to 0.0158. Use this option when local
densities matter and check the other observables independently.

## Protocol

Keep the [previous two-site bath and MPS crossover](2026-12-30-ccs-spin-bath.md)
fixed. Use a second signed interval cover of width $W+1$ for the two
occupations per site. For different sites, reconstruct the joint occupation
from the original connected covariance and new means. Keep every bath
doublon and set the diagonal to the new means. Project each hybrid with
fixed doublons, then average layouts. The new readout uses no reference
data. We selected the extra width after exploratory comparisons on the
12-, 16- and 60-site trajectories. Directly using the spin bath means
worsened the maximum local spin error on 16 sites.

Use alternating down and up spins, $J=1$, the mirrored formula,
$\Delta t=0.2$ and positive steps 1–30 on the small chains. The exact
reference uses the full sector of that same circuit. The 12-site runs
use $W=10$, MPS rank 64. The 16-site runs use $W=14$, rank 256.
Both use U1U1, cutoff $10^{-14}$, paired and shifted layouts. The MPS
share rises from zero at $W/2$ to one at $W$.

## Matched hybrid results

Each entry gives the previous result followed by the wider density result.
Spin RMSE pools $n_\uparrow-n_\downarrow$ across sites and times.
Pair RMSE pools distinct mode pairs over all positive reads. The final
[maximum](../../api/optimizers/fermionic_ccs.md#compare-two-readouts)
also includes spin correlations, means and covariances.

| Chain and reference | Local spin RMSE | Pair RMSE | Final maximum |
| --- | ---: | ---: | ---: |
| 16, $U=-2$, exact | 0.001554 → 0.000749 | 0.001441 → 0.001361 | 0.015806 → 0.015799 |
| 12, $U=-2$, exact | 0.041517 → 0.011435 | 0.015075 → 0.006013 | 0.155078 → 0.085434 |
| 12, $U=4$, exact | 0.005178 → 0.002770 | 0.006345 → 0.005996 | 0.172105 → 0.175839 |
| 60, $U=-2$, width 18 | 0.000885 → 0.000352 | 0.002915 → 0.002901 | 0.047609 → 0.046369 |
| 60, $U=-2$, TDVP | 0.013057 → 0.013450 | 0.005002 → 0.005087 | 0.047499 → 0.048500 |

On 16 sites the peak local spin error fell from 0.007038 to 0.003447.
The final local spin error increased from 0.003293 to 0.003420.
The local spin maximum stayed within $10^{-3}$ through $Jt=4.4$
instead of 4.0. The maximum over **all** channels first exceeded
$10^{-3}$ at $Jt=3.2$ in both runs. With wider densities the worst
error over time was 0.024063 at $Jt=5.4$ on the spin correlation
between sites 1 and 14. The final maximum occurred between sites 1
and 15. Indices start at zero. Better one-body estimates alone cannot
resolve this long-range error.

## Additional exact checks

After selecting the method, we tested four 14-site chains with $W=12$.
For the vacancy, replace the spin at site 6 by an empty site. The table
compares density estimates alone to full-sector evolution, with the same
30 positive time samples and no MPS. The wider bath occupations matched
the separate width-13 sector calculation within $2\times10^{-12}$.

| $U$ | Vacancy | Spin RMSE, width 12 | Spin RMSE, width 13 |
| ---: | --- | ---: | ---: |
| −2 | No | 0.006437 | 0.001210 |
| −2 | Yes | 0.005871 | 0.001769 |
| 4 | No | 0.001838 | 0.000997 |
| 4 | Yes | 0.002088 | 0.001001 |

## Why the 60-site references differ

Use 26 steps and one rank-128 paired layout. The [saved width-18
trajectory](2026-12-30-ccs-adaptive.md#saved-60-site-trajectories)
uses the same circuit with scaled FP16 storage in groups of 256.
The rank-2048 TDVP comparison uses continuous time. Both are approximate.
We separately refined the mirrored step while keeping readout times
fixed. At width 15, spin RMSE against TDVP fell from 0.013450 at step
size 0.2 to 0.009845 at 0.05 and rose to 0.009905 at 0.025.
The worst deviation rose from 0.048500 to 0.056782. The time step can
explain part of the difference. These refined runs are separate controls
and supply no inputs to the hybrid.

## Cost and checks

Two sequential, warm, complex128 runs on an RTX A5000 took 23.70 s
and 25.43 s for the original and wider 16-site bath, respectively.
One additional distinct circuit raised the count from 20 to 21.
The largest ket in both was 706,717,440 bytes, excluding scratch
memory. Both repeats matched their saved joint matrices exactly.
For a different filling or width, check the cap and actual ket sizes.

The 16-site public hybrid with `density_width=15` took 221 s end to end.
It matched a separate reconstruction from stored MPS inputs within
$6.3\times10^{-15}$ in every joint entry. Other hybrid comparisons
reused the earlier MPS matrices. Some Quimb SVDs retried with SciPy
`gesvd`. The [upstream review](2026-12-30-ccs-adaptive.md#numerical-environment)
applies to the same numerical environments. **Prototype** this option
inside Pepsy. Existing gate order and backend dispatch remain unchanged.
