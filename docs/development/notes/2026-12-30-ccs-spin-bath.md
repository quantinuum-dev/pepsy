# A mobile spin bath for Hubbard intervals, 30 December 2026

The [spin bath](../../api/optimizers/fermionic_ccs.md#mobile-spin-bath)
reduced the largest final error on 16 sites from 0.044526 to **0.015806**
at fixed MPS rank and crossover. It missed the $10^{-3}$ target. This
is an experimental Pepsy extension. The published overlap and fixed-parent
reproductions use the original estimators.

## Construction

For each additional site, one spin species can hop across the core boundary.
The other supplies a static exterior density equal to its global filling.
The exact sector solver keeps the original site order, hopping angles,
phases and mirrored layer parity. It conserves each mobile population.
There is no exact full-chain replacement.

Let $C_0$ be the ordinary width-$W$ overlap covariance. For $h>0$ use
width $W+h$ intervals and their signed intersections. Within each interval
use another signed width-$W$ cover for the shorter spin leg. Accumulate
only mobile mode pairs with the product of both signs. Write $C_{h,s}$
for the result with spin $s$ mobile on the longer leg. Use

$$
C_{\rm bath}=\frac{1}{H+1}\left(
{\color{blue} C_0}+
\frac12\sum_{h=1}^{H}{\color{green}(C_{h,\uparrow}+C_{h,\downarrow})}
\right).
$$

Keep the original overlap means, impose the Bernoulli diagonal and
rebuild the joint matrix. Raw pair bounds and number variances can fail.
For the hybrid, ramp the MPS share of covariance linearly from zero at
$\lfloor W/2\rfloor$ to one at $W$. Project with fixed doublons,
then average the joint moments of the two layouts when available.
The ramp and depth averaging were selected after exploratory comparison
on these 16- and 60-site data. A single depth without averaging could
worsen the 60-site spin correlations. The estimator takes no reference
moments as input.

## Exact circuit checks

Use $J=1$, $U=-2$, $\Delta t=0.2$, alternating down and up spins,
open ends and the mirrored schedule. Compare 30 positive steps with
fresh complex128 full-sector evolution of the same circuit. The
[maximum](../../api/optimizers/fermionic_ccs.md#compare-two-readouts)
covers occupations, joint occupations, covariance, local spin and spin
correlations. Pair RMSE pools all 496 unordered distinct mode pairs
over the entire trajectory. The MPS uses paired and one-site-shifted
layouts, U1U1, rank 256 and cutoff $10^{-14}$.

| 16 sites | Final maximum | Peak maximum | Pair RMSE |
| --- | ---: | ---: | ---: |
| Width 14 | 0.071505 | 0.079166 | 0.004697 |
| Width 14 and bath through depth 2 | 0.046611 | 0.051645 | 0.002728 |
| Width 14 and hard switch at 7 | 0.045744 | 0.053839 | 0.002031 |
| Width 14 and ramp | 0.044526 | 0.053299 | 0.002131 |
| Width 14, bath through depth 1 and ramp | 0.016184 | 0.023074 | 0.001593 |
| Width 14, bath through depth 2 and ramp | **0.015806** | 0.024059 | 0.001441 |
| Width 15 and ramp | 0.045050 | 0.045050 | **0.001313** |

The two-site bath hybrid passed through $Jt=3.0$ and first failed at
$Jt=3.2$, the same crossing as the ramp alone. The peak was a spin
correlation at sites 1 and 14 at $Jt=5.4$ using zero-based indices.
The final maximum occurred at sites 0 and 14. Even perfect off-site
covariances would leave a final local spin error of 0.003293 with
these overlap means. The [earlier adaptive run](2026-12-30-ccs-adaptive.md)
gave 0.037166 at the final step with a different switching rule.

Additional 12-site checks used width 10, rank 64, the same two layouts
and 30 steps. The final maximum changed from 0.191566 to 0.155078
at $U=-2$ and from 0.336526 to 0.172105 at $U=4$ when adding the
two-site bath to the ramp. Width 11 with a ramp gave 0.108630 and
0.214659 respectively. Its pair RMSE was lower in both cases.

## 60-site comparison

Use the first 26 positive steps, a single paired rank-128 MPS and the
[Table III data](../../api/optimizers/fermionic_ccs.md#score-a-60-site-quench).
The rank-2048 TDVP trajectory approximates continuous-time dynamics.
These differences include circuit discretization and reference errors.

| Estimate | Pair RMSE | Covariance RMSE | Local doublon RMSE |
| --- | ---: | ---: | ---: |
| Width 14 | 0.006821 | 0.004957 | **0.004863** |
| Width 14 and bath through depth 2 | 0.005300 | 0.002462 | 0.006346 |
| Width 14 and ramp | 0.005135 | 0.002089 | **0.004863** |
| Width 14, bath through depth 2 and ramp | **0.005002** | **0.001723** | 0.006346 |
| Width 16 and ramp | 0.005124 | 0.001859 | 0.007080 |

For raw width 14, the sum of squared covariance differences at site
separations 12 and 13 fell from 3.55815 to 0.46433 with the bath.
Their share of the total fell from 78.0% to 41.3%. Both width-14 ramp
runs had the same maximum of 0.047499, set by the local spin density.
Doublon accuracy regressed. Check each observable before choosing a bath.

## Cost and verification

Single-run sector times on an RTX A5000 used CuPy complex128 with a
warm device. They exclude MPS evolution, projection and file output.
Ket sizes exclude scratch arrays and allocator caches. On 16 sites,
the width-14 solve took 0.76 s with 188 MB. The one-site bath took
7.00 s with 353 MB and the two-site bath 23.48 s with 707 MB.
Width 15 took 2.48 s with 663 MB. A full sector took 7.86 s with
2,650 MB. The public two-layout hybrid took 219 s end to end with the
two-site bath, including the CPU MPS sweeps and projection. For this size,
use the full sector when it fits. At 60 sites
the width-14 two-site bath took 20.82 s for 26 steps. It reused 20
distinct solves including the ordinary cover. Nonuniform models may
lose translation reuse.

The two-site setting for the [hybrid API](../../api/optimizers/fermionic_blocks.md#gradual-mps-crossover)
uses `bath_sites=2, mps_from=8, mps_until=14` and
`max_sector_size=2**26` on the core. Choose the shifted layout via
`alternate_blocks` on 16 sites. The exact 16-site control needs a cap
of at least 165,636,900 amplitudes. The CPU MPS used NumPy complex128
with single-threaded BLAS. Some Quimb decompositions retried with
SciPy `gesvd`. The [upstream review](2026-12-30-ccs-adaptive.md)
applies to these unchanged dependencies. **Prototype** the bath entirely
within Pepsy. The existing native and packed solver defaults remain intact.

An independent dense Fock-space test checks the signed covers, exterior
phase and mobile readout with unequal fillings. CPU and CUDA tests cover
both precisions and preflight rejection. All eight repeated bath runs
gave identical joint matrices. The new full-sector 16-site trajectory
matched the earlier reference within $4\times10^{-15}$ in the joint
matrix. The public two-layout hybrid agreed with separate reconstruction
to within $7\times10^{-15}$ on 16 sites and $3\times10^{-15}$ on
the 12-site repulsive chain. These checks concern the implemented circuit only.
