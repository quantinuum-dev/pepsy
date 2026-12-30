# On-site constraints and long-range MPS correlations, 2026-12-30

In the [mirrored chain study](2026-12-30-fermionic-convergence.md),
ordinary covariance projection increased the error in double occupancy.
Fixing the on-site probabilities removes that change. A second experiment
combines short-range overlap moments with MPS correlations from larger
separations. Both options leave the original estimators available.

## Preserve the on-site probabilities

At site $i$ let the two means be $u_i,d_i$ and the joint occupation
$D_i$. The four probabilities are $D_i,u_i-D_i,d_i-D_i,1-u_i-d_i+D_i$.
The [constrained projection](../../api/optimizers/fermionic_ccs.md#constrain-the-overlap-covariance)
sets both on-site cross entries in every box projection to
$D_i-u_i d_i$. Fixing them only at the end could break the spectral
and number constraints. The solver reports impossible local inputs.
This happened at step 30 for the 16-site width-10 overlap.

On 60 sites we repeated the projection at all 31 times on each of six
saved trajectories. The largest absolute change in any double occupancy
was **zero**. The smallest corrected covariance eigenvalue exceeded
$-6.5\times10^{-13}$. Both absolute particle-number variances were below
$9.3\times10^{-12}$. The comparison below uses 26 nonzero steps through
$Jt=5.2$ and the [public TDVP data](https://github.com/quantum-advantage-tracker/quantum-advantage-tracker.github.io/issues/231)
from the [Table III study](2026-12-30-fermionic-mps.md#table-iii-against-the-public-tdvp-data).
All entries are RMSEs. Free and fixed refer to the on-site constraints.
The final column also equals the unprojected error.

| Width / storage | Pair, free | Pair, fixed | Covariance, fixed | Mean $D$, fixed |
| --- | ---: | ---: | ---: | ---: |
| 14 double | 0.006651 | 0.006641 | 0.004707 | 0.003234 |
| 16 double | 0.006207 | 0.006198 | 0.003954 | 0.005558 |
| 18 FP16 / 32 | 0.005688 | 0.005682 | 0.003067 | 0.006456 |
| 18 FP16 / 256 | 0.005684 | 0.005678 | 0.003067 | 0.006457 |
| 18 INT12 / 32 | 0.005681 | 0.005675 | 0.003067 | 0.006460 |
| 18 INT12 / 256 | 0.005688 | 0.005682 | 0.003066 | 0.006460 |

## Hybrid estimator

This is an experimental Pepsy estimator. A width-$W$ interval stores
no direct connected correlation beyond separation $W-1$. Even within
that range, pairs near the edge have little room for neighboring sites.
Choose a first MPS distance $r$. For site indices $i,j$ and either spin,
prepare the covariance

$$
C^{(0)}_{ij} =
\begin{cases}
{\color{blue}C^{\rm overlap}_{ij}} & |i-j|<r,\\
{\color{purple}C^{\rm MPS}_{ij}} & |i-j|\ge r .
\end{cases}
$$

Use the **overlap means** to rebuild the joint moments. Mixing the
unconnected pairs directly would import inconsistent one-site densities.
Project with the on-site constraints above. With two layouts, repeat
this procedure for each MPS and average the projected joints. Only the
MPS results have an associated wavefunction.

For a fixed overlap the projection set is convex and independent of rank.
If $X$ and $Y$ are two inputs with projections $P$ and $Q$, optimality
gives $\langle X-P,Q-P\rangle\le 0$ and
$\langle Y-Q,P-Q\rangle\le 0$. Adding gives
$\|P-Q\|_F^2\le\langle X-Y,P-Q\rangle$.
Thus projection cannot increase the Frobenius change between ranks
beyond the change in the selected MPS entries, up to numerical tolerance.
The shared short-range estimates may still be biased.

## Same-circuit reference on 16 sites

Start down, up, down, up with $U/J=-2$ and take 30 mirrored steps of
size 0.2. Use U1U1, cutoff $10^{-14}$ and the two pair layouts of the
[rank study](2026-12-30-fermionic-convergence.md#mps-rank-and-layout).
The reference is full double-precision determinant evolution.
Pool all 496 distinct pairs for steps 1–30, 25–30 or just step 30.
We explored several distances on this example and used $r=W/2$ as
a common choice across sizes. This is an empirical choice.

| χ | MPS all | Hybrid 12 / 6 all | Hybrid 14 / 7 all | Hybrid 14 / 7 late | Hybrid 14 / 7 final |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0.038240 | 0.006715 | 0.003928 | 0.006230 | 0.005956 |
| 64 | 0.024242 | 0.005863 | 0.002699 | 0.004878 | 0.004847 |
| 128 | 0.018565 | 0.005670 | 0.002337 | 0.004382 | 0.004335 |
| 256 | 0.013550 | 0.005526 | 0.002031 | 0.004062 | 0.004119 |
| 512 | 0.008759 | 0.005421 | 0.001767 | 0.003664 | 0.003751 |
| 1024 | — | — | — | 0.003392 | 0.003620 |

For width 14 alone the fixed projection gave 0.004693 over all steps.
Replacing the distant connected entries by zero before projection
gave 0.005009. The MPS contribution matters on this chain. A fresh
[public API sweep](../../api/optimizers/fermionic_blocks.md#combine-overlap-and-mps-correlations)
through $\chi=128$ reproduced the saved-input result. The rank and
layout checks passed only through step 6 at $10^{-3}$ for ranks 16, 64
and 128. The change from 256 to 512 in the final averaged hybrid was
still 0.00121 RMS.

At $\chi=1024$ we evolved both layouts for all 30 steps and measured
only steps 25–30. The two uncombined MPS pair errors over that window
were 0.024801 and 0.011295. The MPS mixture gave 0.011719 and the
width-14 hybrid gave 0.003392. At the last step the MPS mixture error
was 0.015708. Changing rank from 512 to 1024 changed the final MPS
mixture by 0.010673 RMS and the hybrid mixture by 0.000657 RMS.
The largest absolute observable change of the hybrid mixture was still
0.007409. The two MPS layouts differed by 0.036393 in pair RMS.
The $10^{-3}$ stability criterion is still unmet.

## Reference window on 60 sites

Use the initial pair layout only. The TDVP reference evolves continuous
time and has its own errors. The following RMSEs pool 7,140 distinct
pairs over steps 1–26. The width-18 calculation uses scaled FP16 with
a scale per 256 amplitudes. The last column measures the connected
covariances at width 14.

| χ | MPS pairs | Hybrid 14 / 7 | Hybrid 16 / 8 | Hybrid 18 / 9 | Hybrid 14 / 7 covariance |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0.040289 | 0.005197 | 0.005215 | 0.005183 | 0.002227 |
| 32 | 0.033341 | 0.005120 | 0.005156 | 0.005150 | 0.002042 |
| 64 | 0.030638 | 0.005113 | 0.005147 | 0.005156 | 0.002022 |
| 128 | 0.024441 | 0.005050 | 0.005116 | 0.005134 | 0.001860 |

Setting all distant connected entries to zero before projection gave
0.005284, 0.005271 and 0.005221 at the three widths. This explains much
of the improvement on 60 sites. At width 14 and rank 128 the pair RMSE
for first MPS distances 4, 7, 10, 12 and 14 was 0.005134, 0.005050,
0.005036, 0.005210 and 0.006630. At step 30 the width-14 hybrid
changed by 0.000396 in pair RMS from rank 128 to 256, but its maximum
observable change was 0.01986. The TDVP series ends before this step.
Neither the late-time rank limit nor the width limit is established.

## Counterexamples and controls

- On eight sites at width 6 and distance 3, step 6 with rank 8 gave
  hybrid pair error 0.00531 versus projected overlap 0.00281.
  At step 8 with rank 16 it gave 0.00587 versus MPS 0.00450.
  The hybrid can lose to one input. The [tests](../../../tests/test_ccs_fermion_hybrid.py)
  include a ten-site control against the full sector.
- We also combined consecutive identical hopping layers between mirrored
  steps, branching for intermediate measurements. On 60 sites at
  rank 128, this increased the initial-layout pair error at $Jt=5.2$
  from 0.06623 to 0.07258. The public gate order is unchanged.

## Reproduce one comparison

Run the [driver](../../../examples/ccs_hubbard.py) and [scorer](../../../examples/ccs_hubbard_table.py)
with the original reference archive. Change the rank, width and first
MPS distance separately. The simulations in the table reuse the same
sector and MPS trajectories across comparisons.

~~~bash
python -m examples.ccs_hubbard --case chain60 --block-size 2 --chi 128 --cutoff 1e-14 --hybrid 14 7 --max-sector-size 16777216 --output chain60.npz
python -m examples.ccs_hubbard_table Archive.zip chain60.npz --include-raw
~~~
