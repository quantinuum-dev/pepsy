# 2026-12-19 — Patch-window series on larger, inhomogeneous lattices

Use the side-increment order $L$ to organize a family of covers. On
larger lattices, accuracy depends on the shapes and the BP boundary.
Complete shape families can overshoot, and the lower BP residual of a
converged run can come with a larger scalar error.

- **Scope.** Sixteen positive bond-dimension-two scalar networks on
  open 10×8 and 6×5×4 lattices. Each size has a uniform control, a
  punctured control, three directional-domain samples, and three
  frustrated samples. Benchmark baseline was `develop` at `9761ab4`.
- **Example.** The [runnable example](../examples/patch_window_series.py)
  builds the networks and compares compact and complete covers with an
  exact spin transfer. The example and this report are working-tree changes.

## Models and estimates

Uniform and punctured controls have $J=0.88$ on every surviving bond.
The holes remove a 2×2 block on the square and a 2×2 tunnel on the
cube. Directional domains favor axis zero in the first half and axis
one in the second half, with small coupling and field variations.
Frustrated lattices draw a random sign on each bond, with probability
0.28 of a negative coupling. Every weight remains positive, including
the antiferromagnetic bonds. The model definitions and seeds live in
the example. The audit uses seeds 17, 83, and 117 for both random families.

Every orientation slides at stride one. Clip each box to the sites
present on a punctured lattice, then take intersections of the clipped
regions. For each BP budget, reuse the same directed product caps at
every level. Compact covers use cuboids whose sides differ by at most
one. Complete covers include all fitting cuboids with side increments
through the stated $L$. [Window selection plan](../docs/development/plans/asymmetric-patch-window-strategy.md)

## Four-sweep results

Errors are absolute relative errors in $Z$, reported as percentages.
Domain and frustrated rows report the median of three seeds. Uniform
and punctured rows report one case per size.

| Lattice and case | Complete $L=0$ | $L=1$ | $L=2$ | $L=3$ | $L=4$ | Compact $L=4$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10×8 uniform | 55.1 | 30.9 | 17.3 | 9.90 | 5.69 | 7.98 |
| 10×8 hole | 41.5 | 18.1 | 7.52 | 3.01 | 1.20 | 2.39 |
| 10×8 domains | 37.1 | 16.9 | 8.07 | 4.01 | 1.99 | 4.28 |
| 10×8 frustrated | 2.20 | 1.34 | 0.242 | 0.144 | 0.0257 | 0.115 |
| 6×5×4 uniform | 99.99 | 99.0 | 67.0 | 116.3 | 151.9 | 33.3 |
| 6×5×4 hole | 98.6 | 87.6 | 63.7 | 40.9 | 29.0 | 39.5 |
| 6×5×4 domains | 97.8 | 90.5 | 72.8 | 44.1 | 19.0 | 35.5 |
| 6×5×4 frustrated | 0.475 | 3.30 | 1.27 | 0.444 | 0.0329 | 0.165 |

The strong uniform 3D case underestimated at complete $L=2$ and
overestimated at later levels. For seed 17 on the frustrated 10×8
lattice, compact $L=3$ gave 0.0179% error and compact $L=4$ gave
0.186%. The ladder can be nonmonotone even when its last estimate
improves over its starting point.

The same geometric-ratio guard used in the earlier study accepted
18 complete-series Wynn extrapolations in 2D and 16 improved their
raw estimates. In 3D, five of 16 accepted extrapolations improved.
On the strong uniform 3D case the complete $L=2$ error grew from
67.0% raw to about 197,000% extrapolated. Requiring the extrapolated
step to stay within the size of the latest raw log increment rejected
that step. This extra screen kept four of the 16 accepted 3D
extrapolations, three of which improved.

## Shape and BP budgets

Selecting eight local promotions by their measured log corrections
improved domain medians over spreading eight promotions uniformly,
from 16.62% to 15.93% on the square and from 90.19% to 89.12% on the
cube. Including the probes, the estimated work rose from 72k to 83k
and from 0.95 million to 1.32 million, respectively. In the
frustrated ensembles the same selection worsened both medians.

On all three 3D domain samples, the strongest two short-axis corrections
selected the plane containing the two favored directions. Growing only
those two sides while fixing thickness two reduced the $L=4$ work from
357 million to 21.4 million estimated operations, including the
direction probes. Median error rose from 19.0% to 71.2%. Complete
$L=3$, which also grew the third side, had 44.1% error at about
28 million estimated operations.

For the largest frustrated ensemble, inserting filled 3×3×1 planes
after $L=1$ reduced median error from 3.30% to 0.782%. Adding
4×2×1 strips at the same stage gave 3.53%. The better planar shape
depended on the loop structure.

The median complete $L=4$ error on the 2D domain cases was 1.99%
after four sweeps and 17.6% with converged BP. The three 3D domain
seeds favored different budgets among the tested snapshots. For
seed 17, complete $L=4$ gave 19.0% at four sweeps, 11.0% at twelve,
and 12.3% at convergence. Seed 83 gave 24.0% after one sweep and
43.6% at convergence. Keeping the boundary fixed while changing
the windows isolates these two sources of variation.

## Boundary conditioning on the strong cube

Split one central virtual bond into its two fixed-value sectors.
The exact network is the sum of these sectors. Solve BP separately
for each sector, evaluate covers, and sum the estimated scalars.
The spin-flip symmetry pairs the sectors in this example. Their
estimated log weights agreed within $2\times10^{-10}$.

| 6×5×4 uniform, absolute relative error | $L=0$ | $L=1$ | $L=2$ | $L=3$ |
| --- | ---: | ---: | ---: | ---: |
| Unconditioned | 99.99% | 99.0% | 67.0% | 116.3% |
| Split, 4 sweeps | 99.89% | 89.19% | 0.577% | 69.73% |
| Split, 8 sweeps | 23.53% | 8.50% | 5.66% | 5.19% |
| Split, 12 sweeps | 5.49% | 5.20% | 5.13% | 5.10% |
| Split, converged | 5.57% | 5.23% | 5.14% | 5.11% |

The split changed the boundary enough to make a small cover useful
again. At four sweeps the isolated $L=2$ value was more accurate
than its neighbors. At twelve sweeps a small range of errors
persisted across the whole measured ladder. Conditioning adds
one BP trajectory per sector before symmetry is exploited.

## Timing and verification

On the domain seed-17 examples, complete $L=4$ took 86 ms for 10×8
and 357 ms for 6×5×4 in the warm numeric stage. Four BP sweeps added
about 30 ms and 80 ms, respectively. The separate exact tensor
sweep took 0.91 ms and 11.6 s. A specialized spin transfer for the
3D domain case took a median 1.12 s over three runs. Warm patch
timings excluded geometry and path setup.

Independent spin transfer and exact sitewise tensor sweeps agreed
within $1.4\times10^{-13}$ relative on all 16 networks. Explicit
signed region counts agreed with the shape-level construction
through the checked levels on both rectangular and punctured
lattices. The public Pepsy contraction matched the complete $L=2$
hole estimates within the $10^{-11}$ log tolerance. The standalone
example can run, for instance, as follows.

```bash
OPENBLAS_NUM_THREADS=1 python examples/patch_window_series.py \
  --shape 10 8 --case frustrated --seed 17 --max-level 4
```

The larger audit scripts and JSON are in
`/tmp/pepsy-scalar-square-cube-20261219/` under the
`window_larger_cases`, `window_plane_larger_cases`, and
`window_larger_bp_budget` names.
