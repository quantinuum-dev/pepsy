# 2026-12-19 — Cover averaging, directional corrections, and extrapolation

The strongest gain came from combining different slab orientations
through inclusion–exclusion. Wynn extrapolation helped the strongly
coupled square, while conditioning on one virtual bond or one Potts
spin helped the strongly coupled larger cube.

## Methods and controls

Reused all 32 positive virtual-only square and cube cases from the
[boundary benchmark](2026-12-19-positive-square-cube-patch-boundaries.md).
Added an open 4×4×4 cube at bond dimension 2, with random seeds 17 and
117 and Potts couplings 0.40 and 0.88. Each cover uses a single shared set
of incoming messages per input. The tables use one normalized,
synchronous BP update unless specified otherwise. The JSON also retains
the results with converged BP.

- **Shift averaging.** On the square, evaluate four width-three covers
  with stride two, varying the two axis offsets and anchoring both ends.
  Average their log scalars. The raw estimates also include an arithmetic
  mean and the dense stride-one control.
- **Directional correction.** Enlarge the base windows from width two
  to width three along selected axes, then take the union of all window
  orientations at that level. The union uses the signed intersection
  counts, and each distinct region scalar is evaluated once. On a cube,
  let $L_S$ be the log estimate for enlarging the axes in $S$. The cover
  containing all orientations of the 3×3×2 windows gives

  $$
  {\color{blue} L_{\mathrm{union}}}
  = L_{xy}+L_{yz}+L_{xz}
    -L_x-L_y-L_z+L_{\emptyset}.
  $$

  The largest window has 18 tensors on the 3×3×3 benchmark. Its full
  27-tensor contraction supplies the reference. This use of rectangular
  differences is related to rectangular linked-cluster expansions.
  [Gan and Hazzard](https://arxiv.org/abs/2005.03177)
- **Extrapolation.** Apply Wynn epsilon to the sequence of log scalars.
  For the square use increasing side length. For the cube use the
  sequence of directional unions or orientation averages. The guarded
  epsilon-2 rule uses the last three values and accepts when the ratio
  of the last two increments is positive and below 0.8. Gray et al.
  use Wynn on increasing loop-cluster sizes and use epsilon-4 for their
  final energy estimates. [Gray et al.](https://arxiv.org/html/2510.05647v3#S3)
- **Selective enlargement.** Evaluate intermediate rectangles as
  probes. For each larger candidate, rank by the sum of the absolute
  corrections of its contained probes. Add a quarter, half, or all of
  the larger windows and recompute their shared intersection counts.
  Compare with the same number of spatially spread larger windows.

## Absolute relative error

Entries are percentages. Random rows are medians. The strongly coupled
Potts cases use $J=0.88$. The last square column uses widths 2, 3, and
4. The last cube column uses the first three directional-union levels.

| Square input | 2×2 | Four shifted 3×3 covers averaged | 3×3 stride one | 4×4 | 5×5 | Guarded Wynn through 4×4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random, bond dim. 2 | 0.354 | 0.124 | 0.0725 | 0.00736 | 0.000810 | 0.0149 |
| Random, bond dim. 3 | 0.145 | 0.0423 | 0.0110 | 0.00266 | 0.0000751 | 0.00370 |
| Potts, bond dim. 2 | 22.9 | 11.1 | 5.81 | 1.37 | 0.235 | 0.00166 |
| Potts, bond dim. 3 | 12.6 | 5.27 | 2.21 | 0.366 | 0.0452 | 0.00497 |

| Cube input | 2×2×2 | Union of 3×2×2 orientations | Average of 3×3×2 orientations | Union of 3×3×2 orientations | 3×3×3 | Guarded Wynn through 3×3×2 union |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3×3×3 random, bond dim. 2 | 0.104 | 0.00518 | 0.0369 | 0.000438 | exact | 0.000455 |
| 3×3×3 random, bond dim. 3 | 0.0105 | 0.000922 | 0.00366 | 0.00000923 | exact | 0.0000390 |
| 3×3×3 Potts, bond dim. 2 | 47.4 | 16.5 | 24.2 | 1.04 | exact | 9.17 |
| 3×3×3 Potts, bond dim. 3 | 38.1 | 16.3 | 20.7 | 3.84 | exact | 8.39 |
| 4×4×4 random, bond dim. 2 | 0.243 | 0.0134 | 0.0734 | 0.0145 | 0.0144 | 0.0149 |
| 4×4×4 Potts, bond dim. 2 | 97.3 | 79.9 | 85.6 | 45.2 | 40.4 | 48.0 |

The strong square's extrapolation was sensitive to the last width.
Extending the input sequence through 5×5 gave 0.143% and 0.0218% with
epsilon-2, compared with the 0.00166% and 0.00497% above. The raw data
include epsilon-4 and the acceptance decisions. The geometric-decay
guard also accepted both strong 3×3×3 cube sequences and made their
errors larger.

At a budget of three of the six 3×3×2 slabs on the 3×3×3 cube,
probe-based selection gave 0.00119% median error versus 0.00446% for
spatial spreading at bond dimension 2. At bond dimension 3 the
ordering reversed, at 0.000709% versus 0.000385%. The all-slab union
had lower error at both bond dimensions.

## Conditioning the strongly coupled cube

For the 4×4×4 Potts case at bond dimension 2, fix a central virtual bond
to each possible value in separate contractions and sum their scalars.
An alternative is to expand a site's tensor into its two positive
Potts spin components and sum those separate contractions. Both are
exact decompositions before the patch approximation is applied.
Recompute the BP boundary within each sector.

| 4×4×4 strongly coupled Potts, bond dim. 2 | 2×2×2 error | 3×3×2 union error |
| --- | ---: | ---: |
| No conditioning, uniform BP seed | 97.29% | 45.22% |
| No conditioning, biased BP seed | 50.37% | 50.13% |
| One virtual bond, two sectors, one BP update | 97.24% | 45.12% |
| One virtual bond, two sectors, converged BP | 5.98% | 5.54% |
| One hidden spin, two sectors, converged BP | 1.59% | 1.12% |
| Two hidden spins, four sectors, converged BP | 1.57% | 1.12% |

The virtual-bond split also applies to the random tensors. On the two
random 4×4×4 inputs the gain from a central bond split was smaller and
depended on the cover and BP budget. The hidden-spin split uses the
explicit Potts tensor factorization.

## Cost and verification

The 3×3×3 union of the 3×3×2 orientations used 63 distinct region
contractions, compared with 27 for 2×2×2. On the bond-dimension-3 random
seed-17 cube, direct absorption of the vector caps into the local
tensors and reuse of preplanned paths gave warm evaluations of 2.28 ms
and 8.62 ms, respectively, plus 0.64 ms for the one-update messages.
The exact site sweep took 26.6 ms for that input. On the strongly
coupled 4×4×4 cube, the 3×3×2 union took 41.5 ms while the 3×3×3
cover took 9.49 ms. The 3×3×3 cover uses fewer Python-level
contractions even though its estimated arithmetic is higher.

The fused-region results agreed with public Pepsy on the timed covers
within $5.3\times10^{-13}$ in log scalar. The all-ones controls
agreed within $2.9\times10^{-14}$ relative. All conditioned reference
sums agreed with the independent unsplit contractions within
$4.5\times10^{-16}$ relative. The larger Potts references were checked
by independent spin-layer transfer. Six focused scalar and sliding
patch tests passed. The scripts passed Ruff.

Benchmark baseline was `develop` at `6f7ffbc`. Results and benchmark
scripts are under `/tmp/pepsy-scalar-square-cube-20261219/`.

```bash
source ~/envs/py312-pepsy/bin/activate
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
run_dir=/tmp/pepsy-scalar-square-cube-20261219
python "$run_dir/window_ladders.py" --reference "$run_dir/results.json" \
  --output "$run_dir/window-ladders.json" --larger-cube
python "$run_dir/window_conditioning.py" --reference "$run_dir/window-ladders.json" \
  --output "$run_dir/window-conditioning.json"
```
