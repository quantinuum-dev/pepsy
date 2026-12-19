# 2026-12-19 — BP sweep budget for directional patch covers

Two to four undamped synchronous BP sweeps captured most of the
boundary improvement on the random positive lattices. The conditioned
strongly coupled 4×4×4 cube needed eight to twelve sweeps to reach the
accuracy of its converged patch estimate.

## Setup

Reused the 36 exact reference scalars from the
[cover and extrapolation study](2026-12-19-patch-window-averaging-and-extrapolation.md).
For each input, the cover, orientation counts, and regional
contraction plans stay fixed while the message snapshot changes.
Each trajectory starts with equal incoming weights. An iteration
updates every directed message from the previous snapshot, in parallel
and with zero damping. The checkpoints are 0, 1, 2, 4, 6, 8, 12,
16, 24, 32, and 64 sweeps. Convergence uses maximum directed-message
L1 change below $10^{-12}$ per sweep. Checkpoints above this budget reuse
the converged snapshot.

Square extrapolation uses the log scalars of the unions of 2×3 and
3×2, 3×4 and 4×3, and 4×5 and 5×4 windows. Cube extrapolation uses
the log scalars of the 2×2×2 cover, the union of the three 3×2×2
orientations, and the union of the three 3×3×2 orientations. A separate
larger-cube control extends the sequence to 3×3×3 windows. All unions
use multiplicative inclusion–exclusion. The same guarded Wynn
epsilon-2 rule from the earlier benchmark operates on each sequence.
The JSON also records the unguarded estimates and the plain 2×2
through 4×4 square sequence. [Gray et al., section III](https://arxiv.org/html/2510.05647v3#S3)

## Random positive inputs

Entries give median absolute relative error as a percentage.
The 6×6 squares and 3×3×3 cubes use five seeds each. The 4×4×4
cube uses two seeds.

| Case and estimate | 0 sweeps | 1 sweep | 2 sweeps | 4 sweeps | 8 sweeps | Converged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Square, bond dim. 2, oriented covers + Wynn | 0.0564 | 0.00142 | 0.0000270 | 0.00000591 | 0.00000571 | 0.00000572 |
| Square, bond dim. 3, oriented covers + Wynn | 0.00379 | 0.000248 | 0.0000112 | 0.0000100 | 0.0000104 | 0.0000104 |
| 3×3×3 cube, bond dim. 2, slab union | 0.0108 | 0.000438 | 0.0000400 | 0.00000982 | 0.0000104 | 0.0000104 |
| 3×3×3 cube, bond dim. 3, slab union | 0.00102 | 0.00000923 | 0.000000988 | 0.00000186 | 0.00000188 | 0.00000188 |
| 3×3×3 cube, bond dim. 3, slab union + Wynn | 0.00123 | 0.0000390 | 0.00000724 | 0.00000234 | 0.00000228 | 0.00000228 |
| 4×4×4 cube, bond dim. 2, slab union | 0.535 | 0.0145 | 0.00410 | 0.00110 | 0.000993 | 0.000993 |

The random networks reached the message tolerance in 18–28 sweeps.
For the bond-dimension-3 random 3×3×3 cube, four sweeps already put
the slab-union scalar within $4.9\times10^{-8}$ percent of the
converged-boundary scalar on every shot. The median maximum directed
message L1 change at four sweeps was still 0.0029. Median CPU time
spent constructing and updating BP messages was 4.0 ms at one sweep,
14.1 ms at four, and 62.6 ms at convergence. These times exclude the
patch evaluation and message snapshots. The lower error at two
sweeps in the table is measured against the exact scalar.

Wynn improved both strongly coupled square cases when applied to
the plain 2×2, 3×3 and 4×4 width ladder. The 4×4 errors of
1.37% and 0.366% at bond dimensions 2 and 3 fell to 0.00166%
and 0.00497%, respectively. Those values were independent of BP
budget because the uniform seed is already a fixed point. For the
random cube ensembles the guarded extrapolation had no median
advantage over the raw slab union at the measured budgets.

## Strongly coupled 4×4×4 cube

These values use the 3×3×2 orientation union at bond dimension 2
and Potts coupling $J=0.88$. Each conditioning split uses two
sectors and runs BP separately in each. The Wynn sequence first sums
the estimated sector scalars at each cover size, then extrapolates
the logarithms of those sums.

| Estimate | 1 sweep | 4 sweeps | 8 sweeps | 12 sweeps | 16 sweeps | Converged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform seed, unconditioned | 45.22 | 45.22 | 45.22 | 45.22 | 45.22 | 45.22 |
| Biased seed, unconditioned | 45.38 | 47.74 | 52.61 | 50.07 | 50.12 | 50.13 |
| Condition one virtual bond | 45.12 | 24.98 | 5.72 | 5.52 | 5.54 | 5.54 |
| Condition one hidden spin | 45.22 | 25.98 | 1.43 | 1.10 | 1.12 | 1.12 |
| Condition one hidden spin + Wynn | 47.96 | 17.70 | 1.40 | 1.08 | 1.11 | 1.11 |

The virtual-bond sectors converged at 39 sweeps each and the
hidden-spin sectors at 40. On the hidden-spin split, the two sectors
used approximately 225 ms of BP time at 12 sweeps and 740 ms at
convergence. The site split uses the explicit Potts tensor
factorization. The virtual-bond split uses an index already present
in the scalar tensor network.

## Verification and files

Every one-sweep estimate matched the previous benchmark. Converged
unconditioned estimates reproduced the previous damped sequential
results to within $1.8\times10^{-13}$ in log scalar. The conditioned
slab-union errors agreed within $1.2\times10^{-14}$ as fractions.
Seven focused scalar-boundary and sliding-window tests passed.
Ruff passed on the benchmark script.

The script, raw JSON, and PNG/PDF convergence figure are in
`/tmp/pepsy-scalar-square-cube-20261219/`.

```bash
source ~/envs/py312-pepsy/bin/activate
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
run_dir=/tmp/pepsy-scalar-square-cube-20261219
python "$run_dir/window_bp_sweep.py" --reference "$run_dir/window-ladders.json" \
  --output "$run_dir/window-bp-sweep.json"
```

Benchmark baseline was `develop` at `6f7ffbc`.
