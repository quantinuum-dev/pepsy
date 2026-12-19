# 2026-12-19 — Uniform, one-update, and loop corrections on scalar lattices

Reused the 32 positive, single-layer cases and exact reference values from
the [square and cube boundary comparison](2026-12-19-positive-square-cube-patch-boundaries.md).
The open 6×6 square and 3×3×3 cube have virtual bond dimensions 2 and 3.
Their overlapping window shapes are 2×2 and 2×2×2, with stride one.

## Projector normalization

The equal-weight projector on a dimension-$D$ bond is
$P_0=\mathbf 1_D\mathbf 1_D^\top/D$. The projector onto a product
of equal-weight vectors on $k$ legs is $P_0^{\otimes k}$.
One-update D1BP starts here and performs one undamped parallel update.
For the updated positive vectors $a,b$ on opposite ends of a bond,
the projector is

$$
{\color{blue} P_1} = \frac{a b^\top}{b^\top a},
\qquad
{\color{purple} Q_1} = I-P_1 .
$$

The window closures use the two vectors scaled to mutual overlap one.
The independent check sums each site's other legs to obtain the
same one-update direction from the equal-weight start. For PNE it also
contracts each projected term with two vector caps per projected bond.

Pepsy's combinatorial partitioned network expansion (PNE) uses the
interblock seams along each axis as factorized multi-index partitions.
The square has four groups of six bonds and 15 terms. The cube has
three groups of nine bonds and seven terms. The reported approximations
omit the residue. The normalization check restores it and compares
with the exact scalar. [Evenbly, Gray, and Chan](https://arxiv.org/abs/2512.10910)

The edge loop series uses converged D1BP from the same uniform seed,
with the default multi-excitation correction. It retains excited-edge
sets through $c=4$ or $6$. The square has 25 and 65 such sets.
The cube has 36 and 200. The site-loop cluster control uses Pepsy's
separate inclusion–exclusion product with region size 4 or 6.
[Edge loop series](https://arxiv.org/abs/2409.03108) · [Loop clusters](https://arxiv.org/abs/2510.05647)

## Absolute relative error

Values are percentages of the exact scalar. Random entries are medians of
the five seeds. The Potts entries use bond coupling $J=0.88$. On these
spin-symmetric Potts tensors, the BP message directions remain uniform,
so one update leaves the uniform-window and uniform-PNE values unchanged.

| Lattice | Bond dim. | Input | Uniform windows | One-update windows | BP windows | Uniform PNE | One-update PNE | BP PNE |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Square | 2 | Random | 5.62 | 0.354 | 0.0114 | 0.0218 | 0.000175 | 0.00000608 |
| Square | 3 | Random | 1.11 | 0.145 | 0.00422 | 0.000465 | 0.00000959 | 0.00000106 |
| Cube | 2 | Random | 2.13 | 0.104 | 0.00616 | 0.218 | 0.0161 | 0.000500 |
| Cube | 3 | Random | 1.13 | 0.0105 | 0.00276 | 0.0512 | 0.00109 | 0.000307 |
| Square | 2 | Potts | 22.9 | 22.9 | 22.9 | 1.97 | 1.97 | 1.97 |
| Square | 3 | Potts | 12.6 | 12.6 | 12.6 | 0.584 | 0.584 | 0.584 |
| Cube | 2 | Potts | 47.4 | 47.4 | 47.4 | 39.1 | 39.1 | 39.1 |
| Cube | 3 | Potts | 38.1 | 38.1 | 38.1 | 29.0 | 29.0 | 29.0 |

| Lattice | Bond dim. | Input | Edge series 4 | Edge series 6 | Site clusters 4 | Site clusters 6 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Square | 2 | Random | 0.00747 | 0.0282 | 0.0114 | 0.00297 |
| Square | 3 | Random | 0.00438 | 0.00459 | 0.00422 | 0.00105 |
| Cube | 2 | Random | 0.0103 | 0.0110 | 0.0104 | 0.00130 |
| Cube | 3 | Random | 0.00140 | 0.00153 | 0.00138 | 0.000305 |
| Square | 2 | Potts | 37.1 | 31.0 | 22.9 | 9.81 |
| Square | 3 | Potts | 22.1 | 18.3 | 12.6 | 4.19 |
| Cube | 2 | Potts | 78.0 | 72.0 | 67.6 | 36.3 |
| Cube | 3 | Potts | 64.2 | 58.6 | 55.1 | 34.9 |

On the strong cubes, using all six plane cuts in PNE lowered the errors
to 22.2% and 15.4% at bond dimensions 2 and 3, respectively. It increased
the expansion from seven to 63 terms. The earlier CMI calculations
with eight shared legs gave 8.31% and 9.98% on the same inputs.

## CPU time and checks

Median milliseconds from the random-input ensemble with one BLAS thread.
The one-update preparation took 4.0–4.3 ms and is excluded from this
table. Loop-series times exclude the BP solve and reusable geometry
enumeration.

| Lattice | Bond dim. | One-update windows | Pepsy one-update PNE | PNE with direct vector caps | Edge series 4 | Edge series 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Square | 2 | 57.1 | 15.4 | 18.6 | 30.0 | 92.0 |
| Square | 3 | 57.3 | 16.3 | 19.0 | 29.7 | 91.6 |
| Cube | 2 | 39.1 | 9.35 | 9.30 | 55.8 | 416 |
| Cube | 3 | 39.3 | 449 | 9.64 | 56.1 | 419 |

The cube's seven-term PNE can use rank-one vector caps at every
projected bond. The comparison includes the whole seven-term estimate
in each timing. Pepsy's D1 implementation evaluates dense gates at the
original bond dimension.

All 32 uniform and one-update window estimates matched the corresponding
built-in Pepsy boundary modes. Updated messages matched the explicit
one-site marginals with component differences below $10^{-15}$. The
opposite-message overlap and projector idempotency errors were below
$5\times 10^{-16}$. Restoring the residue reproduced the exact reference
in every PNE run, and direct vector caps reproduced Pepsy's PNE result.
Both relative differences were below $3\times10^{-14}$. On 16
additional edge-series calls the normalized BP vacuum agreed with
the direct BP estimate within $4.1\times10^{-14}$ relative, and the
unresummed weighted sum matched Pepsy within $5.6\times10^{-15}$.

Focused scalar-boundary, edge-series, and partitioned-expansion checks
passed four tests. The benchmark passed Ruff. Benchmark baseline was
`develop` at `6f7ffbc`.

The script, references, and data are in
`/tmp/pepsy-scalar-square-cube-20261219/`. Run the benchmark from the Pepsy root.

```bash
source ~/envs/py312-pepsy/bin/activate
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
run_dir=/tmp/pepsy-scalar-square-cube-20261219
python "$run_dir/compare_expansions.py" \
  --reference "$run_dir/results.json" --output "$run_dir/expansions.json"
```
