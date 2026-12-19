# 2026-12-19 — Balanced and asymmetric patch-window series

Including elongated windows at the first eligible level helped the
anisotropic lattices and several isotropic inputs. A single
directional correction often recovered most of that gain in the
anisotropic cases. The full series was also sensitive to which shape
families went into the later levels.

## Constructing the series

Use stride one and the same normalized BP messages for every shape in
the series. Define $F(w)$ as the log scalar from the multiplicative
inclusion–exclusion cover for **all translations** of window $w$.
In the finite differences below, omit terms whose window has a side
below two. With
$L=\sum_i(w_i-2)$, sum the rectangular differences over all fitting
shapes through level $L$:

$$
{\color{blue} \Delta F(w)}
= \sum_{\epsilon\in\{0,1\}^d}
  (-1)^{\sum_i\epsilon_i} F(w-\epsilon),
\qquad
{\color{purple} S_L}
= \sum_{\substack{2\leq w_i\leq n_i\\\sum_i(w_i-2)\leq L}}
  \Delta F(w).
$$

The sum gives the log scalar of the union of those covers. The maximal
widths determine the cover, since translations of smaller componentwise
widths already fit in one of the larger windows. Two oriented covers
intersect through all translations of their componentwise minimum
width. Combine the region counts before evaluating the local scalars.

| Order | 2D balanced | 2D complete | 3D balanced | 3D complete |
| --- | --- | --- | --- | --- |
| 0 | 2×2 | 2×2 | 2×2×2 | 2×2×2 |
| 1 | 3×2 | 3×2 | 3×2×2 | 3×2×2 |
| 2 | 3×3 | 3×3, 4×2 | 3×3×2 | 3×3×2, 4×2×2 |
| 3 | 4×3 | 4×3, 5×2 | 3×3×3 | 3×3×3, 4×3×2, 5×2×2 |
| 4 | 4×4 | 4×4, 5×3, 6×2 | 4×3×3 | 4×3×3, 4×4×2, 5×3×2, 6×2×2 |

Each entry includes its distinct axis permutations that fit in the
lattice. Previously admitted shapes stay in the series. On a 4×4×4
cube, the complete level 3 therefore combines all translations and
orientations of 4×3×2 with the 3×3×3 windows. On a 3×3×3 cube the
3×3×3 window gives the exact scalar, so level 2 is the last
approximate level.

For example, the complete level 2 in 2D gives

$$
S_2=F(3,3)+[F(4,2)-F(3,2)]+[F(2,4)-F(2,3)].
$$

Each bracket adds only the correction from extending that orientation.
To add a single long shape in a directional model, rank axis $i$ by
$|F(2\mathbf{1}+e_i)-F(2\mathbf{1})|$, then promote the higher-scoring
axis from length three to four. This rule uses the short-window
estimates. A complete shell uses all those corrections.

Wynn epsilon acts on the sequence $S_0,S_1,\ldots$ for one ladder.
The raw results keep the balanced and complete sequences separate.
This follows the idea of extrapolating cluster-order estimates, with
rectangular log-scalars in place of Gray et al.'s loop-cluster
energies. [Rectangular cluster expansions](https://arxiv.org/abs/2005.03177) ·
[Gray et al., Wynn extrapolation](https://arxiv.org/html/2510.05647v3#S3)

## Comparison

Evaluated the 36 prior scalar networks and five new anisotropic Potts
networks at bond dimension 2, with one, four, and converged BP budgets.
The tabulated values are absolute relative errors in percent at four
synchronous BP sweeps. The anisotropic Potts inputs preserve the
spin-symmetric uniform message directions.

| Input | Balanced L=2 | Complete L=2 | Balanced L=3 | Complete L=3 | Balanced L=4 | Complete L=4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6×6 anisotropic square, $J=(1.15,0.35)$ | 1.29 | 0.491 | 0.276 | 0.140 | 0.257 | 0.0346 |
| 4×4×4 anisotropic cube, $J=(1.20,0.45,0.45)$ | 21.7 | 15.2 | 19.4 | 6.08 | 2.84 | 1.77 |
| 4×4×4 anisotropic cube, $J=(0.40,0.92,0.92)$ | 36.8 | 30.2 | 32.7 | 11.4 | 5.11 | 1.81 |
| 4×4×4 isotropic cube, $J=0.88$ | 45.2 | 30.0 | 40.4 | 18.6 | 6.83 | 14.4 |

At level 2 on the anisotropic square, adding just the high-scoring
4×2 orientation to the 3×3 cover recovered most of the full-shell
improvement, from 1.29% to 0.497% versus 0.491% with both elongated
orientations. As standalone covers, 4×2 along the strong axis and
2×4 across it gave 1.22% and 5.65%. Swapping the couplings swapped
the errors.

On the strong-axis cube, adding the high-scoring 4×2×2 orientation
to the 3×3×2 union gave 15.54%, close to the 15.19% from adding all
three long orientations. In the strong-plane test, promoting the
two strong axes gave 30.30%, close to 30.16% with all three.
The full-shell result can still be worse than the compact one, as
at level 4 on the strongly coupled isotropic cube.

Wynn applied to the anisotropic square's complete sequence through
$L=2$ reduced 0.491% to 0.0726%, and through $L=3$ reduced 0.140%
to 0.00872%. The strong isotropic cube at $L=2$ instead went
from 30.0% to 435% under the existing geometric-ratio guard.
The raw sequences are retained for choosing the ladder and checking
the extrapolation.

## Validation and files

The two ways of constructing the complete series matched coefficient
for coefficient. The largest tested discrepancy against public
Pepsy patch contraction was $1.3\times10^{-12}$ in log scalar.
The exact spin-layer transfer and sitewise sweep agreed within
$7.6\times10^{-14}$ relative on the anisotropic networks. Rotating
the couplings and window orientations changed the measured errors
by at most $5.0\times10^{-14}$ as relative fractions.

Six focused Pepsy tests passed and Ruff passed on the benchmark
script. The script, full series, and directional-promotion data are
under `/tmp/pepsy-scalar-square-cube-20261219/`. Benchmark baseline
was `develop` at `6f7ffbc`.
