# 2026-12-19 — Full-network PNE and CMI against the BP sliding-window series

The comparison uses the full scalar contraction on each lattice and
keeps the raw BP window series through $L=4$ as the baseline. The
[scaling example](../examples/patch_window_scaling.py) uses seed 17 for
the domain and frustrated families. It varies length at fixed
cross-section and then widens the cross-section. The earlier 16-network
ensembles remain the source for the reported three-seed medians.
[Earlier BP-window benchmark](2026-12-19-larger-patch-window-series.md)

## BP window series

Every orientation slides at stride one. Compact and complete covers use
the same four normalized, synchronous BP sweeps at every $L$. Signed
intersection counts reduce the cover product in log space. The
benchmark keeps the raw and guarded Wynn values. For the uniform 3D
inputs, it also tests the central-bond sector boundary at four and
twelve sweeps. Spin flip pairs the sectors, so one sector evaluation
with weight two gives their sum.

The earlier 10×8 domain median fell from 37.1% at $L=0$ to 1.99% at
$L=4$. The earlier 6×5×4 frustrated median fell from 0.475% to 0.0329%,
with a rise at $L=1$. The new runs reproduce those seed-specific
estimates and the strong-cube overshoot. On that cube the four-sweep
sector split gives 0.577% at $L=2$ and 69.7% at $L=3$. Twelve sweeps give
5.13% and 5.10% at the same two levels. These are different ways to use
the boundary, with very different sensitivity to $L$.

Complete-cover absolute relative error in percent, with four sweeps
and no boundary conditioning:

| Input | $L=0$ | $L=1$ | $L=2$ | $L=3$ | $L=4$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10×8 domains | 37.11 | 16.54 | 7.675 | 3.550 | 1.713 |
| 10×8 frustrated | 0.6512 | 0.2521 | 0.6478 | 0.1441 | 0.02525 |
| 24×8 domains | 67.11 | 36.27 | 18.35 | 9.730 | 4.659 |
| 24×12 domains | 85.28 | 56.27 | 32.57 | 18.72 | 9.790 |
| 24×12 frustrated | 17.65 | 1.772 | 1.138 | 0.3703 | 0.2091 |
| 6×5×4 uniform | 99.99 | 98.98 | 67.01 | 116.3 | 151.9 |
| 6×5×4 frustrated | 27.81 | 1.787 | 1.469 | 1.181 | 0.02406 |
| 12×5×4 uniform | 100.0 | 100.0 | 93.70 | 785.0 | 1558 |
| 8×6×4 uniform | 100.0 | 99.99 | 88.19 | 514.2 | 924.2 |
| 8×6×4 domains | 99.94 | 99.26 | 95.94 | 84.65 | 58.77 |

Compact $L=3$ gave 0.0179% on the 10×8 frustrated network and 0.0934%
on the 24×12 frustrated network. In the latter case guarded Wynn raised
the complete $L=4$ error from 0.209% to 2.02%. On the 24×12 domain network
it reduced the complete $L=4$ error from 9.79% to 2.86%.

## Full-network PNE

Split every transverse seam with $I=P+Q$. In the retained expansion,
every run of consecutive $Q$ seams spans at most $w$ layers. Each
term therefore factors into sliding slabs separated by low-rank $P$
operators. Slab contractions are local, and rows integrate the signed
terms with a recurrence from one end of the lattice to the other.

Let $M_{ij}$ be the intact contraction of layers $[i,j)$ with projected
endpoints, with the endpoint overlap inverse absorbed into $M_{ij}$.
The all-$Q$ slab matrix $R_{ij}$ follows by subtracting the terms with a
first internal $P$. The prefix vector $F_j$ sums the retained expansion
through boundary $j$.

$$
{\color{blue}R_{ij}}=M_{ij}-\sum_{i<m<j}R_{im}M_{mj},
\qquad
{\color{purple}F_j}=\sum_{i=\max(0,j-w)}^{j-1}F_iR_{ij}.
$$

The implementation contracts each local slab cap pair once for each
projector family. At fixed $w$ and cross-section, the number of slabs
grows linearly in lattice length. The cross-section and $w$ still
govern the cost of the local contractions. The planner chooses among
greedy and sitewise paths subject to a live-entry budget. It measures
uniform rank one, four-sweep BP rank one, and a BP-free rank-two span
formed from the product boundary vectors for fully aligned spins.
[Evenbly, Gray, and Chan](https://arxiv.org/abs/2512.10910)

On the uniform cubes the rank-two span resolved the two ordered phases.
Rank-one PNE, including the version initialized from the same four BP
sweeps, still gave over 97% error with four-layer slabs on all three
uniform cubes. On the frustrated 6×5×4 network the best measured PNE
was 1.31% with the BP4 projector and width four. For 24×12 directional
domains, increasing the uniform-projector slab width from four to
seven reduced error from 33.6% to 1.63%. The four-leg CMI result was
0.733%. The rank-two phase projector gave 14.3% on 8×6×4 directional
domains, compared with 8.54% for eight-leg CMI and 58.8% for the
complete BP series at $L=4$.

## CMI sweep

Slide two-layer slabs along the same axis. After each absorption, carry
$p(A,B)p(C\mid B)$ with a spatially contiguous shared group $B$. Use two
and four shared legs in 2D and four, six, and eight in 3D. Keeping the
shared-leg count fixed exposes the effect of widening the lattice. The
sweep preflights marginal sizes and local contraction trees. It counts
all marginal contractions in the work figures.

Across the three 2D domain sizes 10×8, 24×8, and 24×12, the four-leg
overlap gave 0.0958%, 0.349%, and 0.733% error. Peak live entries stayed
at 328 when length grew and rose to 1,144 when width grew. The 24×12
frustrated case gave 0.00519% at four shared legs. On the 6×5×4 frustrated
case the six-leg overlap gave 0.524%, the eight-leg overlap gave 0.884%,
and the complete BP window series reached 0.0241%.

## Strong-coupling scaling

Errors are absolute relative errors in percent. Elapsed times include
setup for the indicated approximation and exclude the exact
reference calculation. The PNE times include all slab widths up to
the stated limit. BP uses twelve sweeps in one symmetry-paired bond
sector and the complete $L=4$ cover.

| Lattice | Sector BP error | CMI 8 error | Rank-two PNE $w=3$ | Rank-two PNE $w=4$ | CMI 8 time | PNE $w=3$ time | PNE $w=4$ time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6×5×4 | 5.096 | 0.6962 | 1.054 | 0.2003 | 0.187 s | 0.109 s | 2.66 s |
| 12×5×4 | 5.089 | 1.532 | 1.852 | 0.3478 | 0.266 s | 0.262 s | 9.82 s |
| 8×6×4 | 5.084 | 0.8829 | 1.362 | 0.2466 | 0.678 s | 0.192 s | 6.10 s |

Doubling the length from 6×5×4 to 12×5×4 kept the PNE $w=3$ peak
at 132,320 live entries and raised estimated tree work from 102 to
304 million FLOPs. CMI with eight shared legs stayed at 1.70 million
peak entries, with work increasing from 1.32 to 3.55 billion FLOPs.
On the wider 8×6×4 cut the corresponding peaks were 132,704 and
4.19 million entries. PNE $w=4$ used about 4.20 million peak entries
and 3.08–12.2 billion tree FLOPs across the three cubes. The work counts
exclude vector-cap absorption and the small matrix recurrence. The
heavier width-four calculation took longer than the specialized exact
spin transfer on either 5×4 cross-section. On 8×6×4 the specialized
exact transfer took about 15 seconds per case.

## Validation

The four cases shared with the earlier study reproduced the independent
exact references within $1.4\times10^{-13}$ relative and both BP log
series within $1.5\times10^{-13}$. The BP window counts and values also
matched public `PatchContract` on a 5×5 lattice with a hole. For a
4×3 frustrated lattice, every truncation of all three PNE projector
families matched explicit whole-network $P/Q$ enumeration through the
exact endpoint. The patch and BP cluster checks passed 61 tests with
29 skips. The example and report are working-tree changes on `develop`
at `9761ab4`.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python examples/patch_window_scaling.py \
  --output /tmp/pepsy-full-network-scaling.json

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python examples/patch_window_scaling.py \
  --shape 24 12 --family domains --max-width 7 --output /tmp/pepsy-pne-width7.json
```
