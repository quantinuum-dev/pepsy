# 2026-12-19 — CMI and PNE for sliding-window contractions

The [full-network scaling benchmark](2026-12-19-full-network-pne-cmi-scaling.md)
compares end-to-end PNE and CMI with the complete BP window series. This
entry measures PNE truncation at a single seam after exact half-network
contractions.

The widest tested CMI overlap gave 0.696% scalar error on the strong
6×5×4 cube. On the same cube, the three-term PNE join gave 80.1% error,
the 15-term join gave 21.7%, and a rank-two projector built from the
two aligned spin configurations gave 4.98%.

The [benchmark example](../examples/patch_window_cmi_pne.py) reuses the
16 positive scalar cases and spin-transfer references from the
[larger-window benchmark](2026-12-19-larger-patch-window-series.md).
The working-tree prototype is based on `develop` at `9761ab4`.

## Window selection and combination

Hold four synchronous BP sweeps fixed. Start with the compact $L=2$
cover. Compare eight spatially spread elongated placements with eight
selected by a local CMI score. Each candidate has four layers along its
long axis. Its score averages $I(A;C\mid B)$ over complementary halves
of the middle seam $B$, with $A$ and $C$ the two outer internal seams.
The probe closes the window with the same frozen BP caps. Each complete
candidate uses two probe contractions. On punctured cases, only intact
elongated placements enter this selection. The full union still includes
clipped placements.

The orientation mean takes the geometric mean of estimates from all
placements of one elongated orientation at a time, each added to the
compact cover. The union takes all placements together and applies
inclusion–exclusion to the shared intersections. On the strong cube the
union reduced error from 80.3% to 67.0%, using 1,144 region contractions
against 2,916 across the orientation mean. Across the 16 inputs, the
union had lower error in 13 cases. For the eight-window budget, CMI won
nine cases, tied two, and lost five to spatial spreading. On the 10×8
frustrated inputs the median went from 0.427% with spreading to 1.05%
with CMI. The CMI selection used 172 extra probe contractions and 0.31 s
on the strong cube.

## Boundary and join

The BP-free sweep slides a two-layer slab along the first axis, absorbs
each tensor once, and fits two overlapping marginals on each outgoing
cut. For normalized positive cut weights, the KL loss of this
conditional product is the group CMI.

$$
{color{blue}\widehat p(A,B,C)}
= p(A,B)\,p(C\mid B),
\qquad D_{\rm KL}(p\Vert\widehat p)={\color{purple}I(A;C\mid B)}.
$$

The adaptive option uses Pepsy's maximum pairwise CMI score to choose
among covers with the same marginal sizes. The fixed options use
disjoint groups, then 2 and 4 shared legs in 2D or 4 and 8 in 3D.
When a hole leaves too few legs for a two-group split at the requested
overlap, the sweep retains the joint boundary at that cut.

On the strong cube the four- and eight-leg fixed sweeps both used nine
contractions. The estimated work increased from 145 million to
1.32 billion FLOPs. The same-size adaptive four-leg sweep also gave
9.78% error and used 521 contractions including its probes.

For the PNE diagnostic, build the exact spin-transfer weights on each
side of the center seam and apply explicit virtual projectors there.
Use $P_i=\mathbf 1\mathbf 1^\mathsf{T}/2$ and products of these projectors
over two disjoint groups $A$ and $C$. Leave the shared group live.

$$
Z={\color{blue}Z(P_A)+Z(P_C)-Z(P_AP_C)}
  +{\color{purple}Z[(I-P_A)(I-P_C)]}.
$$

Choose the groups geometrically or with pairwise CMI on a two-layer halo.
Then split each exclusive group in two and evaluate the corresponding
combinatorial PNE. The join measurements use exact half-network weights,
so they measure seam truncation and carry the cost of forming both halves.
The two-mode control projects the fused seam onto the span of two product
vectors constructed from the all-up and all-down spin configurations.
It uses zero-field ferromagnetic couplings and no message passing.
[Evenbly, Gray, and Chan](https://arxiv.org/abs/2512.10910)

The strong-cube PNE refinement raises the maximum number of live seam
legs per term from 12 to 16 out of 20. The two-mode projector gives
20.6% error on the punctured cube and 45.5% and 50.6% on the uniform and
punctured squares. Its span is fixed by the two aligned configurations.

## Exact-reference results

The entries are absolute relative errors in percent. Domain and
frustrated rows give the median over seeds 17, 83, and 117. The BP
window column gives the complete $L=2$ inclusion–exclusion cover.

| Input | BP windows | CMI disjoint | CMI narrow | CMI wide | PNE 3 terms | PNE 15 terms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10×8 uniform | 17.35 | 39.36 | 3.019 | 0.2654 | 3.892 | 0.2609 |
| 10×8 hole | 7.518 | 23.17 | 0.8485 | 0.04892 | 0.8502 | 0.1452 |
| 10×8 domains | 8.068 | 22.99 | 1.310 | 0.09937 | 3.081 | 0.3036 |
| 10×8 frustrated | 0.2425 | 10.73 | 0.1764 | 0.003181 | 0.6251 | 0.1448 |
| 6×5×4 uniform | 67.01 | 93.01 | 9.779 | 0.6962 | 80.15 | 21.67 |
| 6×5×4 hole | 63.66 | 84.72 | 9.749 | 1.226 | 24.27 | 1.420 |
| 6×5×4 domains | 72.80 | 78.60 | 18.76 | 3.690 | 69.10 | 17.02 |
| 6×5×4 frustrated | 1.266 | 19.03 | 1.049 | 0.2920 | 0.6199 | 0.02893 |

The wide CMI overlap improved all 16 narrow-overlap estimates. At
matched widths, the adaptive sweep improved two estimates and matched
the other 14. CMI screening selected the same two-group PNE join
estimate as the fixed geometry in all 16 cases. Refining the partition
improved all 16 PNE joins with a larger term count and wider active cut.
On the strong cube, computing the two exact half weights took about
0.65 s. Scoring the local PNE groups took about 0.74 s.

## Validation

The new spin-transfer references agree with the earlier independent
tensor sweep within $1.4\times10^{-13}$ relative. An independent signed
mode contraction of the PNE residue restored the exact scalar within
$3.7\times10^{-15}$ relative on the 16 inputs. The three-term seam
estimates matched Pepsy's public `partitioned_expand(run_bp=False)`
within $1.1\times10^{-13}$ on the eight squares and two 4×3×3 controls.
The fused rank-two control matched an explicit virtual-boundary QR
projection within $5.0\times10^{-14}$ on a 4×3×3 uniform control.

The patch and BP cluster suites passed 61 tests with 29 skips. A targeted
patch and Symmray selection passed 28 tests with 11 skips. Ruff and
whitespace checks passed. The benchmark and handoff are uncommitted.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python examples/patch_window_cmi_pne.py \
  --output /tmp/pepsy-cmi-pne.json
```
