# Patchwork window selection and series expansion

Patchwork starts with all orientations of the compact sliding windows,
then adds elongated windows where they contribute a large correction.
The resulting adaptive patch-window series is rectangular in 2D and
cuboidal in 3D.

**Status.** Proposed strategy for open square and cubic networks with
positive tensors and only virtual bonds. The starting evidence comes
from the [asymmetric-window benchmark](../../../history/2026-12-19-asymmetric-patch-window-series.md)
and the [BP sweep benchmark](../../../history/2026-12-19-patch-window-bp-sweep.md),
run against Pepsy `develop` at `6f7ffbc`.

## Fix the boundary, then grow the cover

1. Start with uniform virtual-bond messages and run four synchronous BP
   sweeps as an initial budget for random positive networks. Normalize
   opposite message pairs to mutual overlap one.
2. Reuse the same directed messages at every level. For each chosen
   orientation, slide the window with stride one over every position
   where it fits in the whole lattice. Contract the resulting union
   with multiplicative inclusion–exclusion, including intersections
   between different orientations.
3. Evaluate all fitting compact orientations at the current level. Use
   the directional corrections from smaller windows to decide which
   elongated orientations to probe.

Four sweeps is a benchmark starting point. Check the BP budget in a
separate run with the same cover when the problem needs a different
boundary. The [PatchContract API](../../api/boundary/sweeps.md) accepts
explicit messages for the scalar region product.

## Choose the windows

Define the order by $L=\sum_i(w_i-2)$ for a window with side lengths
$w_i$. Each row lists the shapes introduced at that order. Consider
each distinct axis permutation that fits the lattice. The compact
shapes appear first. Retain admitted shapes at later levels.

| Order | 2D shapes | 3D shapes |
| --- | --- | --- |
| 0 | 2×2 | 2×2×2 |
| 1 | 3×2 | 3×2×2 |
| 2 | 3×3, then 4×2 | 3×3×2, then 4×2×2 |
| 3 | 4×3, then 5×2 | 3×3×3, then 4×3×2 and 5×2×2 |

Let $F_w$ be the log scalar from the complete stride-one cover of
shape $w$. Compare $|F_{3,2}-F_{2,2}|$ with $|F_{2,3}-F_{2,2}|$ before
probing a 4×2 or 2×4 window. In 3D, compare the analogous three
increments from 2×2×2 to the 3×2×2 orientations. Probe the most
promising extension first and keep it when its measured correction
justifies the contraction work. Count every probe in the reported cost.

## Form the patch-window series

Let $S_L$ be the cumulative log scalar at level $L$. The series starts
at $S_0$ and adds the correction $S_L-S_{L-1}$ at each later level.
For example, in 3D the first two estimates are

$$
{\color{blue} S_0} = F_{2,2,2},
\qquad
{\color{blue} S_1} = F_{3,2,2} + F_{2,3,2} + F_{2,2,3} - 2F_{2,2,2}.
$$

At level 2 in 2D, the complete series is

$$
{\color{blue} S_2}
= F_{3,3}
  + {\color{purple} (F_{4,2}-F_{3,2})}
  + {\color{purple} (F_{2,4}-F_{2,3})}.
$$

The brackets count only the contribution added by the elongated
orientation. In 3D, extending the union of 3×3×2 orientations with
4×2×2 along the first axis similarly adds $F_{4,2,2}-F_{3,2,2}$.
For larger or mixed covers, combine the signed region counts of the
union so shared intersections are counted once.

## Probe thin windows within the same budget

A 4×2×1 strip, including the 2×1×4 orientation, uses eight tensors
and can include loops that extend farther than a 2×2×2 window.
Treat width-one shapes as optional additions to the current series
level. With fixed BP caps, adding all translations of one 4×2×1
orientation to the base cover contributes

$$
{\color{purple}\Delta S}
= F_{4,2,1}-F_{2,2,1}.
$$

After the 3×2×2 orientation union, the same addition contributes
$F_{4,2,1}-F_{3,2,1}$. Rotate the indices for other orientations and
combine signed counts when adding several strips together. Evaluate a
strip when the direction is promising and check its total cost,
including probes and intersections. In the cube benchmark, probing
all six shorter orientations cost more than evaluating the full thin
cover. Single-file chains gave only roundoff corrections at BP
convergence. [Thin-window benchmark](../../../history/2026-12-19-thin-and-disconnected-patch-windows.md)

For a disconnected window with no bond between its components, frozen
product BP caps factor across those components. Its cover correction
equals the sum of the component corrections, so use the components
directly. A connected strip can capture additional loop contributions.
A disconnected approximation that captures interactions through the
exterior needs a joint boundary across the components.

Filled planar windows gave larger corrections than hollow rings in
the positive-lattice audit. Sampling a few strip placements identified
the strong axis in homogeneous anisotropic cases. On heterogeneous
random cubes, a small local strip budget saved work while the full
orientation union gave lower median error.

Factor disconnected overlap regions before contracting. At a BP fixed
point, remove degree-zero and degree-one vertices, retain their
singleton factors, and merge identical surviving cores in the
inclusion–exclusion sum. With a short BP budget, check agreement of
the outgoing message with the frozen cap up to its scalar factor, or
bound the error introduced by leaf removal. [Sparse-window and pruning benchmark](../../../history/2026-12-19-sparse-patchwork-windows.md)

## Extrapolate and check

Keep the raw estimate $S_L$ at every level. To test extrapolation,
apply Gray-style Wynn to $S_0,S_1,\ldots$ and record the extrapolated
value alongside the raw series. Stop expanding when a full-lattice
window can be contracted exactly. [Gray et al., Wynn extrapolation](https://arxiv.org/html/2510.05647v3#S3)

For validation, compare compact-only, selected elongated, and complete
shape families against exact scalar references wherever available.
Report the largest window, unique region contractions including probes,
elapsed time, and relative error for both the raw and extrapolated
scalars.

On the anisotropic square, the favored 4×2 orientation reduced error
from 1.29% to 0.497%, versus 0.491% with both elongated orientations.
On the strongly coupled 4×4×4 cube, the complete level-3 family reduced
error from 40.4% to 18.6% compared with 3×3×3 windows alone. Wynn helped
on the anisotropic square, while one strong-cube extrapolation increased
error from 30.0% to 435%. Keep the raw series as the baseline.
[Benchmark and derivation](../../../history/2026-12-19-asymmetric-patch-window-series.md)

On larger, inhomogeneous lattices, keep compact and complete ladders
as separate estimates. Use bounding-box order $L$ for punctured
lattices and form intersections from the sites actually present.
The complete ladder improved the 10×8 domain and hole cases and
the 6×5×4 frustrated median. On the strong uniform 6×5×4 control,
the complete series overshot after level 2. Splitting a central
virtual bond and preparing a BP boundary per sector gave a much
smaller error at lower order. A small BP residual alone did not
predict patch accuracy on the domain cases. [Larger lattice benchmarks](../../../history/2026-12-19-larger-patch-window-series.md)
