# 2026-12-19 — Thin and disconnected Patchwork windows

Thin strips can improve a compact cover at the same maximum window
volume. Disconnected windows with product BP caps give the same
correction as adding their components separately.

- **Scope.** Test width-one windows and disconnected regions for scalar
  Patchwork on positive open lattices with bond dimension two.
- **Benchmark baseline.** Pepsy `develop` at `6f7ffbc`.
  [Patchwork plan](../docs/development/plans/asymmetric-patch-window-strategy.md)

## Thin connected windows

Every rectangular orientation used all fitting stride-one translations.
The cover included intersections across shapes and orientations. Each
case reused the same opposite-pair-normalized BP messages across covers.
We compared a four-sweep budget with parallel BP converged to an L1 update
tolerance of $10^{-12}$. The uniform-start Potts messages were already
stationary. The main audit covered eleven 4×4×4 cubes and three 6×6 squares.
A second audit used four 6×4×4 lattices so length-four strips could slide
along a longer axis.

Each table row reports absolute relative scalar error. Shapes listed
under “2×2×2 plus” are added to the compact base. “Union” includes all
axis permutations of the named shape.

| 4×4×4 cover | Max sites | Unique regions | Estimated work | Five random cubes, median | Potts $J=0.88$ | Potts $J=(1.20,0.45,0.45)$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2×2×2 | 8 | 125 | 105k | 0.01330% | 97.29% | 55.43% |
| 2×2×2 plus 3×2×1 union | 8 | 575 | 314k | 0.002385% | 95.25% | 45.08% |
| 2×2×2 plus 4×2×1 union | 8 | 455 | 242k | 0.002239% | 95.07% | 43.72% |
| 3×2×2 union | 12 | 275 | 339k | 0.000555% | 79.86% | 30.86% |
| 3×2×2 union plus 4×2×1 union | 12 | 605 | 506k | 0.000718% | 79.09% | 29.15% |
| 4×2×2 union | 16 | 200 | 282k | 0.000738% | 74.27% | 25.15% |

Work sums the greedy contraction tree costs and an estimate for applying
BP caps in each distinct region with a nonzero coefficient. On random
seed 17, median warm numeric times were 8.2 ms for the base, 11.5 ms
with one preselected strip orientation, 26.8 ms with all six strip
orientations, 26.7 ms for the 3×2×2 union, and 20.2 ms for the
4×2×2 union. These single-thread timings used cached region coefficients
and paths and fresh local contractions. They exclude setup and BP.
With converged BP, the random-cube medians were 0.01276% for the base,
0.002034% with the thin union, and 0.000457% for the 3×2×2 union.

The 3×2×1 probe ranked the strong axis first in all three anisotropic
cubes. For $J=(1.20,0.45,0.45)$, one chosen 4×1×2 orientation reduced
error from 55.43% to 50.63%. Counting all six short-orientation probes
raised work to 322k, versus 242k for the full thin cover. The one
orientation itself used about 136k work. A known strong direction can
save the probe cost.

On 6×4×4, all length-four strip orientations improved both random
seeds over the base. Restricting to the two long-axis orientations
improved seed 17 and slightly worsened seed 117. With the strong
coupling along the length-six axis, the
long-axis-only strip errors for lengths four, five, and six were
80.70%, 80.45%, and 80.42%. Extending length four to six reduced the
number of signed regions from 641 to 481 because fewer windows fit.
Per-window size and whole-cover cost can move in opposite directions.

## Disconnected regions and bridges

Let $Z_R^{\rm BP}$ be a region's contraction with frozen product caps.
If $A$ and $B$ share no sites or bonds, their capped tensors split
into separate contractions.

$$
{\color{blue}\log Z_{A\cup B}^{\rm BP}}
  = {\color{purple}\log Z_A^{\rm BP}+\log Z_B^{\rm BP}}.
$$

Every overlap $(A\cup B)\cap R$ with a cover region $R$ splits the same
way. Inclusion–exclusion therefore adds the same log correction as
adding $A$ and $B$ separately. Two separated end caps already contained
in compact windows changed the log estimate by zero in the audit.
Two separated strips that did extend the cover changed the strong
Potts cube log estimate by +0.01669, with joint and separate insertion
agreeing within $1.5\times10^{-14}$ across tested cases.

Joining the end caps with one row forms a tree. Adding all translations
of that tree changed log estimates by at most $10^{-5}$ after four
sweeps and $1.5\times10^{-14}$ at convergence across the main audit.
A two-row bridge forms a loop-bearing strip. Sliding it in one
orientation changed the strong Potts cube log estimate by +0.10012.
The same comparison in the anisotropic cube gave +0.10219 for the
strong long axis and +0.00273 for a strip entirely in the weak plane.

To measure coupling through the exterior, we multiplied a virtual index
at each separated end by the positive weights $(1.5,0.5)$. The subscripts
indicate which ends were perturbed in the mixed log response.

$$
{\color{blue}\Delta_{AB}} =
\log Z_{11}-\log Z_{10}-\log Z_{01}+\log Z_{00}.
$$

With both caps fixed to unperturbed BP, the response
of the disconnected region was zero. The full exact network gave
+0.17579 for the strong Potts cube and $-9.40\times10^{-5}$ for
random seed 17.

## Validation

Exact references used a tensor-by-tensor lattice sweep. Independent
Potts spin transfers agreed within $3\times10^{-12}$ relative
tolerance. The audit checked opposite-message overlap, verified the
thin-cover overlap identities by signed region counts, and compared
explicit stride-one covers and disconnected insertions with
`PatchContract` on the square and cube for random seed 17. The
diagnostic scripts and data are in
`/tmp/pepsy-scalar-square-cube-20261219/` as
`window_thin_disconnected.py`, `window_thin_timing.py`,
`window-thin-disconnected.json` and `window-thin-timing.json`.
