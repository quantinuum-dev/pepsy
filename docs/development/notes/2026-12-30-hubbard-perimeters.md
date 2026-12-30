# Which Hubbard perimeter supports enter the sum?

With a fourteen-hop limit on **each new support**, Pepsy reproduces all
three printed 6×6 staggered magnetizations in
[Appendix D](https://arxiv.org/pdf/2612.29058#page=20). The
[loop example](../../../examples/ccs_hubbard_loops.py) defaults to this
rule for 6×6 and to a full perimeter region for 4×4. Both use the same
three-step π-flux quench at $Jt=1.2$ with $U/J=8$.

## Why the totals changed

The F4 cover misses 29 rectangular perimeters of at most fourteen edges.
They are nine 4×4, eight 3×6 and twelve 4×5 placements, including
rotations. Each is a chordless cycle, so a connected proper subset is a
path. Its shortest closed walk goes out and back along every edge.

$$
{\color{blue}2(k-1)}\le {\color{purple}14}
\quad\Longleftrightarrow\quad k\le 8
$$

Here $k$ counts sites on a path. After excluding subsets already in F4,
**80 paths** of eight sites pass this test. All 29 whole cycles also pass.
Each distinct support contributes its connected weight once, as defined
in [Eq. (12)](https://arxiv.org/pdf/2612.29058#page=4). The walk selects
sites. Every selected region still uses its full interacting circuit.

| Addition to the same 6×6 F4 run | Change in $M_s$ | Cumulative $M_s$ | Appendix D |
| --- | ---: | ---: | ---: |
| F4 baseline | | 0.681637782675 | |
| Cycles and eligible paths | +0.000191718537 | 0.681829501211 | 0.68183 |
| Remaining 3,672 eight-site supports | +0.013342538419 | 0.695172039630 | 0.69517 |
| Remaining 7,008 nine-site supports | −0.024043290929 | 0.671128748701 | 0.67113 |

The paths contributed $+1.9171728071\times10^{-4}$ and the complete
cycles $+1.2558\times10^{-9}$. Adding each perimeter as a full region
via Eq. (13) instead gives $0.681818414732$ at the first stage. This
also includes open paths of 9–13 sites. Nine-site paths alone contribute
$-1.24078\times10^{-5}$. The longer paths partly cancel that change.
This accounts for the earlier discrepancy in double precision without
changing the circuit or F4 baseline.

## Separate 4×4 check

[Table I](https://arxiv.org/pdf/2612.29058#page=7) reports a 4×4 error
of $1.67\times10^{-7}$. The [full-region calculation](2026-12-30-hubbard-loops.md)
gives $1.66632\times10^{-7}$. The closed-walk rule keeps only the outer
cycle and gives $2.54619\times10^{-7}$. Clipping 6×6 perimeters to the
central square and taking only their connected weights retains the
cycle and four ten-site paths, giving $1.60619\times10^{-7}$.
The paper leaves the subset convention implicit. The two defaults
reproduce the respective printed results, and the example exposes
both choices for comparison.

## Verification

We evaluated the 1,085 changed perimeter terms using saved regional
moments and additional CPU runs of the restricted circuits. For this
check we reused equivalent path values. A path has no flux, so hopping
signs can be gauged away. The position of the vacancy and the relative
order of adjacent hops determine its staggered sum up to reflection
and global spin exchange. Fresh runs for lengths 10–13 with and without
the vacancy agreed within $5\times10^{-16}$.

As a separate check we evolved all 1,085, 8,456 and 21,820 weighted
regions of the three increments directly on two CPU workers. Adding
them to the archived F4 baseline gave 0.681829501211313,
0.695172039630385 and 0.671128748701409. The
[tests](../../../tests/test_ccs_hubbard_loops.py)
recompute the 80 path contributions and reuse the expensive cycle,
F4 and remaining walk sums for the cumulative comparison.

~~~bash
python -m examples.ccs_hubbard_loops --side 6 --plan-only
python -m examples.ccs_hubbard_loops --side 6 --time 1.2 --increments-only
python -m examples.ccs_hubbard_loops --side 6 --time 1.2 --increments-only --perimeter-rule cover
~~~

Omit the increments-only flag to evolve the F4 baseline too.
