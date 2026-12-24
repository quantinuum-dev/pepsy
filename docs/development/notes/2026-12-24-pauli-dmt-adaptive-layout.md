# Rank reserves and storage order for Pauli DMT

A reserve limits optional protection at each split while keeping the full
bond dimension available to represent the result. The
[driver guide](../../api/optimizers/pauli_dmt.md#reserve-rank-for-residual-correlations)
covers the controls and reports. Both the reserve and reordering are opt-in.

## Numerical decision

With mandatory regions fixed, try successive cumulative levels from most
to least protection. For a resolved Schur seed the minimum border cost is

$$
{\color{purple}r_{\rm border}}
= r_{\rm pivot}+r_{\rm left}+r_{\rm right},
\qquad
{\color{blue}r_{\rm available}}=\chi-r_{\rm border}.
$$

The last two contributions are the ranks of the independent off-diagonal
blocks after removing the pivot. The protected SVD seed uses the conservative
sum of protected ranks. Each eligible construction may spend the entire
remaining capacity on its free block. Cutoff, numerical support and refinement
affect the final rank. Mandatory protection can consume the reserve.
Exact passes need no rank allocation decision.

The [reserve tests](../../../tests/test_pauli_dmt_reserve.py) include a
diagonal 85-dimensional target at $\chi=80$. A shared rank-64 pivot left
16 available directions and the returned factors represented the leading
80 entries. A rank-65 pivot failed the 20% reserve. A singular pivot with
two independent strips cost three directions. At $\chi=10$ on a six-site
density, strict pairs consumed nine directions, leaving a shortfall of one.
A weighted four-core transfer tested NumPy and Torch with `min_cover` and
`rank_aware`. All four cases kept triples on the compressed cut and matched
the dense triple marginals within $10^{-12}$.

## Static 5 × 6 comparison

The [layout regression](../../../tests/test_pauli_dmt_layout.py) uses a
28-site snake with $(0,5)$ and $(4,0)$ omitted. Visit the 45 open-grid
edges once each. Protect 108 connected triples, then 18 plaquettes, then
all 269 connected fours. At $\chi=80$ with a 20% reserve the string
thresholds are 80, 64 and 64. Both trace columns count. A visit means
one gate crossing one storage cut.

| Order | Splits | Longest span | Peak strings by level | Visits over threshold by level |
| --- | ---: | ---: | --- | --- |
| Input snake | 155 | 11 | 38 / 80 / 149 | 0 / 89 / 127 |
| Diagonal | 152 | 7 | 29 / 38 / 128 | 0 / 0 / 134 |
| Column major | 129 | 5 | 32 / 68 / 128 | 0 / 15 / 103 |

Diagonal ranked first among seven distinct orders because the planner gives
priority to protecting plaquettes before all connected fours. It increased
the number of over-threshold visits for the last level relative to the input.
Column major had the fewest splits. The preferred order can change with the
circuit, rank budget and tier priorities. String counts estimate pressure
before seeing the state. They do not determine the retained tiers.

The planner groups nonidentity strings by the sets of crossing regions
that contain their support. A pair needs protection when these sets intersect.
This permits a weighted minimum cut without expanding each Pauli labeling.
Counts agreed with the explicit driver plans on 1,600 cut comparisons for
100 random nine-site inventories using both static selections, plus 567
comparisons for the seven orders and three levels above. The large-window
test counts $4^{18}+1$ strings on one balanced cut without constructing them.
Overlapping inventories can still require many distinct sets. Multi-region
flow capacities retain the sparse solver's integer limit.

## Validation scope

**Adopt** the existing rank-revealing solver, weighted cover and `OneDMap`.
The [same-session upstream review](2026-12-24-real-pauli-dmt-review.md#validation-scope)
applies. The implementation adds no backend dispatch or dependency change.
CPU checks used Quimb 1.15.0, Torch 2.14.1, Autoray 0.11.0 and Symmray 0.5.0.
The layout tests cover a directed CNOT, repeated supports and exact logical
evolution on six sites. The 30-site guide example was constructed separately.
No GPU or 120-step trajectory was run for these changes. The
[earlier purity warning](2026-12-24-pauli-dmt-tiers.md#checks-and-limitations)
remains relevant. Compare observables and physicality on matched trajectories
before using the reserve or layout as an accuracy recommendation.
