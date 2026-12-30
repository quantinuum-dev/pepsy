# Hubbard CCS beyond F4, 2026-12-30

This first calculation used full perimeter regions on both grids.
The [closed-walk check](2026-12-30-hubbard-perimeters.md) accounts
for the 6×6 discrepancy below. Use `--perimeter-rule cover` to repeat
the original 6×6 calculation.

The [loop example](../../../examples/ccs_hubbard_loops.py) gives a **4×4
staggered magnetization error of 1.66632e−7** at $Jt=1.2$, consistent
with [Table I](https://arxiv.org/pdf/2612.29058#page=7). It uses the
[square quench](../../../examples/ccs_hubbard.py) at π flux with one
vacancy, $U/J=8$ and three steps of $J\Delta t=0.4$.

## Which supports enter

For lattice size $N$, the regional contribution and its connected weight
follow [Eqs. (12) and (13)](https://arxiv.org/pdf/2612.29058#page=4).

$$
{\color{blue} F(R)}=\frac{1}{N}\sum_{(x,y)\in R}
(-1)^{x+y}\langle n_{xy,\uparrow}-n_{xy,\downarrow}\rangle_R,
\qquad
{\color{purple} W(S)}=\sum_{R\subseteq S}(-1)^{|S|-|R|}{\color{blue}F(R)}.
$$

The [core simulator](../../api/optimizers/fermionic_ccs.md) restricts
the original ordered circuit to $R$. Disconnected components contribute
additively for this observable. We combine signed integer coefficients
before evolving any of the changed regions.

- **Perimeters.** [Appendix D](https://arxiv.org/pdf/2612.29058#page=20)
  leaves open how to include subsets of a newly added ring. We add each
  missing rectangular perimeter of at most 14 edges to the overlapping
  F4 cover. This includes all previously uncovered subsets of the ring.
  On 4×4, adding only $W(S)$ for the outer ring gave a change of
  $7.88\times10^{-10}$, leaving error $2.55\times10^{-7}$.
- **Walks.** On 6×6, add $W(S)$ for each uncovered eight- or nine-site
  support of a closed walk of at most 14 hops, once per support. Every
  connected eight-site support works by doubling a spanning tree. A
  nine-site tree needs 16 hops. If a cycle exists, traverse it once and
  visit the remaining sites along doubled tree edges. A grid cycle of
  length $\ell\ge4$ gives $18-\ell\le14$ hops.

## Numerical checks

| Grid | Addition | New supports | Regions with changed weight | Change in $M_s$ |
| --- | --- | ---: | ---: | ---: |
| 4×4 | Rectangular perimeters | 1 | 9 | +0.0000000887749 |
| 6×6 | Rectangular perimeters | 29 | 261 | +0.000180632057 |
| 6×6 | Eight-site walks | 3,672 | 8,456 | +0.013342538419 |
| 6×6 | Nine-site walks | 7,008 | 21,820 | −0.024043290929 |

The [earlier 4×4 runs](2026-12-29-hubbard-ccs.md#square-lattice-at-π-flux)
gave F4 $0.609218555753$ and full-sector $0.609218811160$.
The measured perimeter change gives $0.609218644528$. We also checked
the signed changes against the difference of two custom region covers.

For 6×6, we computed the F4 baseline and the changes separately in
double precision. The last two increments reproduce the published
changes at the precision of the printed values. **The cumulative
values differ** by about $1.2\times10^{-5}$ from
[Appendix D](https://arxiv.org/pdf/2612.29058#page=20).

| Included through | Measured $M_s$ | Appendix D |
| --- | ---: | ---: |
| F4 | 0.681637783 | — |
| Rectangular perimeters | 0.681818415 | 0.68183 |
| Eight-site walks | 0.695160953 | 0.69517 |
| Nine-site walks | 0.671117662 | 0.67113 |

Three CPU workers computed the 265 distinct F4 circuits for 283 weighted
regions. Reassembling those moments through the public solver agreed
within $2.2\times10^{-14}$ for every joint occupation. We also built a
second cover from F4 and all 29 extra perimeters. All 261 changes in
integer weights agreed. Reusing the F4 moments and evolving the additional
circuits, that cover gave $0.681818414732109$ before the walk changes.
The discrepancy is present at the perimeter stage and exceeds rounding
to five decimals. Its cause is unresolved.

## Reproduction

Run from the repository root. Planning counts regions without evolution.
Use the incremental mode to skip the expensive F4 baseline, or omit that
flag to compute cumulative values. The largest F4 ket alone occupies
632 MiB in complex128. One CPU thread took 208 seconds for the three
6×6 increments in this run.

~~~bash
python -m examples.ccs_hubbard_loops --side 4 --time 1.2
python -m examples.ccs_hubbard_loops --side 6 --plan-only
python -m examples.ccs_hubbard_loops --side 6 --time 1.2 --increments-only
~~~

[Focused tests](../../../tests/test_ccs_hubbard_loops.py) check the
4×4 error, overlap geometry, walk bound, disconnected subsets and 6×6
counts. These results cover staggered magnetization at one target time.
