# Gram pruning and weight redistribution · 2026-12-22

**Keep magnitude pruning as the default.** Gram ranking with refitting
lowered the local squared error by 0.29–0.66% but increased the final
partition-function RMSE in all six settings. It took 2.4–3.4 times as long.

## What the contractions measure

The [branching MPS](2026-12-22-frontier-branching.md) has one adjustable
transition per connected pattern. For a transition $q=(a,r,b)$, let $F_q$
be the boundary with that entry set to one and all other entries **at that
site** set to zero. Equivalently, $F_q=\partial X/\partial w_q$.

$$
{\color{purple}S_q}
=\|X-X_{w_q=0}\|_F^2
=|w_q|^2\,{\color{blue}G_L(a,a)}\,{\color{green}G_R(b,b)}.
$$

The two Grams contract the prefix and suffix of the same boundary with
a second copy, summing matching physical symbols. The score is exact for
one deletion. It omits cross terms between multiple deletions.

1. Build the normalized candidate MPS $U$ from up to 511 connected patterns
   by magnitude and the BP vacuum. Score each pattern once with $X=U$.
2. Protect the vacuum. Take the highest 255 scores and pack them into $X$
   subject to $\chi$ and $b$. Unit edges stay fixed.
3. Optionally sweep the retained weighted edges once from left to right.
   Within a site, visit them in packing order. Update the residual after
   each change.

$$
{\color{purple}\Delta w_q}=
\frac{\langle F_q,{\color{blue}U}-{\color{green}X}\rangle}
{\langle F_q,F_q\rangle},
\qquad
\|U-X_{\rm new}\|_F^2=\|U-X\|_F^2-
{\color{purple}(\Delta w_q)^2}\|F_q\|_F^2.
$$

For one dropped contribution $U-X=w_pF_p$, this transfers
$w_p\langle F_q,F_p\rangle/\|F_q\|^2$ to $q$. Orthogonal contributions
transfer zero. The [implementation](../../../examples/sparse_frontier/gram.py)
contracts $X$ with $U$ and itself. It skips changes at roundoff scale.
The guarantee concerns the current candidate MPS in its BP basis.
The magnitude search can omit useful patterns before Gram ranking.

The sparse cores require no SVD, inverse or physical boundary enumeration.
The extra dense virtual environments can cost $O(mC^2)$ storage for
candidate bond size $C$, which can exceed $\chi$. Updating overlaps
among $n_i$ adjustable entries at one site costs $O(n_i^2)$ in this sweep.
Incremental candidate search still requires full-chain Gram contractions.

## Why a better boundary can give a worse scalar

For an exact boundary $T$ and the exact remaining network $R$, a single
replacement gives

$$
{\color{purple}\hat Z-Z}=
\langle{\color{blue}R},{\color{green}X}-T\rangle.
$$

The Frobenius norm weights all directions equally. The scalar depends on
one signed projection. The [single-cut diagnostic](../../../examples/sparse_frontier/gram_diagnostic.py)
restarts from exact $T$ at each step and contracts the entire future exactly.
It compares the same Gram-selected support before and after refitting,
with $\chi=b=16$. All unmodified cuts reproduce the exact scalar within
$10^{-11}$ relative error. Dense enumeration is confined to this check
and the small [regression tests](../../../examples/sparse_frontier/test_gram.py).

On the 12 squares, 324 cuts required pruning. With a $10^{-12}$ absolute
tolerance on the change in each metric, results were

| Metric | Improved | Tied | Worsened |
|---|---:|---:|---:|
| Squared error against the candidate pool | 294 | 30 | 0 |
| Squared error against the full boundary | 294 | 30 | 0 |
| Absolute relative error in $Z$ | 117 | 1 | 206 |

Single-cut relative RMSE rose from 0.000123% to 0.000138%.
For example, at step 15 of seed 0 the full squared error fell from
$4.6162\times10^{-5}$ to $4.6069\times10^{-5}$ while the signed relative
error in $Z$ moved from $-1.03\times10^{-7}$ to $+1.94\times10^{-6}$.

## Complete sweeps

**Relative RMSE in percent.** Each row uses $D=3$, $K=256$, a candidate
budget of 512 and beam 4096. The two refit columns use the same procedure
with different initial rankings.

| Grid | χ / b | Magnitude | Gram | Magnitude + refit | Gram + refit |
|---|---:|---:|---:|---:|---:|
| 6×6 | 8 / 8 | 0.008351 | 0.008358 | 0.008434 | 0.008435 |
| 6×6 | 16 / 16 | 0.0004655 | 0.0004643 | 0.0006593 | 0.0006581 |
| 6×6 | 32 / 96 | 0.0001350 | 0.0001345 | 0.0001374 | 0.0001364 |
| 3³ | 8 / 8 | 0.01589 | 0.01597 | 0.01612 | 0.01611 |
| 3³ | 16 / 16 | 0.01251 | 0.01251 | 0.01233 | 0.01300 |
| 3³ | 32 / 96 | 0.007377 | 0.008548 | 0.007893 | 0.008985 |

**Median milliseconds including BP.** The last column measures the
percentage reduction in summed squared error against each step's own
normalized pool, immediately before and after the Gram refit.

| Grid | χ / b | Magnitude | Gram | Magnitude + refit | Gram + refit | Local reduction |
|---|---:|---:|---:|---:|---:|---:|
| 6×6 | 8 / 8 | 60 | 113 | 179 | 193 | 0.295% |
| 6×6 | 16 / 16 | 68 | 133 | 215 | 230 | 0.393% |
| 6×6 | 32 / 96 | 74 | 141 | 224 | 240 | 0.369% |
| 3³ | 8 / 8 | 79 | 155 | 222 | 246 | 0.661% |
| 3³ | 16 / 16 | 108 | 188 | 273 | 291 | 0.485% |
| 3³ | 32 / 96 | 142 | 220 | 316 | 341 | 0.445% |

[Benchmark](../../../examples/sparse_frontier/gram_bench.py) and
[run instructions](../../../examples/sparse_frontier/README.md#quick-start).
204 paired evaluations on 12 open squares (seeds 0–11, saved Cotengra
order) and five open cubes (900–904, layer order). Positive independent
uniform inputs, common BP messages and exact greedy references per sample.
No unresolved beam bounds. The metric is
$100\sqrt{\operatorname{mean}[(\hat Z/Z-1)^2]}$. Warm CPU runs used
one BLAS thread, shuffled trials and precomputed plans. The sample is too
small to establish a general ranking.

**Next test.** Estimate the remaining network from a reverse sparse sweep.
Use the exact cuts above to check whether its signed overlaps predict
the effect of removing a transition before using them for selection.

**Compatibility.** Example prototype only. Reused the
[upstream audit](2026-12-22-patch-frontier.md#upstream-audit) in the same
environment. NumPy 2.5.2 and SciPy 1.18.0 provide the real CSR reshapes,
indexed writes and sparse products. No public package or dependency change.
