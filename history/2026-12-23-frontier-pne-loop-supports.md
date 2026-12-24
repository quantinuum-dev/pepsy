# 2026-12-23 — Loop content of the seven-cut approximation

Branch `develop` at `7a60908b` with existing working-tree changes.
Diagnostic calculations only, no package edits, staging, commit or push.
Used the [paired driver](../examples/sparse_frontier/evenbly.py) and the
[blocked-model settings](../docs/development/notes/2026-12-23-frontier-evenbly.md).

## First possible omitted support

For the seven BP projectors of [Fig. 13(a)](https://arxiv.org/pdf/2512.10910#page=10)
the error is precisely the contraction with $Q=I-P$ on all seven bonds.
Expand the remaining 24 bonds in $P+Q$. At an exact BP fixed point a
single excited incident bond gives zero. The mandatory edges have ten
vertices of degree one. No remaining edge joins two of those vertices,
so every allowed residue needs at least ten more excited edges. The
14-edge perimeter plus the three edges across the central row attains
the bound of $7+10=17$. Symmetries can further suppress allowed terms.

A row-major enumeration processed each bond once at its earlier endpoint,
rejecting degree one as each vertex was completed. Forcing the seven
cuts gave 64 allowed supports at degree 17 and none below. These are
binary supports including disconnected configurations, before summing
excited directions or imposing extra tensor symmetries.

## Numerical checks

Direct contraction of the all-$Q$ residue relative to $Z$ gave
$1.6554983\times10^{-5}$ for critical Ising and $3.7753068\times10^{-8}$
for AKLT, consistent with the difference from the seven-term sum.
For 64 other seven-edge sets (NumPy default RNG seed 835, each set sampled
without replacement in index-map order), median absolute relative
residues were $7.14\times10^{-5}$ and $1.61\times10^{-6}$. This checks
accuracy only. Arbitrary choices may have different contraction costs.

For Gram $K=256$, record each actual forward selection and replay it
on the 12 individual plaquettes. For each plaquette sum its $15^4$
excited assignments with vacuum elsewhere, before and after the masks.
The missing signed plaquette sums divided by $Z$ were $1.025\times10^{-4}$
and $3.389\times10^{-4}$ respectively. They account for 8.60% and 1.36%
of the total signed deficits on these two inputs. This decomposes the
observed approximate contraction with its selections held fixed. It
does not predict the result of reranking with a protected plaquette set.
