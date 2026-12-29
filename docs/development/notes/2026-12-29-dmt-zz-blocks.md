# Block QR for fixed ZZ intervals

The shared [interval kernel](../../../src/pepsy/operators/_dmt_zz.py)
groups the four channels of a ZZ conjugation during canonicalization.
The [protected split](../../api/operators/mpo_dmt.md) still receives
the entire canonical cut.

## Endpoint coordinates

Let $P$ conjugate by $Z$, $D$ denote the anticommutator with $Z$ divided
by two, and $J$ the commutator divided by $2i$. In the stored Pauli
coordinates the far endpoint uses the ordered maps

$$
{\color{blue}((I+P)/2,D)} \quad
{\color{purple}((I-P)/2,J)}.
$$

The first pair has output on $I,Z$ and the second on $X,Y$. The weight
changes the two entries of $D$ to $\alpha$ and $1/\alpha$ and preserves
this separation. In ordinary matrix-unit coordinates the corresponding
diagonal maps use four independent output projectors.

Write the flattened far maps as columns of $F$, the near maps as rows of
$N$ and the new basis as columns of $B$. Extract the coefficient matrix
$C$ from independent entries of $F$. Require $BC=F$ and $B(CN)=FN$
entrywise in storage precision before replacing the endpoints by $B,CN$.
This check uses a bilinear contraction. It handles either direction,
rechecks mutable transfers, and falls back on any mismatch.

The [identity bridge](2026-12-29-dmt-direct-schur.md#identity-transport)
keeps the groups disjoint. For a uniform interior bond $\chi$, a
$16\chi\times4\chi$ QR becomes two $8\chi\times2\chi$ QRs in Pauli
coordinates. This takes one quarter of the leading QR arithmetic.
The code reassembles dense isometries for the return sweep. At a square
center $M$, the opposite tensor is already isometric and $M=IM=MI$.
Omitting the identity during projection and expansion saves a second
factorization. Rectangular centers still need the thin factors.

## Measurements

Compared with block dispatch disabled on the same inputs. The baseline
was Pepsy 06e7636e. The 98-site tests used step-50 checkpoints, one Torch
CPU thread, float64, $\chi=128$, $\alpha=0.25$, strict optimized DMT,
automatic relative cutoff and zero refinement sweeps. The table gives
median process CPU seconds for two trials per method in alternating order
(dense, grouped, grouped, dense). Single gates used $e^{0.05iZZ}$ and
excluded setup, the move to the starting endpoint and final readout.

| State and protected regions | Dense QR (s) | Block QR and square reuse (s) |
| --- | ---: | ---: |
| h2 pairs, 39 to 58 | 4.30 | 3.02 |
| h4 pairs, 58 to 39 | 5.40 | 3.39 |
| h1 triples, 51 to 46 | 1.19 | 0.80 |
| h2 pairs, 103 consecutive gates | 10.54 | 7.24 |

The prefix included center moves, 98 one-site gates and five ZZ gates
crossing 50 bonds. Three distant gates used blocks. After undoing the
weight, the largest entry difference over 176 pair and 474 triple
density matrices was below $2.51\times10^{-14}$ for the prefix and
$1.62\times10^{-13}$ for the individual transfers. The reviewed kernel
repeated the prefix in 10.46 and 7.24 seconds with the same differences.
These comparisons measure agreement with the previous approximation.
They cover part of one step. Full trajectories and GPU speed are untested.

The dispatch threshold uses live state dimensions. An eight-site
transport-only CPU probe of the weighted prototype broke even near
$\chi=16$ and reached $1.64\times$ at 32. The automatic path requires
at least one crossed bond of dimension 32 or more. The crossover can
depend on hardware and BLAS. A change of gauge can affect the selected
subspace at a degenerate truncation boundary.

The [regressions](../../../tests/test_dmt_zz_blocks.py) compare both
directions against dense conjugation and explicit transfer expansion,
including real truncation, physical marginals, center isometries, input
mutation, rollback and Torch gradient guards. A separate six-site
Torch probe lowered the dispatch threshold for testing. Across 24 gates
at $\chi=12$, entries agreed within $8.18\times10^{-15}$ in weighted,
unweighted and matrix-unit coordinates. Each four-gate untruncated
comparison with dense evolution agreed within $10^{-16}$.

## Compatibility

**Adopt** the [existing upstream review](2026-12-29-pauli-dense-gates.md#compatibility-review)
and the registered thin QR. On 29 December the Quimb 1.15.0 and 1.16.0
environments with Autoray 0.8.4 and 0.11.0 both reconstructed the NumPy
and Torch $8\times4$ QR probes within $4.2\times10^{-15}$ entrywise.
**Defer** changes to backend registration, Cotengra and Symmray.
No new dependency or compatibility shim is needed.
