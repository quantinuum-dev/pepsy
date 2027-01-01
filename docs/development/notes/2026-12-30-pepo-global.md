# Single-layer pair constraints and SU loop closures

The [PEPO replay API](../../api/optimizers/pepo.md#single-layer-pair-protection)
now chooses the norm and the trace environments independently. SU spectra
can close a weighted norm patch with no BP iterations. A single layer of
identity slices supplies the density constraint. Keeping the trace
accurate did not always improve the final pair densities.

## Two different contractions

For a gate in column $y$, contract traced columns to its left and right
into MPSs $L$ and $R$. Contract the active column between them, replacing
the gated sites by their unweighted exterior QR factors $Q_A,Q_B$.
For an ordinary spectator tensor $A$, the trace slice in the orthonormal
Pauli basis is $\sqrt{2}A^I$. Omitting the common scalar, the result is

$$
{\color{blue}T_{ij}} =
\operatorname{contract}\!\left(
  L,\ \{\ldots,Q_A^i,Q_B^j,\ldots,A^I,\ldots\},\ R
\right).
$$

The virtual links along $L$ and $R$ carry correlations between the two
sites. Multiplying two independent endpoint vectors would force
$\operatorname{rank}T\le1$. For the weighted error, the
[double-layer Gram matrix](../../api/optimizers/pepo.md#what-the-refinement-guarantees)
uses all four physical components on each spectator. Replacing that
Gram matrix by the trace slice would leave many errors invisible.

With $X_{ip,jq}=\sum_{t=1}^k A_{ipt} B_{jqt}$ and $T=U\Sigma V^\dagger$,
the pair readout before undoing physical weights has the form

$$
{\color{blue}C_T(X)}_{pq} =
\sum_{h,t}{\color{purple}\sigma_h}
\left(\sum_i U_{ih}A_{ipt}\right)
\left(\sum_j\overline{V_{jh}}B_{jqt}\right).
$$

This is a sum of at most $k\operatorname{rank}T$ outer products.
In exact arithmetic this count is also sufficient for a prescribed
pair. Assign each singular term of the desired pair to a distinct
$(h,t)$, embedding its factors along $\overline U_{:h}$ and $V_{:h}$
and dividing each factor by $\sqrt{\sigma_h}$. Orthogonality cancels
cross terms. Small $\sigma_h$ can cause severe norm growth.

The [joint solver](../../../src/pepsy/optimizers/_pepo_joint.py)
first tries corrections that retain one weighted SVD span. For a
fixed orthonormal right factor, the linear system in each physical
row has four equations with coefficients
$D_{q,it}=\sum_j T_{ij}B_{jqt}$. Least squares gives the shortest
correction. The solver also attempts the constructive split when
both span repairs fail or $k<4$. Feasibility is checked again with
the rebalanced factors in physical coordinates. A growth guard is
optional. There is no global optimality or positivity guarantee.

## Independent checks

The [tests](../../../tests/test_pepo_plaquette.py) cover both norm
choices, real Pauli and complex computational storage, nonunitary gates
and reversed site order. On 2×4, the gate starts with a six-site patch.
One extra shell covers all eight sites. The weighted error then agrees
with explicit enumeration of the dense Pauli coefficients within
$10^{-12}$. With the exact trace map or a dimension-16 boundary the
unnormalized active pair agrees with dense evolution within $10^{-11}$
even with the smaller norm patch.

Other checks cover a 14-site patch on 4×4, custom tags, boundary cache
invalidation, SU closure versus direct insertion of $\sqrt{\lambda}$,
and rollback on an exceeded contraction budget. A 2×2 example realizes
a rank-four pair at $\chi=2$ through two independent exterior modes.
At $\chi=1$ the constraint is infeasible. On the Ising product start,
the first entangling gate already requires four directions when the
trace environment has rank one. The example reports this failure per
method at $\chi=2$.

## 4×4 Ising replay

All rows use $\alpha=0.4$, $\Delta t=0.25$, the same ordered Strang
gates, and two sweeps over the immediately adjacent plaquettes.
RMS measures the Frobenius error of the 24 trace-normalized final pair
densities against the exact statevector. Trace error is measured
separately before normalization. Times are single CPU replay measurements
excluding readout. They vary with host load.

| $\chi$ | Steps | Trace constraint | SU RMS | BP RMS | SU trace error | BP trace error |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 4 | 4 | None | 0.036891 | 0.041550 | 0.03634 | 0.05945 |
| 4 | 4 | MPS 2 | 0.033165 | 0.039259 | 0.01280 | 0.01378 |
| 4 | 4 | MPS 16 | 0.033337 | 0.041875 | $7.8\,10^{-14}$ | $2.5\,10^{-14}$ |
| 4 | 8 | None | 0.102864 | 0.102995 | 0.10861 | 0.06057 |
| 4 | 8 | MPS 16 | 0.209799 | 0.845497 | $1.6\,10^{-13}$ | $9.0\,10^{-14}$ |
| 8 | 4 | None | 0.008389 | 0.007302 | 0.00566 | 0.00801 |
| 8 | 4 | MPS 16 | 0.007970 | 0.007022 | $3.0\,10^{-6}$ | $5.4\,10^{-8}$ |
| 8 | 8 | None | 0.052105 | 0.052522 | 0.03894 | 0.04678 |
| 8 | 8 | MPS 16 | 0.054889 | 0.054588 | 0.00123 | 0.00279 |
| 8 | 8 | Exact | 0.054711 | 0.055938 | $1.4\,10^{-13}$ | $5.6\,10^{-14}$ |

At $\chi=4$ and four steps, omitting the norm correction gave RMS
0.045991 for SU and 0.057415 for BP with either exact or dimension-16
trace maps. At eight steps the corrected, protected trajectories had
minimum pair eigenvalues of $-0.00133$ (SU) and $-0.720$ (BP).
The unweighted trace stayed accurate on both. The separate ordinary
simple-update control produced nonfinite data at this cap and time.

At $\chi=8$ and eight steps, SU and BP took 24.0 and 36.4 seconds for
weighted evolution, 28.2 and 40.4 seconds with MPS 16, and 27.7 and
39.4 seconds with exact trace maps. The MPS cache reused 64 sides over
192 pair updates. All 168 lossy steps accepted a norm refinement. The
peak tree estimates were $2^{23.17}$ elements for the largest norm patch
and $2^{19.59}$ for the exact single layer. Wider lattices may reverse
the relative cost of these contractions. A finite MPS dimension needs
an independent convergence check.

### Reproduction

Run the [example](../../../examples/pepo_protected_ising_4x4.py) in the
activated development environment. Change the cap and step count as in
the table. For the exact rows replace the final line by
`--trace-environment exact`. For the uncorrected controls omit both
`--loop-correction plaquette` and `--loop-su`.

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python examples/pepo_protected_ising_4x4.py --chi 8 --steps 8 \
    --alpha 0.4 --iterations 20 --bp-schedule local \
    --loop-correction plaquette --loop-su \
    --trace-environment boundary-mps --boundary-chi 16
```

## Compatibility

The [CPU environments and upstream checks](2026-12-30-pepo-weighted.md#environment-and-compatibility)
are unchanged. The benchmark used Quimb 1.16.0. The 1.15.0 and 1.16.0
signatures for directional contractions use `mode` and `method`,
respectively. **Adopt** the existing
[QuimbMpsBoundaryStore](../../../src/pepsy/optimizers/sweep/environments.py)
and its existing dispatch, with `layer_tags=None`, zero boundary cutoff
and `advance_sweep` on both sides. Standard plane tags are local to the
private trace layer. **Adopt** Pepsy's
[SU trace message builder](../../../src/pepsy/bp/gauges.py) and
[open-cluster SU norm caps](../../../src/pepsy/bp/reduced_update.py)
without inserting spectra into the state again.
[`BPState`](../../../src/pepsy/bp/relay.py) requires a D1BP fixed point
on unchanged topology. Replay can change a bond dimension and uses the
current spectra directly. No new upstream shim or backend path was
needed. **Defer** matrix-free norm application and
simultaneous constraints on additional regions.
