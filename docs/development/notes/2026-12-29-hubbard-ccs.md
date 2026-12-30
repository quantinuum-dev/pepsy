# Fermionic coherent cores and native replay, 2026-12-29

The [CCS implementation](../../api/optimizers/fermionic_ccs.md) follows
[Bermejo and Cerezo, Sections II and III](https://arxiv.org/pdf/2612.29058#page=2).
A fixed-parent run adds signed corrections to each observable.
An overlap run adds signed corrections to occupations and **connected**
density covariances, then reconstructs joint occupations. The two estimators
coincide in their exact limits. Each restricts the original ordered circuit
to its chosen sites.

## Checks of signs, ordering and charge

- A direct [Jordan–Wigner calculation](../../../tests/test_ccs_fermionic.py)
  uses interleaved spin modes, a flux ring and sparse matrix exponentials.
  It checks the spin-grouped determinant basis, reversed bonds, overlap
  reconstruction and the first-order and full-bath limits. A second-order
  bath check enumerates the complete set of exterior subsets.
- [A common gate stream](../../../tests/test_ccs_hubbard_interop.py)
  exercises U1U1, Z2Z2, U1 and Z2. A three-site circuit with directed complex
  hopping compares mode populations and doublons in full-core CCS and
  native MPO DMT. Hopping on distant and reversed sites agrees across
  ordinary and blocked MPS and the MPO. These small comparisons retain
  enough rank to avoid truncation.
- For a four-site plaquette with one hole and π flux, a Torch U1U1
  `PepsOptimizer` step with rank 16 reproduced all eight mode densities
  and four doublon densities within $10^{-12}$. Rank 4 lost up to
  $9.73\times10^{-4}$. The spinful hopping operator can need rank 16.
- [Native DMT checks](../../../tests/test_mpo_fermion_dmt.py) independently
  compare a Hubbard operator to a full Fock-space reference, prohibit
  dense conversion during replay, and verify protected marginals when
  the global operator changes at a smaller cap. The tests cover spinless
  U1 and Z2 and all four spinful symmetries. Ordinary U1 MPO compression
  has a separate [regression](../../../tests/test_mpo_dmt.py).
- [Patchwork Propagation](https://arxiv.org/pdf/2612.06180#page=30)
  uses Dirac moments. The [Julia example](../../../examples/patchwork_hubbard.jl)
  at upstream revision `76e7478b0185927100c1669420b7f8a27ffb67b3`
  gave maximum errors 0.04636, 0.008404 and $2.56\times10^{-15}$ at
  patch sizes 2, 3 and 4 against independent 256-amplitude replay. This
  first-order circuit has four hopping bonds followed by local interactions.
  Full-core CCS reproduces the final exact row. [Reproduction instructions](../../api/optimizers/patchwork_hubbard.md)
  include the external Julia requirements.

## What converged

The [benchmark driver](../../../examples/ccs_hubbard.py) uses alternating
spin with site zero down on the attractive chain. It takes 30 mirrored
steps with $J\Delta t=0.2$ and $U/J=-2$. For 16 sites we compared four
widths against a full-sector run with 165,636,900 complex amplitudes
and no truncation. The table shows root mean square errors over the 30
nonzero readout times. Local columns also average over sites. This
measures cover error within the same solver. The small Jordan–Wigner
test checks the solver independently.

| Width | Staggered spin | Local spin | Mean double occupancy | Local double occupancy |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 0.289924 | 0.325196 | 0.115934 | 0.136714 |
| 10 | 0.077520 | 0.090611 | 0.034882 | 0.039407 |
| 12 | 0.008016 | 0.010536 | 0.007226 | 0.011929 |
| 14 | 0.000191 | 0.001554 | 0.000999 | 0.002420 |

On 60 sites the spin totals
remained at 30 each to $2\times10^{-12}$. This check alone is insufficient.
The table gives the spatial mean double occupancy $D$ and the smallest
mode covariance eigenvalue at the last time.

| Sites per region | $D(1.2)$ | $D(6)$ | Minimum eigenvalue at 6 |
| ---: | ---: | ---: | ---: |
| 8 | 0.195327 | −0.499028 | −1.122095 |
| 10 | 0.195314 | −0.062934 | −0.285021 |
| 12 | 0.195314 | 0.283734 | −0.093475 |
| 14 | 0.195314 | 0.176377 | −0.066441 |

The late-time estimates remain unphysical even at width 14. The estimator
does not clip the output. `result.diagnostics()` also checks the minimum
of all four occupation outcomes and the spin-number variances.
Width 14 used an explicit `--max-sector-size 16777216` override.

## Square lattice at π flux

At $Jt=1.2$ the full-sector 4×4 calculation gave staggered magnetization
0.609218811160. For the five families, absolute errors against that run
agree with [Table I](https://arxiv.org/pdf/2612.29058#page=7) to its
reported precision. The 4×4 families are central restrictions of the
6×6 placements. F1 adds shapes without increasing the sector cap.

| Family | Largest region in sites | Absolute error |
| --- | ---: | ---: |
| F0 | 12 | 2.99075e−4 |
| F1 | 12 | 9.56000e−5 |
| F2 | 13 | 7.80040e−6 |
| F3 | 14 | 1.19373e−5 |
| F4 | 15 | 2.55407e−7 |

The F4 root mean square error across all 496 distinct mode pairs was
$1.07\times10^{-6}$ at this time. Even here, the minimum covariance
eigenvalue was slightly negative at $-2.47\times10^{-7}$.

```bash
python -m examples.ccs_hubbard --case chain16 --core-size 16 --max-sector-size 268435456
python -m examples.ccs_hubbard --case square4 --core-size 16 --time 1.2 --max-sector-size 268435456
python -m examples.ccs_hubbard --case square4 --family F4 --time 1.2 --max-sector-size 67108864
```

The two full-system commands require several GiB of free memory each.

On the repulsive 6×6 grid with a vacancy at (2, 2), three steps through
$Jt=0.6$ with width 8 gave $M_s=0.588543$ and $D=0.052104$. The two
populations were 17 and 18 to $10^{-12}$. At $Jt=1.2$ family F0 gave
$M_s=0.691472$ but the least pair probability was $-0.000255$.
These are small-cover checks. The driver also ran on the chain with a hole.
The checks exclude hardware fitting, larger chain widths and perimeter
corrections beyond F4.

## Performance and implementation choices

For the uniform 60-site chain, the 101 nonzero width-10 placements reduce
to four distinct circuits, then two under global spin exchange. On one
CPU thread, with five readouts, elapsed time fell from 9.25 to 0.37 and
then 0.30 seconds. Across widths 8, 10, 12 and 14, enabling the exchange
changed joint occupations by at most $4.83\times10^{-15}$.
The key contains the restricted initial occupations, directed spin-specific
hops in chronological order, phases and local interactions. No ket or
readout cache survives a call.

The [version and upstream audit](2026-12-29-blocked-mps.md#dependency-decisions)
applies with Quimb 1.16.0, Autoray 0.11.0, Cotengra 0.8.4, Symmray 0.5.0,
NumPy 2.5.5, SciPy 1.18.1 and Torch 2.14.1+cu126.

- **Adopt** native Symmray fusion, neutral virtual legs and graded transposes.
  [Blocked replay](../../api/optimizers/fermionic_blocks.md) keeps the
  full local basis by fusing a native identity before projecting the product
  ket. Symmray owns fermionic phases. The explicit Jordan–Wigner strings
  belong only to the independent oracle.
- **Adopt** ordinary physical traces by compensating the outgoing parity
  when closing graded legs. The raw graded closure gives −1 for the tested
  odd projector. The [physical trace](../../api/tensors/constructors.md#fermionic-density-operators)
  gives +1 and is shared by the readout and protected DMT environments.
- **Adopt** optional Numba in-place rotations for at least $2^{18}$
  amplitudes and a NumPy fallback. Width 12 gave identical joint moments
  on both paths in the five-readout run. Before using spin exchange the compiled path took 4.88
  seconds including compilation versus 11.21 seconds for NumPy.
- **Defer** GPU sector evolution and accelerator-backed native DMT.
  [DMT](../../api/optimizers/mpo.md#native-hubbard-replay) supports neutral,
  open MPOs with NumPy blocks and strict smallest-side protection.
  Its full sweeps have a shared rank budget. Extra protected observables,
  MPO sandwiches, dense transfer cores and density norm guards remain
  outside this route.
