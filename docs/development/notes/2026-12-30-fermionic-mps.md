# Charge-resolved Hubbard blocks, 2026-12-30

For the subsequent rank, covariance and width-18 results see the
[long-time study](2026-12-30-fermionic-convergence.md). The
[perimeter comparison](2026-12-30-hubbard-perimeters.md) resolves
the Appendix D discrepancy recorded below.

On 16 sites, grouping sites in pairs lowered occupation-pair error at
$\chi=16$. Overlapping sectors of width 14 were more accurate than any
of the MPS runs below. The [blocked MPS](../../api/optimizers/fermionic_blocks.md)
gave consistent number variances and covariance spectra even at small
bond dimension.

## Maturity before the follow-up study

| Workflow | Verified scope | Remaining gap |
| --- | --- | --- |
| Overlapping sectors | Small exact controls, 4×4 Table I and 60-site Table III | Signed reconstruction can give nonphysical covariances. Width 18 with scaled half storage remains untested and unimplemented. |
| Fixed-parent expansion | Small-system signed sums, full-bath limit and CPU/CUDA agreement | The complete 4×4 bath study and INT12 storage remain open. |
| Additional supports | 4×4 perimeter error and two 6×6 walk increments | The [6×6 perimeter total](2026-12-30-hubbard-loops.md) differs from Appendix D. |
| Native blocked MPS | Graded signs, four Abelian symmetries and exact small-circuit limits | This research extension needs a bond-convergence study for long times and 2D systems. MPS evolution uses NumPy complex128. |
| CUDA determinant evolution | Two ket precisions on one GPU with CPU references | Large-sector throughput, peak memory and multiple devices have not been measured. |

## Exact controls

- A four-site ring with complex directed hops, a vacancy and unequal
  block widths agrees with an independent [Jordan–Wigner calculation](../../../tests/test_ccs_fermionic.py)
  to $10^{-12}$. The nonadjacent hop crosses the middle block.
- On a six-site mirrored chain with two up and three down fermions,
  the three two-site blocks at $\chi=16$ agree with the full determinant
  sector in all first and second moments at steps 0, 1, 3 and 6 to
  $2\times10^{-12}$ for U1U1, U1, Z2Z2 and Z2.
- A separate seeded review (NumPy seed 13001) compared 48 four-site
  circuits over those symmetries, four partitions and three gate orders.
  At $\chi=64$, three steps of $J\Delta t=-0.33$ gave maximum joint
  occupation error $1.67\times10^{-15}$. Twelve zero-Hamiltonian cases
  preserved the vacuum, filled state and alternating product.
- The [dimer check](../../../tests/test_ccs_fermionic_mps.py) solves
  $J=1$, $U=2$ with `SymDMRG2`, converts its state to native grading and
  replays the unblocked CCS gates with `MpsOptimizer`. Ground energy
  $1-\sqrt{5}$ and double occupancy per site 0.13819660 agree with the
  two-state singlet calculation. After three symmetric steps of size
  0.2, the predicted and measured double occupancy is 0.13136385.

## Accuracy and cost on 16 sites

Use the [Hubbard example](../../../examples/ccs_hubbard.py) with the
alternating down/up product, $U/J=-2$ and 30 mirrored steps of
$J\Delta t=0.2$. The [untruncated reference](2026-12-29-hubbard-ccs.md#what-converged)
is the same digitized circuit in the full $(8,8)$ sector. For 32 modes,
the distinct-pair error is

$$
\epsilon_{nn}^2=\frac{1}{30\binom{32}{2}}
\sum_{s=1}^{30}\sum_{p<q}
\left({\color{purple}\langle n_p n_q\rangle_{s}}
-{\color{blue}\langle n_p n_q\rangle_{s,\rm ref}}\right)^2 .
$$

The spin column gives the RMSE of the staggered spin per site over the
same times. The last column gives the smallest covariance eigenvalue over
all reads including step zero. Elapsed seconds include setup, evolution
and all 31 pair matrices. They exclude imports, diagnostics and file I/O.
These are single runs on a shared host with one CPU thread per run.

| Method | Peak step bond | Seconds | Pair RMSE | Pair RMSE at 6 | Spin RMSE | Min eigenvalue |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single sites, χ=16 | 16 | 14.48 | 0.050989 | 0.072745 | 0.098054 | −2.1e−15 |
| Pairs, χ=16 | 16 | 16.46 | 0.042891 | 0.041018 | 0.075110 | −1.4e−15 |
| Pairs, χ=64 | 64 | 27.77 | 0.034759 | 0.040775 | 0.057013 | −4.0e−15 |
| Pairs, χ=128 | 128 | 46.43 | 0.022877 | 0.033472 | 0.031185 | −4.0e−15 |
| Overlap width 10 | — | 0.22 | 0.035948 | 0.098234 | 0.077520 | −0.11335 |
| Overlap width 12 | — | 3.11 | 0.009035 | 0.019399 | 0.008016 | −0.01258 |
| Overlap width 14 | — | 27.54 | 0.004697 | 0.006005 | 0.000191 | −0.00455 |

All MPS rows use U1U1 and `cutoff=1e-14`. With zero cutoff a separate
$\chi=64$ pair run reached 209 at a step boundary. The solver reports
a warning and actual bond dimensions. Some $\chi=128$ decompositions
used Quimb's SciPy `gesvd` fallback. See the
[Symmray audit](symmray.md#upstream-audit-and-current-opportunities).

## Late times on 60 sites

These are estimates for the same mirrored circuit on 60 sites.
$D$ is double occupancy per site. The MPS runs read only steps 26 and 30.

| Method | $M_s(5.2)$ | $M_s(6)$ | $D(6)$ | Min covariance eigenvalue at 6 |
| --- | ---: | ---: | ---: | ---: |
| Pairs, χ=16 | −0.094258 | −0.014930 | 0.150726 | −3.9e−16 |
| Pairs, χ=64 | 0.093433 | 0.073458 | 0.147735 | −1.1e−15 |
| Pairs, χ=128 | 0.113981 | 0.077516 | 0.139110 | −6.4e−15 |
| Overlap width 14 | −0.028902 | 0.014208 | 0.176377 | −0.066441 |
| Overlap width 16 | −0.026577 | 0.019541 | 0.169987 | −0.093161 |

Both spin totals stay at 30 to numerical precision. The MPS values vary
with rank and even the direction of the late-time change varies. The
overlap estimates have negative spin-number variances. Neither check
establishes the long-time limit. The public TDVP series ends at $Jt=5.8$.

Width 16 combines the archived exact 16-site trajectory and a fresh
15-site run by the interval sum in [Appendix B](https://arxiv.org/pdf/2612.29058#page=19).
Odd starts exchange the two spins on both axes. The same reconstruction
using widths 14 and 13 agrees with the public width-14 result within
$2.1\times10^{-15}$ at both depths. Across all 31 reads of width 14,
CPU complex64 propagation changed any joint occupation by at most
$1.56\times10^{-7}$ relative to double precision.

## Table III against the public TDVP data

The [scorer](../../../examples/ccs_hubbard_table.py) reproduced all seven
width-14 and all seven mitigated IBM entries in
[Table III](https://arxiv.org/pdf/2612.29058#page=20) to six decimal places.
We used the original [archive](https://github.com/quantum-advantage-tracker/quantum-advantage-tracker.github.io/issues/231)
and its `tdvp` and `mm_and_dr` series. The reference is a continuous-time
TDVP calculation with $\chi=2048$. Errors can include product-formula
and reference errors as well as compression or overlap errors.

| Method | Staggered spin | Local spin | Mean doublon | Local doublon | Occupations | Joint pairs | Covariances |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MPS pairs, χ=16 | 0.099252 | 0.110632 | 0.044819 | 0.047701 | 0.055447 | 0.040289 | 0.007271 |
| Overlap width 14 | 0.010802 | 0.013057 | 0.003234 | 0.004863 | 0.007200 | 0.006821 | 0.004957 |
| Overlap width 16 | 0.011132 | 0.013416 | 0.005558 | 0.007080 | 0.007361 | 0.006294 | 0.004103 |
| IBM mm+dr | 0.012666 | 0.018957 | 0.012756 | 0.014789 | 0.010658 | 0.008083 | 0.003424 |

Each RMSE includes steps 1 to 26. A separate MPS run read every step
and reproduced the sparse run's step-26 joint occupations exactly.
The last two columns include all
7,140 distinct mode pairs. Moving from width 14 to 16 improved these
two columns while all five other errors increased. See the
[reproduction commands](../../api/optimizers/fermionic_ccs.md#score-a-60-site-quench).

## Square lattice

For the 6×6 square with one vacancy, π flux, $U/J=8$ and three steps to
$Jt=1.2$, staggered spin was 0.864599 and 0.819519 for pairs with
$\chi=16$ and 64 in the default site order. F3 and F4 gave 0.687271 and
0.681638. These differences warrant larger bond studies before using
the MPS estimates quantitatively. The [loop checks](2026-12-30-hubbard-loops.md)
give the separate perimeter and walk contributions.

## Reproduction

Run from the repository root. Vary the block size and bond dimension
or use `--core-size` for the interval estimator. The last command needs
space for 165,636,900 complex amplitudes plus phases and work arrays.

```bash
python -m examples.ccs_hubbard --case chain16 --block-size 2 --chi 64 --cutoff 1e-14 --output pairs.npz
python -m examples.ccs_hubbard --case chain16 --core-size 14 --max-sector-size 16777216 --output overlap.npz
python -m examples.ccs_hubbard --case chain16 --core-size 16 --max-sector-size 268435456 --output full.npz
```

```python
import numpy as np

i, j = np.triu_indices(32, 1)
with np.load("full.npz") as data:
    exact = data["joint_occupations"][1:, i, j]
for path in ("pairs.npz", "overlap.npz"):
    with np.load(path) as data:
        diff = data["joint_occupations"][1:, i, j] - exact
        print(path, np.sqrt(np.mean(diff**2)))
```
