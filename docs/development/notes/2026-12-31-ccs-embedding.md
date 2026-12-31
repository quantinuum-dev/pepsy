# Entangled Hubbard baths and CCS comparisons, 31 December 2026

On the 16-site chain an [embedded MPS](../../api/optimizers/fermionic_blocks.md#evolve-an-embedded-core)
reduced the hybrid's long-range spin RMSE by **19.4%**. The largest
final error increased. The previous hybrid remains preferable for
the tested 60-site parameters. All new algorithms are opt-in.

## Hubbard chains

Use the alternating product starting with down, open boundaries,
$U/J=-2$, the mirrored circuit and $J\Delta t=0.2$. The 16-site
reference evolves the same full complex128 sector. A fresh CuPy run
agreed with the archived trajectory to $7.33\times10^{-15}$.
For 60 sites use the [rank-2048 TDVP data](../../api/optimizers/fermionic_ccs.md#score-a-60-site-quench).
That comparison includes finite-rank and time-discretization errors.

The far column is joint spin RMSE over $j-i\ge8$ and all positive
readouts. Pair RMSE covers distinct mode pairs. The maximum covers
all entries of occupations, joint occupations, covariance, spin density
and spin products. With $s_i=n_{i\uparrow}-n_{i\downarrow}$ and $P$
the far pairs, the first metric is

$$
E_{\rm far}^2=\frac{1}{T|P|}\sum_{k=1}^{T}\sum_{(i,j)\in P}
\left({\color{blue}\langle s_i s_j\rangle_k}
-{\color{purple}\langle s_i s_j\rangle_{k,\rm ref}}\right)^2.
$$

### Live MPS environments

A single charge-resolved MPS carries the left bath, central interval
and right bath. Internal splits can use a larger rank. Interface hops
update both sides in the original order. No projection onto a classical
bath history occurs. The separate hybrid still uses overlap means and
short-distance covariances, with a [two-site mobile bath](2026-12-30-ccs-spin-bath.md)
and a gradual MPS contribution over distances 8–14. Its final covariance
projection preserves doublons. Use width 14 with density width 15 on
16 sites and the original width-14 densities on 60 sites.

| Hybrid | Steps | Far | Pair | Peak | Final max |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16, [previous two layouts](2026-12-30-ccs-density.md) | 30 | 0.004627 | 0.001361 | 0.024063 | 0.015799 |
| 16, single sites, uniform 256 | 30 | 0.007040 | 0.001862 | 0.036744 | 0.028939 |
| 16, single sites, bath 256, center 1024 | 30 | 0.003728 | 0.001239 | 0.021012 | 0.018692 |
| 60, previous paired 128 | 26 | 0.003613 | 0.005002 | 0.047499 | 0.047499 |
| 60, single sites, uniform 32 | 26 | 0.003687 | 0.005015 | 0.047499 | 0.047499 |
| 60, single sites, bath 32, center 128 | 26 | 0.003692 | 0.005014 | 0.047499 | 0.047499 |

The 16-site uniform comparison isolates the rank change. Both new
embedded runs use the middle eight sites. Relative to uniform 256 the
far error fell by **47.0%**. Each four-site exterior has dimension
$4^4=256$. The bath cap therefore cannot save rank over a uniform
1024-cap MPS on this chain. The observed 16-site improvement costs
extra work. Both the previous and embedded 16-site
hybrids first exceeded $10^{-3}$ at step 16 ($Jt=3.2$). These comparisons
used existing baseline files and separately reconstructed uniform
hybrids. Both new embedded hybrid trajectories ran end to end, taking 176 s
and 161 s respectively. The overlap matrices matched the earlier
archives within $10^{-12}$. All MPS runs used NumPy complex128, U1U1,
one BLAS thread and relative squared cutoff $10^{-14}$.

Before hybrid reconstruction on 16 sites, raising the central rank from
256 to 1024 reduced far RMSE from 0.011529 to 0.006302 and increased
wall time from 32.1 to 143.3 s. A separate 60-site check at $Jt=5.2$
reduced far RMSE from 0.022264 to 0.019058 when increasing the center
from 32 to 128 at fixed bath rank 32. The all-channel maximum changed
from 0.24402 to 0.24454. A larger central rank alone leaves substantial
exterior error. These timings are individual observations on a shared host.

### Why the 60-site gain disappears

Repeat the 26 readouts with identical single-site blocks and bath rank
32. Decompose the spin moment into the product of the one-point means
and its connected part. Both columns below use the same far pairs and
time points as the joint RMSE. Component RMSEs need not add in quadrature
because the two errors can be correlated. The benchmark reports them as
`far_product_rmse` and `far_connected_rmse` alongside `far_spin_rmse`.

| 60 sites | Center rank | Joint RMSE | Product RMSE | Connected RMSE |
| --- | ---: | ---: | ---: | ---: |
| MPS | 32 | 0.045818 | 0.045246 | 0.004156 |
| MPS | 128 | 0.041030 | 0.040592 | 0.004111 |
| Hybrid | 32 | 0.003687 | 0.003223 | 0.001946 |
| Hybrid | 128 | 0.003692 | 0.003223 | 0.001964 |

Raising the central rank reduced the MPS joint RMSE by 10.4%. Most
of the gain came from more accurate products of means. The hybrid
takes its means from the same overlap calculation in both runs.
The residual connected error after blending and projection rose
slightly. On 16 sites the connected MPS error itself fell from
0.011726 to 0.006530, and the hybrid kept much of this gain.
The [follow-up](2026-12-31-ccs-coupling.md) varies the interface
rank, fits the core and bath together and measures connected errors.

### Three-block Schmidt control

The [finite-sector control](../../api/optimizers/fermionic_ccs.md#schmidt-bath-control)
applies both exterior Schmidt projections after every complete step.
It evolves the resulting state at the next step. No reference moments
or exact fallback enter the estimate. All rows use **full-sector memory**
during propagation. The two equal exterior blocks have dimension
$4^{(16-W)/2}$ each. A shared threshold over spin-charge sectors
retains numerical ties. The table lists target ranks.

| Center $W$ | Rank / exterior dimension | Peak | Final max | Far RMSE |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 192 / 256 | 0.105458 | 0.084256 | 0.003452 |
| 8 | 240 / 256 | 0.015749 | 0.015384 | 0.000662 |
| 8 | 252 / 256 | 0.003495 | 0.003495 | 0.000116 |
| 6 | 768 / 1024 | 0.049311 | 0.049311 | 0.001833 |
| 6 | 960 / 1024 | 0.005745 | 0.005745 | 0.000311 |
| 6 | 1000 / 1024 | 0.001342 | 0.001283 | 0.000047 |
| 6 | 1008 / 1024 | 0.000712 | 0.000669 | 0.000020 |
| 4 | 3584 / 4096 | 0.005934 | 0.005934 | 0.000293 |
| 4 | 3968 / 4096 | 0.000433 | 0.000373 | 0.000018 |

The six-site center at rank 1008 achieved the tolerance at every
readout, keeping up to 98.4% of the exterior dimension before ties.
A fresh run took 42.4 s and peaked at 9.28 decimal GB of live CuPy
pool memory. The exact solver took 7.66 s with the same peak. Use
the exact sector at this size when available. As a separate holdout,
we changed to $U/J=4$ and removed the spin at position 6. The same
width and rank gave peak error $5.67\times10^{-6}$ over 30 steps.
This experiment cannot establish a scalable $10^{-3}$ result.

### Block placement

A single-site pilot supplies cumulative local infidelities by cut.
[Dynamic programming](../../api/optimizers/fermionic_blocks.md#place-blocks-using-a-pilot)
chooses the exposed cuts under the original dense SVD work estimate.
The two physical runs have the same block widths and rank cap.
The time column is input / placed with the pilot cost listed separately.
Survival is the product of locally retained weights. It measures
compression loss and can disagree with observable accuracy.

| Sites, $U/J$, rank | Widths before → after | Work ratio | Survival | Pair RMSE | Seconds | Pilot s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 12, −2, 128 | 1311222 → 2311221 | 0.812 | 0.438 → 0.442 | 0.02791 → 0.03259 | 13.6 / 14.1 | 3.3 |
| 12, 4, 128 | 1311222 → 2311221 | 0.812 | 0.734 → 0.725 | 0.01506 → 0.01547 | 15.0 / 15.6 | 3.6 |
| 16, −2, 128 | 131122222 → 222213211 | 0.663 | 0.166 → 0.209 | 0.02600 → 0.02989 | 29.2 / 31.2 | 4.9 |
| 16, −2, 256 | 14122222 → 21412222 | 0.634 | 0.317 → 0.370 | 0.01597 → 0.01509 | 64.0 / 64.8 | 6.2 |

Each digit is a block width. Use pilot rank 32 for rank 128 and 64
for rank 256. Survival was checked in separate final-only runs.
Increasing survival in three of four cases improved pooled pair RMSE
in only one. **Retain the input layout as a control.** The work
estimate excludes charge sparsity, pilot and measurement overhead.
Some Quimb SVDs retried with SciPy gesvd.

## Matched Ising ladders

The [comparison](../../../examples/ccs_method_comparison.py) uses an
open two-leg Ising ladder, all zeros, RZ(0.37) on every spin followed
by RXX(−0.43) on every rung and leg. It compares every local Z and
edge ZZ after each of six cycles against independent bit-index evolution.
This spin problem allows the four solvers to share a physical gate stream.
The [PEPO driver](../../api/optimizers/pepo.md) accepts dense inputs.
No fermionic PEPO capability is inferred.

The cap means width for isolated linear CCS, MPS swap rank, Pauli DMT
rank with protected contiguous triples or PEPO simple-update rank.
Normalize density readouts by their measured trace. Complex residuals
enter the RMSE. Times include initialization, evolution and all six
readouts, excluding reference and process startup. Report the median
of three warm CPU runs after one warm-up in a fresh process per row.

| 8 spins | Cap | Z RMSE | ZZ RMSE | Seconds |
| --- | ---: | ---: | ---: | ---: |
| CCS | 4 / 6 / 8 | 0.578 / 0.196 / <1e−13 | 0.918 / 0.229 / <1e−13 | 0.016 / 0.021 / 0.010 |
| MPS | 4 / 8 / 16 | 0.0883 / 0.00722 / <1e−13 | 0.0561 / 0.00717 / <1e−13 | 0.125 / 0.127 / 0.129 |
| DMT | 8 / 16 / 32 | 0.112 / 0.0349 / 0.00688 | 0.236 / 0.0517 / 0.0226 | 0.162 / 0.233 / 0.316 |
| PEPO | 2 / 4 / 8 | 0.840 / 0.125 / 0.0666 | 1.131 / 0.124 / 0.0622 | 0.092 / 0.111 / 0.175 |

At PEPO caps 2, 4 and 8, maximum trace drift was 0.975, 0.516 and
0.395. Maximum imaginary parts were 1.30, below $10^{-13}$ and
0.0894. DMT trace drift stayed below $10^{-12}$. Full CCS fits easily
at eight spins. Smaller independent cores cost more here because of
overlap bookkeeping.

| 12 spins | Cap | Z RMSE | ZZ RMSE | Seconds |
| --- | ---: | ---: | ---: | ---: |
| CCS | 6 / 8 / 10 | 0.381 / 0.0549 / 0.00204 | 0.257 / 0.0826 / 0.0130 | 0.027 / 0.031 / 0.031 |
| MPS | 8 / 16 / 32 | 0.0189 / 0.000340 / 2.70e−6 | 0.0242 / 0.00126 / 1.87e−5 | 0.207 / 0.218 / 0.238 |
| DMT | 16 / 32 / 64 | 0.0358 / 0.00880 / 0.00131 | 0.0412 / 0.0142 / 0.00340 | 0.463 / 0.885 / 2.916 |
| PEPO | 4 / 8 / 12 | 0.0849 / 0.0505 / 0.0929 | 0.0690 / 0.0524 / 0.126 | 0.219 / 0.362 / 0.689 |

At 12 spins the fastest tested setting below 0.02 edge RMSE was
CCS width 10. MPS rank 32 gave the lowest error at 7.55 times that
wall time. DMT trace drift stayed below $2\times10^{-13}$. PEPO trace
drift ranged from 0.468 to 0.599. At cap 8 the maximum imaginary part
was 0.0848. The PEPO error increased from cap 8 to 12. These small
workloads give no asymptotic ranking.

## Stochastic echoes

The [echo driver](../../../examples/ccs_echo_scaling.py) uses one
cycle per spin, phased iSWAPs and random single-spin rotations.
Each estimate averages four independent scrambled Sobol sets of 32
histories. Full cores matched an independent physical-frame statevector
echo with explicit SWAPs within $10^{-11}$ on all six reference circuits.
Errors below are RMS over seeds 0 to 2. SE is the mean of the estimated
standard errors across independent scrambles for each circuit.

| Spins | Core | C2 RMSE | C4 RMSE | C2 SE | C4 SE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 6 | 0.02804 | 0.02414 | 0.00976 | 0.00930 |
| 12 | 8 | 0.02790 | 0.02496 | 0.00589 | 0.00651 |
| 12 | 10 | 0.01160 | 0.01805 | 0.00291 | 0.00288 |
| 16 | 6 | 0.01737 | 0.01120 | 0.01494 | 0.01145 |
| 16 | 8 | 0.01127 | 0.01146 | 0.00610 | 0.00472 |
| 16 | 10 | 0.00505 | 0.00251 | 0.00408 | 0.00168 |

On 12 spins all nine means agreed exactly between batch sizes 1 and 16.
Median times by width fell from 1.080, 1.172 and 1.535 s to 0.109,
0.157 and 0.410 s. These include setup for each width on a shared CPU.
Increasing the number of histories cannot remove the bias from measured
bath contacts. Two seeds each at 32 and 64 spins completed without
reference runs. At 64 spins and core 12 the runs each processed 3,266
contacts per history in 11.83 and 11.88 s per circuit. Hardware ensembles
and larger-system accuracy remain unverified.

## Reproduction

Use Python 3.12, one BLAS thread and a CUDA device for the large
sector cases. The driver also supports CPU. The 60-site archive
is the verified input to the [Table III scorer](../../../examples/ccs_hubbard_table.py).

~~~bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m examples.ccs_hubbard --case chain16 --core-size 16 --device cuda \
    --max-sector-size 268435456 --output exact16.npz
python -m examples.ccs_hubbard_embedding schmidt --length 16 --width 6 --chi 1008 \
    --device cuda --max-sector-size 268435456 --separation 8 --reference exact16.npz
python -m examples.ccs_hubbard_embedding hybrid --length 16 --width 8 --chi 256 --core-chi 1024 \
    --device cuda --max-sector-size 67108864 --separation 8 --reference exact16.npz
python -m examples.ccs_hubbard_embedding hybrid --length 60 --width 8 --chi 32 --core-chi 128 \
    --device cuda --max-sector-size 67108864 --separation 8 --steps 26 --tdvp Archive.zip
python -m examples.ccs_hubbard_embedding hybrid --length 60 --width 8 --chi 32 --core-chi 32 \
    --device cuda --max-sector-size 67108864 --separation 8 --steps 26 --tdvp Archive.zip
python -m examples.ccs_hubbard_embedding placement --length 16 --chi 256 --pilot-chi 64 \
    --sizes 1 4 1 2 2 2 2 2 --reference exact16.npz --separation 8
python -m examples.ccs_method_comparison dmt 32 --size 8
python -m examples.ccs_method_comparison mps 32 --size 12
python -m examples.ccs_echo_scaling --size 16 --cycles 16
python -m examples.ccs_echo_scaling --size 64 --cycles 64 --widths 8 10 12 --seeds 2 --no-reference
~~~

The tested environment had NumPy 2.5.2, SciPy 1.17.1, Quimb 1.16.0,
Autoray 0.11.0, Symmray 0.5.0, Cotengra 0.8.5.dev2, Torch 2.14.1+cu126
and CuPy 14.1.1 on an RTX A5000. Reviewed installed gate splitting,
canonicalization, contraction, block access and array dispatch alongside
the [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html),
[Autoray](https://github.com/jcmgray/autoray),
[Cotengra guide](https://cotengra.readthedocs.io/en/latest/) and
[changelog](https://cotengra.readthedocs.io/en/latest/changelog.html),
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
and [source](https://github.com/jcmgray/symmray).
**Adopt** existing native swap replay, norm events and charge-aware
contractions. **Prototype** bath policies and block placement in CCS.
No backend registration or dependency changes were needed.

## Validation

On 31 December the focused checks passed **859 tests**. The CCS and
public API files passed 816 with one missing optional PDF dependency.
The coherent core and package layout files passed 43.
All nine Hubbard dynamics tests, including
that case, passed in a separate environment with pypdf. The default
smoke suite passed 117 tests. Ruff passed. The new
[embedding](../../../tests/test_ccs_embedding.py) and
[scaling](../../../tests/test_ccs_scaling.py) tests cover fermionic
signs, caps, pilot choices, spin decomposition, ladder references
and batched echoes. On six sites with rank 64 inside and 4 outside,
the embedded four-step peak error against exact evolution was
$1.12\times10^{-9}$ at the benchmark cutoff and $4.22\times10^{-15}$
at zero cutoff. Even a full rank allowance permits cutoff loss.
The full nightly suite and the original paper-scale circuits were
outside these checks.

~~~bash
python -m pytest -q -o addopts='' -rs tests/test_ccs*.py tests/test_public_api.py
python -m pytest -q -o addopts='' -rs tests/test_coherent_core.py tests/test_package_layout.py
python -m pytest -q
python -m ruff check src tests examples/ccs_*.py
~~~
