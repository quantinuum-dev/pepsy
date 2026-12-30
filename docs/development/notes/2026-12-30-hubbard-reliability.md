# Checking Hubbard convergence against the full circuit

A fixed discarded-weight cutoff can give identical results at three
bond dimensions even when local observables have substantial errors.
The optional [cutoff check](../../api/optimizers/fermionic_blocks.md#check-bond-convergence)
repeats the highest rank with a tighter tolerance. It leaves estimates
at the original cutoff unchanged.

## A six-site counterexample

On the alternating chain with $U/J=-2$, group adjacent sites in pairs.
Every block boundary has a two-site side of dimension 16. The requested
ranks 16, 32 and 64 can all carry the entire state at these cuts. Yet a
relative squared-weight cutoff of $10^{-4}$ retains at most 12 states
at the first three step boundaries. At $Jt=0.6$ all three MPS estimates
coincide and compression survival exceeds 0.999. The largest observable
error against the determinant calculation is **0.003999**. Tightening
the cutoff to $10^{-14}$ at rank 64 detects the difference.
The [regression](../../../tests/test_ccs_hubbard_convergence.py) checks
this example and the two-layout comparison.

## Protocol

The [driver](../../../examples/ccs_hubbard_convergence.py) uses the same
open chain, alternating down/up product and mirrored $J\Delta t=0.2$
circuit for every approximation and full-sector reference. Each read
at steps 1–30 compares **raw** moments before any covariance projection.
These checks measure the error for the specified circuit. They exclude
continuous-time discretization error.

For occupation means, joint occupations, connected covariances, spin
densities and joint spin densities, define the largest entrywise change
between two results by

$$
d(A,B)=\max_{O,i}\left|{\color{purple}O_i(A)}
-{\color{blue}O_i(B)}\right|.
$$

The accuracy test uses $B$ equal to the full circuit and $d\le 10^{-3}$.
The stability test uses two successive changes at the same time, each
with that tolerance. Each terminal MPS rank $\chi$ uses the sequence
$\chi/4,\chi/2,\chi$. For the looser cutoff the additional check compares
the two cutoffs at $\chi$. The small chains use all interval widths
from 2 through $L-1$. Only widths 4 and higher have two predecessors.
A stable time sample does not establish convergence beyond the chosen
observables and resolution.

The pair RMSE is the square root of the mean squared error over times
and **distinct** mode pairs. In the CSV, square `pair_rmse` at each
time, average, then take the square root. `max_change` uses only the last
increment. The stability flags use both increments. The two methods have
independent parameters. `width` means interval length for overlapping CCS
and largest physical block size for MPS.

## Overlapping intervals

| Sites | $U/J$ | Pair RMSE, width 4 | Width 6 | Width $L-1$ | First $Jt$ failing accuracy at $L-1$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | −2 | 0.46278 | 0.14294 | 0.070847 | 1.2 |
| 8 | 8 | 0.39075 | 0.04247 | 0.029002 | 1.2 |
| 10 | −2 | 0.57080 | 0.22774 | 0.023472 | 1.8 |
| 10 | 8 | 0.49783 | 0.05143 | 0.008651 | 1.8 |

Across the four controls, 40 of 600 eligible readouts passed the two
width changes. All 40 met the accuracy criterion. Another 43 accurate
readouts failed the stability check. Even a region one site short of
the full chain misses late-time correlations.

## Rank, layout and cutoff

The main sweep compares four layouts at $\chi=16,64,256$ and cutoffs
$10^{-4}$ and $10^{-14}$. Single sites expose every boundary. Pairs
start at site zero, shifted pairs start at site one with singletons at
both ends, and `outer3` merges the two end singletons with their
neighboring pairs. In a separate rank-only comparison, `center4` uses
one four-site block in the middle and singletons elsewhere.

Pair RMSEs at cutoff $10^{-14}$ show how moving block boundaries can
reverse the ordering at a different rank.

| Sites | $U/J$ | Layout | $\chi=16$ | $\chi=64$ | $\chi=256$ |
| ---: | ---: | --- | ---: | ---: | ---: |
| 8 | −2 | Single | 0.059425 | 0.024394 | 2.96e−9 |
| 8 | −2 | Pairs | 0.039655 | 0.024394 | 2.45e−9 |
| 8 | −2 | Shifted | 0.080759 | 1.46e−9 | 1.46e−9 |
| 8 | 8 | Single | 0.058008 | 0.004622 | 4.24e−9 |
| 8 | 8 | Pairs | 0.054365 | 0.004622 | 3.48e−9 |
| 8 | 8 | Shifted | 0.054839 | 2.20e−9 | 2.20e−9 |
| 10 | −2 | Single | 0.056543 | 0.027681 | 0.008941 |
| 10 | −2 | Pairs | 0.045578 | 0.041203 | 2.10e−9 |
| 10 | −2 | Shifted | 0.068574 | 0.019106 | 0.008941 |
| 10 | 8 | Single | 0.071890 | 0.013009 | 0.000461 |
| 10 | 8 | Pairs | 0.057981 | 0.008061 | 2.62e−9 |
| 10 | 8 | Shifted | 0.077120 | 0.009463 | 0.000461 |

The per-step pair RMSEs of `outer3` and shifted pairs agreed within
$1.3\times10^{-14}$ throughout the main sweep. These layouts share
all the cuts except the two nearest the ends.

For example, on ten sites with $U/J=8$, shifted pairs at 256 achieve
a pooled pair RMSE below the target. The maximum observable error
at $Jt=6$ is still 0.01167. Averaging can conceal a late failure.

### When the rank test passes

Counts pool the 30 times, four layouts, three terminal ranks and four
chains. Samples share trajectories and some layouts are numerically
equivalent. These counts describe this sweep only.

| Test | Accepted and accurate | Accepted with excess error | Rejected but accurate | Rejected with excess error |
| --- | ---: | ---: | ---: | ---: |
| Rank at $10^{-4}$ | 48 | 280 | 0 | 1112 |
| Rank at $10^{-4}$ plus cutoff check at $10^{-14}$ | 48 | 0 | 0 | 1392 |
| Rank at $10^{-14}$ | 288 | 0 | 368 | 784 |

All 48 accurate loose-cutoff samples came from the first step. The worst
false acceptance was at $Jt=2.2$ on eight sites with $U/J=8$, single
sites and $\chi=256$. The peak step bond was 55 and the rank change was
zero, yet the maximum error was 0.04102. The tighter replay detected
a change of 0.04102. This check can only detect sensitivity to the
parameter range actually tested.

An intermediate cutoff of $10^{-6}$ gives a less extreme test. We used
shifted pairs on eight sites and pairs on ten sites, both at $\chi=256$.
Across 120 times and couplings, the two rank changes accepted 77
readouts. Of these, 29 missed the accuracy target. A check at $10^{-14}$
rejected all 29 and kept the other 48. Another 21 accurate readouts
failed the rank test. On the eight-site attractive chain all 30 steps
passed both tests, with a maximum error of 0.000585. At $U/J=8$ the
same layout and rank passed both tests only through $Jt=1$.

### Geometry and the rank-only control

For nearest-neighbor gates and zero cutoff, a sufficient rank to rule
out truncation is the largest dimension of the smaller side of any
block boundary. A cut after $k$ sites has Schmidt rank at most

$$
{\color{blue}4^{\min(k,L-k)}}.
$$

| Sites | Single | Pairs | Shifted | Outer triples | Center four |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 256 | 256 | 64 | 64 | 16 |
| 10 | 1024 | 256 | 1024 | 1024 | 64 |

Removing the central cut reduces the required rank at the cost of a
larger physical basis. The central four-site block has dimension 256.
With cutoff zero, setting $\chi$ to the last column gives the following
pair RMSEs. The two layouts have different work and memory requirements.

| Sites | $U/J$ | $\chi$ | Pairs | Center four |
| ---: | ---: | ---: | ---: | ---: |
| 8 | −2 | 16 | 0.039655 | 3.64e−16 |
| 8 | 8 | 16 | 0.054365 | 7.00e−16 |
| 10 | −2 | 64 | 0.041203 | 7.38e−16 |
| 10 | 8 | 64 | 0.008061 | 1.71e−15 |

At these settings the center block can represent the entire state.
The two preceding ranks can still truncate, so the rank stability test
accepts just 9 of these 120 accurate center-block readouts. A failed
sensitivity test calls for more checks.

## Sixteen-site validation

At $U/J=-2$, use widths 8, 10, 12 and 14, and MPS ranks 32, 64 and
128. The table gives pair RMSEs against the archived full sector.
The late window includes steps 25–30. For each method the last column
gives the largest observable error at step 30.

| Estimate | Cutoff | All steps | Late | Final maximum |
| --- | ---: | ---: | ---: | ---: |
| Overlap 8 | — | 0.130430 | 0.272146 | 2.00573 |
| Overlap 10 | — | 0.035948 | 0.076456 | 0.44670 |
| Overlap 12 | — | 0.009035 | 0.014618 | 0.14521 |
| Overlap 14 | — | 0.004697 | 0.006831 | 0.07150 |
| Pairs 128 | 1e−6 | 0.022644 | 0.034394 | 0.14797 |
| Pairs 128 | 1e−14 | 0.022877 | 0.034851 | 0.14939 |
| Shifted 128 | 1e−6 | 0.027358 | 0.049181 | 0.21981 |
| Shifted 128 | 1e−14 | 0.027307 | 0.049082 | 0.21847 |
| Center four 128 | 1e−6 | 0.026760 | 0.039190 | 0.21804 |
| Center four 128 | 1e−14 | 0.027362 | 0.039869 | 0.23182 |

Every MPS layout passed the stability test through $Jt=1$ and met
the accuracy target through $Jt=1.8$. Width 14 passed the width test
through $Jt=1.8$ and met the accuracy target through $Jt=2.8$. No
estimate met the target at $Jt=6$. The center block now has a rank
bound of 4096, well above 128. Its advantage on short chains did not
extend to this test.

For pairs at cutoff $10^{-6}$ the final maximum change was 0.11927
between ranks 64 and 128, and 0.00967 on tightening the cutoff at 128.
Changing either setting affected individual entries more than the
pooled errors suggest. Quimb retried some SVDs with SciPy `gesvd`.

## How much can the bond represent?

At $Jt=6$ across the central cut of the 16-site chain, the **best**
possible squared overlap for a rank-128 approximation is **0.23894**.
This limitation exists even if the preceding evolution is exact.
An individual observable may be accurate at much smaller rank.

The [spectrum driver](../../../examples/ccs_hubbard_schmidt.py)
reads the full complex128 state at the same six steps for each
requested cut. For a cut after $k$ sites, group each spin's
determinants by its particle count on the left. Within a charge block,
moving right-up modes past left-down modes introduces a constant sign,
which cancels in the reduced density matrix. Changing the mode order
within either side also leaves the Schmidt coefficients invariant.
Diagonalize the smaller reduced matrix of each block and merge its
eigenvalues across both charges. The [regressions](../../../tests/test_ccs_hubbard_schmidt.py)
include an independent SVD in interleaved Fock order with explicit
fermionic permutation signs.

Let $p_i$ be these squared Schmidt coefficients in decreasing order
with unit sum. For any normalized approximation with rank at most
$\chi$ at this boundary, truncating the SVD gives the sharp one-cut
bound

$$
|\langle\psi|\phi_\chi\rangle|^2
\le 1-{\color{purple}\sum_{i>\chi} p_i}.
$$

The table gives the tail weight at the middle cut and the minimum
rank to retain 99% or 99.9% of the norm squared there, for $U/J=-2$.
These are properties of the exact state at each time. Discarded weights
from separate times should not be added.

| $Jt$ | Tail at 128 | Tail at 512 | Rank for 99% | Rank for 99.9% |
| ---: | ---: | ---: | ---: | ---: |
| 1.0 | 1.83e-10 | <1e-12 | 12 | 16 |
| 1.8 | 0.000197 | 7.36e-9 | 47 | 79 |
| 2.8 | 0.059015 | 0.001435 | 249 | 555 |
| 4.0 | 0.458661 | 0.126471 | 1,907 | 3,604 |
| 5.0 | 0.668693 | 0.374600 | 6,759 | 15,171 |
| 6.0 | 0.761062 | 0.510114 | 14,071 | 26,461 |

At the final step, cuts after 6 and 7 sites need ranks 2,967 and
8,597 respectively for 99% retained weight. These are boundaries of
the center-four and shifted layouts. Moving the cut away from the
center reduces this requirement substantially. Even the smaller
requirement exceeds 128. Satisfying one boundary alone does not
guarantee the same fidelity across a whole MPS.

The rank requirement is sensitive to the interaction. Repeating the
same 16-site circuit at $U/J=8$ with `--interaction 8`, the central
rank for 99% at $Jt=6$ drops to 575. A rank-128 cut discards 0.077836
of the weight. At $Jt=4$ it discards only 0.009005. Both 16-site runs
used a shared RTX A5000. Each took about 333 seconds including all
three cuts, six readouts and process startup.

```bash
python -m examples.ccs_hubbard_schmidt --length 16 --device cuda --cuts 6 7 8 \
    --ranks 16 64 128 256 512 1024 2048 4096 --steps 5 9 14 20 25 30 > spectrum.csv
```

## Reproduction

Use one CPU thread per numerical library. The native MPS uses U1U1 and
NumPy complex128. The [upstream review](symmray.md#upstream-audit-and-current-opportunities)
applies to the unchanged graded gate, SVD and readout paths.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for n in 8 10
do
    chi=$((4 ** (n / 2 - 2)))
    layout=shifted
    if [ "$n" = 10 ]
    then
        layout=pairs
    fi
    for u in -2 8
    do
        python -m examples.ccs_hubbard_convergence --length "$n" --interaction "$u" \
            --layouts single pairs shifted outer3 > "study-$n-$u.csv"
        python -m examples.ccs_hubbard_convergence --length "$n" --interaction "$u" \
            --layouts pairs center4 --chis "$chi" --cutoffs 0 --widths > "center-$n-$u.csv"
        python -m examples.ccs_hubbard_convergence --length "$n" --interaction "$u" \
            --layouts "$layout" --chis 256 --cutoffs 1e-6 1e-14 --widths > "intermediate-$n-$u.csv"
    done
done
```

The untruncated reference grows exponentially with chain length. For
16 sites reuse the [full-sector trajectory](2026-12-29-hubbard-ccs.md#what-converged)
or generate it with the first command below. It needs several GiB of RAM.
The archive must be a double-precision full-chain run with the same
initial state and sample times. The named chain uses $U/J=-2$.

```bash
python -m examples.ccs_hubbard --case chain16 --core-size 16 \
    --max-sector-size 268435456 --output exact16.npz
python -m examples.ccs_hubbard_convergence --length 16 --widths 8 10 12 14 \
    --max-sector-size 16777216 --layouts pairs shifted --reference exact16.npz \
    --chis 128 --cutoffs 1e-6 1e-14 > check16.csv
python -m examples.ccs_hubbard_convergence --length 16 --widths \
    --layouts center4 --reference exact16.npz --chis 128 --cutoffs 1e-6 1e-14 > center16.csv
```

See the [larger rank study](2026-12-30-fermionic-convergence.md)
for the long-time limitations on 16 and 60 sites.
