# Simultaneous PEPS patch compression, 29 December 2026

[All-bond environments](../../api/boundary/sweeps.md#open-peps-environments)
and the [layer update](../../api/optimizers/peps.md#simultaneous-patch-compression)
reuse a single SU or BP snapshot. The regression tests compare the four
map products of a complex $2\times2$ PEPS against independent least-squares
fits of the full wavefunction. Each fit sees the same unprojected state.

## Layered PEPO application

The default PEPO path now runs [grouped-site BP](../../api/bp.md#grouped-site-bp)
on the lazy operator application. Each patch contains the ket and bra
factors of both layers. The edge density, open metric and left/right
maps all use the same joint basis. The driver contracts a map into an
incident factor first at each truncated site. It constructs only the
output PEPS. Local contraction paths can still have large intermediates.

On a complex $2\times3$ PEPS (seed 391, $D=2$) and PEPO (seed 11, $K=3$),
compare with explicitly applying the operator before D2BP. Use $2\times2$
windows, greedy paths, no DIIS, BP tolerance $10^{-11}$, $\chi=2$ and
five ALS sweeps. With Quimb 1.16 all seven normalized environments
agreed to $2.0\times10^{-15}$ in maximum absolute error. The relative
state-vector error was $2.46\times10^{-14}$ or less. The regression
uses a tighter BP solve because Quimb 1.15 can stop a sweep apart.

The following [TFIM example](../../../examples/tfim_pepo.py) uses $J=h=1$,
a diagonal wall, a Strang step of $0.2$ and a BP tolerance of $10^{-9}$.

```bash
python examples/tfim_pepo.py --method patch --initial wall --lx 4 --ly 4 --d 2 --dt .2 --steps 4
```

Compare against an independent dense replay with onsite rotations
$e^{0.1iX}$ before and after all edge rotations $e^{0.2iZZ}$.

| Step | L2BP iterations | Bonds fit together | Squared normalized overlap |
| ---: | ---: | ---: | ---: |
| 1 | 0 | 0 | 1.00000000 |
| 2 | 2 | 24 | 0.99999991 |
| 3 | 6 | 24 | 0.99993386 |
| 4 | 12 | 24 | 0.99697937 |

The environment phase took 0.76 s for step two and 0.16 s each for
steps three and four in one CPU run with a single BLAS thread. The
same 254 contraction trees served all three compressed steps. A
separate replay with $h=0.625$, $J=1$ and step size $0.24$ gave
0.99902888 after four steps. Neither run measures production accuracy.

## Mixed rectangular windows

The sliding-window factory combines translated supports before calling
the existing intersection counter. For a cut with endpoints $S$ and
windows $W_i$, an explicit reference for the raw tensor is

$$
{\color{blue}N_{\mathrm{eff}}} =
\sum_{\varnothing\ne A\subseteq\{1,\ldots,m\}}
(-1)^{|A|+1}\,
{\color{purple}\frac{E_{R_A}}{z_{R_A}}},
\qquad R_A=S\cup\bigcap_{i\in A}W_i .
$$

The regression enumerates the 15 subsets of four strips on both a
$3\times3$ and a $4\times4$ lattice. Independent single-region
contractions of the explicitly applied PEPO check the raw and
PSD-corrected tensors for corner and interior cuts. A second check
enumerates all 4,095 subsets of the 12 translated $2\times3$ and
$3\times2$ supports on a $4\times4$ lattice. The 45 surviving
coefficients include $-3$ and $+2$.

Repeat the four-step dense comparison above from the same wall for
each cover. This comparison fixes the path search to 16 seeded random
greedy trials across all sizes. All 24 bonds fit together after the
first exact step.

| Window shapes | Placements | Squared normalized overlap at step four |
| --- | ---: | ---: |
| 2×2 | 9 | 0.9969793712 |
| 2×3 | 6 | 0.9969793159 |
| 3×2 | 6 | 0.9969793159 |
| 2×3 and 3×2 | 12 | 0.9969792602 |
| 4×3 | 2 | 0.9969792635 |
| 3×4 | 2 | 0.9969792635 |
| 4×3 and 3×4 | 4 | 0.9969792629 |

The larger windows did not improve the global overlap in this case.
For the two largest orientations, Cotengra with Cotengrust estimated
195.65 billion operations for greedy and 3.17 billion for a 16-trial
random greedy search across 344 regional contractions. The largest
estimated live intermediate storage per path fell from 38.01 million
to 8.39 million entries. These are planner estimates for a separate
$4\times4$ random PEPS and PEPO with $D=K=2$. They do not measure process
memory or wall-time speedups. The pure Python fallback also reduced
the estimates. Adopt `ReusableRandomGreedyOptimizer` with seed 42 and
`parallel=False` by default in `run_patch` for layered windows larger
than six sites. Smaller windows keep the cheap greedy search. Pass
`optimize` explicitly to choose the path optimizer for a comparison.

## Environment timing

On CPU with one BLAS thread, use `qtn.PEPS.rand(6, 6, 2, seed=173, dtype="complex128")`,
two batched SU gauge sweeps and all $2\times2$ sliding windows. Both plans
use greedy paths, identical frozen weights and PSD projection. Compare
`plan.contract_bonds(core, gauges=g)` with a dictionary of individual
`plan.contract_open(core, output_inds=ix, gauges=g)` calls over the same
60 bonds. The batch size was 32. Times exclude gauging and ALS.

| Method | First call, seconds | Median of three warm calls, seconds |
| --- | ---: | ---: |
| Separate cuts | 6.789 | 1.673 |
| Shared snapshot | 1.168 | 0.230 |

The largest relative Frobenius discrepancy was $8.92\times10^{-15}$
or less. The speed ratio includes shared preparation, cancellation of
disconnected spectators, tree reuse and batching. It applies to this
environment benchmark only. Larger windows and bond dimensions can make
the contractions and the $d^4$ entries per open bond expensive.

## Earlier contracted gate reference

Start the open $4\times4$ lattice in $|0\rangle$ for $i+j<4$ and
$|1\rangle$ elsewhere. Apply $e^{0.15iX}$ at every site followed by
$e^{0.24iZZ}$ on every edge. Repeat this synthetic layer twice at
$\chi=2$ and compare against an independent dense gate replay. The
first layer fits exactly. The second reduces all 24 bonds from four to
two in one ALS batch with five sweeps and the default windows.

| Closure | Squared normalized global overlap after two layers |
| --- | ---: |
| SU, two sweeps | 0.99999814225 |
| D2BP, converged after five iterations | 0.99999814299 |

The SU run used a fixed sweep budget. These are short-time checks on
a synthetic input. No production Eli schedule or 98-spin replay was run.

## Repeated quench and conditional fits

The [quench example](../../../examples/peps_patch_quench.py) runs
the public optimizer on **every edge**, including all 32 cuts on a
$4\times4$ torus. Use the intermediate-temperature parameters of
[Haghshenas et al., Fig. 2d](https://arxiv.org/html/2503.20870v3)
on this smaller lattice. Start with $R_y(\pi/18)|0\rangle$ per site
and evolve $H=2\sum_i X_i-\sum_{ij\in E}Z_iZ_j$ with a second-order
step of $0.25$ and a bond-two PEPO. Compare with an independent dense
replay of the same circuit.

```bash
python examples/peps_patch_quench.py --d 6 --ell 2 --warm-start
python examples/peps_patch_quench.py --d 6 --ell 2 --warm-start --correction
python examples/peps_patch_quench.py --d 6 --ell 2 --warm-start --pbc --final-only
python examples/peps_patch_quench.py --size 6 --d 6 --warm-start --pbc --profile --periods 5
```

Use connected regions through two sites, five ALS sweeps, parallel
DIIS with tolerance $10^{-10}$, 200 iterations and up to 200 additional
damped iterations. All selected residuals met tolerance. The first two
periods fit exactly. Times average periods 3–6 and exclude dense readout.
Report the squared normalized overlap $F$ and the absolute error of
$\langle(\sum_i Z_i/16)^2\rangle$ at **period six**. BP iterations
sum over the four compressed steps. The second count is the optional
correction. All corrected runs also used warm starts.

| Edges | D | Method | BP iterations | Seconds/update | F | Moment error |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Open | 4 | Cold | 191 | 0.989 | 0.6593 | 0.0228 |
| Open | 4 | Warm | 114 | 0.719 | 0.6593 | 0.0228 |
| Open | 4 | Corrected | 159 + 273 | 1.668 | 0.6232 | 0.0109 |
| Open | 6 | Cold | 129 | 2.234 | 0.9117 | 0.0028 |
| Open | 6 | Warm | 113 | 2.102 | 0.9117 | 0.0028 |
| Open | 6 | Corrected | 127 + 249 | 3.771 | 0.8827 | 0.0063 |
| Periodic | 4 | Cold | 153 | 1.616 | 0.0152 | 0.3008 |
| Periodic | 4 | Warm | 134 | 1.533 | 0.0152 | 0.3008 |
| Periodic | 4 | Corrected | 369 + 285 | 4.466 | 0.0493 | 0.0242 |
| Periodic | 6 | Cold | 158 | 5.121 | 0.2023 | 0.4188 |
| Periodic | 6 | Warm | 181 | 5.361 | 0.2023 | 0.4188 |
| Periodic | 6 | Corrected | 185 + 626 | 9.750 | 0.0376 | 0.0416 |

Warm starts reduced BP iterations in three of the four comparisons.
Periodic D = 6 took 23 more iterations with transport. Higher D
improved fidelity in both warm runs. The periodic moment
error grew at the final time. The second sweep helped that observable
on the torus and reduced fidelity at D = 6. It remains opt-in.
On a periodic $6\times6$ system at D = 6, the first three compressed
updates averaged 11.13 s across 72 independent cuts. No dense readout
was performed there. Times are estimates on a shared Xeon W-3375,
with one BLAS thread except four for the periodic $4\times4$ D = 6 runs.

At the first periodic D = 4 compression, a separate 32-cut profile
used the same frozen layered problem and 32 seeded random greedy
trials per topology. Reusing exact dangling branch contractions
cut warm environment time from 0.884 to 0.393 s at order two, 3.33
to 1.79 s at order three and 27.59 to 21.45 s at order four.
The moment and fidelity agreed within $10^{-9}$. The unprojected
tree contractions also agree with independent fused cuts for arbitrary
nonstationary messages. Only the branch layout survives between calls.

### Queued gates across a periodic boundary

The [periodic quench comparison](2026-12-29-peps-pbc/README.md) checks
sequential SU and patch ALS updates against the simultaneous PEPO route.

For a gate between the first and last sites of a periodic axis,
the coordinate distance test sent the entire queue to the contracted
target path. Warm starts and retries then raised a layered BP error.
The patch path now checks the shared PEPS bond. Directional strip
sweeps retain their coordinate check. The PEPO route is unchanged.

The [seam regression](../../../tests/test_peps_patch_update.py)
checks both axes on a 3×3 torus. It compares an untruncated ZZ and
one-site rotation with direct gating, checks the selected bond after
truncation and verifies message transport. Open lattices still reject
layered warm starts for the same distant coordinates.

Adopt Quimb's tensor bond query for the dense patch path. The check
used Quimb 1.16.0, NumPy 2.5.5, Autoray 0.11.0 and Cotengra 0.8.4.
The [lazy BP](https://github.com/jcmgray/quimb/blob/main/quimb/tensor/belief_propagation/l2bp.py)
and [dense BP](https://github.com/jcmgray/quimb/blob/main/quimb/tensor/belief_propagation/d2bp.py)
compressors produced relative state errors below $6\times 10^{-15}$
against simultaneous BP projection with identical messages on the
period-five torus input. This comparison checks map insertion.
The local truncation error remains a separate issue.

## Backend audit

Adopt the public [Quimb](https://quimb.readthedocs.io/en/latest/changelog.html)
`PEPO.apply(contract=False, compress=False)` and `L2BP` APIs for the
layered path. Explicit SU uses `contract=True` and `Tensor.gate_`.
Use
[Autoray](https://github.com/jcmgray/autoray) batched QR, SVD and Hermitian
solves, and [Cotengra](https://cotengra.readthedocs.io/en/latest/)
[cached expressions](https://cotengra.readthedocs.io/en/latest/changelog.html).
Use an explicit matrix transpose for the left factor on both Quimb 1.15.0
and 1.16.0. Only 1.16 accepts the new `transpose` keyword here.
Defer [Symmray](https://github.com/jcmgray/symmray)
[graded arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
because the dense ALS reshape does not preserve charge sectors.

Measurements used Python 3.12.16, Quimb 1.16.0, Cotengra 0.8.4, NumPy
2.5.5 and Autoray 0.11.0. The extended CPU checks used Cotengra
0.8.5.dev2+g6d7f7578b, NumPy 2.5.2, Symmray 0.5.0, Torch 2.14.1 and
JAX 0.11.2. No package changes or new compatibility shims were required.
