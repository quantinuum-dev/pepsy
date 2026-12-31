# 2026-12-30 — Adaptive DAOE and convergence on mapped 2D lattices

Increasing the bond cap improved accuracy more consistently than varying
damping in this Ising circuit. Keep damping optional and include an
undamped control. A displacement limit controls one source of error.
It gives no guarantee of stable long-time evolution.

[Adaptive filter](../../api/optimizers/mpo.md#adaptive-daoe) ·
[Zero-damping estimator](../../api/optimizers/pauli_dmt.md#zero-damping-extrapolation) ·
[Study](../../../examples/pauli_daoe_convergence.py) ·
[Tests](../../../tests/test_daoe_convergence.py)

## Protocol

We used the [previous Ising circuit](2026-12-30-pauli-dmt-daoe.md#ising-circuit)
with open edges, snake row-major storage, $J_{ZZ}=1$, $h_x=1.05$,
$h_z=0.5$ and $\Delta t=0.2$. The input mixes 60% pure product state
with 40% maximally mixed state. Each step applies half the field, all
ZZ gates and half the field. Errors are relative to this discrete circuit.

Native float64 Pauli DMT used storage weight $\alpha=0.5$, all physical
three-site L regions, strict protection, relative cutoff $10^{-12}$ and
zero refinement sweeps. Each nonzero filter followed a complete step and
kept weights through three intact. Full region scans were off in these
runs. The minimum residual rank budgets were 10 on 4×4 and 4×5,
and 12 on 5×5. A smaller cap can fail strict protection even for a weak
filter. For example, a 2×3 zero product at $\alpha=0.5$ and 5% change
required four directions at the middle cut when starting with $\chi=3$.

The **adaptive** rule is a Pepsy heuristic. At each filter choose the
largest $\gamma\le0.02$ whose exact relative Hilbert–Schmidt displacement
is at most 5%. This uses the current physical Pauli mass before truncation.
The **fit** follows the weak-damping idea of
[Rakovszky, von Keyserlingk and Pollmann](https://arxiv.org/pdf/2004.05177).
We fit a line in fixed $\gamma$ to each complex entry of each edge density.
The undamped and adaptive controls stay outside the fit. With strengths
$(0.005,0.01,0.02)$ the intercept weights are $(1,1/2,-1/2)$, giving
worst-case amplification 2 and scaled design condition number 4.38.

For the physical edge set $E$ let $A_e$ be the unnormalized two-site
density. Report arithmetic means of the per-step distances

$$
{\color{blue}d(A,B)}=\sqrt{\frac{1}{|E|}\sum_{e\in E}\|A_e-B_e\|_F^2},
\qquad
{\color{purple}\epsilon_\chi}=d(A_\chi,A_{\rm exact}),\qquad
\Delta_\chi=d(A_\chi,A_{\chi_{\rm prev}}).
$$

## Exact circuit errors

Through 20 sites the reference evolves the pure statevector, applies
the full commuting ZZ layer as a binary diagonal and adds the invariant
identity contribution analytically. The table averages $\epsilon_\chi$
over steps 9–16.

| Grid | χ | γ = 0 | 0.005 | 0.01 | 0.02 | Adaptive | Fit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4×4 | 24 | 0.024004 | 0.024206 | 0.024408 | 0.024704 | 0.024335 | 0.024559 |
| 4×4 | 32 | 0.020774 | 0.020112 | 0.019759 | 0.019473 | 0.019957 | 0.020585 |
| 4×4 | 40 | 0.017320 | 0.017420 | 0.016857 | 0.016722 | 0.016725 | 0.017855 |
| 4×5 | 24 | 0.020282 | 0.020153 | 0.020115 | 0.020251 | 0.020161 | 0.020617 |
| 4×5 | 32 | 0.016754 | 0.016368 | 0.016226 | 0.016177 | 0.016397 | 0.016765 |
| 4×5 | 40 | 0.014604 | 0.014473 | 0.014267 | 0.014242 | 0.014442 | 0.014954 |

On 4×5, increasing χ from 24 to 40 without damping reduced the error
by 28%. At χ = 40, fixed 0.02 improved the control by 2.5% and adaptive
damping by 1.1%. The adaptive strengths ranged from 0.00518 to 0.00891
at this cap. The best sampled strength varied with χ and grid.

### Sensitivity to the fit window

We repeated 4×5 with all positive strengths divided by ten. The table
uses steps 9–16. The control column measures $d(A_{\rm fit},A_0)$ at
the same χ. The window column measures the change of intercept when
dropping the largest strength. Both use the local matrix differences.

| χ | Positive γ values | Fit error to exact | Distance to control | Window change |
| ---: | --- | ---: | ---: | ---: |
| 32 | 0.005, 0.01, 0.02 | 0.016765 | 0.003195 | 0.005286 |
| 32 | 0.0005, 0.001, 0.002 | 0.016906 | 0.002206 | 0.002239 |
| 40 | 0.005, 0.01, 0.02 | 0.014954 | 0.003376 | 0.004347 |
| 40 | 0.0005, 0.001, 0.002 | 0.014841 | 0.001255 | 0.001637 |

The weaker window tracked the held-out control more closely. The
smallest single strength at χ = 40 was even closer to that control
(0.000507). Extra recompression at every positive strength and finite-rank
changes can spoil a smooth fit. On a single Pauli string at sufficient
rank, halving the strengths reduced linear extrapolation error by the
expected factor of about four. The truncated lattice trajectories give
no evidence for assuming this rate.

### Longer 4×4 trajectories

Mean edge errors over steps 17–32 show a modest advantage for fixed
0.01 at χ = 32. The 5% adaptive policy first reached its 0.02 cap at
step 17 for χ = 24 and step 20 for χ = 32.

| χ | γ = 0 | 0.005 | 0.01 | 0.02 | Adaptive | Fit |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 0.013410 | 0.013375 | 0.013384 | 0.013594 | 0.013602 | 0.013423 |
| 32 | 0.012841 | 0.012534 | 0.012504 | 0.012675 | 0.012609 | 0.012643 |

The physical Hilbert–Schmidt norm decreased at every period boundary
in all ten runs. At χ = 32 the final norms were 0.006281 undamped,
0.005332 with fixed 0.01 and 0.005245 with adaptation. The exact
unitary value was about 0.600. Even the undamped compression removed
substantial global weight. This limits what local accuracy can establish.

Across all five studies the peak recompression ratio was 1.07823 for
fixed damping and 1.02612 for adaptation, both on 4×5. The largest
absolute trace deviation was below $1.6\times10^{-12}$. We monitored
the ratio with the optional rejection guard off. These observations
cover the sampled steps and parameters only.

## 5×5 convergence

For a local edge observable, a commuting ZZ layer adds at most one
nearest-neighbor shell in backwards evolution. Gates outside that
shell commute past the current support and cancel. On the product
component we can therefore evolve the induced subgraph of radius $t$
for $t$ steps. The independent 3×4 test checks every edge against a
full statevector. On 5×5 we used this exact local reference at steps
1 and 2 only. At step 2, undamped errors for χ = 32, 40, 48 were
0.001877, 0.001093 and 0.000806. Adaptive errors were 0.001885,
0.001098 and 0.000822.

Below are the **differences between bond caps** $\Delta_\chi$ averaged
over steps 7–12. The later reference error is unknown. Two capped
trajectories can agree while sharing a bias.

| χ pair | γ = 0 | 0.005 | 0.01 | 0.02 | Adaptive | Fit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 → 40 | 0.010921 | 0.010829 | 0.010380 | 0.009653 | 0.010931 | 0.011663 |
| 40 → 48 | 0.007526 | 0.007193 | 0.007057 | 0.006745 | 0.007201 | 0.007816 |

The differences decreased for every method. At χ = 48 the adaptive
strength ranged from 0.00412 to 0.00679. This is convergence evidence
for the MPO bond cap on a fixed grid. Finite-size scaling and PEPO
evolution remain outside this experiment.

## Reproducibility check

The optimized DMT split used in the tables restores the two protected
projections after inverting a multidimensional pivot. Leaving this
correction out changed the 4×4, χ = 32, γ = 0.01 edge error by up to
0.000224 over 16 steps. With the correction, the isolated source tree
matched every recorded error to within $4\times10^{-18}$. A
[rotated weak-pivot regression](../../../tests/test_dmt_refinement.py)
checks both protected borders after an actual rank reduction.

## Reproduction

Run from the repository root with `PYTHONPATH=src` and one BLAS thread.
Each command emits JSON lines grouped by step, bond cap and method.

```bash
python examples/pauli_daoe_convergence.py --shape 4 4 --steps 16 --chis 24 32 40
python examples/pauli_daoe_convergence.py --shape 4 5 --steps 16 --chis 24 32 40
python examples/pauli_daoe_convergence.py --shape 5 5 --steps 12 --chis 32 40 48
python examples/pauli_daoe_convergence.py --shape 4 5 --steps 16 --chis 32 40 --gammas .0005 .001 .002
python examples/pauli_daoe_convergence.py --shape 4 4 --steps 32 --chis 24 32
```

Group by `chi`, `method` and `gamma_cap`. Use `pair_rms` for reference
error, `chi_delta` for adjacent caps and `undamped_delta` for distance
to the same-cap control. An unavailable reference produces JSON null.
The extrapolated rows describe local estimates only. They have no
global operator norm.

## Compatibility and checks

The [upstream sources and installed versions](2026-12-30-mpo-daoe.md#compatibility-and-validation)
were checked again. **Adopt** the existing matrix-unit and native Pauli
transfers with backend-matched cores, Autoray operations, Quimb
`compress(form=None, create_bond=False, **compress_opts)` and the existing
DMT interval transfer. Both environments expose NumPy
`svd(a, full_matrices=True, compute_uv=True, hermitian=False)`. The host
fit uses reduced SVD on the scaled design matrix. No shim was needed.
**Defer** block-sparse DAOE and accelerator validation.

CPU Quimb 1.16.0 produced the tables. Some decompositions emitted
Quimb's fallback warning and completed with SciPy `gesvd`. Independent
checks covered dense Pauli enumeration, adaptive cache changes, a lossy
3×3 corner sweep, failed-update rollback, complex fits, singular input
rejection and exact light cones. The second environment covered CPU
Torch and JAX. See the [validation record](../../../history/2026-12-30-daoe-convergence.md).
