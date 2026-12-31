# 2026-12-30 — Real Pauli DMT and DAOE on 2D spin lattices

[Native replay](../../api/optimizers/pauli_dmt.md#daoe-with-physical-2d-regions) ·
[Diagnostics](../../api/optimizers/mpo.md#daoe-diagnostics) ·
[Reference tests](../../../tests/test_pauli_dmt_daoe.py)

## Findings

Weak damping helped the 4×4 Ising example. On the 3×3 Ising and exchange
examples the undamped controls had lower mean errors in the second half.
Keep a zero-damping control at the same rank, geometry and gate order.
These are finite trajectories for one initial condition per model.

The [DAOE map of Rakovszky, von Keyserlingk and Pollmann](https://arxiv.org/abs/2004.05177)
is diagonal in Pauli coordinates. It commutes with the change of storage
metric $c_P\mapsto\alpha^{w(P)}c_P$. We can apply the original counter
directly to weighted cores. The filter changes dynamics. The storage metric
changes the approximation chosen at finite bond dimension.

## Ising circuit

The [2D benchmark](../../../examples/pauli_daoe_2d.py) uses the existing
[scaling model](../../../examples/dmt_2d_scaling.py), an open grid in snake
row-major order, $J_{ZZ}=1$, $h_x=1.05$, $h_z=0.5$, $\Delta t=0.2$.
The initial density mixes a product pure state (60%) and the maximally
mixed state (40%). Each period applies half the field, all commuting ZZ
edges in order and the other field half. The reference evolves the pure
statevector and adds the invariant mixed component analytically at readout.
No global 16-spin density matrix is formed. The
[earlier ordinary MPO study](2026-12-30-mpo-daoe.md) used different gates
with fields distributed over edges, so the trajectories differ.

Real float64 Pauli storage, optimized strict DMT, no alternating refinement,
relative cutoff $10^{-12}$ and $\ell_*=3$ throughout. Every sampled local
error compares unnormalized two-site densities with the undamped circuit.

$$
{\color{blue}\epsilon_t}
=\sqrt{|E|^{-1}\sum_{e\in E}\|\rho_{e,t}-\rho^{\rm ref}_{e,t}\|_F^2},
\qquad
{\color{purple}r_t}
=\frac{\|\rho^{\rm compressed}_t\|_F}{\|\mathcal D(\rho^{\rm input}_t)\|_F}.
$$

The ratio isolates filter recompression after that period's gates. The
table shows the mean of $\epsilon_t$ over steps 17–32 and the largest
filter ratio. The undamped runs skip the additional sweep.

### 4×4, χ = 32, all 36 corners

| α | γ | Periods between filters | Step 4 | Step 12 | Step 32 | Late mean | Peak ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | — | 0.012669 | 0.027345 | 0.012335 | 0.013857 | — |
| 1 | 0.01 | 1 | 0.012370 | 0.027517 | 0.012129 | 0.013316 | 1.0182 |
| 1 | 0.03 | 1 | 0.011554 | 0.026014 | 0.012287 | 0.013338 | 1.0428 |
| 1 | 0.06 | 2 | 0.011932 | 0.026896 | 0.012355 | 0.013441 | 1.0729 |
| 1 | 0.10 | 1 | 0.014892 | 0.029776 | 0.014313 | 0.015392 | 1.0652 |
| 0.5 | 0 | — | 0.007655 | 0.022887 | 0.011345 | 0.012841 | — |
| 0.5 | 0.01 | 1 | 0.007241 | 0.022027 | 0.011348 | **0.012504** | 1.0142 |
| 0.5 | 0.03 | 1 | 0.007701 | 0.022814 | 0.011767 | 0.012824 | 1.0343 |

At $\alpha=0.5$, $\gamma=0.01$ improved the late mean by about 2.6% over
the matching undamped control. Their final errors were nearly equal.
The final physical norms were 0.00533 and 0.00628 respectively, close
to the maximally mixed norm 0.00391 and far below the exact unitary norm
of about 0.600. Accurate local measurements do not imply global accuracy.

### Geometry and bond cap

Same 4×4 circuit, $\alpha=1$. The budget column is the smallest reported
residual rank budget for the damped run. Full region scans were enabled
in a separate two-step 4×4 corner check at χ = 32 and throughout the
3×3 runs. The long 4×4 runs retained the usual bond and trace checks.

| Protection | χ | Late mean γ = 0 | Late mean γ = 0.03 | Budget |
| --- | ---: | ---: | ---: | ---: |
| Edges | 32 | 0.024892 | 0.014402 | 18 |
| Corners | 32 | 0.013857 | 0.013338 | 14 |
| All connected triples | 32 | 0.013412 | 0.013380 | 13 |
| Corners | 24 | 0.014296 | 0.013985 | 10 |

The largest trace error at period boundaries was below $2.2\times10^{-12}$
in these 4×4 runs. At 3×3, χ = 24 and all 16 corners, the mean over
steps 13–24 was 0.074285, 0.077677 and 0.083216 for $\gamma=0,0.03,0.10$.

### Reproduce the Ising runs

Run from the project root with `PYTHONPATH=src` and one BLAS thread.
Each example prints one JSON record per period and damping strength.

```bash
python examples/pauli_daoe_2d.py --shape 4 4 --chi 32 --steps 32 --gammas 0 .01 .03 .1
python examples/pauli_daoe_2d.py --shape 4 4 --chi 32 --steps 32 --alpha .5 --gammas 0 .01 .03
python examples/pauli_daoe_2d.py --shape 4 4 --chi 32 --steps 32 --interval 2 --gammas .06
python examples/pauli_daoe_2d.py --shape 4 4 --chi 32 --steps 32 --protection edges --gammas 0 .03
python examples/pauli_daoe_2d.py --shape 4 4 --chi 32 --steps 32 --protection triples --gammas 0 .03
python examples/pauli_daoe_2d.py --shape 4 4 --chi 24 --steps 32 --gammas 0 .03
python examples/pauli_daoe_2d.py --shape 4 4 --chi 32 --steps 2 --check-regions --gammas 0 .03
python examples/pauli_daoe_2d.py --shape 3 3 --chi 24 --steps 24 --check-regions
```

## Infinite-temperature spin transport

The [exchange benchmark](../../../examples/pauli_daoe_transport.py)
starts from a traceless $Z$ operator on site $c$ at the integer midpoint.
Use `mode="heisenberg"`, `variant="operator"`, real coefficients, L-regions,
the conservative protected SVD, full checks and one filter per period.
The palindrome of exchange gates uses $(XX+YY+ZZ)/4$ with $\Delta t=0.4$.
Compare to direct dense conjugation by the same undamped gates on at
most nine spins. Total spin conservation gives a separate check.

$$
{\color{blue}C_i(t)}=2^{-N}\operatorname{Tr}[Z_i Z_c(t)],\qquad
{\color{purple}\sum_i C_i(t)}=1.
$$

| Grid | χ | Steps | Mean profile RMS in second half, γ = 0 | γ = 0.03 | γ = 0.10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2×3 | 16 | 16 | 0.083555 | 0.088526 | 0.091977 |
| 3×3 | 32 | 8 | 0.009368 | 0.009487 | 0.010191 |

The largest absolute sum-rule defect was below $5\times10^{-14}$.
Quimb retried an SVD with SciPy's `gesvd` on 3×3. Both runs completed.
The optional `--truncation optimized` hit strict marginal precision
checks on 3×3 at χ = 24 and 32 during the second undamped period, and
at χ = 48 during the third period with γ = 0.03. The χ = 32 defect
was $3.64\times10^{-13}$ against a $2.56\times10^{-13}$ limit.
Those incomplete runs are excluded. No tolerance was relaxed.

```bash
python examples/pauli_daoe_transport.py --steps 16
python examples/pauli_daoe_transport.py --shape 3 3 --chi 32 --steps 8
```

## Guard and compatibility

On a 2×3 all-zero product density, χ = 2 and γ = 1.2, one filter with
strict corner constraints produced $r=1.1488645$ in both MPO drivers.
All eight corner densities matched. A bound of 1.05 rejected the update
and preserved the committed state. This illustrates growth relative to the
filtered target. No runaway trajectory or PEPO stability result follows.

**Adopt** the existing interval transfer, backend-native matrix products
and public Quimb `squeeze(fuse=False, include=None, exclude=None, inplace=False)`.
The 48-site unit-bond product exposed a greedy initial norm path with more
than 52 einsum labels. At 64 sites the intermediate exceeded NumPy's rank
limit. Squeezing the unit legs on a temporary network before the norm
avoids both issues. No upstream code or global dispatch was changed.
**Defer** block-sparse DAOE, accelerators and PEPO evolution.

The [upstream sources and environment versions](2026-12-30-mpo-daoe.md#compatibility-and-validation)
were rechecked. Quimb 1.16 on CPU produced the tables. Both Quimb versions
support the same `compress`, `canonicalize_`, `squeeze` and Autoray
`do` operations used here. The second environment covered CPU Torch and JAX.
