# 2026-12-03 — Stabilizer MPS versus Clifft at growing active width

The stabilizer MPS was 25× faster on Torch CPU for the single exact parity
query at 28 qubits. Clifft's active width equaled the number of qubits for
every successful compile. The coefficient MPS peaked at bond dimension 2.
The comparison used the existing `develop` working tree at `1e7e3d1` and
the Torch fixes from the [preceding audit](../docs/development/notes/2026-12-03-stabilizer-torch-compression.md).

## Circuit and reference

Prepare $|+\rangle^{\otimes n}$, apply $R_Z(a_j)$ at each site,
$R_{ZZ}(b_j)$ on every open-chain bond $(j,j+1)$, then $R_Y(c_j)$ at each
site. Use radians with zero-based indices and
$a_j=0.18+0.035(j\bmod 5)$, $b_j=0.29+0.06(j\bmod 4)$, and
$c_j=0.24+0.034(j\bmod 7)$. Query the probability of the $+1$ outcome of a
single $X^{\otimes n}$ measurement. Every cut is crossed by one entangling
gate of operator Schmidt rank 2. The on-site rotations introduce
non-Clifford degrees of freedom throughout the chain. Clifft uses a dense
array over its active coordinates. [Clifft cost model](https://unitaryfoundation.github.io/clifft/stable/theory/stabilizer-optimization/)

The reference contracts bra and ket Z spins along the chain with a
four-state transfer matrix. With $z_j,z'_j\in\{+1,-1\}$, define
$E(z)=\sum_j a_j z_j+\sum_{j=0}^{n-2}b_j z_jz_{j+1}$ and
$A_j=R_Y(c_j)^\dagger X R_Y(c_j)$. Then

$$
{\color{blue}\langle X^{\otimes n}\rangle}
=2^{-n}\sum_{z,z'} e^{i[E(z')-E(z)]/2}
\prod_j (A_j)_{z'_j,z_j},\qquad
{\color{purple}p_+}=\frac{1+\langle X^{\otimes n}\rangle}{2}.
$$

A dense statevector cross-check agreed at 8 and 16 qubits. The wide MPS
checks used the raw parity expectation as well as the probability to
resolve biases too small for float64 probabilities near $1/2$. At 256
qubits the Torch expectation agreed with the $9.3551\times10^{-22}$
reference to $6.9\times10^{-14}$ relative error. Across successful
probability queries, maximum absolute errors were $2.3\times10^{-16}$
for MPS and $3.8\times10^{-14}$ for Clifft.

## Single-core CPU timings

Each time is the median of three warm runs, with five at 23 qubits, on a
single pinned Xeon W-3375 core. Clifft 0.14.0 used default compilation and
`record_probabilities(program, "0")`. Pepsy 0.6.0 used `direct`, `chi=None`,
complex128, and the default numerical cutoff with `expectation("X" * n)`.
Pepsy ran with Quimb 1.15.0, isolated Autoray 0.11.0, and Torch
2.14.1+cu126 for the Torch CPU column. Times include Clifft compilation or
MPS construction and evolution, plus the query. Imports and warmup are
outside the timings.

| Qubits | Clifft, s | Pepsy NumPy, s | Pepsy Torch, s |
| ---: | ---: | ---: | ---: |
| 16 | 0.00129 | 0.0309 | 0.0576 |
| 20 | 0.00831 | 0.0384 | 0.0693 |
| 22 | 0.0342 | 0.0436 | 0.0799 |
| 23 | 0.0849 | 0.0451 | 0.0831 |
| 24 | 0.147 | 0.0479 | 0.0891 |
| 26 | 0.651 | 0.0526 | 0.0943 |
| 28 | 2.534 | 0.0560 | 0.101 |
| 32 | Allocation failed under 2 GiB cap | 0.0664 | 0.119 |
| 64 | Dense-width compile limit | 0.143 | 0.257 |
| 128 | Dense-width compile limit | 0.332 | 0.588 |
| 256 | Dense-width compile limit | 0.853 | 1.430 |

At 28 qubits Clifft succeeded with an 8 GiB address-space cap and used
4.03 GiB peak process RSS. The 32-qubit run used a 2 GiB cap. At 64, 128,
and 256 qubits compilation hit Clifft's built-in 60-coordinate limit, and
its reconstruction fallback also hit the limit. Explicitly replacing the
default scheduling pass with `ActiveWidthSchedulePass()` preserved the
observed widths at 22, 26, and 32 and the compile limit at 64. Clifft's
exact probability API evaluates the original executable. [Clifft exact-query API](https://unitaryfoundation.github.io/clifft/stable/guide/strong-simulation/)

Adding a final layer of CZ gates between opposite chain halves and
measuring $Y^{\otimes n}$ preserved the probability because conjugation by
each CZ maps the paired $XX$ to $YY$. The 64-qubit Torch run took 0.257 s,
kept coefficient bond 2, and matched the transfer-matrix result. Clifft
again reached its compile limit. These timings cover one exact parity
query on a constructed circuit family. QEC workloads and shot throughput
are outside the benchmark scope.
