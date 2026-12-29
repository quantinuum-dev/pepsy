# Dense gates as real Pauli interval transfers

The [persistent DMT driver](../../api/optimizers/pauli_dmt.md#dense-gates-on-distant-sites)
compiles a dense two-qubit gate using only its endpoints. The span sets
the number of intermediate identity maps and the number of DMT splits.

## Minimal transfer bond

Group each site's output and input legs in MPO order and split the
resulting $4\times4$ matrix to obtain $U=\sum_{k=1}^r A_k\otimes B_k$.
Use the adjoint gate first in Heisenberg mode. At any cut separating the
two operands, vectorization gives the following rank in exact arithmetic.

$$
{\color{blue}D_{\min}} =
\operatorname{rank}\left(M_U\otimes\overline{M_U}\right)
= {\color{purple}r^2}.
$$

Here $M_U$ is the grouped gate matrix. Local changes to Pauli coordinates
and nonzero diagonal weights are invertible. Spectator identities leave
the rank unchanged. A real transfer has the same rank over the real and
complex numbers. Thus $r^2$ is sufficient and necessary for a nonzero
gate. This bound concerns the **transfer**. The density MPO can still
require a larger state bond after a gate.

## Real endpoint factors

Define each left map by $F_{kl}^{ab}=\operatorname{Tr}(P_a A_k P_b A_l^\dagger)/2$
and define $G$ with the right factors. For fixed $a,b$, interchanging
$k,l$ conjugates the entry. The real part is symmetric and the imaginary
part antisymmetric. The two cross terms vanish on summation, giving

$$
\sum_{kl} F_{kl}\otimes G_{kl} =
\sum_{kl}
{\color{blue}(\Re F_{kl}+\Im F_{kl})}
\otimes {\color{purple}(\Re G_{kl}-\Im G_{kl})}.
$$

The compiler applies $S T S^{-1}$ to each real endpoint with
$S=\operatorname{diag}(1,\alpha,\alpha,\alpha)$. The interior carries
the shared product of the channel identity and the physical identity.
The existing interval update applies the complete map before truncation.

## Analytical ZZ construction

The default compiler recognizes the exact pattern $\operatorname{diag}(a,b,b,a)$
in a fixed matrix or a four-axis gate. Write $u=(a+b)/2$, $v=(a-b)/2$,
so $U=u II+v ZZ$. Its two operator Schmidt values are $2|u|,2|v|$.
The same numerical rank test as the general compiler reduces product gates
to one channel. A trainable dense Torch gate can have off-diagonal
derivatives even at a diagonal value, so it stays on the general path.

Define the local maps $C(P)=ZPZ$, $D(P)=\{Z,P\}/2$ and
$F(P)=[Z,P]/(2i)$. With $t=2\Re(v\bar u)$ and $s=-2\Im(v\bar u)$,
the real conjugation transfer is

$$
\mathcal T =
|u|^2 I\otimes I + |v|^2 C\otimes C
+ {\color{blue}D}\otimes(tD+sF)
+ {\color{purple}F}\otimes(sD-tF).
$$

For $R_{ZZ}(\theta)$, $t=0$ and $s=\sin\theta$. The four left maps are
independent, and so are the four right maps when $\sin\theta\ne0$.
In weighted Pauli coordinates only $D$ changes, with
$D_{Z,I}=\alpha$ and $D_{I,Z}=1/\alpha$. The ordinary MPO adapter
uses $[Z,P]/2$ in matrix units and adjusts the coefficients accordingly.
No gate SVD, angle reconstruction or full transfer matrix is needed.
This specialization leaves the subsequent state factorizations intact.

Both Pauli entry points compile distant dense gates automatically.
Ordinary DMT replay uses the joint interval on the first and subsequent
fixed two-qubit conjugations. Explicit canonical and full schedules remain
available. A general gate can expand each state bond by up to 16 before
the protected sweep. The Torch lattice examples reuse fixed maps by span.

## Precision and differentiation

The automatic split keeps singular values above $4\epsilon\sigma_{\max}$
on the gate. Forming a transfer first would square the smallest relative
singular value. The gate threshold is independent of the state cutoff.
Fixed factorization retains all 16 channels via an identity factor.

For trainable Torch gates, freeze the right singular basis $V$ at the
current point and compute a thin QR of $M_U V$. In a constant-rank
neighborhood this spans the columns of $M_U$, so $Q(Q^\dagger M_U)$
represents the gate throughout that neighborhood. This avoids derivatives
of singular vectors at repeated singular values. Rank changes and singular
state factorizations still require care. In particular, keeping redundant
channels for a ZZ rotation can make a subsequent QR rank deficient.

The ZZ rotation is a product gate at zero angle. Its conjugation
$e^{-i\theta ZZ}XI e^{i\theta ZZ}$ has derivative $2YZ$ at zero. The
rank-one chart misses that derivative. Automatic compilation warns for
trainable product gates. The fixed transfer recovers the weighted
coefficient derivative $2\alpha$ before state factorization. In a
five-site Torch check, differentiation through a singular state QR
returned a nonfinite result with native QR. Adaptive QR gave a finite
but inaccurate derivative. Check against a dense calculation or finite
differences at a rank transition.

## Validation

[Regression tests](../../../tests/test_pauli_dmt_dense_gates.py) cover
direct dense conjugation in both pictures, reversed operands, gate reuse,
real and complex storage, both sweep directions, protected marginals
under finite-rank loss, rollback and a differentiable ZZ rotation.
The CPU comparison against independently constructed float64 transfer
maps used one 372-gate Trotter step and a 13,320-gate compressed circuit.

| Input | Pauli weight | Maximum absolute entry difference |
| --- | ---: | ---: |
| Trotter | 0.25 | $1.12\times10^{-15}$ or less |
| Compressed | 0.25 | $6.22\times10^{-15}$ or less |
| Compressed | 0.625 | $1.78\times10^{-15}$ or less |

All two-site ZZ transfers had width four. The check compared the contracted
endpoint maps and interior identities. It did not replay full trajectories.

### Independent review on 29 December

Using NumPy seed 6680, 1,600 random two-qubit operators covered Schmidt
ranks one through four, both operand orders and pictures, four storage
dtypes and weights 0.125, 0.625, 1 and 2. All compiled widths matched
$r^2$. The maximum relative Frobenius discrepancy from dense Pauli
conjugation was below $6.7\times10^{-15}$ in double precision and
$1.41\times10^{-6}$ in single precision.

For 20 trainable full-rank complex128 gates, the Torch gradients of
random linear measurements of the compiled transfer matched direct
conjugation within $1.8\times10^{-15}$ relative Frobenius error.
This check covered both pictures with reversed operand order.

On an RTX A5000, a five-site Torch sequence of ZZ, a one-site rotation
and a reversed general two-site unitary agreed with direct evolution
in both pictures to $3.47\times10^{-16}$ maximum entrywise error in
float64 and $1.18\times10^{-7}$ in float32.

A six-site CUDA test used a rank-ten product mixture, $\chi=10$ and
$\alpha=0.25$. Three updates covered both interval sweep directions
and a reversed adjacent pair. Each split sequence changed the global
density matrix by more than 0.013 in Frobenius norm. The largest error
on the four protected two-site marginals was below $2.43\times10^{-14}$.
The largest absolute isometry defect outside the recorded center was
below $5.03\times10^{-14}$. A rejected nonfinite adjacent gate preserved
the preceding report and center.

### Default compiler timings on 29 December

The CPU microbenchmark used one thread and a 16-site driver with
$\alpha=0.25$. It compiled the same native dense $R_{ZZ}(0.1)$ for
positions $(1,14)$ in five batches of 1,000 calls each. The comparison
disabled only ZZ recognition for the general compiler. Times are medians
in microseconds per construction and exclude applying the transfer.

| Backend | Analytical | General | Speedup |
| --- | ---: | ---: | ---: |
| NumPy float64 | 100.76 | 231.08 | 2.29× |
| Torch CPU float64 | 341.68 | 1,224.75 | 3.58× |
| NumPy float32 | 96.60 | 234.42 | 2.43× |
| Torch CPU float32 | 364.96 | 1,280.02 | 3.51× |

Across 100 angles including zero, $\pi$, small angles and 90 uniform
samples on $[-30,30]$ with seed 84, the largest absolute discrepancies
from the independent trigonometric transfer were $9.80\times10^{-16}$
in float64 and $3.88\times10^{-7}$ in float32. A separate check against
the archived gate maps found a maximum difference of $2.23\times10^{-16}$
or less for the 372-gate Trotter step and both 13,320-gate compressed
circuits above. Each compressed circuit contained 3,520 RZZ gates.

Applying a prepared map eliminates construction work. For a six-site
product input, $\chi=16$, $\alpha=0.25$ and repeated $R_{ZZ}(-0.1)$
on $(0,5)$, the median over five batches of 20 gates was 7.82 ms per
automatic gate versus 7.61 ms with reuse in NumPy. Torch CPU measured
15.09 ms versus 14.03 ms. Final states agreed entrywise in this test.
These figures do not predict large-system trajectory timings.

## Queue validation

The [stream tests](../../../tests/test_dmt_gate_stream.py) reproduce
overflow with a finite gate scaled by $10^{22}$ in single precision.
Only endpoint maps contain products of gate elements or Pauli weights.
Checking these endpoints during compilation lets the driver reject
nonfinite cores before installing any part of the new stream.
During application, every position still needs a bond check. Consecutive
references to the same identity tensor share one finiteness check per
application so a subsequent edit to a supplied core is still detected.

A CPU check reconstructed 224 transfers per dtype against dense Pauli
conjugation. The sample used ZZ angles $0,\pi,0.37,-0.12$ and 24 random
two-qubit unitaries from complex Gaussian QR (NumPy seed 7091), both
endpoint orders across 16 sites, both pictures and weights 0.25 and 1.
Maximum absolute entry errors were $7.83\times10^{-6}$ for
float32 and $1.74\times10^{-14}$ for float64, rounded up. This checks the
transfer before state compression.

## Symbolic rotation gradients

The shared resolver used to convert the angle in a `rot` entry to a Python
float. That conversion dropped the gradient before transfer compilation.
The resolver now moves the constant matrices to the angle's backend via
the existing dense converter and evaluates sine and cosine there.

The [stream regressions](../../../tests/test_dmt_gate_stream.py) compare
the matrices and projected derivatives on all three optimizers. A separate
four-site replay checks the derivative of a density matrix entry after a
distant ZZ rotation. On the CPU, every one-, two- and three-site Pauli
string at angle $-0.61$ agreed with a dense exponential. Maximum entry
errors over 84 strings were below $2\times10^{-8}$ in Torch float32 and
$2\times10^{-16}$ in float64. Traced JAX 0.11.2 derivatives of the gate
constructor also passed for X, ZZ, XY and XIY.

## Compatibility review

**Adopt** existing Quimb `array_split` for SVD and QR with the package
dispatch policy. Checked installed split and Autoray dispatch signatures,
including NumPy and Torch reshaping, transposition, conjugation and linear
algebra. The CPU environment used Quimb 1.15.0, Autoray 0.8.4,
Cotengra 0.8.5.dev2, NumPy 2.5.2 and Torch 2.14.1. The second environment
used Quimb 1.16.0, Autoray 0.11.0, Cotengra 0.8.4, Symmray 0.5.0 and
NumPy 2.5.5. **Defer** changes to upstream dispatch and sparse arrays.
The compiler uses the existing dense Pauli storage contract.

Reviewed the [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html),
[Autoray repository](https://github.com/jcmgray/autoray),
[Cotengra guide](https://cotengra.readthedocs.io/en/latest/) and
[changelog](https://cotengra.readthedocs.io/en/latest/changelog.html),
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
and [Symmray repository](https://github.com/jcmgray/symmray).
