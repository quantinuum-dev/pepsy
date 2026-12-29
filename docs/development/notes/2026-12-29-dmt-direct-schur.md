# Direct Schur completion and identity transport

On 29 December 2026 the comparison used Pepsy `79ce419a` as the baseline.
Both [ordinary MPO compression](../../api/operators/mpo_dmt.md#optional-improved-bond-truncation)
and [Pauli replay](../../api/optimizers/pauli_dmt.md#exact-interval-transfer-mpos)
use the same canonical workspace.

## When the initial SVD is redundant

For a square cut the full Schmidt factors are unitary. Rotating the
target and both protected spaces together preserves rank, Frobenius
distance and the two border equations. In canonical coordinates the
solver can therefore calculate the Schur completion directly. For a
resolved border of cost $c$ and projected free block $F$, the one-cut
optimum in the stored metric satisfies

$$
{\color{purple}\|A-M\|_F^2} =
\sum_{j > {\color{blue}\chi-c}}\sigma_j(F)^2.
$$

The direct path requires a full-rank pivot and $c=\max(p,q)$, with
$p,q$ the protected ranks. It keeps the original conservative budget
test for eligibility. The reserve still applies to the border cost.
The last retained singular value must clear both the first discarded
value and the relative cutoff by a numerical margin. The code compares
the reconstructed post-QR error with the tail norm and checks the
border, relative trace and any density norm limit. A rejected trial can
cost one extra residual SVD before the original solver takes over.
Uncertain ranks, rank-sharing under a tight cap, cutoffs that discard
additional residual directions, trainable inputs and rectangular cuts
use the original path. The sweep limit is an upper bound. Once the
measured error matches the optimal tail norm, further sweeps cannot
improve the objective beyond the numerical tolerance.

## Stability review after `6d4faa9d`

In a rotated $12\times12$ cut with a $10^{-12}$ perturbation, nearly
dependent directions or a near tie at the rank boundary changed which
components survived. The direct and Schmidt solutions could preserve
the same border and have nearly equal errors while differing by up to
$9.54\times10^{-5}$ in individual entries across four NumPy examples.

For the direct trial, let $t=\max(m,n)\epsilon$ for an $m\times n$ cut.
The smallest retained protected direction must clear $\sqrt{t}$ times
the norm of its original vector panel. The pivot and the two remaining
off-diagonal blocks use the full cut norm as their reference. This catches
a tiny rank-one remainder even when its own condition number is one.
At retained residual rank $k$, the gap above the first discarded value
and the relative cutoff must also exceed $\sqrt{t}\,\sigma_k$ plus the
absolute roundoff allowance for the Schur subtraction. These tests
only decide when to retry with the existing Schmidt solver.

All four [sensitivity regressions](../../../tests/test_dmt_direct_schur.py)
now agree with the Schmidt solution within $2\times10^{-13}$ entrywise.
Repeating the four 98-site replays below kept all 44 direct completions.
The trace, pair and triple panels and per-cut discarded norms matched
the saved `6d4faa9d` results exactly on the CPU run. The same
[dependency review](#compatibility-review) applies.

## Identity transport

For an interior identity transfer, a state bond $a$ and transfer
channel $x$ form a combined index $(a,x)$. A right-moving gauge acts as

$$
{\color{purple}B_{c,(b,x),s}} =
\sum_a R_{c,(a,x)}{\color{blue}A_{a,b,s}}.
$$

Fusing $c,x$ into rows gives a matrix product. A left-moving gauge
uses the corresponding column fusion. This avoids materializing the
block-diagonal input at every interior site. Transported cores still
carry the expanded bond. Before transport, the trace check contracts
each channel independently. Diagnostics that need the post-gate target
retain explicit cores. Every application rechecks the shared identity.

## Replay measurements

Four independent gates used the saved step-50 states of a 98-site
snake ordering, Torch CPU float64, one thread, $\chi=128$ and Pauli
weight $0.25$. The transfer was $e^{0.05i ZZ}$ with four channels.
The optimized split used automatic relative cutoff, strict constraints,
smallest-region selection and zero refinement sweeps. Each timing covers
one prepared transfer including canonicalization and protected splitting.
Preparing the state, moving to the starting endpoint and measuring the
final panels were outside the timer.

| State | Protected regions | Sites and sweep | Baseline (s) | Updated (s) | Speedup | Largest local entry change |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| h2 | Pairs | 39 to 58 | 7.772 | 4.381 | 1.77× | $2.91\times10^{-14}$ |
| h4 | Pairs | 58 to 39 | 8.884 | 5.236 | 1.70× | $5.20\times10^{-14}$ |
| h1 | Triples | 51 to 46 | 2.056 | 1.169 | 1.76× | $8.26\times10^{-14}$ |
| h2 | Pairs | 48 to 49 | 0.346 | 0.196 | 1.76× | $2.45\times10^{-15}$ |

All 44 cuts accepted the direct solution. Both versions reported Schur
completion with cost 31 and residual budget 97. For each gate the check
removed the Pauli weight and contracted all 176 pair and 474 triple
density matrices, normalized by the measured trace. The largest absolute
change in trace was $1.23\times10^{-14}$ or less. The largest relative
change in the vector of per-cut discarded norms was below $3.36\times10^{-12}$.
These are comparisons to the previous approximation on identical inputs.
They do not measure physical truncation error or predict a full run.

For ordinary complex128 MPOs an eight-qubit NumPy sweep with full
region checks measured 178.0 ms with the direct solver disabled and
100.9 ms with it enabled. These are median single-thread CPU times
over five alternating trials after warmup, including one $256\times256$
cut at $\chi=64$, zero cutoff and no refinement. The input was a
trace-normalized complex Gaussian Gram matrix with seed 1709. The
largest entrywise change in the dense result was below
$6.64\times10^{-17}$.

The pre-publication review repeated that ordinary MPO check on
`e79b3b14` with all six contiguous triples supplied explicitly. The
public defaults picked optimized truncation, automatic relative cutoff
and a limit of eight refinement sweeps. Median CPU time went from
248.2 ms to 134.9 ms with direct completion enabled. The central cut
used zero refinement sweeps and the largest entrywise change was below
$6.73\times10^{-17}$.

A separate check compared 120 square NumPy cuts of sizes 12 through 32
with direct completion enabled and disabled. It used real and complex
Gaussian matrices, orthonormal protected spaces of ranks one through four,
both sweep directions, an eight-sweep limit and seed 1701. All 60 cuts
with zero or $10^{-12}$ relative cutoff used direct completion. With
relative cutoffs 0.05 and 0.7, 25 used direct completion and 35 retried.
The largest change in Frobenius error divided by the input norm was
below $2.57\times10^{-16}$.

A separate six-site NumPy replay compared 24 gates with both shortcuts
enabled and disabled. It used seed 559, a rank-six product mixture,
$\chi=12$, Pauli weight $0.25$, adjacent and distant ZZ rotations and
complex unitary gates. The direct solver handled 28 of 64 cuts. The
maximum dense Frobenius difference across all steps was
$3.35\times10^{-14}$ or less. GPU performance remains unmeasured.

See the [direct solver tests](../../../tests/test_dmt_direct_schur.py)
and [identity transport tests](../../../tests/test_dmt_identity_bridges.py).

## Compatibility review

**Adopt** the existing Quimb `array_split` and Autoray `do` dispatch.
Rechecked the [upstream references and environment versions](2026-12-29-pauli-dense-gates.md#compatibility-review)
on 29 December. The two CPU environments used Quimb 1.15.0 and 1.16.0
with Autoray 0.8.4 and 0.11.0 respectively. Both supported bounded SVD
and thin QR on NumPy and Torch. The largest QR reconstruction residual
in the four-by-four probes was below $2.4\times10^{-14}$.
**Defer** changes to Cotengra planning, Symmray and backend registration.
This change needs no compatibility shim or additional dependency.
