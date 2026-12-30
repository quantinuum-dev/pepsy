# Scalar measurement constraints at a DMT cut

[Scalar protection](../../api/operators/dmt_protection.md#scalar-observable-protection)
keeps the regional split's isometry and adjusts its center. The default
endpoint method is unchanged. Both methods protect the current target.

## Construction and limitations

For right absorption let $U C$ be the regional candidate, $U^\dagger U=I$.
Let $L_j,R_j$ denote the two covectors returned by the observable
environment, with $f_j(M)=\operatorname{Tr}(L_j^\dagger M R_j)$.
Projectors $P,Q$ remove the column spaces of $U^\dagger F_L^\dagger$
and $F_R^T$ respectively. The projected row and right-hand side are

$$
{\color{blue}G_j} = P U^\dagger L_j R_j^\dagger Q,\qquad
{\color{purple}b_j} = f_j(M-U C).
$$

The Frobenius inner product with $G_j$ measures the change for every
admissible correction. Normalizing each pair of covectors scales both sides
of its equation equally. The existing numerical pseudoinverse gives the
minimum-norm correction for the resolved system. The implementation
projects once more and checks feasibility before the usual trace, region
and observable checks. The fixed isometry can make some equations
infeasible. The solver raises in that case. It does not optimize the
isometry or enforce positivity.

The [dense tests](../../../tests/test_dmt_observable_protection.py) cover
ordinary and weighted Pauli coordinates, complex measurements, duplicate
and zero rows, both absorption directions and rollback. One 16-channel
measurement and a collective moment fit at $\chi=8$ on six sites. The
endpoint method exceeded the budget on the same target. The positive
cutoff test covers an unchanged factor width with nonzero loss.

## Single-thread CPU measurements

The 36-site folded Ising test uses NumPy float64, $\alpha=0.375$,
optimized density DMT, zero cutoff and no refinement. Ten measurements
combine the degree-five Strang BCH energy per site and nine symmetry
averages of ZZ pairs. The energy MPO has peak bond 100. At $\chi=64$
the automatic channel method required 83 protected directions at bond 24
of gate 80. Scalar protection completed the period.

Two cProfile runs of the first period at $\chi=32$ measured 420 splits
and 324 center corrections. Times include profiling overhead. Other CPU
jobs ran concurrently. Both runs skipped identical before/after reads on
single-site updates. The second also reused the valid exteriors for
interval measurements. The physical readouts, purity and nearest-pair
minimum eigenvalue agreed exactly. The maximum gate defect was below
$10^{-13}$ in both runs.

| Cumulative seconds | Full expectation reads | Reused exteriors |
| --- | ---: | ---: |
| Interval replay | 18.00 | 16.05 |
| Observable reads | 5.87 | 3.86 |
| Scalar corrections | 1.65 | 1.66 |

Subtimings are included in replay. [Cache tests](../../../tests/test_dmt_observable_environments.py)
compare changing cores with a full contraction and count visited sites.
The independent trace guard remains a fresh contraction.

## Compatibility review

**Adopt** the existing Quimb `array_split` and Pepsy pseudoinverse.
The run used NumPy 2.5.2, SciPy 1.17.1, Quimb 1.15.0, Autoray 0.8.4
and Cotengra 0.8.5.dev2. Inspected the local split signature,
NumPy SVD and Autoray dispatch. Checked the [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html),
[Autoray source](https://github.com/jcmgray/autoray),
[Cotengra guide](https://cotengra.readthedocs.io/en/latest/),
[Cotengra changelog](https://cotengra.readthedocs.io/en/latest/changelog.html),
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
and [Symmray source](https://github.com/jcmgray/symmray).
**Defer** upstream changes. Dense DMT requires no new dependency,
dispatch shim or block-sparse implementation.
