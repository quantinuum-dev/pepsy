# Weighted PEPO replay and protection checks

Weighting improved the [4×4 Ising comparison](2026-12-30-pepo-protected.md)
at two steps. The effect of adding pair protection varied with time and
bond dimension. The new [weighted SVD](../../api/optimizers/pepo.md#weighted-svd)
baseline uses the same storage, initial state, order, norm environment,
weight and rank cap as protected replay.

## Reproduction

Run the [comparison](../../../examples/pepo_protected_ising_4x4.py) from
the repository root in an activated environment.

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python examples/pepo_protected_ising_4x4.py --steps 4 --chi 8 --alpha .4 --iterations 20
```

The ordinary simple update uses the computational basis. Both weighted
methods use real Pauli coefficients. Protected runs use optimized
two-sided pair constraints. The statevector follows the same gate sequence.
Each error is the RMS Frobenius distance between 24 trace-normalized
nearest-neighbour densities and their exact targets. Full single-layer
contractions supply the PEPO densities. The benchmark reports trace
drift and Hermiticity separately, and takes the minimum eigenvalue of
the Hermitian part of each normalized density.

### Weight 0.4 and bond cap 8

All trace and norm solves reached tolerance $10^{-8}$ within 20 iterations.
The BP columns on the right give absolute physical trace errors.

| Steps | Ordinary SU | Weighted SU | Protected SU | Weighted BP | Protected BP | Weighted BP trace error | Protected BP trace error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.001157 | 0.000652 | 0.000629 | 0.000631 | 0.000594 | 0.00000195 | 0.0000291 |
| 4 | 0.034147 | 0.009289 | 0.008979 | 0.008304 | 0.008881 | 0.017619 | 0.014805 |
| 8 | 0.330256 | 0.064252 | 0.058501 | 0.058885 | 0.060966 | 0.156640 | 0.096136 |

At two steps, `run(physical_diagnostics="trace")` independently reproduced
both BP trace errors within $10^{-11}$. At four steps and weight 0.6,
weighted and protected BP gave RMS 0.014950 and 0.012046. Respectively
38 and 40 of 96 norm solves missed tolerance. At eight steps with weight
0.6 the errors were 0.068017 and 0.070901, with 134 and 115 of 192 norm
solves missing tolerance.

### Small bond cap

At four steps, $\chi=4$ and $\alpha=0.4$, weighted BP gave RMS 0.049473.
Optimized pair BP gave RMS 15.45 and trace error $3.30\times10^{10}$.
Its maximum frozen residual was $6.05\times10^{-12}$ or smaller, while
the largest weighted norm ratio was 853. Eighteen trace solves and one
norm solve missed tolerance. Weight 0.6 also showed large growth.

The optional guard tests the ratio of the compressed norm to the
post-gate target norm in weighted coordinates.

$$
g=\frac{\lVert {\color{purple}A}\rVert_F}
        {\lVert {\color{blue}M}\rVert_F}.
$$

With `--steps 8 --chi 4 --alpha .4 --iterations 20 --max-weighted-norm-ratio 2`,
both protected trajectories stopped at zero-based gate 137, with ratios
4.19 (SU) and 31.04 (BP). Weighted SU and BP completed with RMS 0.11672
and 0.11982. Ordinary SU produced nonfinite data. The example reports
failed methods individually. A local growth limit does not certify the
final physical trace, positivity or accuracy.

## Numerical changes

- Check reality per virtual tuple. Reject parallel or non-neighbour bonds.
  Balance extreme reciprocal virtual scales with powers of two.
- Apply physical gates before weighting the reduced target. Use the
  unweighted exact path when the two-site inverse can amplify machine
  epsilon beyond $10^{-9}$. Reject lossy splits on that path.
- Reuse unchanged trace and norm tensors within a run. A vanishing signed
  trace message triggers a deterministic retry. BP still runs globally.
- [Regression tests](../../../tests/test_pepo_protected.py) exercise
  rank-16 reconstruction at weight $10^{-4}$, compensating virtual gauges,
  signed messages, a dense 256-string SVD reference, independent trace
  and norm measurements, and rollback on excessive local growth.

## Environment and compatibility

The table used Quimb 1.16.0, NumPy 2.5.5, SciPy 1.18.1, Autoray 0.11.0,
Cotengra 0.8.4 and Symmray 0.5.0 on CPU. Quimb 1.15.0 with NumPy 2.5.2,
SciPy 1.17.1, Autoray 0.8.4 and Cotengra 0.8.5.dev2 reproduced the
two-step weighted and protected results to six decimals.

**Adopt** public tensor operations and the existing Pepsy BP and DMT
interfaces. **Compatibility shim** for trace diagnostics with nonzero
network exponent, which Quimb 1.15 omitted on the tested trace path.
Distribute the exponent on a private copy before contracting. **Defer**
local BP scheduling, loop corrections and additional backends.

Upstream checks covered the [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html),
[Autoray](https://github.com/jcmgray/autoray), [Cotengra documentation](https://cotengra.readthedocs.io/en/latest/)
and [changelog](https://cotengra.readthedocs.io/en/latest/changelog.html),
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
and [source](https://github.com/jcmgray/symmray).
