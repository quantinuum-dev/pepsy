# Real Pauli PEPO replay on an open 4×4 square

The [protected split](../../api/optimizers/pepo.md#protected-svd) reduced
nearest-neighbor density errors for some Pauli weights. The best tested
weight depends on the observable, bond cap and trajectory.

## Reference and measurement

The [comparison](../../../examples/pepo_protected_ising_4x4.py) starts in
$|+\rangle^{\otimes16}$ and evolves $H=-\sum_{\langle i,j\rangle} Z_i Z_j
-0.7\sum_i X_i$ with a half field layer, one ZZ layer in Quimb edge order
and another half field layer. The statevector follows the identical schedule
with $\Delta t=0.25$. Independent full single-layer contractions give the
24 final nearest-neighbor densities $R_e$.

$$
\epsilon=\sqrt{\frac{1}{24}\sum_e
\left\|{\color{purple}R_e/\operatorname{Tr}R_e}
-{\color{blue}\rho_e^{\rm exact}}\right\|_F^2}.
$$

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python examples/pepo_protected_ising_4x4.py --alpha 0.4 --iterations 20
```

## Two steps and 48 two-site gates

The table uses $\chi=8$ and double precision. Protected runs use real
Pauli cores and the two-sided optimized split. SU and BP name the norm
metric. Both use trace messages. The last column counts norm solves
that exhausted the budget without reaching $10^{-8}$. All trace solves
in this table converged.

| Update | $\alpha$ | Iteration cap | RMS pair error | Absolute trace error | Unconverged norm solves |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary simple update | 1 | — | 0.001154 | 0.001332 | — |
| Protected SU | 1 | 3 | 0.001990 | 0.001543 | — |
| Protected BP | 1 | 3 | 0.001990 | 0.001543 | 22 |
| Protected SU | 0.6 | 3 | 0.001286 | 0.000536 | — |
| Protected BP | 0.6 | 3 | 0.001267 | 0.000511 | 40 |
| Protected SU | 0.4 | 3 | 0.000629 | 0.000042 | — |
| Protected BP | 0.4 | 3 | 0.000594 | 0.000029 | 40 |
| Protected BP | 0.4 | 20 | 0.000594 | 0.000029 | 0 |

For the converged final row the maximum frozen pair residual was
$2.66\times10^{-14}$. The nonzero physical error includes the effects of
loops and repeated truncations. A small local residual cannot certify the
trajectory. These runs do not isolate the effect of weighting alone.

At $\chi=4$ with `--truncation projected --alpha 0.6 --iterations 3` the
RMS errors were 0.007407 for ordinary SU, 0.006054 for protected SU and
0.006044 for protected BP. One SU trace solve and 40 BP norm solves
exhausted their budgets.

At three steps with $\chi=8$, $\alpha=0.6$ and ten iterations, optimized BP
gave RMS error 0.002912 and trace error 0.01265. Protected SU gave
0.005431 and 0.00419, respectively. Of 72 norm solves, 41 missed tolerance.
Long-time stability and positivity remain open.

## Implementation and compatibility

**Adopt.** The CPU run used Quimb 1.15.0, Autoray 0.8.4, Cotengra
0.8.5.dev2+g6d7f7578b, Cotengrust 0.2.1, NumPy 2.5.2 and SciPy 1.17.1.
The second test environment had Quimb 1.16.0, Autoray 0.11.0, Cotengra
0.8.4, Symmray 0.5.0, NumPy 2.5.5 and SciPy 1.18.1. The first environment
lacked Symmray. The implementation uses Quimb named tensor axes,
`view_as`, `gate_` and Pepsy's D1BP/D2BP wrappers with directed
`(index, destination_tid)` messages. The existing MPO DMT split handles
both two-sided methods. No dependency or dispatch changes were needed.

Reviewed the [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html),
[Autoray](https://github.com/jcmgray/autoray),
[Cotengra documentation](https://cotengra.readthedocs.io/en/latest/) and
[changelog](https://cotengra.readthedocs.io/en/latest/changelog.html),
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
and [repository](https://github.com/jcmgray/symmray).
The [BP gauging construction](https://arxiv.org/abs/2306.17837) motivates
the factorized norm metric. **Defer** block-sparse and accelerator support,
larger patches and loop corrections.
