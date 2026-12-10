# 2026-12-10 — TFIM TDVP time-step and boundary refinement

Working-tree study on `develop` at `80af92f`. The
[TFIM quench](../examples/peps_tdvp_tfim.py) uses the same seeded $4\times4$
open-boundary PEPS at $D=4$, $J=1$, and $h=4\to1.5$ as the
[baseline](2026-12-10-peps-tdvp-tfim-baseline.md). All comparisons run on
JAX CPU through $t=0.4$, with ridge $10^{-4}$ and eight balancing passes.
Boundary caps 32 and 36 retain five and six ket states per half, respectively.

## Projected physical velocity

The new `--velocity-error` diagnostic contracts the full PEPS tangent by
inserting one fitted velocity tensor at a time. For $\lvert u\rangle
=\lvert\psi\rangle/\|\psi\|$ and $P_\perp=I-\lvert u\rangle\langle u\rvert$,
it reports

$$
e_{\dot\psi}
=\frac{
\bigl\|P_\perp\bigl(J_A B^{\mathrm{vec}}/\|\psi\|+iH\lvert u\rangle\bigr)\bigr\|
}{
\bigl\|P_\perp H\lvert u\rangle\bigr\|
}.
$$

Here $J_A$ differentiates the full, uncompressed PEPS. The exact target
velocity is evaluated at the same PEPS as the fitted velocity. The
separate exact trajectory supplies the fidelity and observable references.
The extra velocity solves and dense readouts are excluded from reported
midpoint solve times.

The initial velocity errors are $0.069838301$ at cap 32 and
$0.095195855$ at cap 36. The corresponding actual diagonal shifts are
$3.1010321\times10^{-4}$ and $3.1132523\times10^{-4}$. Both initial
shifted residuals are below $10^{-7}$.

```bash
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -Bu examples/peps_tdvp_tfim.py --backend jax --velocity-error
python -Bu examples/peps_tdvp_tfim.py --backend jax --velocity-error \
  --dt 0.01 --steps 40 --report-every 20
python -Bu examples/peps_tdvp_tfim.py --backend jax --velocity-error \
  --boundary-chi 36
```

## Results at a common endpoint

| Boundary cap | $\Delta t$ | Fidelity at $t=0.4$ | Physical velocity error | Energy drift per site | Raw norm ratio | Midpoint solve time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0.02 | 0.955781988 | 0.155437315 | $+0.01562$ | 0.0279866 | 61.69 s |
| 32 | 0.01 | 0.956332919 | 0.153527738 | $+0.01612$ | 0.0283878 | 132.21 s |
| 36 | 0.02 | 0.970474648 | 0.114905557 | $+0.006793$ | 0.0243577 | 89.04 s |

The exact $t=0.4$ transverse magnetization and mean bond correlation
are $0.280370$ and $0.160943$. The cap-32 baseline gives $0.271326$ and
$0.159576$. The half-step run gives $0.271217$ and $0.159348$, and the
cap-36 run gives $0.274985$ and $0.161800$.

At $t=0.2$, the physical velocity errors were $0.088225$ for cap 32 and
$\Delta t=0.02$, $0.087539$ for cap 32 and $\Delta t=0.01$, and $0.072242$
for cap 36 and $\Delta t=0.02$. The increased cap starts with a larger
initial velocity error and produces smaller errors at both evolved
checkpoints. The three shifted residual maxima through $t=0.4$ are below
$10^{-7}$. Solve times are observed wall times from concurrent CPU runs.

For this short trajectory, increasing the cap from 32 to 36 reduces
infidelity by about 33% and reduces energy drift. Halving the time step
at cap 32 changes fidelity by about $5.5\times10^{-4}$. The raw norm
falls to between $2.4\%$ and $2.9\%$ of its initial value in all three runs.

The analytic one-site tangent check passed to relative $4.7\times10^{-16}$.
The Torch CPU smoke run and all three JAX trajectories completed with the
new diagnostic. Ruff and `git diff --check` passed.

## Higher boundary caps over time

The frozen-ket construction sets the half rank to
$r=\lfloor\sqrt{\chi_{\mathrm b}}\rfloor$, and the merged column bond
has cap $r^2$. Nominal caps 36 and 46 both use $r=6$ and column cap 36.
Nominal cap 56 uses $r=7$ and column cap 49. The seeded quench and midpoint
step $\Delta t=0.02$ are the same as above.

The matched CUDA runs sample nominal caps 46 and 56 every $0.1$ in
physical time. Use the CPU cap-32 trajectory as an accuracy reference
across the same window.

```bash
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for cap in 46 56; do
  python -Bu examples/peps_tdvp_tfim.py --backend jax --velocity-error \
    --boundary-chi "$cap" --steps 60 --report-every 5
done
```

At $t=0.4$, the cap-56 CPU and CUDA runs both gave fidelity $0.981568513$
and physical velocity error $0.095412$ to the displayed precision. The
cap-56 CUDA run reached $t=1.2$ with fidelity $0.371128490$, velocity error
$0.514513191$, and energy drift per site $+0.06855$. Its raw norm ratio was
$3.48936\times10^{-5}$ and its maximum shifted residual was below $10^{-7}$.

Both CUDA runs completed 60 midpoint steps. The cap-46 CUDA fidelity at
$t=0.4$ agrees with the cap-36 CPU result within $2\times10^{-9}$.

| Time | Cap 32 with effective 25 (CPU) | Cap 46 with effective 36 (CUDA) | Cap 56 with effective 49 (CUDA) |
| ---: | ---: | ---: | ---: |
| 0.20 | 0.992234724 | 0.993399509 | 0.995085331 |
| 0.40 | 0.955781988 | 0.970474646 | 0.981568513 |
| 0.60 | 0.844190651 | 0.904421422 | 0.937051961 |
| 0.80 | 0.583556179 | 0.738373214 | 0.841128796 |
| 1.00 | 0.301279441 | 0.484917066 | 0.645390587 |
| 1.20 | 0.128434944 | 0.255703480 | 0.371128490 |

At $t=1.2$, caps 46 and 56 give projected physical velocity errors of
55.87% and 51.45%, and energy drift per site of $+0.07920$ and $+0.06855$.
Their mean $ZZ$ correlations are $0.137057$ and $0.136742$ against the
exact $0.177732$. Both shifted residual maxima are below $10^{-7}$.
Solve times were 208 s and 240 s, respectively, on the same CUDA device.

For this quench, more retained boundary states improve fidelity at the
tabulated checkpoints. Energy drift can increase with rank at early times,
and late-time fidelity remains below $0.4$ in both CUDA runs.
