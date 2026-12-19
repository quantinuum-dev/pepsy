# 2026-12-19 — Frozen 4×4 PEPS probe readout on CUDA

- Scope. Isolate readout error at a fixed driven PEPS endpoint and check direct TDVP with dense and flat-Z₂ PEPS.
- Branch and baseline. `develop` at `1d6264e`.
- Commit status. Uncommitted benchmark record.

## Frozen endpoint

Replayed the [driven 4×4 check](2026-12-19-netket-sample-space-tdvp.md) on the RTX A5000 with 256 samples per midpoint stage and dense open-virtual-bond PEPS at $D=4$. The Hamiltonian has periodic physical couplings. At $t=-0.89$, the exact contraction of the two PEPS with their phases restored gives $C=0.17827536615210-0.00473253756813i$. Its absolute error against the physical sparse reference is $1.92\times10^{-4}$, including handoff error. The error against sparse propagation from the fitted handoff is $8.07\times10^{-5}$.

The direct parameter-space Cholesky solve replayed both branches with the same seed and stage sampling. The phase-aligned endpoint distances between the direct and physical-slice sample-space solves were $5.95\times10^{-12}$ and $1.21\times10^{-11}$. Their complex correlations differed by $9.07\times10^{-14}$.

## Readout convergence

The readout uses GPU spin-flip sampling with an exact Born table made by contracting the frozen tensors. Chains start independently at their exact stationary probabilities. A separate independent Born draw is the control. Both estimators use the same frozen phases and [Born bridge](../src/pepsy/vmc/correlations.py). Each sample count is per branch. Readouts at different counts use prefixes of the same draw within a repeat. The table reports complex RMS error from the full-vector PEPS result over 24 independent repeats.

| Readout | 2,048 samples | 8,192 samples | 32,768 samples |
| --- | ---: | ---: | ---: |
| Independent Born draws | 3.51e-3 | 1.78e-3 | 8.47e-4 |
| 16 proposals per retained draw | 6.09e-3 | 3.42e-3 | 1.34e-3 |
| 64 proposals per retained draw | 4.38e-3 | 2.09e-3 | 1.05e-3 |
| 256 proposals per retained draw | 3.68e-3 | 1.64e-3 | 8.69e-4 |

At 32,768 samples and 64 proposals per draw, real and imaginary RMS errors were $8.83\times10^{-4}$ and $5.69\times10^{-4}$. Using known branch norms reduced the complex RMS from $1.05\times10^{-3}$ to $1.00\times10^{-3}$ on the same draws. Under a fixed 524,288-proposal budget per branch, retaining 32,768 samples with 16 proposals gave the smallest RMS of the three tested local-sweep schedules.

A second grid used 12 new independent repeats. At 1,048,576 samples per branch, the complex RMS was $1.48\times10^{-4}$ for independent draws and $1.45\times10^{-4}$ with 64 local proposals per draw. The latter had real and imaginary RMS errors of $1.19\times10^{-4}$ and $8.21\times10^{-5}$. Its observed complex noise is comparable to the total full-vector PEPS error and remains above the propagation-only error. Componentwise 95% intervals for the mean signed error include zero at this setting.

An additional native NetKet run reevaluated the frozen PEPS amplitudes and connected spin flips on CUDA with 8,192 samples per branch and 64 proposals per draw. Its correlation was $0.17898810-0.00614048i$, at absolute error $1.58\times10^{-3}$ from the frozen reference. The amplitude and lookup implementations agreed within $6.60\times10^{-17}$ on the same draws. The million-draw experiment measures estimator noise and Markov mixing using cached amplitudes. Practical million-draw live PEPS timing remains open.

## Flat-Z₂ direct TDVP

- The [public NetKet example](../examples/tfim_netket_tdvp.py) ran 2×2 open-boundary flat-Z₂ PEPS at $D=4$ with a boundary cap of 4 and a dense parameter-space Cholesky solve. At the near-product $t=0.02$ Trotter handoff, the endpoint pair-flip acceptances for the two sampled steps were 0.098% and 0%. One sampled batch had essentially zero tangent target and zero reported regularized residual. The final phase-aligned distance from sparse propagation was $3.59\times10^{-3}$.
- With that same near-product handoff, exact summation over all eight allowed even-sector configurations gave a phase-aligned distance of $2.57\times10^{-6}$ after two midpoint steps. Exact and boundary contractions agreed on this distance. Their endpoint regularized residuals were $2.78\times10^{-16}$ and $3.37\times10^{-16}$.
- The separate 2×2 control starting at the less polarized $t=0.24$ Trotter handoff used 1,024 samples per stage. Its final pair-flip acceptance was 15.6% and its phase-aligned distance after two midpoint steps was $3.94\times10^{-7}$. The endpoint even-sector parity was unity to roundoff. This handoff changes the test state and provides a direct sampled-solver check where the pair sampler moves.
- A sampled 4×4 open-boundary flat-Z₂ control with exact contraction and $D=2$ accepted one direct Cholesky midpoint step from $t=0.16$ to $0.161$. The two stage batches each used 128 samples, with 31 and 23 distinct configurations and pair-flip acceptances of 3.63% and 3.82%. The odd-sector norm was zero. The phase-aligned distance from sparse evolution of the same handoff was $2.17\times10^{-3}$.
- A separate 4×4 boundary-contraction trial at $D=2$, boundary cap 4, and 64 samples per stage timed out after 190 seconds during its first direct Cholesky step. Its start at $t=0.01$ was closer to the product state than the exact-contraction trial. These runs used different handoffs and sample counts.

## Environment and artifacts

- RTX A5000, NetKet 3.22.4, JAX 0.11.2, float64. JAX forced to CUDA and the shadowing library path removed. This JAX version exceeds Pepsy's declared NetKet extra bound.
- Local artifacts are in `/tmp/pepsy-frozen-readout.NXRnnG`. `freeze.py` writes `endpoint-sample.npz` and `endpoint-parameter.npz` under `--space sample` and `--space parameter`. Both archives hold the endpoint tensors, raw vectors and fixed phases. `sweep.py` produced `sweep.jsonl` and `sweep-refined.jsonl`. `live.py` produced the native amplitude control. `flat_fullsum.py` and `flat_sampled_exact.py` ran the flat-Z₂ exact-summation and 4×4 exact-contraction controls.
