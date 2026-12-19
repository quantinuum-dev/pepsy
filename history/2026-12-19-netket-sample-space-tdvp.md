# 2026-12-19 — NetKet sample-space PEPS–TDVP

- Scope. Implement and verify the NetKet sample-space solve, physical-slice derivative storage, dense gauge projection, and sampled pump–probe readout.
- Baseline. `develop` at `395cfb6`, with prior working-tree changes.
- Commit scope. PEPS–tVMC code, examples, regressions and validation records.

## Changes

- [`make_netket_tdvp_driver`](../src/pepsy/vmc/netket.py) accepts `solver_space="sample"` and retains the regularized centered TDVP equation. It uses NetKet's Euler, midpoint, and RK4 integration and Pepsy's accepted-state rollback.
- [`_netket_tdvp.py`](../src/pepsy/vmc/_netket_tdvp.py) implements the sample solver, physical-slice log gradients, and opt-in gauge projection of the dense parameter QGT. A local spin sample selects one slice of each exact dense PEPS tensor. The sample kernel includes the local Gram entry only when two samples share that site's physical index. The tangent and its adjoint gather and scatter along those same indices.
- [`BornBridge`](../src/pepsy/vmc/correlations.py) estimates a branch norm ratio from two Born batches and uses it to estimate normalized complex overlaps and probe transitions. [`--sampled-bridge`](../examples/tfim_netket_pump_probe.py) uses sampled overlap and energy for phase transport and contracted spin-flip amplitudes for the probe.
- The final review made physical-slice differentiation honor changes to the variational state's chunk size. The sampled tests change the chunk size after stepping and verify that endpoint diagnostics use the new value.

## Validation

- Four product-state comparisons matched native parameter velocities and midpoint parameter updates using both sample and full-sum weights, and both coordinate charts. Four 2×2 tests matched dense and physical-slice velocities and updates with the full Jacobian call disabled on the sliced route. Retained log-derivative storage fell by 2× for holomorphic and 4× for explicit real/imaginary coordinates. A sampled boundary-contracted real-chart force check also matched both solver spaces.
- Two full-sum 2×2 gauge checks verified $SG=0$, $G^\dagger v=0$, and preservation of the velocity with a positive diagonal shift. They exercised complex Cholesky and real-chart CG.
- Injected a generator failure after a yielded stop. Both solver spaces restored the stop and the sampler state, and the retried trajectory matched the uninterrupted control.
- `tests/test_vmc_correlations.py` and `tests/test_vmc_api.py` passed 52 checks. The Torch TDVP module passed 29 checks. The isolated package-layout and public-API run passed 57 checks in `py312-pepsy`, where Pepsy is installed for `python -I` subprocesses.
- The NetKet TDVP module passed 147 checks in the broader CPU run. The follow-up cases for compressed sample-space solve and sample-space rollback passed targeted runs.
- The commit review reran 13 focused NetKet checks, all four physical-slice cases after the chunk-size change, 81 VMC/Torch/correlation checks and 57 public-API and package-layout checks. Ruff and the staged whitespace and journal-link checks passed.
- The CPU 2×2 periodic-TFIM check accepted two midpoint steps per branch with an open virtual PEPS at $D=3$, 128 samples per stage, and 4,096 samples per measurement. At $t=-0.86$ the full-vector PEPS correlation was $0.01795071-0.00368755i$. The sampled bridge gave $0.01500096-0.00218041i$. Its absolute difference from the full-vector value was $3.31\times10^{-3}$. The background and inserted endpoint phase errors were $3.44\times10^{-5}$ and $-2.44\times10^{-5}$ radians.
- With the same 2×2 propagation batches, 32,768 measurement samples and 64 proposals between measurements gave $0.01783395-0.00373470i$. The absolute readout error fell to $1.26\times10^{-4}$. The total absolute error against the sparse reference was $3.59\times10^{-4}$.
- A 4×4, $D=4$ CPU step from the refined background handoff used 64 samples per stage with static exchange. It advanced to $t=0.001$ and gave a fresh endpoint regularized residual of $3.13\times10^{-13}$. The endpoint diagnostics reported a $64\times64$ Gram matrix and 1,638,400 bytes of physical-slice derivatives.
- Both driven 4×4 branches accepted a midpoint step from $t=-0.90$ to $-0.89$ with 64 samples per stage and an open virtual PEPS at $D=4$. The sparse reference was $0.17845684-0.00479594i$ and the full-vector PEPS result was $0.17792383-0.00465430i$, an absolute difference of $5.52\times10^{-4}$. With 128 measurement samples per branch, the bridge gave $0.17832199-0.00028328i$, differing from the full-vector result by $4.39\times10^{-3}$. The sampled endpoint phase errors were $-6.02\times10^{-4}$ and $-3.50\times10^{-4}$ radians.
- The 4×4 repeat used 256 samples per TDVP stage and 2,048 readout samples per branch, with 64 proposals between measurements. The full-vector PEPS value $0.17827537-0.00473254i$ had absolute error $1.92\times10^{-4}$ from the sparse reference. The bridge value $0.18242949-0.00719321i$ had absolute readout error $4.83\times10^{-3}$. Both sampled phase errors were below $9\times10^{-6}$ radians. The two runs give evidence for short-window propagation and leave the 4×4 transition readout accuracy open.

```bash
python examples/tfim_netket_pump_probe.py --size 4 --bond 4 \
  --handoff /tmp/pepsy-pump-probe.tdtxhy/d4-refined.npz --steps 1 --dt .01 \
  --samples 64 --measure-samples 128 --measure-sweep-size 16 --discard 4 \
  --chains 8 --chunk-size 16 --solver-space sample \
  --jacobian-storage physical_slice --sampled-bridge
```

## Scope and environment

- The sample system uses the centered ridge equation, so it agrees with the existing parameter solve on a fixed batch. Wu and Nys also discuss uncentered holomorphic minSR and more efficient gauge and contraction routines. [Wu and Nys, sections III.3–4 and supplement](https://arxiv.org/html/2512.06768).
- The validation environment used CPU float64, NetKet 3.22.4, Flax 0.12.10, JAX 0.11.2, Quimb 1.15.0, and Cotengra 0.8.5.dev2. JAX is above the declared NetKet extra bound. The CUDA driver was unavailable in this session.
- The Gram matrix remains dense in sample space. The physical-slice and gauge routines cover exact dense PEPS. The earlier [4×4 GPU pump–probe baseline](2026-12-19-peps-pump-probe-4x4.md) records the convergence limits of the prior workflow.
