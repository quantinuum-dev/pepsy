# 2026-12-19 — Sampled periodic 4×4 PEPS pump–probe

- Scope was phase and two-time measurement validation, followed by a short driven 4×4 comparison with dense NetKet PEPS. Baseline `9761ab4` on `develop`. The code and evidence are in the working tree.
- The [benchmark](../examples/tfim_netket_pump_probe.py) uses the existing periodic exchange pulse and transverse probe, with sparse DOP853 reference and fixed-shape sampled midpoint PEPS dynamics. The phase and connected-correlation routines live in [correlations.py](../src/pepsy/vmc/correlations.py).

## Setup and controls

- The probe time is $t'=-0.90$, with measurements through $t=-0.84$. The ground state is first found at $t=-25$ in the periodic zero-momentum and even global-X sector. The periodic edges are used for physics in both evolutions. The dense PEPS uses an open virtual network.
- The background and normalized connected probe insertion are fitted separately to the reference at $t'$. A snake-ordered truncated MPS seeds a full square PEPS, then Torch optimizes its exact overlap. The initial insertion norm is 0.42343822 and is included in the measured correlation.
- The exact-contraction NetKet path uses holomorphic coordinates, `IsingJax`, Cholesky with shift $10^{-5}$, and midpoint stages evaluated at the actual drive time. The stage residual guard uses $10^{-6}$. Unless noted otherwise, there are 16 chains, 16 discarded samples per chain, 32-row chunks and seeds 45/46.
- The phase tracker parallel-transports each branch and integrates its instantaneous energy. The endpoint readout optionally uses sampled Born indices from both branches in the correlation helper. The benchmark uses full PEPS vectors for phase, amplitudes and normalization. Sparse evolution from the physical and fitted handoffs gives separate preparation, propagation and readout comparisons.

## Endpoint comparison

The physical reference is $C(-0.84,-0.90)=0.1715784873-0.0268470287i$.
Preparation compares the two sparse trajectories, propagation compares full
PEPS readout with sparse evolution from the fitted states, and readout compares
Monte Carlo measurement with the full PEPS correlation. Each column is an
absolute complex error. The total compares the sampled correlation directly
with the physical reference.

| Bond and fit | Step | Stage samples | Readout samples per branch | Preparation | Propagation | Readout | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D=3, 120 iterations | 0.02 | 256 | 4,096 | 3.345e-3 | 3.524e-3 | 8.871e-3 | 1.571e-2 |
| D=3, 120 iterations | 0.02 | 1,024 | 32,768 | 3.345e-3 | 3.940e-3 | 2.710e-3 | 4.339e-3 |
| D=3, 120 iterations | 0.02 | 4,096 | 32,768 | 3.345e-3 | 1.637e-4 | 1.116e-3 | 2.218e-3 |
| D=3, 120 iterations | 0.01 | 4,096 | 32,768 | 3.345e-3 | 3.002e-4 | 2.246e-3 | 5.567e-3 |
| D=3, seeds 79/80 | 0.02 | 4,096 | 32,768 | 3.345e-3 | 6.640e-4 | 6.760e-3 | 2.918e-3 |
| D=4, 200 iterations | 0.02 | 4,096 | 32,768 | 1.578e-3 | 4.281e-4 | 3.284e-3 | 5.004e-3 |
| D=4, 650 iterations | 0.02 | 4,096 | 32,768 | 2.324e-4 | 7.254e-5 | 4.982e-3 | 5.238e-3 |
| D=4, 650 iterations, 64 readout proposals | 0.02 | 4,096 | 32,768 | 2.324e-4 | 7.254e-5 | 1.457e-3 | 1.702e-3 |

At 4,096 stage samples, the 32,768 endpoint draws per branch visited 87.9% of
the fitted background's evolved Born mass and 69.5% of the inserted branch's.
The inserted branch visited more distinct configurations (12,443 versus
6,456), reflecting its broader distribution. The D=4 fit with 650 iterations
reduced handoff infidelities to $8.41\times10^{-5}$ and $2.09\times10^{-3}$ and
lowered the preparation error to $2.324\times10^{-4}$ in sparse evolution.
The resulting full-vector PEPS correlation is $0.1713003758-0.0268159789i$,
with total absolute error $2.798\times10^{-4}$. The branch-relative dynamical
phase is $-0.163109$ radians. Using parallel transport alone would give
$0.1733812978+0.0013568555i$ and error $2.826\times10^{-2}$.

## Readout controls

In a frozen-state control the input vectors came from sparse propagation of
the refined fitted handoff. Eight repeated draws with 32,768 samples per
branch gave RMS complex errors of $7.97\times10^{-4}$ for independent Born
draws, $2.53\times10^{-3}$ for 16 local proposals between retained draws,
and $1.02\times10^{-3}$ for 64 local proposals. The Markov chains were
initialized from the exact Born distribution for this control. Median visited
Born mass stayed near 87.8% for the background and 69.8% for the inserted
branch across the three policies. Longer sweeps reduced readout noise even
with comparable visited mass. The benchmark's `--measure-sweep-size` uses a
separate NetKet readout state initialized from the same final walkers.

On the refined 4×4 trajectory, 64 proposals per retained endpoint sample
gave $C=0.1701453049-0.0259285895i$ with leave-one-chain-out standard errors
of $1.23\times10^{-3}$ and $9.22\times10^{-4}$ for the real and imaginary
components. The full-vector PEPS correlations in the two sweep runs agree
within $6\times10^{-11}$. Readout time per branch increased from about 7 to
26 seconds. The 4,096-draw prefix of the longer-sweep readout had error
$7.26\times10^{-3}$ against the full-vector correlation. The measured
window is short, and the longer probe delays and Fourier spectrum remain
unverified.

The refined case can be reproduced or remeasured from a saved handoff.

```bash
python examples/tfim_netket_pump_probe.py --bond 4 --fit-iters 650 \
  --handoff /tmp/tfim-drive-d4-refined.npz --samples 4096 --measure-samples 32768 \
  --measure-sweep-size 64
```

## Validation

- The 2×2 CPU example completed both branches and reported the complex correlation. Four focused tests cover branch-relative phase, the complex Born-mixture estimate, disjoint sampling support, and the sparse 2×2 reference. Public API and package-layout tests passed all 57 checks.
- The 4×4 sparse oracle reproduced the three independently recorded periodic correlations at probe times $-3.7$, $0$ and $3.7$, with the observation one time unit later, within $5.8\times10^{-9}$ of the saved values.
- The 4×4 dynamics and initial PEPS fits used the RTX A5000. The 650-iteration fit used CPU Torch. The local environment used JAX 0.11.2, NetKet 3.22.4, Torch 2.14.1 and float64. JAX is above the declared NetKet extra bound. Run logs and fitted handoffs are in `/tmp/pepsy-pump-probe.tdtxhy`.
