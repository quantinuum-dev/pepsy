# 2026-12-19 — CUDA PEPS–tVMC bond and boundary scaling

- Scope. Compare $D$ and $\chi$ on 4×4 and test which conclusions carry to a 6×6 lattice.
- Baseline. `develop` at `1d6264e`, with the working-tree [native probe preparation](2026-12-19-native-peps-probe-insertion.md).
- Commit status. Uncommitted benchmark record. No source changes.

## Protocol

The 4×4 physical system has periodic boundaries and $h=1.2$. Both lattice sizes use open virtual PEPS bonds. At each $D$, both contraction routes start from the same two fixed PEPS. The PEPS at the three $D$ values were fitted to the same sparse background and inserted target vectors, using an existing fit at $D=3,4$ and a new 600-iteration fit at $D=2$. Background / insertion fit infidelity is $0.00650/0.0420$, $0.00638/0.0100$, and $0.0000841/0.00209$, respectively. These are the observed fits, with different fit budgets.

The trajectory comparison uses $\Delta t = 0.01$ from $t'=-0.90$, the time-dependent $J(t)$ evaluated at each midpoint stage, 256 draws per stage, 8 local-Metropolis chains, 8 discarded draws per chain, one lattice sweep per draw, sample-space Cholesky, and diagonal shift $10^{-5}$. Exact and boundary-MPS runs use real and imaginary coordinates and dense Jacobian storage, unless labeled physical-slice. The boundary contractions sweep from one side with `sequence=("xmin",)`, `max_separation=1` and `cutoff=0`. Sparse references use both the physical handoff and the same fitted PEPS handoff as the trajectory.

Profiling synchronizes between sampling, local energy, Jacobian and sample-kernel assembly, and solution. First-step times include initial JIT compilation. The warm-step timers exclude readout and setup. Memory numbers use peak bytes in use from the JAX allocator. CUDA runs used an RTX A5000, float64/complex128, NetKet 3.22.4, and JAX 0.11.2, above the declared JAX upper bound.

## 4×4 exact-contraction reference tracks

Each trajectory reached delay 0.03. The absolute complex correlation errors against sparse physical propagation at $D=2,3,4$ were $6.14\times10^{-3}$, $3.53\times10^{-3}$, and $2.77\times10^{-4}$. Starting the sparse propagation from each respective fitted handoff gave errors $2.46\times10^{-3}$, $1.59\times10^{-3}$, and $3.24\times10^{-4}$.

| $D$ | First step, background (s) | Warm steps, background / inserted (s) | Readout, background / inserted (s) | JAX peak (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 14.27 | 0.495 / 0.427 | 0.020 / 0.018 | 102 |
| 3 | 13.70 | 0.489 / 0.547 | 0.026 / 0.025 | 163 |
| 4 | 16.00 | 0.687 / 0.686 | 0.068 / 0.060 | 317 |
| 4, holomorphic physical slices | 13.84 | 0.922 / 0.927 | 0.051 / 0.053 | 104 |

The two exact $D=4$ charts agreed in the final complex correlation to $9.7\times10^{-15}$. The physical-slice Jacobian occupied 6.25 MiB versus 25 MiB for dense real/imaginary assembly. The complex Cholesky stage took 83–85 ms in the physical-slice run versus about 6 ms for the dense real-coordinate run at this sample count.

## Frozen 4×4 contraction grid on CUDA

For each branch, the test draws 48 configurations from its exact Born distribution and evaluates each configuration and its 16 single-spin flips. Exact amplitudes agree with the independent full-vector contraction up to a constant normalization. The table gives the slower of the two synchronized warm passes over 816 amplitudes, in 16-row batches, and the larger branch RMS relative amplitude error. Local-energy comparisons use those same rows and both paths' connected amplitude ratios.

| $D$ | Exact warm (s) | $\chi=4$ warm (s) / RMS | $\chi=8$ warm (s) / RMS | $\chi=16$ warm (s) / RMS |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0.0643 | 0.119 / $6.15\times10^{-14}$ | 0.106 / $6.15\times10^{-14}$ | 0.101 / $6.15\times10^{-14}$ |
| 3 | 0.0578 | 0.570 / $1.64\times10^{-3}$ | 0.560 / $5.97\times10^{-6}$ | 0.176 / $4.57\times10^{-15}$ |
| 4 | 0.0586 | 0.929 / $8.02\times10^{-3}$ | 0.928 / $3.35\times10^{-4}$ | 0.310 / $3.30\times10^{-15}$ |

The worst relative $D=4$ local-energy RMS is $2.45\times10^{-3}$ at cap 4 and $2.85\times10^{-4}$ at cap 8. Cap 16 agrees with exact on these rows. The GPU forward tests use both branches, so the grid shows larger errors for the more demanding inserted state than the background-only comparison.

On the CPU, an independent 64-row exact Born batch per branch held both configurations and tensors fixed during differentiation. The centered log-Jacobian relative Frobenius error for the $D=4$ insertion is $2.73\times10^{-2}$ at cap 4, $2.57\times10^{-3}$ at cap 8 and $1.64\times10^{-13}$ at cap 16. The corresponding real-coordinate TDVP force errors are $1.51\times10^{-2}$, $1.25\times10^{-3}$ and $1.38\times10^{-13}$. At $D=3$ the inserted-branch Jacobian errors are $1.18\times10^{-2}$, $6.13\times10^{-5}$ and $5.31\times10^{-14}$. The $D=2$ grid agrees to roundoff.

In the propagated $D=3,\chi=4$ comparison, both branches reached delay 0.03. The original 135 s job completed the background and timed out during inserted-branch startup. An inserted-branch-only retry completed from the same handoff and seed. First/warm steps were 60.09/24.12 s (background) and 62.09/24.24 s (inserted). Per warm midpoint stage, sampling used about 5.7 s, local energy 6.2 s, Jacobian and sample kernel 0.10 s, and Cholesky 0.004 s. The complex correlation changed by $2.98\times10^{-5}$ from the same-seed exact-contraction trajectory. Directly comparing the normalized states gave infidelity $4.06\times10^{-8}$ in the background and $1.89\times10^{-3}$ in the inserted branch.

An exact-contraction CPU rerun reproduced the $D=3$ CUDA correlation at delay 0.03 to $4.1\times10^{-14}$. Changing the sampler seed on CPU from 45 to 87 shifted the correlation by $2.71\times10^{-3}$ at the same sample budget. The observed same-seed boundary shift is much smaller than this seed-to-seed shift. Both numbers are single comparisons.

The $D=4,\chi=8$ background accepted both steps within its 180 s paired budget. Its first step took 73.61 s and its warm step took 38.87 s. The warm stages used about 9.6 s for sampling, 9.5 s for local energy, 0.18 s for the Jacobian and kernel, and 0.005 s for Cholesky. The CUDA job timed out during the inserted branch's second midpoint stage, before its first acceptance. A CPU run of the inserted branch completed the two steps. Pairing that branch with the CUDA background gives a difference of $1.82\times10^{-5}$ from the exact-contraction CUDA correlation at delay 0.02. The background and inserted state infidelities relative to their exact-contraction counterparts were $1.05\times10^{-10}$ and $3.82\times10^{-4}$.

At $D=2,\chi=4$ both CUDA branches reached delay 0.02. The two warm steps took 3.15 s and 2.99 s, and the complex correlation differs from exact contraction by $5.11\times10^{-12}$ at that endpoint.

## 6×6 reference checks

The 6×6 Hamiltonian and virtual PEPS both have open boundaries. The input is the [imaginary-time filtered state](2026-12-19-driven-window-and-6x6-itf.md) at $\tau=0.16$ with preparation $J=1$, $h=1.2$. Real-time evolution starts at $t'=-0.90$ under the 4×4 pulse parameters. At delay 0.03 the $D=2$ exact-amplitude background has infidelity $6.02\times10^{-5}$ against two uncompressed Strang PEPO steps from that same handoff. This uses double-layer boundary cap 24. Cap 32 changes the infidelity by $3\times10^{-13}$. A single Strang step across the same interval gives $5.95\times10^{-5}$. Readout at caps 16 and 24 agrees in energy per spin to $10^{-13}$, and the total work-corrected energy drift at the endpoint is $1.69\times10^{-4}$.

From the same $D=2$ background, the bond-two transverse-probe PEPO makes a state with maximum bond $D=4$. Fixed-bond insertion fits gave infidelity 0.365 at $D=2$ and 0.0232 at $D=3$. Keeping $D=4$ retained the insertion to $6.4\times10^{-15}$ infidelity. The insertion norm is 0.2930116192.

Both $D=2$ and $D=3$ exact-amplitude backgrounds accepted all three steps. Warm step and CPU readout medians were 0.929 s and 0.685 s at $D=2$, and 2.092 s and 2.913 s at $D=3$. The first steps took 20.19 s and 22.41 s. JAX memory peaked at 141 MiB and 324 MiB. The $D=3$ endpoint infidelity against the two-step uncompressed PEPO is $6.71\times10^{-5}$ at readout cap 24. The total work-corrected energy drift is $2.53\times10^{-4}$.

The frozen 6×6 CUDA check uses 48 uniformly drawn configurations per background and all their single-flip neighbors. Warm time per 1,776 amplitudes at caps 4, 8, and 16 was 1.53, 0.69, and 1.44 s for $D=2$, and 4.72, 6.45, and 5.08 s for $D=3$. Exact contraction took 0.206 s and 0.294 s, respectively. All three caps agreed with exact within $6\times10^{-13}$ RMS relative amplitude error on these early-time background checkpoints. A CPU check on the $D=4$ inserted state found RMS error $2.67\times10^{-7}$ at cap 4 and roundoff agreement at caps 8 and 16.

The 6×6 $D=2,\chi=4$ CUDA trajectory accepted its first step in 100.91 s, compared with 20.19 s for the matched exact-amplitude trajectory. The phase-independent infidelity between the two accepted states was $3.33\times10^{-15}$ by exact tensor-network overlap. Measured warm stages use about 14.5 s for sampling, 3.29 s for local energy, 0.18 s for the Jacobian and kernel and 0.004 s for Cholesky. The 145 s budget expired during local-energy evaluation in the second midpoint stage of step two. There is no accepted warm-step timing for this case.

The $D=2$ background and $D=4$ insertion give $C(t'+0.03,t')=0.0852485773-0.0088399479i$. The inserted branch accepted all three steps, with first/warm steps of 31.55/1.23 s, a median 2.68 s CPU energy readout and 317 MiB peak JAX memory. Its bond dimensions are nonuniform because the probe is a bond-two PEPO on a snake path. The transition matrix elements, norms and consecutive overlaps used exact scalar PEPS contractions. The phases used energies from cap-32 double-layer contractions. Cap-24 and cap-16 calculations of $C$ differed from this result by $3.57\times10^{-7}$ and $1.26\times10^{-5}$, respectively. The equal-time result agrees with the squared insertion norm to $3\times10^{-15}$.

The independent same-handoff Strang reference is $0.0852399848-0.0087481613i$. Its absolute discrepancy from tVMC is $9.22\times10^{-5}$. The midpoint-Strang reference conjugates each onsite probe through the layers of the unitary and contracts the resulting local operators against the initial states. A small 2×2 check matches explicit unitary PEPO application to $10^{-12}$ absolute tolerance. This checks short propagation and readout relative to the filtered handoff. A physical finite-size comparison still requires matching the Hamiltonian boundaries and the preparation to the 4×4 test.

## Artifacts

The local [benchmark directory](/tmp/pepsy-dchi.kZzeXb) holds `bench.py`, the fixed-row grids in `frozen.py` and `frozen_derivatives.py`, `compare_paths.py`, `compare6_paths.py`, `oracle6.py`, `correlation6_exactscalar.py`, `strang_probe6.py`, the raw logs and the checkpoints. CUDA briefly failed device initialization during the second batch of runs. The RTX A5000 was visible again on retry. Reported CUDA results come from device-verified runs.
