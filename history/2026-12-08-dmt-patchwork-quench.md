# 2026-12-08 — DMT on the periodic Patchwork quench

- Scope. Benchmark Pauli DMT at χ64 and χ128 on the 7×8 intermediate quench and add the readouts to the downstream notebook.
- Pepsy baseline. The `develop` branch at `dfbd93f`.
- Publication. Local work in the Pepsy Examples checkout and this handoff.

The [downstream runner](../../pepsy_examples/experiments/mps_magnetization/benchmark/digital_quantum_magnetism/dmt_quench.py)
uses the public interval transfer API. Four-site protection uses every periodic
plaquette. The archived Strang step and ZZ gate order are shared with the
Patchwork runs. The folded-ring MPO ordering limits the largest gate interval
to 15 sites. The readout contracts the collective second moment over all pairs.

Strict paper and optimized splits rejected the first step at both caps with
the minimum-cover planner. Rank-aware strict paper trials also stopped at
step 1. The downstream comparison uses the explicit relaxed policy and saves
the number of relaxed splits, largest reported relative constraint defect, trace,
occupied bond cap and elapsed seconds at each readout.

An independent dense state vector agrees with the periodic 3×3 test at χ256
through two steps within 2.4e-15 in the plotted second moment. The focused DMT
interval and lattice suites passed 93 tests. See the
[downstream record](../../pepsy_examples/experiments/mps_magnetization/benchmark/digital_quantum_magnetism/records/intermediate_2503_20870v3/README.md#plaquette-dmt)
for settings and measured trajectory coverage.

The χ64 pilot reached step 2 at $t|J|=0.5$ in 353 s total. Its completed
readouts are preserved. The user requested detachment, so both 20-step jobs
were restarted from the product state with nohup in the
[benchmark store](../../pepsy_examples/experiments/mps_magnetization/benchmark/store/patchwork_dmt_7x8_20261208/).
The detached supervisor refreshes the comparison CSV and renders the notebook
output when both runs finish.

## CPU factorization check

Both detached workers use one thread with Torch CPU float64 storage and
contractions. A probe of the actual Quimb split entry point confirmed SciPy
GESDD for SVD and SciPy pivoted QR. Each run requests 20 evolution steps at
$\Delta t|J|=0.25$, with 21 rows including preparation. The first two restarted
χ64 readouts match the pilot and both reach bond dimension 64.

The median of two runs of a 15-site transfer update on the same synthetic
rank-128 Pauli MPO was 13.75 s for the live one-thread configuration, 10.63 s
for the same factorizations at four threads, 9.78 s with four threads and
native Torch QR, and 5.76 s with both factorizations native to Torch at four
threads. All four probes report trace one, the same collective second moment
to nine decimal places, and 14 relaxed splits.

On the real first 7×8 step at χ128, the detached one-thread SciPy run took
632.89 s. A four-thread native Torch SVD and QR trial took 250.51 s. Both
reached bond dimension 128 and recorded 358 relaxed splits. Their collective
second moments were 0.53783931 and 0.53780526. The native result differs
from the exact first-step value by 2.82e-5 and its trace error is 1.14e-13.
This check kept the detached production settings in use.

## CUDA recovery

The original CPU χ64 run stopped in step 8 with SciPy GESDD nonconvergence
on a DMT residual. Steps 0–7 stay in its CSV and in the notebook archive.
The user requested a GPU trial. The downstream runner accepts a CUDA device
with float64 cores and an exact GESVD driver. Its fallback is explicitly
configured as SciPy GESVD for the recovery run. The default CPU settings
reproduced the previous dense-validated 3×3 check.

The GPU was an NVIDIA RTX A5000 with CUDA 12.6 and Torch 2.14.1+cu126.
The installed Quimb 1.15.0 array split and Pepsy public interval driver
worked on CUDA with Autoray 0.8.4. The paired 3×3 CUDA trajectory agrees
with the dense-validated CPU result through step 2 within 2.0e-15.
The synthetic rank-128 interval took 8.93 s on CUDA GESVD. The matched
prior CPU timings were 13.75 s with one thread and 5.76 s with four native
Torch threads. The additional Jacobi timing was stopped after it ran
longer than the GESVD probe.

The [detached CUDA trial](../../pepsy_examples/experiments/mps_magnetization/benchmark/store/patchwork_dmt_cuda_7x8_20261208/)
restarted χ64 at step 0 and saved its first step in 209.37 s. Four-thread
native Torch CPU took 117.32 s for the same step. Both reached bond 64 and
kept trace within 7e-14 of one. Their $Z^2$ values differed by 4.69e-4.
The CUDA trial was stopped after that saved step. The
[detached CPU recovery](../../pepsy_examples/experiments/mps_magnetization/benchmark/store/patchwork_dmt_cpu_native_7x8_20261208/)
restarts χ64 with the faster route and an explicit SciPy GESVD fallback.
The original χ128 CPU worker continues under its existing configuration.
