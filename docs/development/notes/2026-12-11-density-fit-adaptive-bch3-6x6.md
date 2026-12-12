# 6×6 CUDA DensityFit with adaptive gates and BCH3 energy

Run the [standalone Python benchmark](../../../examples/density_fit_adaptive_bch3.py)
from the repository root with the JAX CUDA and Gaugy dependencies installed.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 COTENGRA_NUM_WORKERS=8 \
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
JAX_COMPILATION_CACHE_DIR=/tmp/pepsy-density-fit-adaptive-bch3-xla \
python -u examples/density_fit_adaptive_bch3.py
```

## Setup

The 22 applications are complete Strang steps on an open 6×6 square in
snake order. Each application supplies 132 elementary gates, with 36
onsite rotations on either side of 60 RZZ gates. Use $J=-1$, $h=-1.05$,
$\Delta t=0.07$, and a normalized seed-52 random complex128 MPS at bond
cap 16. The final time is $1.54$. All 148 connected three-site patches
enter the fit.

The hybrid benchmark starts with normal one-site DMRG gate replay at bond
cap 16. The retained-norm fidelity floor is 0.9999 per gate. The product
across applications must stay above 0.9995. A rejected trial moves to
DensityFit at that same gate, and later applications start in DensityFit.
`--rdm-from-start` enables an all-DensityFit run.

After the switch, the adaptive scheduler uses mountain order with direct
replay at bond cap 64. Accepted gates have a fidelity of at least 0.999995,
with a cumulative replay infidelity budget of $5\times10^{-6}$ per batch.
Every accepted batch targets its capped replay and runs compiled JAX
L-BFGS for up to 500 iterations, with `lr=0.5` and the DensityFit stopping
tolerances. One fitter reuses compatible loss layouts, JAX executables,
and the default cached 256-trial Cotengra planner.

The benchmark uses the same left-right-physical axis order and tensor order
for successive fits. Reference cores are zero-padded to the bond-64 profile.
Candidate cores use bond 16 with smaller ranks at the ends and a fixed
canonical center at chain site 18. The padding preserves the reference state.
`--dynamic-reference-layout` selects the ordinary replay and layout policy.
The runner now uses the shared `DensityFit(fixed_bond_layout=True)` API.
The timing measurements below came from the original benchmark implementation.

The fit uses the shared-environment dense 8×8 RDM readout for this short
patch size. The runner also supports `--rdm-loss scalar`. Each fit uses

$$
0.01 (1-F_{\rm replay}) + 0.99 E_{\rm RDM,replay}
+ 2 |e_{\rm BCH3}-e_{\rm BCH3}(0)|^2.
$$

The BCH3 observable is built once from the same signed Strang schedule
and divided by 36. Its energy reference stays fixed at the initial
per-site expectation. The penalty is used in every adaptive fit, including
fits before the full Strang step has finished.

## Diagnostics

The runner logs each application's wall time, DMRG prefix length, switch
gate and trial fidelity, RDM batch sizes, solver iterations and stop
reasons, replay fidelity, and objective terms. It
checks the gate indices, bond cap, device, norm, and the weighted objective.
Reported fit fidelity and RDM errors compare against the last batch's
capped replay.

For an independent local check, an exact `IsingLightCone` computes all
patch RDMs for the complete step on the incoming MPS. The audit compares
those panels with the returned MPS and reports the mean and worst squared
Frobenius errors. This measures per-application error. The 36-qubit global
trajectory is assessed through the capped references and energy drift.
Audit times are recorded independently of the adaptive replay and fit.

## Fidelity switch and compilation

The first application ran on an RTX A5000 with JAX 0.11.2. DMRG accepted
three gates at bond cap 16. Original gate index 44, the fourth operation
in the scheduled sequence, returned a trial fidelity of 0.99984603.
The local threshold triggered the switch while the attempted product
was still above 0.9995. DensityFit retried that gate and processed the
129 remaining gates in batches of 37, 46, and 46. All three fits hit the
500-iteration cap. The last two reused the first fit's compiled layout.
The first application took 351.95 s including compilation. The BCH3 MPO
had bond 22, and the energy drift was $-5.2892\times10^{-5}$ per site.
The exact-step audit measured mean squared RDM error $1.1206\times10^{-4}$
and worst patch error $1.4763\times10^{-3}$. Its cold time was 387.16 s
with the default Cotengra search.

The second application took 106.06 s for replay and fitting across three
cached batches. Its audit took 3.72 s and reused all 149 cone expressions.

The host-side SRC compatibility path for supplied MPOs was verified with
CUDA JAX and with JAX and Torch on CPU. A separate Torch L-BFGS check
reused the fixed canonical loss layout across two different input
reference ranks. The 6×6 benchmark measures JAX CUDA.

## Completed trajectory

All 22 applications and 22 exact-step audits completed, with 2,904 gates
applied once each and bond cap 16 throughout. There were 66 DensityFit
batches, with 65 compiled-layout hits. L-BFGS took 17,859 iterations in
total. Seven fits reached 500 iterations and 59 stopped at `ftol`.
The smallest optimizer count was 123 iterations. Across the RDM batches,
the lowest gate replay fidelity was 0.9999955383 and the highest batch
replay infidelity was $4.4617\times10^{-6}$.

Warm replay and fitting took 40.07–106.06 s per application, with a median
of 59.39 s. The median warm audit took 3.36 s. Replay and fitting took
1,706.91 s across the trajectory, and the independent audits took 457.41 s.
The measured first-application time includes layout compilation and uses
paths and executable caches partly populated by the initial RDM-only
pilots. Those pilots were stopped before a completed application.

The initial and final energies per site were −0.0474625962 and
−0.0474830297. The final drift was $-2.0433\times10^{-5}$ per site, with
peak absolute drift $5.2892\times10^{-5}$. The final exact-step mean and
worst squared RDM errors were $3.2030\times10^{-5}$ and $2.4697\times10^{-4}$.
The final last-batch fidelity and RDM error to the capped replay were
0.96416740 and $1.1790\times10^{-5}$.

| App. | Time | Batches | L-BFGS iterations | Replay and fit (s) | BCH3 drift/site | Exact-step RDM error | Last replay fidelity |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.07 | 3 | 1500 | 351.95 | -5.28923e-05 | 0.000112064 | 0.97228912 |
| 2 | 0.14 | 3 | 1500 | 106.06 | -2.50388e-05 | 9.83566e-05 | 0.97293998 |
| 3 | 0.21 | 3 | 1467 | 103.48 | -2.54419e-06 | 8.58008e-05 | 0.97329979 |
| 4 | 0.28 | 3 | 1298 | 94.97 | +1.50228e-05 | 7.49616e-05 | 0.97344870 |
| 5 | 0.35 | 3 | 1137 | 85.69 | +2.21565e-05 | 6.64713e-05 | 0.97336289 |
| 6 | 0.42 | 3 | 1033 | 79.14 | +2.05626e-05 | 6.05111e-05 | 0.97306882 |
| 7 | 0.49 | 3 | 932 | 73.10 | +1.04598e-05 | 5.70263e-05 | 0.97261618 |
| 8 | 0.56 | 3 | 894 | 71.16 | -1.72729e-06 | 5.57991e-05 | 0.97205378 |
| 9 | 0.63 | 3 | 849 | 69.10 | -1.17709e-05 | 5.61342e-05 | 0.97141181 |
| 10 | 0.70 | 3 | 773 | 64.91 | -2.67121e-06 | 5.69258e-05 | 0.97001998 |
| 11 | 0.77 | 3 | 760 | 64.26 | -8.53413e-06 | 5.71898e-05 | 0.96919734 |
| 12 | 0.84 | 3 | 687 | 59.39 | -1.26248e-05 | 5.63016e-05 | 0.96839507 |
| 13 | 0.91 | 3 | 649 | 56.84 | -1.49151e-05 | 5.39336e-05 | 0.96767972 |
| 14 | 0.98 | 3 | 612 | 54.38 | -1.54185e-05 | 5.01130e-05 | 0.96709988 |
| 15 | 1.05 | 3 | 566 | 52.34 | -1.48632e-05 | 4.52784e-05 | 0.96665420 |
| 16 | 1.12 | 3 | 538 | 51.01 | -1.42918e-05 | 4.02321e-05 | 0.96630276 |
| 17 | 1.19 | 3 | 518 | 49.33 | -1.48904e-05 | 3.59189e-05 | 0.96599578 |
| 18 | 1.26 | 3 | 475 | 47.03 | -1.52445e-05 | 3.30173e-05 | 0.96568857 |
| 19 | 1.33 | 3 | 449 | 45.23 | -1.59394e-05 | 3.16504e-05 | 0.96535083 |
| 20 | 1.40 | 3 | 437 | 44.77 | -1.63349e-05 | 3.13846e-05 | 0.96497320 |
| 21 | 1.47 | 3 | 409 | 42.70 | -1.77018e-05 | 3.16311e-05 | 0.96456725 |
| 22 | 1.54 | 3 | 376 | 40.07 | -2.04334e-05 | 3.20305e-05 | 0.96416740 |

The DensityFit CPU suite passed 199 cases with three CUDA-only CuPy/JAX
cases skipped. Thirty-two focused MPS sub-MPO regression cases also
passed.
