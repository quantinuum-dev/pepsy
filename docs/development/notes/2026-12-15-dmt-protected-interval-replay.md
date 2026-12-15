# Protected interval replay on the 5×5 wall

`MpoOptimizer.run(dmt_update="interval")` applies eligible distant diagonal
gates as exact transfer MPOs within an existing canonical workspace. For a
qubit gate, four virtual channels carry the left endpoint's ket/bra index
to the right endpoint. The interval sweep applies the existing regional and
observable constraints to the exact post-gate target. Cold starts and guarded
interval failures use the full sweep.

## Four-step CPU replay

Both routes start from the same corner-removed 5×5 wall and use the same 82
Strang gates per step, $\Delta t=0.1$, $\chi=64$, Torch CPU complex128 and
12 threads. They protect 84 connected triples and both squared magnetization
moments with `min_cover`, optimized truncation and zero ALS sweeps. Optional
RDM and Hilbert–Schmidt measurements are enabled on the fourth step in both
runs. Timings exclude exact propagation and trajectory readout.

Canonical replay took 170.36 s. Interval replay took 35.33 s, a 4.82×
speedup for this four-step sample. The interval route used 56 interval
updates and one initial full sweep. The canonical route used 57 full sweeps.
The largest reported protected-observable defect was $1.69\times10^{-15}$
across both runs. On the fourth step, the peak RDM error was
$5.35\times10^{-14}$ for canonical and $6.46\times10^{-14}$ for interval.
Against exact Strang replay through $t=0.4$, the peak $\langle M_X^2\rangle$
error was $1.23\times10^{-6}$ for canonical and $9.01\times10^{-7}$ for
interval. The respective $\langle M_Z^2\rangle$ errors were
$1.99\times10^{-8}$ and $4.09\times10^{-8}$. The distinct split schedules
can produce different trajectories at finite bond.

## CUDA and dependencies

The first interval step on the RTX A5000 used Torch complex128 and the
default exact `gesvd` driver. It took 113.02 s and reported a peak global
observable defect of $4.63\times10^{-13}$. It recorded 14 interval attempts
and two full sweeps, including the initial workspace setup. The exact Jacobi
driver `gesvdj` took 116.17 s for the same first interval step and reported
the same peak protected-observable defect. Each GPU probe was stopped after
its saved interval step. The 12-thread CPU took 5.16 s for that step.

This change adopts the existing interval compressor and native array
operations. The environment used Quimb 1.15.0, Autoray 0.8.4,
Cotengra 0.8.5.dev2+g6d7f7578b, NumPy 2.5.2 and Torch 2.14.1+cu126.
The installed MPO copy and sandwich signatures and CPU/CUDA diagonal dispatch
were checked. Upstream review covered
[Quimb](https://quimb.readthedocs.io/en/latest/changelog.html),
[Autoray](https://github.com/jcmgray/autoray),
[Cotengra](https://cotengra.readthedocs.io/en/latest/changelog.html), and
[Symmray](https://symmray.readthedocs.io/en/latest/abelian_arrays.html).

The local benchmark script and per-step records are under
`/tmp/pepsy-dmt-interval.eF3HQc`. See the [validation handoff](../../../history/2026-12-15-dmt-protected-interval-replay.md).
