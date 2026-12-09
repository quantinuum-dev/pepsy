# 2026-12-08 — Intermediate-temperature torus benchmark

- Scope — compare DensityFit with DMT, global FIT, ordinary MPS, and PwP
  on the periodic $4\times4$ Ising quench of arXiv:2503.20870.
- Branch and baseline — `develop`, `2137d687`.
- Commit status — working-tree edits.

The notebook companion `patchwork_ising_2d.py` lives beside
`patchwork_ising_plots.ipynb` in the notebook workspace. The benchmark uses
the paper's $J=-1$, $h=2$, $\delta t=0.25$, and $\theta=\pi/18$ product state.
All methods share the circuit containing all 32 torus bonds. The DensityFit
array solver matches all 280 connected four-site RDMs and can refine global
fidelity under the original short-patch error bound. The Python TN methods
use open snake storage. A native PEPO boundary fit is outside this measured
comparison.

The private MPS RDM readout seam in `DensityFit` lets the notebook batch
its exact statevector partial traces while keeping the existing solver and
constraints. Candidates remain bond-capped MPSs. The batched readout and
its JAX gradients agree with the usual MPS contractions on small reference
states. The connected supports match `ClusterLattice` enumeration. The
80 DensityFit, public API and package layout tests passed. A $2\times2$
full-cover PwP check matched the exact circuit to floating-point accuracy.

The matched eight-step run is saved as
`patchwork_propagation/results/torus4_intermediate/benchmark_t2.jsonl` in the
notebook workspace. All eight methods completed. DensityFit used six
trust-NCG steps, four refinement iterations and an 80-product Hessian
budget. At $t=2$, its short-patch squared error fell from $5.31\times10^{-3}$
at the ordinary FIT seed to $9.37\times10^{-4}$. The short-patch bound held
at all eight steps. Its absolute collective $Z$ second-moment error was
0.0124. The DMT baseline used ordinary chain triple protection. PwP used
the pinned Julia implementation with connected covers of sizes four through
six. Its four-site cover closed the eight antipodal pairs for the reported
collective second moment.
