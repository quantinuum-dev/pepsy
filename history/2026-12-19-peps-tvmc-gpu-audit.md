# 2026-12-19 — PEPS tVMC CUDA audit

- Scope: assess current PEPS tVMC maturity and run independent GPU checks.
- Branch / baseline commit: `develop` / `9761ab4`.
- Commit status: working-tree journal entry. The audit used existing code.

## Environment and measurement

The NVIDIA RTX A5000 ran Torch `2.14.1+cu126` and NetKet `3.22.4` with JAX
`0.11.2` and float64 enabled. The `py312` CUDA environment imported current
Pepsy source via `PYTHONPATH`. A temporary overlay supplied Symmray `0.5.0`
and Autoray `0.11.0` from the sibling development environment. Quimb was
`1.15.0`. This locally working JAX version is above the package's declared
NetKet extra bound. JAX was forced to CUDA,
and the standalone Torch checks asserted that parameters and amplitudes were
on CUDA. Logs are in `/tmp/pepsy-tvmc-gpu.vRk84o`.

## Verified paths

- Nine CUDA regressions in [test_netket_tdvp.py](../tests/test_netket_tdvp.py)
  passed in 33.48 s. The selection covered full-sum midpoint evolution
  against a Schrödinger reference and guarded solves, including later RK
  stages. The other 126 tests in that file were deselected.
- The public `tvmc_flat_z2.py` example accepted three sampled CUDA steps on
  2×2, with `D=4`, boundary cap 16, 128 samples and `aot_eager`.
- A separate flat-Z2 2×2 oracle used all eight even configurations with
  current Born weights at each midpoint stage. After three steps of 0.001,
  eager and `aot_eager` produced identical normalized states on CUDA. The
  phase-aligned error against an independent dense Schrödinger evolution was
  $2.14\times10^{-8}$, and odd-sector amplitudes remained exactly zero.
- The public dense 2×2 NetKet example accepted three sampled Cholesky steps
  after PEPO startup, using 256 samples, `D=2`, boundary cap 9 and step size
  0.005. At $t=0.035$ the full-history infidelity was $2.21\times10^{-8}$.
  The last regularized linear residual was $1.90\times10^{-15}$ and the
  relative tangent residual was $2.22\times10^{-3}$.
- The symmetric 2×2 NetKet example also accepted three sampled CUDA steps
  after four symmetric startup steps of 0.05. With `D=4`, 512 samples and
  step size 0.005, the final infidelity relative to the fitted handoff was
  $2.22\times10^{-7}$ at $t=0.215$. The final acceptance was 12.0%.
- A 2×2 full-sum NetKet check passed a callable Hamiltonian through the
  existing adapter and used the exchange pulse from the Ising-chain
  spectroscopy study. The driver evaluated the generator at distinct
  midpoint stage times. Over $t=1.00$ to 1.06, the phase-aligned error against
  a high-accuracy time-dependent sparse ODE fell from $2.00\times10^{-5}$
  to $5.01\times10^{-6}$ when the step fell from 0.01 to 0.005. Freezing
  the same Hamiltonian at the initial time gave error $1.29\times10^{-3}$.

## Sampled 4×4 scale check

The open-boundary dense NetKet run used `D=3`, boundary cap 9, 512 samples,
16 chains, chunk size 32, Cholesky with shift $10^{-6}$ and step size 0.005.
Four of ten requested steps completed before the 190 s wall-time limit
(exit 124 during step five). At $t=0.040$, the full-history infidelity was
$6.00\times10^{-8}$ and the endpoint tangent residual was
$5.97\times10^{-5}$. The first step took 74.6 s inside the driver and the
fourth took 9.6 s. These are observed wall times with cold compilation and
overlapping probes.

The 4×4 NetKet symmetric Cholesky run, with 1,024 samples and boundary cap
16, reached startup and TDVP setup. Flat storage padded unequal charge
blocks in 12 tensors, so startup bond dimension 4 became 6 at handoff
(6,608 real coordinates). The handoff infidelity was $1.01\times10^{-11}$.
The first TDVP step exceeded a 180 s wall-time budget and the run exited
124 with zero accepted steps. This gives a turnaround bound for this
configuration, with no solver or trajectory outcome. Other probes shared
the machine during the cold runs.

The random flat-Z2 Torch 4×4 boundary run at `D=2`, boundary cap 8 and 32
samples reached driver setup on CUDA. It also exited 124, with no accepted
endpoint within 110 s. A smaller eager run with exact amplitude contractions
and 16 samples accepted one midpoint step of 0.001 within its 85 s budget.
Its normal-equation residual was $5.27\times10^{-9}$ with 16 distinct
configurations in the last stage. This was an execution smoke check without
a full-state trajectory comparison. The change in sample budget and the
overlapping runs preclude a clean contraction timing comparison.

## Maturity and remaining gaps

The [VMC API](../docs/api/vmc.md) exposes two complementary paths. Torch
offers sample-space minSR and a direct dense-PEPS gauge projection, plus
eager and optional compiled inference for flat-Z2 amplitudes. The NetKet
adapter supports sampled and full-sum states, with dense Cholesky or
parameter-space QGT solves via CG, explicit real coordinates
for compressed PEPS, stage solve guards and endpoint diagnostics. Long
trajectories require independent convergence in the time step, PEPS bond
dimension, boundary cap and sample count.

Pepsy does not yet reproduce the paper's tensor-local small-o memory
optimization. The NetKet path retains sample Jacobians and lacks the
paper's native gauge-projected/sample-space TDVP solver. Torch minSR avoids
the dense parameter-space metric but still forms sample Jacobian rows.
Flat-Z2 gauge projection and NetKet flat-Z2 restart remain gaps. Near
product states can have weak sampled support even after startup.
The shipped NetKet TFIM example uses constant couplings and a static sparse
reference. The tested callable generator is a lower-level path for a
scheduled drive. A sampled 4×4 pulse with a converged two-time spectrum
and a schedule-aware public example remain open.
