# 2026-12-19 — PEPS tVMC implementation review

- Reviewed the Torch and NetKet real-time PEPS implementations and remaining pump–probe work against the published method. [Wu and Nys, PRX Quantum 7, 033035](https://journals.aps.org/prxquantum/abstract/10.1103/tggc-8fjx)
- Baseline `9761ab4` on `develop`. This uncommitted journal is the sole file added for the review.

## Current implementation and evidence

- [Torch TDVP](../src/pepsy/vmc/torch/tdvp.py) has a dense direct gauge projection, uncentered holomorphic minSR, and centered minSR in doubled real coordinates. It merges repeated configurations before forming the Jacobian. [The derivative implementation](../src/pepsy/vmc/torch/sr.py) still materializes the retained Jacobian rows.
- [NetKet TDVP](../src/pepsy/vmc/netket.py) has full-sum and sampled stage integration, a callable Hamiltonian generator, explicit real coordinates for truncated amplitudes, guarded solves, and diagnostics recomputed at the endpoint. The compressed path retains reverse-mode sample Jacobians. CG avoids allocating the dense parameter metric. The [TFIM example](../examples/tfim_netket_tdvp.py) has atomic dense checkpoints and restarts with fresh sampling.
- The [October static convergence probe](../docs/development/notes/2026-10-13-netket-peps-convergence.md) completed seven sampled dense 4×4 trajectories to $t=0.22$, with best infidelity $3.76\times10^{-7}$ from the fitted handoff. An [older extended run](../docs/development/notes/2026-10-13-netket-peps-stopped-run.md) reached $t=0.99$ with infidelity 0.184 relative to the initial-state reference. The [December CUDA evidence](2026-12-19-peps-tvmc-gpu-audit.md) adds small-system checks and a short sampled dense 4×4 segment. The driven 2×2 refinement used full sums. Both 4×4 symmetric boundary probes timed out before an accepted step.

## Newly verified findings

- [Torch direct gauge projection](../src/pepsy/vmc/torch/tdvp.py#L278) applies exact bond generators by default, including when a dense boundary contraction actively truncates. A random complex 3×4 PEPS at $D=2$ (PEPS seed 12, eight binary configurations from Torch seed 42, cutoff zero) in real coordinates gives $\max_j \|C g_j\|_2/(\|C\|_F\|g_j\|_2)$ of $4.0\times10^{-17}$ with exact contraction and $4.5\times10^{-2}$ at boundary cap 1. The cap-2 and cap-8 checks return to roundoff for the same snapshot. This tests whether exact gauge generators remain null under the approximate contraction.
- [NetKet's residual guard](../src/pepsy/vmc/netket.py#L2800) reports failure but leaves the driver unusable for an in-place retry. Reusing the [later-stage regression setup](../tests/test_netket_tdvp.py#L350) with a solver that fails only at midpoint, `advance(0.01)` raised, the native time reached `0.01`, the native endpoint became nonfinite, and the visible parameter displacement from the initial state was `0.0023833`. The existing regression asserts the exception. A recovery test should also check time, accepted state and the ability to retry.

## Remaining work

1. Use the existing dense NetKet generator for a short sampled 4×4 drive. Compare the complex two-time correlations against sparse evolution at matched times, including branch phase and normalization where applicable. Refine the time step, $D$, boundary cap, sample count and seeds independently. A checkpoint from the fitted state allows startup error to be measured separately.
2. Validate the Torch gauge projection with genuinely truncated boundaries and add recoverable step failure for longer NetKet runs. For symmetric runs, profile the steady-state contraction, sampling and solve independently of compilation, quantify charge-block padding, and support symmetric checkpoints.
3. Add tensor-local small-o Jacobian storage to a validated sample-space TDVP path. The paper's direct gauge projection and sample-space minSR are alternative formulations. Benchmark the real-coordinate solver and sampling when scaled, and test the declared NetKet/JAX dependency profile separately from the local audit stack.

## Validation

- Focused CPU selection from `test_vmc_tdvp.py`, `test_vmc_tdvp_compile.py`, and `test_netket_tdvp.py` completed with 96 passed and 74 deselected in 232.52 s. The selection excluded parameter sweeps for integration order, QGT solver choices, log-amplitude scaling, and example snapshot reconstruction. The standard-SR test triggered NetKet's warning for 16 samples and 256 parameters.
- Used `py312`, Torch `2.14.1+cu126`, NetKet `3.22.4`, JAX `0.11.2`, and the December audit's isolated Symmray/Autoray overlay. JAX ran on CPU with float64 enabled. JAX `0.11.2` exceeds the declared optional dependency range. CUDA trajectory results are from the earlier audit.
