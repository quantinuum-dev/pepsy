# Native fermionic SRC guess: relative-cutoff repair

> Historical randomized-SVD repair, superseded by the
> [native SRCMPS/QR replacement](2026-12-14-native-src-qr.md). The results below measured
> the old native randomized-SVD warm start, which was not genuine SRC.
> Its implementation and compatibility callback have now been removed.

**The U1/U1U1 guess remains fully native, and relative-cutoff replay now works
on the tested NumPy/Torch CPU stack without a deterministic fallback.**
This follows the [mode comparison](2026-12-14-native-u1-hubbard-modes.md),
whose recorded Torch failure describes the pre-repair source.

## Native representation and dimensions

`MpsOptimizer._build_native_randomized_fit_guess` copies a native MPS and
replays native gates through Symmray auto-swap and `svd:rand`. Symmray owns
fusion, charge-sector allocation, graded phases, dual legs, and factor
reconstruction. The raw matrix SVD operates inside a charge block, not on
a densified state or a Jordan–Wigner substitute.

For the spinful local space, U1 has charge degeneracies `{0:1, 1:2, 2:1}`;
U1U1 has one state for each `(0,0), (1,0), (0,1), (1,1)`. Both have physical
dimension four. The randomized guess's total bond dimension obeys

$$
{\color{blue}D}=\sum_q {\color{purple}D_q}\le\chi,
$$

where q is an integer for U1 or a pair for U1U1. Left/right bond maps match
and have opposite duals. The exact target is separate from this disposable
guess. Positive cumulative-error cutoffs still select deterministic native
SVD because eager randomized allocation cannot enforce that error policy.

## Reproduced defects and implementation

1. Installed Quimb's randomized matrix split drew `rng.normal(size=...)`
   without dtype/device. Torch produced float32 sketches for complex128
   blocks and failed at matrix multiplication. NumPy silently promoted
   complex64 blocks to complex128.
2. The low-precision native canonical-center helper called Quimb's identity
   scan when metadata was unknown. That path materialized dense bond Gram
   arrays, even though the state remained a native MPS.

`native_randomized_svd_block` is passed as Symmray's local block-split callback.
It delegates the randomized SVD algorithm to Quimb and only adapts an owned
RNG when its default sketch dtype/device differs from the block. NumPy uses
a private subclass of its public Generator; Torch configures the owned
generator's normal draws. No installed file, global RNG, global dispatch or
array namespace is modified. Complex sketches have unit total variance.
The canonical-center helper now uses lossless graded QR when the center is
unknown, retaining tracked centers when available.

Classification: **compatibility shim** for sketch creation, **adopt** existing
Symmray native splitting and native QR. No dense fallback, new compression
algorithm, default-mode change or dependency upgrade.

## Checks and limits

New replay regressions cover NumPy/Torch, U1/U1U1, dmrg/dmrg2, complex64/128,
and chi=4/16. They forbid native `to_dense`, dense compression and dense SRC
during replay, inspect the actual randomized guess factors with Symmray's
checks, verify total bond caps and dtypes, and measure conserved charges.
The U1 input includes a spin-mixing rotation; the U1U1 input stays in `(2,2)`.
Full-rank outputs agree with native exact circuits. Raw-kernel checks cover
real/complex single/double precision, seeded reproducibility, reconstruction,
and unchanged global Torch RNG state. CUDA cases are present but skipped
on this machine.

The former failing full Hubbard command now completes for Torch CPU at chi=4
and 16 with `cutoff_mode='rel', fit_init_strategy='guess-src'`. At chi=16,
dmrg/dmrg2 reach fidelity one to displayed precision and energy-density
errors below `2e-16` versus the independent JW circuit. At chi=4, fidelities
are `.677761` / `.747444`; randomness is not a guarantee of the best finite-chi
initialization. Output diagnostics report `symmray-svd:rand`, not direct SVD.
JSON: `/tmp/pepsy_hubbard_modes/2x2_torch_rel_fixed.json`.

The environment and upstream audit are recorded in the
[preceding comparison](2026-12-14-native-u1-hubbard-modes.md#environment-upstream-audit-and-validation).
Versions remain unchanged: Quimb 1.15.0, Autoray 0.8.4, Symmray
0.5.1.dev5+g2105c828f, Torch 2.9.1. Autoray remains below the declared >=0.9
requirement. This repair does not certify every supported dependency version,
GPU execution, JAX/CuPy randomized guesses or long-time 2D convergence.

Validation results and baseline-only failures are recorded in the
[handoff](../../../history/2026-12-14-native-src-fermion-fix.md).
