# 2026-12-19 — VMC to PEPS tVMC API

- Scope was the public state handoff and a direct NetKet drive argument. Baseline `9761ab4` on `develop`. Changes are in the working tree alongside the earlier [TDVP fixes](2026-12-19-peps-tvmc-incremental-validation.md).

## Public workflow

- The [portable `VMC` class](../src/pepsy/vmc/api.py) and native Torch and NetKet setups expose `make_tdvp_driver(dt=...)` and `to_peps()`. TDVP works on the setup's active parameters and sampler. The drivers share `step()` and `time`; NetKet retains its interval and stop-based APIs.
- The Torch façade inherits the `MCState` sampling recipe and continues the already seeded chain stream. Both Torch examples use the native VMC factory.
- The NetKet TDVP factory accepts a native operator or callable `H(t)` on the existing state. The override supplies the stage generator, while VMC retains its original Hamiltonian. The NetKet fermion builder now accepts the read-only observable mapping that `VMCProblem` supplies.

## Validation

- The sampled NetKet regression verified calls at the start and midpoint and reconstruction from the evolved state. The 2×2 pump–probe controls reproduced the prior absolute errors of $5.91\times10^{-6}$ at 1,024 samples and $3.40\times10^{-7}$ with full summation through the new factory argument.
- The public Torch flat-Z2 example accepted an exact-contraction sampled step. A separate portable Torch `VMC` run used 16 samples at both midpoint stages and reconstructed the evolved fermionic PEPS.
- Portable NetKet `VMC` also evolved and reconstructed a flat-Z2 fermionic PEPS with exact, unchunked contractions. An initial chunked `MCState.to_array()` attempt encountered a JAX mesh mismatch during Symmray physical selection.
- Selections passed 75 VMC API and Torch TDVP tests, 13 NetKet TDVP tests, and 57 public API and package-layout tests. The JAX tests used the local NetKet 3.22.4 and JAX 0.11.2 stack on CPU. The JAX version exceeds Pepsy's declared optional dependency range.
