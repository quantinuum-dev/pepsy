# 2026-12-19 — PEPS-native transverse probe insertion

- Scope. Prepare the connected probe branch directly from a PEPS, verify the 2×2 and 4×4 handoffs, and check native flat-Z₂ sector preservation.
- Branch and baseline. `develop` at `1d6264e`.
- Commit status. Working-tree implementation and benchmark record.

## Construction

[`prepare_transverse_peps_insertion`](../src/pepsy/vmc/probe.py) represents $B=\sum_iX_i/(2\sqrt N)$ by a bond-two PEPO. It contracts the background norm and probe expectation, centers the operator, and measures the centered target norm. The PEPO and ket form the fixed layered target. A compressed copy seeds the existing global fitter, and a final scalar aligns the fitted branch's overlap with the target to be real and positive. State preparation uses scalar network contractions. The benchmark uses vectors for independent validation.

The flat-Z₂ route works in the X basis, where the probe is diagonal, and uses native charge blocks for the fit. The resulting SymPEPS can be packed back into flat storage for NetKet. The fit reports residual overlap with the normalized background after compression.

## Validation

- The 2×2 dense $D=3$ handoff gives insertion norm $0.14029250810124$ and infidelity $1.01\times10^{-8}$ relative to the centered, normalized target. The phase check gave agreement to roundoff. A midpoint step per branch with 128 samples per stage reached $t=-0.89$. Its full-vector correlation was $0.01930635-0.00095710i$, with absolute error $2.10\times10^{-4}$ from the physical sparse reference.
- The 2×2 flat-Z₂ control starts from a flat $D=4$ PEPS prepared by symmetric Trotter gates. The fit and the repacked result both retain $D=4$. The insertion norm is $0.23218921273497$ and agrees with the exact oracle to roundoff. The repacked fit has infidelity $3.08\times10^{-9}$ and zero odd-sector norm. The phase agrees to roundoff.
- The dense $4\times4$, $D=4$ fit used the existing background handoff at $t'=-0.90$ and an 800-iteration budget. The PEPS probe mean is $1.24765144839528$ and the insertion norm is $0.42337023797531$. The fit infidelity is $5.81\times10^{-4}$ and the residual overlap magnitude with the background is $1.34\times10^{-4}$. Both branches accepted a midpoint step to $-0.89$ with direct Cholesky, 256 samples per stage and exact PEPS amplitudes. The full-vector correlation was $0.17839666034271-0.00471424297856i$, at absolute error $1.01\times10^{-4}$ from the physical sparse reference. Sparse evolution from the same background shows a compression contribution of $5.28\times10^{-5}$ relative to the exact probe insertion. The final comparison uses full-vector readout to remove readout sampling noise.
- The probe and correlation regressions passed on CPU and CUDA. The package-layout and public-API run passed 57 tests. Ruff and whitespace checks passed.

## Reuse and scope

The [pump–probe example](../examples/tfim_netket_pump_probe.py) accepts `--peps-insertion` to derive the second branch from its background PEPS. `--save-insertion PATH` stores both tensor networks with the exact index order, global scale and measured insertion norm. The round-trip regression exercises transposed site tensors because applying the PEPO can change axis order. Local artifacts are in `/tmp/pepsy-native-insertion.HhaBIm`. Replaying `handoff-native-d4-verified.npz` through `--handoff` reproduced the full-vector complex correlation within $2.05\times10^{-14}$.

CUDA validation used the RTX A5000, JAX 0.11.2, and NetKet 3.22.4 with float64 enabled. This JAX version exceeds the declared NetKet extra bound. The current fit uses exact network contractions. Boundary-approximate fitting at larger lattices remains open.
