# Adaptive DensityFit gate batches

Each trial appends one gate to the current replay at bond cap $4\chi$.
Accept the trial when its minimum retained-norm fidelity meets the
threshold and $1-\prod_i F_i$ stays within the batch budget. At a failure,
fit the last accepted reference at bond cap
$\chi$ and retry that gate from the fitted ket. Replay snapshots the
gate stream before fitting and preserves the caller's input MPS on failure.

The chain scheduler preserves every dependency between overlapping gates
unless both are exactly diagonal in the computational basis. It can move
disjoint operations and reorder the shared-site ZZ gates of a Strang layer.
The gate indices in the result refer to the original stream, including
when replay uses adjoint gates.

## One-step quench checks

The periodic 4×4 and 5×5 inputs are the saved bond-16 MPSs at $t|J|=1$
and $t|J|=2$, respectively, used in the [capped reference accuracy study](2026-12-10-density-fit-reference-accuracy.md).
Each run applies one complete Strang block with $\Delta t |J|=0.25$.
The fit uses direct reference replay on NumPy complex128, greedy
contractions and one DMRG iteration per fit. These comparisons used a
per-compression threshold of 0.99999. Use `min_local_fidelity=0.99999` and
`max_batch_infidelity=1.0` to reproduce that policy. The whole-block
baseline uses a single bond-64 reference.

| Lattice | Replay schedule | Gates per fit | Worst accepted compression fidelity | Final ket infidelity | Final mean squared patch RDM error |
| --- | --- | --- | ---: | ---: | ---: |
| 4×4 | Whole block | 64 | 0.99863548 | 0.071416 | 0.00092838 |
| 4×4 | Adaptive, input order | 35, 4, 4, 4, 17 | 1.00000000 | 0.091042 | 0.00160537 |
| 4×4 | Adaptive, mountain | 12, 14, 12, 26 | 1.00000000 | 0.088872 | 0.00152401 |
| 5×5 | Whole block | 100 | 0.97924359 | 0.426485 | 0.01250707 |
| 5×5 | Adaptive, input order | 51, 6, 3, 5, 6, 29 | 1.00000000 | 0.478891 | 0.01361468 |
| 5×5 | Adaptive, mountain | 14, 15, 18, 26, 27 | 1.00000000 | 0.468072 | 0.01305454 |

The global and RDM weights are $(1,4)$ for the 96 three-site 4×4 patches,
and $(0.02,0.98)$ for the 475 four-site 5×5 patches. The final errors use
exact evolution of each incoming ket as the common reference. Each
intermediate fit can contribute error even when its gate replay satisfies
the threshold. Mountain ordering saved one fit and reduced both final
errors for adaptive replay on each sample. The whole-block fit had the
lowest final errors at the tested optimizer budget.

The implementation adopts the installed Quimb MPS copy and sub-MPO APIs
and the existing Pepsy gate-replay norm diagnostics. The numerical checks
used Quimb 1.15.0, Autoray 0.8.4, Cotengra 0.8.5.dev2+g6d7f7578b and
Symmray 0.5.1.dev5+g2105c828f. [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html),
[Autoray](https://github.com/jcmgray/autoray),
[Cotengra documentation](https://cotengra.readthedocs.io/en/latest/),
[Cotengra changelog](https://cotengra.readthedocs.io/en/latest/changelog.html),
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html),
[Symmray](https://github.com/jcmgray/symmray).

## Fidelity near working precision

A 40-gate two-qubit circuit at full rank produced apparent per-gate
infidelity of up to about six machine epsilons in NumPy DMRG and nine in
CuPy direct replay. The initial roundoff policy treated a CuPy direct loss
within sixteen machine epsilons as zero. On `complex64`, that also hid a
true loss of $1.5\times10^{-6}$ under the original $10^{-6}$ budget.

Single-precision estimates near unity, the local fidelity floor, or the
batch budget now trigger a double-precision overlap with the lazy exact
gate target. The overlap resolves a genuine truncation in this range even
when the retained-norm ratio has comparable rounding error. Double
precision keeps its norm-based roundoff threshold. The initial cap loss
uses the normalized overlap of the two cap states in double precision.

Both replay paths now start NumPy and CuPy from a full canonical sweep.
The approximate isometry scan could miss a small scale change after a
fit or virtual-bond rescaling and bias the initial norm. For a two-site
direct reference the same ket reported losses of $5.96\times10^{-7}$ and
$6.56\times10^{-6}$ before the fix.

The changes use the installed Quimb 1.15.0 canonicalization and lazy gate
application APIs and Autoray 0.8.4 dtype dispatch. The validation
environment used Cotengra 0.8.5.dev2+g6d7f7578b and Symmray 0.5.1.dev5+g2105c828f.
[Quimb 1D reference](https://quimb.readthedocs.io/en/latest/autoapi/quimb/tensor/tn1d/core/index.html) ·
[Autoray](https://github.com/jcmgray/autoray) ·
[Cotengra changelog](https://cotengra.readthedocs.io/en/latest/changelog.html) ·
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html).

## Four-period check with the default budget

The saved 4×4 bond-16 input evolves from $t|J|=1$ to $2$ with 96 three-site
patches and weights $(1,4)$. All arms use a bond-64 reference, one-site DMRG
replay with an SRC guess, and greedy contractions on NumPy complex128.
The whole-block arm uses four directional sweeps per fit. The adaptive
arms use one sweep per fit and the then-default batch infidelity budget of
$10^{-6}$. All final errors use exact Strang evolution of the same input MPS.

| Schedule | Fits per period | Total fit sweeps | Replay and fit time over four periods | Final ket infidelity | Final patch RDM error | Final $\lvert\Delta\langle M_Z^2\rangle\rvert$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole block | 1 | 16 | 9.70 s | 0.196876 | 0.005214 | 0.059034 |
| Adaptive, input order | 5 | 20 | 13.69 s | 0.226785 | 0.008301 | 0.063387 |
| Adaptive, mountain | 4 | 16 | 11.77 s | 0.224118 | 0.008263 | 0.061351 |

Both adaptive schedules applied every gate once and met the replay fidelity
limits on all four periods. Both kept the same partition at each period,
with batch sizes $(35,4,4,4,17)$ in input order and $(12,14,12,26)$ in
mountain order. The whole-block fit had the lowest final errors and elapsed
time at the same 16 accepted sweeps as mountain order. The adaptive replay
budget controls compression of the batch reference. Each subsequent fit to
bond 16 also affects agreement with the exact trajectory.
