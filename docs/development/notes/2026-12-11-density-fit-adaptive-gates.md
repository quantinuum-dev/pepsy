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
per-compression threshold of 0.99999. Set `max_batch_infidelity=1.0` to
reproduce that policy. The whole-block baseline uses a single bond-64
reference.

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
