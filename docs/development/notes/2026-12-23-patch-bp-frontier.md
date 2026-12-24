# BP-guided Frontier in PatchContract · 2026-12-23

**Gram rotation reduced the PEPS norm error on 23 of 24 held-out inputs**
at the same fixed order and $K=256$. Degree-eight loop series gave lower
RMSE on the uniform ensemble. Gram pruning gave lower RMSE on the
lognormal ensemble. These comparisons measure accuracy at the stated
settings. The algorithms have different work budgets.

## Implemented

[PatchContract](../../api/boundary/sweeps.md#bp-guided-frontier-experimental)
now supports the [four guided variants](2026-12-23-guided-frontier.md#what-each-trial-measures)
with `basis="bp"` and optional `"gram"` or `"parity"` coordinates.
The signed kernel merges complete labels before truncation. It stores
one integer per live leg and assignment, which also works for unequal
bond dimensions. A multi-tensor patch closes internal bonds before
selection. Adaptive order moves the sets of newly absorbed tensors.

| Variant | `ranking` | `window` |
| --- | --- | ---: |
| A | `"magnitude"` | 1 |
| B | `"environment"` | 1 |
| C | `"magnitude"` | 3 |
| D | `"environment"` | 3 |

**Why the basis matters.** In a real $D=3$ PEPS norm the fused bond
has eight excited directions. Four plaquettes crossing a cut can
require $1+4(9-1)^2=257$ labels even before competition with other
contributions. A loop calculation can sum a plaquette's internal
labels together. A sparse sweep may drop parts of that contribution
at several earlier cuts. See the [frozen-mask diagnosis](../../../history/2026-12-23-frontier-loop-diagnosis.md).

Gram rotation concentrates local squared amplitudes while preserving
the BP vacuum. For each edge with excited site unfoldings $A,B$ and
unitary $U$, the transformations $A'=U^\top A$ and $B'=U^\dagger B$
preserve the bilinear pairing. The opposite frames transform as

$$
{\color{blue}F_a'}=F_a\,\mathrm{diag}(1,U),\qquad
{\color{green}F_b'}=F_b\,\mathrm{diag}(1,\overline U),\qquad
{\color{purple}F_a'(F_b')^\top}=I .
$$

The rotation preserves the exact contraction. Finite-$K$ selection
depends on these coordinates. No step projects the boundary onto the
positive cone. See the [positivity probe](../../../history/2026-12-23-frontier-norm-positivity.md).

## Reproduction

Run the [comparison driver](../../../examples/sparse_frontier/patch_norm.py)
in a fresh process from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python examples/sparse_frontier/patch_norm.py
python examples/sparse_frontier/patch_norm.py --start 100
```

Each row uses 12 real $4\times4$ PEPS, physical dimension two and
bond dimension three. Entries are uniform on $[0,1)$ or lognormal
with underlying normal parameters $(0,1.25)$. All methods share
converged D1BP messages from the explicitly fused network.
`PatchContract` takes the ket and fuses physical legs locally. The
reference contracts the entire ket and computes its squared norm.
Each basis uses variant B with row-major singleton patches, $K=K_{\rm env}=256$
and $\alpha=0.8$. Values are relative RMSE in percent.

| Distribution | Seeds | BP basis | Parity | Gram | BP loops 8 |
| --- | --- | ---: | ---: | ---: | ---: |
| Uniform | 0–11 | 0.00278818 | 0.000801741 | 0.0000688844 | 0.0000471395 |
| Lognormal | 0–11 | 0.168778 | 0.0640010 | 0.0332382 | 0.136055 |
| Uniform | 100–111 | 0.00440822 | 0.000500371 | 0.0000683096 | 0.0000367537 |
| Lognormal | 100–111 | 0.206000 | 0.117300 | 0.0527449 | 0.0764828 |

**Replay.** Rechecked 616 A–D evaluations from the
[original benchmark](../../../examples/sparse_frontier/guided_bench.py)
on flat grids, PEPS norms, random cubes and Ising cubes. Across these
evaluations the maximum $|Z_{\rm package}/Z_{\rm example}-1|$ was
$8.22\times10^{-15}$. Counts of moved sites and trial proposals matched.
The 33 symmetric Ising runs used `tie_order` sorted by bond midpoint
with axes $(2,1,0)$, matching the packed-label driver. Default index
order changed some equal-score decisions, by up to 0.93% in the scalar
relative to that driver. Use the same priority for reproducible comparisons.

[Public tests](../../../tests/test_bp_frontier.py) cover singleton BP,
full capacity, signed cancellation, exponent handling, reuse, overlap,
mixed bond dimensions, actual PEPS and backend guards.
[Trial tests](../../../examples/sparse_frontier/test_guided.py) check
the package against the packed implementation and independently
contracted dense suffixes, including complex inputs. Complex accuracy
at finite $K$, asymptotic scaling and equal-runtime comparisons remain open.

## Dependency decisions

Reused the [same-session upstream audit](2026-12-23-guided-frontier.md#dependency-audit).
Measurements used Python 3.12.16, NumPy 2.5.5, Quimb 1.16.0, Autoray
0.11.0, Cotengra 0.8.4 and Symmray 0.5.0. Inspected `Tensor.modify`,
`TensorNetwork.copy` and `contract`, `array_contract_tree`, `one_norm_bp`
and `numpy.linalg.eigh`. The project environment lacks Cotengrust,
CMA-ES and KaHyPar. The checks also exercised the existing Cotengra
fallback. The secondary environment has Quimb 1.15.0, Autoray 0.8.4
and Cotengra 0.8.5.dev2.

- **Adopt** the existing D1BP solver, patch geometry, Cotengra order
  search, NumPy contractions and Hermitian eigensolver.
- **Prototype** opt-in BP coordinates, reverse ranking and order trials.
  Preserve the original nonnegative sweep and `FrontierOptimizer`.
- **Defer** accelerator and graded-array execution for BP Frontier,
  stochastic signed pruning and general binary-tree scheduling.
  No dependency changes or compatibility shims were needed.
