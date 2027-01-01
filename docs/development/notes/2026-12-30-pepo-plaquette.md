# Joint plaquette environments for PEPO compression

The [plaquette refinement](../../api/optimizers/pepo.md#plaquette-correction)
reduced weighted BP pair error for both caps and both times tested.
With adaptive protection the four-step pair error improved, while the
eight-step pair error increased. All four adaptive trace errors fell.

## A four-qubit example

The [closing-gate test](../../../tests/test_pepo_protected.py) uses a
product of four $+Y$ states, a one-site unitary and four adjacent
two-qubit unitaries. The last gate closes the square. At $\chi=4$,
$\alpha=0.4$ the adaptive split selects trace protection on this gate.
The best rank-one approximation to its joint trace matrix has relative
Frobenius error 0.47858 in the reduced coordinates.

| Quantity on the last gate | Product BP split | After two plaquette sweeps |
| --- | ---: | ---: |
| Relative weighted error on all four sites | 0.075858 | 0.049136 |
| Relative unnormalized pair defect | 0.132160 | 0.086682 |
| Physical trace change | 0.024601 | below $10^{-12}$ |
| Frozen product trace defect | below $10^{-12}$ | below $10^{-12}$ |

With strict pair protection at the same cap, both retained borders
consume all available freedom. The physical trace error remains
0.109445. Refinement keeps that split. Choosing the adaptive policy
explicitly allows a less restrictive initial split.

The [dense reference tests](../../../tests/test_pepo_plaquette.py)
apply the exact gate to the current operator and enumerate all Pauli
coefficients on 2×2 and 2×3 systems. They also check the unnormalized
partial trace and include complex gauges, reversed site order and
an exterior with independent branches.

## Refinement in the reduced space

Let $M$ be the weighted target scaled to unit Frobenius norm, $X$ the
current split in the same coordinates and $D=X-M$. The
[joint metric](../../api/optimizers/pepo.md#what-the-refinement-guarantees)
acts on the outer indices and leaves the physical ones unchanged.
At each half-sweep, vary $X$ by $UZV^\dagger$. Hold the right span of
$X$ fixed while changing the left factor, then reverse roles. Restrict
$U,V$ to satisfy the retained product borders

$$
{\color{blue}F_L}U=0,\qquad V^\dagger {\color{blue}F_R^T}=0 .
$$

Projected protection uses only the second condition. With $C$ the
selected joint readout (one or sixteen components), define the map
$J:Z\mapsto C(UZV^\dagger)$ and $Z_g=-U^\dagger G(D)V$. In vectorized
coordinates the first proposal is

$$
{\color{purple}z}=(I-J^+J)\operatorname{vec}(Z_g)
-J^+{\color{blue}C(D)} .
$$

The pseudoinverse uses singular values above
$\sqrt{\epsilon_{64}}\lVert C\rVert_F$ to avoid inverting numerical
noise when the product constraint already removes the same direction.
The second proposal omits the repair term. Weighted SVD uses the
unconstrained gradient. Along each descent direction the step starts
at the quadratic minimizer capped at one and can be halved. The solver
checks the rebalanced factors before accepting a step. A partial step
can leave nonzero joint residuals. This is a constrained local search,
with no guarantee of a global optimum.

## 4×4 Ising replay

Run the [example](../../../examples/pepo_protected_ising_4x4.py) from
the repository root with an activated environment. Omit
`--loop-correction plaquette` to reproduce the
[product BP control](2026-12-30-pepo-adaptive.md#reproduction).

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python examples/pepo_protected_ising_4x4.py --steps 4 --chi 8 \
    --alpha .4 --iterations 20 --bp-schedule local --protection adaptive \
    --loop-correction plaquette
```

The pair RMS compares the 24 trace-normalized nearest-neighbor densities
with exact statevector targets. Trace errors are measured independently
before normalization. The two BP entries in the example receive the
correction. SU controls are unchanged. All reported BP solves reached
$10^{-8}$ in the iteration budget.

| Method | $\chi$ | Steps | BP RMS | Plaquette RMS | BP trace error | Plaquette trace error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Weighted | 4 | 4 | 0.049473 | 0.041550 | 0.087630 | 0.059450 |
| Weighted | 4 | 8 | 0.119817 | 0.102995 | 0.081994 | 0.060570 |
| Weighted | 8 | 4 | 0.008304 | 0.007302 | 0.017619 | 0.008009 |
| Weighted | 8 | 8 | 0.058885 | 0.052522 | 0.156640 | 0.046777 |
| Adaptive | 4 | 4 | 0.050948 | 0.047645 | 0.089235 | 0.055172 |
| Adaptive | 4 | 8 | 0.133419 | 0.138258 | 0.100461 | 0.065738 |
| Adaptive | 8 | 4 | 0.008887 | 0.007593 | 0.014886 | 0.000883 |
| Adaptive | 8 | 8 | 0.057449 | 0.059240 | 0.089604 | 0.075580 |

At $\chi=8$ and eight steps, the 168 lossy splits all accepted at
least one refinement for each method. Weighted replay took 35.6 s
and adaptive replay 39.8 s, compared with earlier product BP timings
of 12.5 s and 13.4 s. These are single CPU timings without readout.
The largest estimated contraction peak was $2^{23.17}$ elements.
At $\chi=4$ and eight steps ordinary SU produced nonfinite data as
in the earlier comparison.

## Implementation and compatibility

The [CPU environments and upstream checks](2026-12-30-pepo-weighted.md#environment-and-compatibility)
apply here. Measurements used Quimb 1.16.0. Quimb 1.15.0 also passed
the focused tests. **Adopt** the existing Pepsy open-cluster builder
and Cotengra tree preflight, with the weighted spectator tensors and
undressed QR factors. The single layer uses the directed trace messages
on the same boundary. No compatibility shim was needed. **Defer**
larger overlapping clusters and matrix-free metric application.
