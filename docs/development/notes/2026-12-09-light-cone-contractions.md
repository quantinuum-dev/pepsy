# Light-cone path search and cost reporting

`CircuitLightCone` and `IsingLightCone` build the expression and cost report
from the same Cotengra tree. The default explores 256 accelerated random-greedy
paths and reconfigures the best tree by work and tensor size. The path with the
lowest `combo-64` score is persisted for the next process. FLOPs use the
working-dtype convention in `ContractionTree.total_flops`. Peak live tensor
sizes use `ContractionTree.peak_size` and the working dtype's storage width.
[Light-cone API](../../api/fitting/local.md#fit-exact-circuit-rdms-directly)

## Upstream compatibility

The environment used Quimb 1.15.0, Autoray 0.8.4, Cotengra 0.8.4, Cotengrust
0.2.1, and Symmray 0.5.1.dev5+g2105c828f. Adopt Cotengra's public
`array_contract_tree`, `ReusableRandomGreedyOptimizer` and
`update_from_tree` APIs to preserve the chosen tree across processes.
Preserve Quimb ket/bra assembly and Autoray backend dispatch. The light
cones continue to accept dense arrays.
[Cotengra search](https://cotengra.readthedocs.io/en/latest/basics.html) ·
[Cotengra changelog](https://cotengra.readthedocs.io/en/latest/changelog.html) ·
[Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html) ·
[Autoray](https://github.com/jcmgray/autoray) ·
[Symmray](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)

## Periodic 4×4 check

At $\Delta t|J|=0.25$, 40 steps of the three notebook weight pairs
$(1,1)$, $(1,16)$, and $(0.25,16)$ used an MPS cap of 16, reference cap of 32,
and an eight-iteration L-BFGS-B budget. All 120 fits reduced the weighted loss.
Independent dense checks at steps 1, 2, 20, and 40 found a maximum RDM
difference of $2.0\times10^{-15}$.

The cached bond-16 trajectory trees took an estimated 15.49 GFLOPs per
280-patch readout and peaked at 6.13 MiB of live tensors.
The median warmed wall time was 4.82 s per fit, compared with 1.09 s for
the archived MPO sweep. A separate exact rotation-absorption probe reduced
the 280-patch CPU readout from 2.96 s to 1.74 s with a maximum RDM difference
of $5.0\times10^{-16}$ against dense partial traces.

With the new default planner on a bond-16 state from the same quench, the
280-patch cost estimate was 15.46 GFLOPs with 4.05 MiB peak live tensors.
An empty-cache evaluation took 63.88 s. A fresh instance loading the same
disk cache returned the same cost report and RDMs in 5.00 s.

## Diagonal Ising review

For an MPS input, rotate each core once before forming the separate ket and
bra layers. A crossing bond contributes a three-index phase because the
traced site's ket and bra labels coincide. This keeps the physical dimension
two on the traced site and removes the two dense gate tensors from that bond.
The phases of internal bonds multiply the patch RDM elementwise, followed
by the outgoing onsite rotation. Cotengra searches the resulting hypergraph
and caches the path by indexed topology and bond dimensions. Report the
FLOPs and peak live tensor bytes from the same tree used for execution.
[Cotengra contraction guide](https://cotengra.readthedocs.io/en/latest/contraction.html)

The 8×8 product-state check exposed a NumPy einsum axis limit when a greedy
path collected redundant size-one virtual axes. Remove singleton internal
axes from the operands and tree specification before contraction. The
remaining axes preserve the patch ordering and the exact contraction.

### Periodic lattice scaling

Use folded-ring site ordering, complex128, a normalized random MPS with
$\chi=16$, $x_{\rm angle}=0.25$, and $zz_{\rm angle}=-0.25$. Each case includes
all connected patches of exactly $\ell$ sites and one norm contraction.
Both representations use the same 256-trial Cotengra search with subtree
refinement. The explicit-gate columns describe full-cover tree estimates.
The diagonal path evaluates the full cover.

| Lattice | $\ell$ | Patches | $\log_{10}$ FLOPs, explicit → diagonal | $\log_2$ peak bytes, explicit → diagonal |
| --- | --- | --- | --- | --- |
| 6×6 | 3 | 216 | 10.217 → 9.371 | 25.003 → 20.843 |
| 6×6 | 4 | 684 | 11.385 → 10.226 | 26.588 → 22.322 |
| 8×8 | 3 | 384 | 10.685 → 9.833 | 25.170 → 20.843 |
| 8×8 | 4 | 1,216 | 11.902 → 10.692 | 29.044 → 23.088 |

All 2,500 diagonal readouts had unit trace and nonnegative eigenvalues.
Sampled entangled-state RDMs agreed with the explicit-gate path within
$1.7\times10^{-16}$. Sampled product-state RDMs agreed with independent
dense causal-cone evolution within $5.6\times10^{-16}$. Across both lattices,
4,400 partial traces of four-site RDMs matched the corresponding three-site
RDMs within $2.3\times10^{-16}$.
