# Connected-region DMT: paper check, API and timing

The protected-SVD path matches the paper's connected-correlation construction;
the new square-lattice API enumerates every connected region of a chosen site
count. Optimized splits now reuse work within each immutable canonical cut.

## Mathematical scope

[White et al., Section III](https://arxiv.org/pdf/1707.01506#page=5) protects
the trace and the two cut-extended half-chain marginals. In its trace-aligned
basis, equations (23)–(25) remove the disconnected contribution, truncate the
free connected block, and restore the contribution. Appendix B bounds the
output bond rank by the retained free rank plus eight for generic qubit
boundaries. Pepsy's `variant="density", truncation="protected-svd"` uses
this rule with actual protected ranks rather than assuming four per side.

At one canonical MPO cut, write the target as `M`, the embedded compressed
matrix as `A`, and its defect as `D=A-M`. The generalized region construction
retains both trace directions and enough region-product endpoints to enforce

$$
{\color{blue}F_LD=0},\qquad
{\color{blue}DF_R^T=0}.
$$

The right contraction uses a transpose because partial trace is linear. For
each requested region and product operator on it, one selected endpoint is
protected. Its expectation therefore has zero defect. A complete product
basis gives equality of the entire reduced operator. Applying this argument
at every cut preserves each requested RDM through a compression sweep.

For a physical square graph `G=(V,E)`, the new inventory is

$$
{\color{blue}\mathcal C_\ell}
=\{R\subseteq V:|R|=\ell,\ G[R]\text{ connected}\},\qquad
\operatorname{Tr}_{V\setminus R}
({\color{purple}\rho_{\rm out}}-\rho_{\rm target})=0
\quad(R\in\mathcal C_\ell).
$$

Physical connectivity uses nearest-neighbor grid edges, including seam edges
when periodic. MPO index distance does not define connectivity. All connected
smaller regions can be extended to an ℓ-site region on this connected graph,
so their RDMs follow by partial trace. Separate overlapping parents do not
protect an arbitrary larger union. Plaquettes alone omit straight triples.

The guarantee concerns each compression's current target, including its
preceding gate. It does not certify the exact long-time trajectory. Global
positivity is not imposed. Canonical MPO cuts do not establish an analogous
isometric cut for a loopy PEPO.

`protected-svd` minimizes its free-residual SVD objective with conservative
budget `chi-p-q`. `optimized` imposes the same protected border while trying
rank-sharing Schur completion and optional guarded alternating updates. Its
resolved, zero-cutoff one-cut optimum is distinct from a global MPO optimum.
`DmtOptimizer` fits RDMs through a weighted or bounded nonlinear loss; those
fits have the guarantees of their selected weights/bounds, rather than the
paper split's exact linear constraints.

## API

```python
regions = square_lattice_dmt_regions(
    lx, ly, mapper=mapper, kind="connected", region_size=ell,
)
```

Use this inventory as `regions=` for ordinary/Pauli compression or as
`patches=` for `DmtOptimizer`. After installing a layout on `MpoOptimizer`,
use its `dmt_lattice_regions(mapper, kind="connected", region_size=ell)`
method to obtain storage positions. Enumeration reuses `ClusterPlan`'s
geometry cache. Its `max_clusters` budget includes intermediate subsets;
exhaustion raises without omitting regions. The unique whole-lattice region
is returned without enumerating proper subsets.

For replay, select the numerical method explicitly:

```python
rho = opt.run(
    dmt_regions=regions, dmt_truncation="optimized",
    dmt_max_refinement_sweeps=0, dmt_region_selection="min_cover",
)
```

Change only `dmt_truncation` to `"protected-svd"` for the paper rule. A
positive alternating-refinement budget is an optional accuracy/cost choice.
The requested inventory and cap remain explicit; no protected data is
dropped to make an insufficient cap appear feasible.

## Measured kernel changes

Classification: **adopt exact work reuse**. The optimized paper seed reuses
the strict protected bases already computed on the same SVD support. Candidate
checks reuse fixed target projections and guard scales only inside that cut.
No cutoff, numerical tolerance, rank decision or acceptance check is removed.
Protected-SVD timing is essentially unchanged.

Matched complex128 CPU compression uses the positive product-mixture fixture
from [the benchmark](../../../examples/mpo_dmt_benchmark.py), `cutoff=0`,
`min_cover`, no alternating sweeps, and `check_regions=False` in the timed
calls. Five repetitions after warm-up alternate old/new order. Every requested
RDM is independently checked outside timing. The baseline functions were
saved before this task's kernel changes, retaining the earlier review fixes.

| Geometry / regions | Input rank / cap | Method | Before (s) | After (s) | Relative global HS error |
| --- | --- | --- | ---: | ---: | ---: |
| 6×6 / 25 plaquettes | 136 / 96 | protected-svd | 0.9581 | 0.9513 | 0.765923 |
| 6×6 / 25 plaquettes | 136 / 96 | optimized | 1.2656 | 1.1986 | 0.528700 |
| 4×4 / all 52 connected triples | 96 / 64 | protected-svd | 0.1739 | 0.1703 | 0.183290 |
| 4×4 / all 52 connected triples | 96 / 64 | optimized | 0.2107 | 0.2041 | 0.129800 |
| 3×3 / all 36 connected four-site regions | 160 / 128 | protected-svd | 0.1306 | 0.1310 | 0.006326 |
| 3×3 / all 36 connected four-site regions | 160 / 128 | optimized | 0.1631 | 0.1591 | 0.002248 |

Optimized end-to-end reductions are 2.5–5.3% in these cases. Old/new core
arrays are identical in all six comparisons; maximum independently measured
RDM error is below `1.1e-14`. Baseline profiling identifies QR and SVD as the
main cost, so these measurements do not establish a large general speedup.
The errors compare different algorithms with the same region contract and
cap, not identical approximation families or guaranteed trajectory accuracy.
Raw measurements: `/tmp/pepsy_connected_compare_isolated.log`.

For the same 6×6 physical input and plaquettes, a separate matched storage
comparison used three alternating repetitions after warm-up:

| Method | Ordinary complex128 MPO (s) | Real float64 Pauli cores (s) | Relative physical HS error |
| --- | ---: | ---: | ---: |
| protected-svd | 0.9553 | 0.3476 | 0.765923 |
| optimized | 1.1984 | 0.4444 | 0.528700 |

This is approximately 2.7× lower compression time for inputs already stored
in real Pauli cores on this CPU. Both representations match all requested
RDMs to below `1.1e-14`. Construction and basis conversion are outside timing;
the macOS exact real-QR workaround is active. Converted readout MPOs are
recanonicalized before using a last-core physical-norm diagnostic, since
raw Pauli basis vectors have Hilbert–Schmidt norm `sqrt(2)`. The physical
global errors then agree to displayed precision. These storage timings
are separate from the kernel speedup and do not establish a conversion-free
speedup for arbitrary complex virtual gauges or other backends.
Raw measurements: `/tmp/pepsy_connected_real_storage_final.log`.

The maintained benchmark accepts `--region-kind connected --region-size`,
`--dmt-truncation`, `--dmt-max-refinement-sweeps`, and `--region-selection`.
For example:

```bash
python examples/mpo_dmt_benchmark.py --square 4 --chis 64 --initial-rank 96 \
  --operation compress --methods dmt --region-kind connected --region-size 3 \
  --dmt-truncation optimized --dmt-max-refinement-sweeps 0 \
  --region-selection min_cover --cutoff 0 --repeats 3
```

The four-gate 3×3 replay with all 22 connected triples, `protected-svd`,
cap 40 and input rank 64 measured peak per-step RDM error below `2e-15`.
Its final error against the completely untruncated trajectory is `8.22e-4`;
per-step preservation and accumulated physical error are separate quantities.

## Environment and checks

Versions: Quimb 1.15.0, Autoray 0.11.0, Cotengra 0.8.4,
Symmray 0.5.1.dev5+g2105c828f, NumPy 2.5.2, Torch 2.9.1, JAX 0.8.2.
Timing runs set BLAS/OMP/Accelerate thread counts to one. Installed
`array_split`, `ClusterPlan`, `ClusterLattice.square` and connected-shape
signatures were inspected. The upstream Quimb changelog, Autoray repository,
Cotengra docs/changelog and Symmray array docs/repository were checked;
no upstream numerical algorithm was substituted.

Exhaustive subset/reachability oracles check every size on 3×3, 2×2 and 1×4
graphs with open/periodic boundaries, two mappings and reversed storage.
Lossy compression checks both truncation methods and both storage bases for
all connected triples and four-site regions. Replay independently constructs
each dense post-gate target, including a routed physical neighbor. A density
optimizer seed shares the inventory and is checked by explicit RDM differences.
See the [handoff](../../../history/2026-12-14-dmt-connected-regions.md) for
final suite results and remaining limits.
