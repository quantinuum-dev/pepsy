# 2026-12-16 — DMT patching

Implemented an opt-in geometry planner for `DmtOptimizer`; the owning API is
the [DMT patching guide](../../api/optimizers/dmt.md#dmt-patching).

- Separate required connected ℓ-site supports from selected rectangular
  fitting patches. Map physical coordinates once; verify complete containment
  coverage before fitting. Respect connected-enumeration and term budgets.
- Reuse scalar patch losses and target contractions for MPS and density MPO
  inputs. Exact MPS gate batches now support layered scalar patch targets on
  this opt-in route. Existing unpatched target policy remains unchanged.
- Preserve trace/norm normalization inside the objective. Protected-SVD
  initialization uses the original small supports, not the enlarged fitting
  patches. Finite patch penalties still include additional correlations.
- Reports describe the configured cover. Startup fidelity-gated replay keeps
  its existing semantics; disabling it requests patch fitting immediately.
- Squeeze size-one indices only in **closed** contraction networks. A 64-site
  product-state check exposed NumPy's maximum-axis limit under greedy plans.
  Squeezing open replica windows breaks DMRG active-core axes and is excluded.

## Upstream audit

Installed: Quimb 1.15.0, Autoray 0.11.0, Cotengra 0.8.4, Cotengrust 0.2.1,
Symmray 0.5.1.dev5+g2105c828f. Inspected `make_overlap`, `gate_with_op_lazy`,
`TensorNetwork.squeeze`, and the existing region-selector signatures.

Reviewed the [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html),
[Autoray source](https://github.com/jcmgray/autoray),
[Cotengra documentation](https://cotengra.readthedocs.io/en/latest/) and
[changelog](https://cotengra.readthedocs.io/en/latest/changelog.html), and
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
and [source](https://github.com/jcmgray/symmray).
**Adopt:** installed public Quimb contractions and closed-network `squeeze`;
existing Pepsy cover selection and scalar replica losses. **Defer:** changes
to dependencies, contraction planners, and native symmetry capabilities.
No compatibility shim or dependency modification was required.

## Scoped evidence

Independent graph-subset coverage checks include mappings and periodic seams.
End-to-end dense references cover both representations, gate/MPO evolution,
and DMRG/Torch/JAX solvers. Torch directional gradients agree with finite
differences and candidate rescaling leaves normalized loss unchanged.
64-site MPS and density MPO product-state fits score 25 four-by-four patches
without materializing patch RDMs. These checks establish correctness, not a
speedup or positivity guarantee.

Open 8×8 geometry counts, with default snake mapping and deterministic greedy
selection:

| Required size | Shapes | Required supports | All patches | Greedy patches |
| --- | --- | ---: | ---: | ---: |
| 3 | 3×3 | 292 | 36 | 27 |
| 4 | 4×4 | 801 | 25 | 19 |
| 4 | 3×4, 4×3 | 801 | 60 | 34 |

Greedy counts are measured cover sizes, not proofs of minimality. Larger
patches change correlation weights; compare original-support errors and
runtime on matched targets before claiming a simulation improvement.

Validation: 43 new cases passed (41 end-to-end/geometry cases and two
directional-gradient checks); 391 related domain/API checks passed with
11 optional skips; default smoke had 114 passes. The full-suite attempt
passed 1251 tests with 83 skips before stopping after independent reproduction
of the existing missing-`gen_block_environments` Quimb blocker. See the
[session handoff](../../../history/2026-12-16-dmt-patching.md).

The [second review](../../../history/2026-12-16-dmt-patching-review.md) fixed
direct MPS `fit_step(state)` compression without evolution by using the
input as its scalar replica target. Expanded checks cover sizes one through
four, direct state fits, mapped adjoints, changing targets and operator
penalties. The review selection passed 242 tests with 11 skips, including
all 57 patching cases. Layout rebuilding after rank changes and subsequent
reuse were checked separately from target-value freshness.
