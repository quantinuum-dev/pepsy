# `pepsy.boundary.sweeps`

## Patch contractions

`PatchContract` accepts ordered tensor-id patches on a Quimb network. An
exact sweep absorbs each tensor at its first occurrence and keeps the
requested output indices open. Connection, cut geometry, and Cotengra
paths are reused when topology and dimensions match.

```python
from pepsy.boundary import PatchContract

runner = PatchContract(patches, boundary="exact", workers=2)
value = runner.contract(tn, output_inds=logical_inds)
batch = runner.contract_batch(networks, output_inds=logical_inds)
```

Pass `output_inds=()` for a scalar. `contract_batch` shares one exact schedule
across identical topologies and keeps a leading batch index in the kernels.
Fixed exact sweeps also work under Torch `vmap` over tensor values.
`workers` runs independent boundary marginals or BP regions concurrently.
Each sweep step consumes the preceding boundary.

`boundary="cmi"` contracts overlapping marginal groups on a nonnegative real
frontier. `boundary_groups={step: [(left, right), ...]}` supplies candidate
covers of that cut. All surviving output indices belong to both groups. The
largest cross-group conditional mutual information selects the cover. Each
score conditions on the shared indices, and the score uses pair marginals
across the two exclusive groups. `max_overlap_size` sets the overlap for
automatically generated covers. An explicit empty candidate list keeps the
joint boundary. Pass `boundary_support` to retain exact constraints on the
frontier while preserving the selected shared marginal. The result is an
approximation whose accuracy depends on the chosen covers.

`boundary="bp"` dispatches to `pepsy.bp.loop_cluster_expand` for a closed
scalar network. Pass `messages` to reuse an available BP state, or configure
the solve with `bp_options`. `PatchContract.from_connected_regions(tn, L)`
prepares every connected tensor support up to size `L` for that expansion.
The inclusion–exclusion geometry includes intersections of any order. Use
`pepsy.bp.linked_cluster_expand` for the separate connected-polymer
expansion of the log contraction. The patch size counts tensor sites. The
CMI overlap budget counts cut indices.

## Boundary MPS sweeps

Direct Quimb boundary modes accept `fit_compression_opts` to separate
intermediate oversampling from final truncation. The same policy passes
through boundary metrics and PEPS optimizers; see
[compression stages](compression.md).

`CompBdy(contraction_opt=None)` builds Pepsy's reusable Cotengra optimizer
with `build_optimizer` (the current name of `build_contraction`). Local
boundary FIT uses that same optimizer by default: `fit_contraction_opt=None`
inherits `contraction_opt`. Explicit overrides remain supported for either
policy, without an implicit `auto-hq` or `greedy` FIT fallback.

`CompBdy(..., fit_mode="dmrg2")` fits the complete boundary interval with
`FIT.run_gate(block_size=2)`, using two-site warm-up sweeps followed by
one-site refinement. The legacy `fit_mode="two-site"` remains fixed
two-site FIT. The direct modes `"direct"`, `"src"`, `"src-mps"`, `"zipup"`,
`"sdc"`, `"sdcr"`, and `"dm"` use Quimb boundary compression without FIT.
Quimb's supported `*-first` and `*-oversample` variants are accepted too;
`"src-mps"` is the readable alias for `"srcmps"`.

Direct modes derive their output length from the lattice axis perpendicular to
the sweep and replace each visited boundary outright. They do not initialize
or copy a variational MPS guess, and increasing the requested cap does not
globally pad reused boundaries before compression.

With `max_separation=1`, the boundary engine leaves one center slice for the
final contraction. A sweep axis of length one therefore performs no boundary
fits and contracts that sole slice directly.

The randomized `"sdcr"` split accepts only absolute or relative cutoff
interpretations. If the shared default resolves to cumulative `"rsum2"`,
`CompBdy` uses `"rel"` for that mode so the request remains valid.

Configure FIT modes with:

- `fit_max_bond`: required for rank growth beyond the current boundary bond;
  omission safely caps direct `CompBdy` use at the current bond.
- `fit_init_strategy="guess-direct"`, `"guess-src"`, or `"guess-sdc"`:
  initialize FIT from a disposable compression of the exact boundary target;
  `"direct"` is the default and `"auto"` is its compatibility alias.
- `fit_init_seed`: seed for the disposable SRC guess.
- `fit_sweep_sequence="RL"`: alternating sweep directions.
- `fit_cutoff` and `fit_cutoff_mode`: native SVD truncation policy;
  `"auto"` selects a dtype-aware cutoff and the standard `"rsum2"` mode.
- `fit_min_iter`, `fit_rtol`, and `fit_patience`: adaptive stopping policy.
- `fit_timing=True`: include elapsed and per-sweep/site timing records in each
  public `BoundaryFitDiagnostic`; add `fit_timing_sync_device=True` only when
  kernel-complete accelerator profiling is required.

`reuse-direct` and `reuse-src` reuse a fitted boundary only as a starting
guess, then fit the current target. Non-differentiable NumPy/Torch/CuPy
one-site/global FIT opens undersized warm bonds with zero padding and QR
canonicalization, preserving the represented starting state. Otherwise
one-site sweeps could remain trapped at a small earlier bond dimension.
A lowered cap, differentiable inputs or other backends use a fresh disposable
seed when needed. Two-site/block FIT grows locally and retains low-rank warm
starts. Native Symmray initialization keeps its existing capability/fallback
behavior. Diagnostics label padded starts `reuse-expanded`.

For the direct modes on a multilayer, non-flat target,
`fit_layer_mode="joint"` (default) compresses all tagged layers in a boundary
target together. Set `fit_layer_mode="sequential"` to compress layers one at a
time in the order specified by `layer_tags`; this supports explicitly tagged
targets such as `("BRA", "PEPO", "KET")`. FIT modes do not support sequential
layer compression. The separate `contract_flat` API is for one already-
flattened effective layer and requires the joint policy.

The implementation builds the fixed environment once per sweep and updates
the moving environment after each pair. Thus it does not turn a linear cached
boundary sweep into a full environment rebuild at every bond.

`CompBdy.fit_diagnostics` is reset by each public run/move call. Convergence
metadata is always cheap and available; detailed timers are opt-in.
