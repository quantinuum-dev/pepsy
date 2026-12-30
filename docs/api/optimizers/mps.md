# `pepsy.optimizers.mps.optimizer`

Use `MpsOptimizer` to replay gate streams on an MPS. Jump to
[imports](#imports-and-ownership), [replay options](#replay-options),
[Torch SVD policy](#torch-svd-policy), or
[permutation replay](#lazy-permutation-swap-and-split).

Use [DmtOptimizer](dmt.md) to replay a gate stream or compress a higher-order
MPO step with patch density and observable penalties.
Use [`build_mps_reference`](../fitting/local.md#independent-local-rdms-and-global-mps-reference)
from `pepsy.optimizers.mps` to replay gates or an MPO at a separately chosen
reference bond cap for a local-RDM fit.

## Imports and ownership

Import the optimizer from `pepsy.optimizers` and specialized layout helpers
from `pepsy.optimizers.mps`:

```python
from pepsy.optimizers import MpsOptimizer
from pepsy.optimizers.mps import MpsGateStreamLayoutFinder, MpsGateStreamSchedule
```

The MPS package loads each component when requested. Listing its exports with
`dir()` loads no numerical implementation. Importing layout helpers does not
initialize replay, Gibbs preparation, or MPO optimization; the layout helpers
still use their own numerical dependencies. `GibbsMps` remains available from
`pepsy.optimizers` and `pepsy.optimizers.mps`.

Standalone `guess` and `svd_guess` helpers can be imported from
`pepsy.optimizers.mps` without initializing the replay optimizer. Their owner
is `pepsy.optimizers.mps.compression`; the previous imports from
`pepsy.optimizers.mps.optimizer` remain compatible. Replay methods, defaults,
and canonical-state bookkeeping are unchanged by this module separation.

Layout installation, scheduling, and logical readout remain methods of
`MpsOptimizer`. Their execution helpers live in a private module; callers and
subclasses continue to use the same methods and layout-finder hooks.

## Replay options

Start with the defaults and add options for the part of replay you need:

| Purpose | Main controls | Lifetime |
| --- | --- | --- |
| State and bond cap | Constructor `p`, `gates`, `chi`; `set_p`, `set_gates` | Optimizer state and queued stream |
| Compression algorithm | `mode`, `submpo_method`, `compression_opts`, `compression_seed` | `run(mode=...)` changes the retained mode; other listed run controls apply to that call |
| Accuracy | `cutoff`, `cutoff_mode` | That replay; independent of the bond cap |
| Variational FIT | `n_iter`, `fit_single_pair_n_iter`, `fit_rtol`, `fit_patience`, `fit_init_strategy` | That replay; select a DMRG mode first |
| Layout | `apply_layout(...)`, `logical_order`, `to_dense()` | Persistent physical ordering and logical readout |
| Diagnostics | `finite_check`, `timing`, `fit_overlap_diagnostics` | Opt-in work for that replay |
| Shot ensemble | `shots`, `seed`, `strategy`, `run_kwargs`, `retain` | Child trajectories; see the [noise guide](noise.md) |

An ordinary `run()` mutates the optimizer's current state. Calling it again
replays the queued gates again. Shot execution uses child states; explicit
`run_kwargs` overrides the numerical settings inherited by those children.
Use the documented `fit_*` names in new code rather than legacy `mix_fit_*`
spellings. `finite_check=False` and `timing=False` keep extra diagnostics off.

Quimb replay accepts `run(compression_opts=...)` for independently controlled
intermediate and final compression. See [compression stages](../boundary/compression.md)
for supported options, capability checks, and final bond-limit semantics.

`MpsOptimizer` defaults to `mode="direct"`: Quimb's direct compression to
the requested `chi`. Prefer this algorithm name in new code. `mode="mpo"`
remains a silent compatibility alias for the same path; an MPO is an operator
representation, not a distinct replay algorithm.

```python
opt = MpsOptimizer(state, gates, chi=64)  # mode="direct"
opt.run()
```

Use `complex128` as the standard initialization dtype. Pepsy's
`pepsy.tensors.ps_to_mps(...)` already defaults to it. `MpsOptimizer` inherits
the supplied state's dtype and device, so explicitly created `complex64`
states remain complex64.

`MpsOptimizer.supported_modes()` returns the accepted names and compatibility
aliases from the installed implementation. Keep `dmrg2`/`dmrg3` intact when
forwarding a selection: their schedules differ from `dmrg`. The mode list
describes dispatch names; backend, gate-event and derivative support must be
checked separately.

DMRG sub-MPO replay fits the interval from the first to the last support site,
including gaps. Supports may contain more than two sites; the exact layered
target remains separate from the disposable compression guess.

`run()` defaults to `cutoff="auto"`, resolved from the live state precision:

| State dtype | Automatic cutoff |
| --- | ---: |
| `complex128` (or `float64`) | `1e-12` |
| `complex64` (or `float32`) | `1e-6` |

An explicit numeric cutoff overrides this policy. The same resolution applies
to trajectory replay; the bond cap `chi` remains independent of the cutoff.

The previous constructor default was `"dmrg"`. Specify `mode="dmrg"` (or a
named `dmrg2`/`dmrg3` schedule) to retain variational FIT replay.

For a normalized base-2 entropy diagnostic, use the middle MPS bond by
default or pass an explicit bipartition index:

```python
entropy = opt.entropy()       # sites 0 .. L // 2 - 1 versus the rest
entropy = opt.entanglement_entropy(cut=8)
```

Both names canonicalize an owned private copy and keep the SVD and entropy
reduction on the MPS backend. The live state, exponent, and canonical-center
metadata are preserved.

For correlation lengths of repeating unit cells or local MPS tensor windows,
see the [MPS transfer diagnostics](../tensors/observables.md).
These measurements live in `pepsy.tensors` and do not change optimizer state.
For example, `mps_correlation_length(opt.p, i)` left-canonicalizes a private
copy and estimates the bulk correlation length at site `i`.
`mps_transfer_spectrum(opt.p, i, canonicalize="right", k=6)` uses the opposite
canonical direction and returns several mode lengths. These estimates assume
approximately repeating bulk tensors; the optimizer state is preserved.

For finite-temperature preparation from Hamiltonian terms, see the dedicated
[`GibbsMps` guide](gibbs_mps.md). It uses an interleaved physical/ancilla MPS
and delegates non-unitary gate replay to this optimizer.

## Torch SVD policy

For JAX direct replay under `jit`, use `cutoff=0` and a fixed `chi`, and pass
the packed MPS arrays as runtime arguments. `register_jax_linalg(stabilized=True,
qr_rank_policy="adaptive")` installs truncation-safe SVD and adaptive QR
derivatives. The default QR policy remains native. Adaptive JAX QR uses native
VJPs at every nonzero primal pivot, including pivots below the regularization
scale. Only exactly zero pivots select its relative-regularized extension.
Selecting from primal factors keeps the pullback linear and transposable;
small nonzero pivots must retain cancellations in composed replay gradients.
At zero pivots the extension retains the direct `Q dR` contribution and
regularizes only the remaining solve.
Adaptive Torch QR preserves finite native VJPs and extends singular charts;
it does not remove singular-value degeneracies or rank-crossing limitations.
`reset_linalg_registrations("jax")` restores both native registrations.

Dense Torch/JAX `direct`, `dm` and `zipup` replay with zero cutoff uses a fixed exact operator
bond for two-site gates, then performs the requested Quimb state compression.
It avoids a separate value-dependent operator-SVD rank choice. Canonicalization
establishes the center with a full sweep instead of inspecting backend tensor
values in Python. JAX runtime zero-norm errors remain checked through a callback.
NumPy `direct` replay with `cutoff=0` also keeps the two-site gate exact:
Quimb's independent default gate-MPO factorization cutoff is bypassed before
applying the requested state bond cap. NumPy unitary norm tracking does not
require an Autoray stop-gradient registration.
Gaugy's prepared global MPSEngine evaluator configures these policies itself.

Adaptive Torch QR also supports FX capture of its first-order VJP with
fixed-shape masks instead of value-dependent Python branches. Captured MPS
zero-norm validation uses a runtime tensor assertion. This permits downstream
capture of a complete forward/VJP program while preserving Pepsy's linalg
policy; forward-only FX tracing alone does not preserve a custom backward.
The fixed-rank derivative remains a local approximation at singular charts.

Torch/Autoray SVD dispatch is process-global, so configure it once at
application startup or use a scoped policy for an experiment:

```python
import pepsy

svd_policy = pepsy.TorchLinalgConfig(
    mode="complex",
    stabilized=False,       # native Torch forward and backward
    svd_driver="gesvd",    # CUDA: Pepsy's exact fast default
    cpu_svd="torch",       # CPU: Torch's native LAPACK path
    svd_fallback="auto",   # no fallback for native mode
)
svd_policy.register()
print(svd_policy.describe())
```

`svd_driver` applies only to CUDA and accepts `"auto"`, `"gesvdj"`,
`"gesvda"`, or `"gesvd"`. Pepsy defaults to the exact `"gesvd"` route;
`"auto"` and `"gesvdj"` remain explicit alternatives. `gesvda` is approximate and requires
`allow_approximate=True`. `cpu_svd` accepts `"torch"`, `"scipy_gesdd"`, or
`"scipy_gesvd"`; the SciPy choices are intended for explicit forward-only
CPU experiments when `stabilized=False`, or for stabilized autodiff when
`stabilized=True`. `svd_fallback="auto"` means no fallback for native mode
and SciPy `gesvd` for stabilized mode.

`cpu_qr="scipy_pivoted"` is an explicit forward-only CPU factorization
alternative for 2D float32/64 and complex64/128 matrices. It keeps Torch
storage and returns exact paired factors with the column permutation absorbed
into R: Q is isometric, but R is generally **not triangular**. Use it for
paired tensor factorizations, not triangular linear solves. Gradient-bearing
inputs are rejected even with `stabilized=True`; use `cpu_qr="torch"` for
autodiff. CUDA keeps the configured Torch QR route. The default is `"torch"`.
Set `quimb_split_drivers=True` when Quimb's raw QR/SVD paths must use this
same policy. See the [DMT CPU evidence](../../development/notes/2026-11-20-dmt-torch-interval.md)
for the platform-specific motivation and measured limits.

The non-approximate choices are CUDA `gesvdj` and `gesvd`, plus CPU Torch,
SciPy `gesdd`, and SciPy `gesvd`. For `complex64`, benchmark CUDA
`gesvdj` against the default `gesvd` route on your hardware; on CPU,
benchmark `scipy_gesdd` against the native Torch path. The approximate CUDA `gesvda`
driver is never selected unless `allow_approximate=True` is passed, and the
policy exposes this decision as `policy.exact` and `policy.approximate`.

For example, an exact complex64-oriented CPU experiment is:

```python
pepsy.TorchLinalgConfig(
    mode="complex",
    stabilized=False,
    cpu_svd="scipy_gesdd",
).register()
```

On CUDA, select the exact Jacobi driver explicitly with
`svd_driver="gesvdj"` when it is faster on your hardware. These settings do
not change the tensor dtype; they change only the underlying SVD implementation.

For ordinary MPS simulation, native mode is the recommended default. The
regularized mode exists for finite SVD gradients and difficult autodiff
inputs, not as a faster forward SVD. A temporary policy restores the previous
one when the block exits:

```python
with pepsy.TorchLinalgConfig(
    stabilized=True,
    svd_fallback="scipy_gesvd",
).activated():
    run_differentiable_workflow()
```

Use `pepsy.get_torch_linalg_config()` to inspect the last Pepsy-installed
policy. `pepsy.reset_linalg_registrations(backend="torch")` restores native
Torch and Quimb split registrations.

`MpsOptimizer` consumes canonical bundled gate streams of the form
`[(gate, where), ...]`. It also accepts stabilizer-style symbolic entries
`("H", site)`, `("CNOT", control, target)`, and
`("rzz", angle, site_a, site_b)`, along with the matching one- and two-qubit
rotation forms. A numeric suffix embeds the angle in the name, as in
`("rx-0.41", site)` or `("rzz-0.23", site_a, site_b)`. Include a leading
minus sign in the suffix for negative angles, as in `("rx--0.41", site)`.
Uppercase gate names work too.

You can pass a single bundled gate such as `(("rx", angle), site)` or
`(("rzz", angle), (site_a, site_b))` directly or in a sequence. For one
site, `site`, `(site,)` and `[site]` are equivalent. Each descriptor needs
its targets, so a bare `("rx", angle)` or `("rzz", angle)` raises an error.

For a Pauli string, `("rot", angle, "XY", (3, 0))` applies the rotation
$\exp(-i\,\mathrm{angle}\,X_3 Y_0 / 2)$. The first letter acts on the first
supplied site. A Torch angle retains its gradient on a Torch state.

The optimizer infers a converter from the initial MPS and converts generated
matrices before checking the stream backend. Pass `to_backend=...` to supply
your own converter.

```python
import torch

backend = pepsy.backend_torch(dtype=torch.complex128, device="cuda")
state.apply_to_arrays(backend)
opt = pepsy.MpsOptimizer(
    state,
    [("H", 0), ("rzz", 0.19, 0, 1)],
    chi=64,
    mode="dmrg3",
    to_backend=backend,
)
```

For CuPy, the corresponding converter is
`pepsy.backends.backend_cupy(device=0, dtype="complex128")`.
Select complex64 explicitly when its accuracy and performance fit the workload;
`cutoff="auto"` then uses `1e-6` instead of `1e-12`.

Optional logical-qubit roles can travel with the stream without changing gate
semantics. Supply a site-to-role mapping (or one role per site), then request a
role-grouped candidate when useful:

```python
roles = {0: "data", 1: "data", 2: "ancilla", 3: "ancilla"}
opt = pepsy.MpsOptimizer(state, [("rzz-0.23", 0, 2)], chi=16,
                         qubit_roles=roles)
plan = opt.current_gate_stream_layout(
    objective="replay", role_order=("data", "ancilla"), replay_candidates=4,
)
opt.gate_stream_info()["qubit_roles"]
```

For code-agnostic QEC streams, coordinates can be supplied independently of
the code representation. They become layout candidates, not just plotting
metadata:

```python
coords = {
    0: (0, 0), 1: (1, 0),       # data
    2: (0, 1), 3: (1, 1),       # ancillas
}
plan = opt.current_gate_stream_layout(
    site_coords=coords,
    objective="smart",
    replay_candidates=4,
    replay_steps=128,
)
```

The finder also accepts raw measurement/reset events in the class-level
layout API. When coordinates are absent, it constructs deterministic
pseudo-coordinates from the interaction graph and records them as inferred
geometry; these are search aids, not claims about CSS-code coordinates. The
quality search automatically adds coordinate, lifetime, role-interleaved, and
graph-embedding candidates when the relevant information is available.
`objective="smart"` is the state-aware alias for the bounded replay pilot: it
applies each candidate to a private copy of the initial MPS, replays the
stream, and selects by the observed transient bond profile. The source
optimizer and its initial state remain unchanged.

When both `data` and `ancilla` roles are present, the quality search adds
role-grouped, role-interleaved, and lifetime candidates automatically.
`role_order` overrides the default data-first preference; use
`order="role-grouped"` when the explicit role-grouped candidate should be
selected. Connectivity and the selected objective still decide the winner
unless that explicit order is requested. The
`lifetime` candidate uses event timing, measure/reset boundaries, interaction
degree, and role labels as soft hints, while `role_interleaved` keeps inferred
ancillas near their strongest data neighborhoods. The plan and compiled
schedule retain `qubit_roles`, `site_coords`, and role evidence, and the plan
exposes `site_usage` with per-site use windows and reusable lifetime intervals.
Direct cap events are supported as explicit lifetime barriers; conditional caps
remain a state-dependent branching choice.

Numeric matrix gates and sub-MPO payloads retain the explicit-preparation
contract described below. The same ordered one- and two-qubit gate list
also drives [Pauli DMT](pauli_dmt.md#replay-a-gate-stream) and
[ordinary MPO DMT](mpo.md#dmt-gate-stream-replay) for conjugation.
Bare Quimb compression names such as `mode="src"`,
`mode="zipup"`, and `mode="direct"` are accepted; they normalize internally
to `quimb-<method>`. The qualified `mode="quimb-<method>"` forms, direct alias
`mode="quimb"`, and legacy `mode="mpo-<method>"` / `mode="mpo"` spellings
remain supported. The bare name `fit` remains the DMRG alias, so Quimb's
`fit` compression method is selected as `mode="quimb-fit"`. Quimb's newer
successive deterministic compressors are available explicitly as
`mode="quimb-sdc"`, `mode="quimb-sdc-oversample"`, `mode="quimb-sdcr"`, and
`mode="quimb-sdcr-oversample"` when the installed Quimb build provides them.
The `sdcr` pair uses randomized SVDs for its successive environments. These
modes are opt-in and do not change existing defaults.

## Start from an ordered MPS

Use `MpsOptimizer.from_ordered_mps(p, site_order, chi=64, gates=gates)`
when the tensors in `p` already follow a physical permutation.
For example, `site_order=[2, 0, 1]` puts logical site 2 at chain position 0.
The constructor installs this layout without moving tensors or truncating
bonds. Subsequent gates, `to_dense()` and sample remapping use logical
indices. Choose a fixed MPS mode such as `"svd"` or `"direct"`.
Exact and lazy permutation modes cannot install a persistent layout.
For an evolved [blocked state](blocked_mps.md#continue-as-a-qubit-mps),
`sim.to_mps_optimizer()` handles the basis change and permutation.

## Lazy permutation swap-and-split

`mode="perm"` mirrors Quimb's `gate_with_auto_swap(..., swap_back=False)`:
each non-local two-site gate is routed to an adjacent physical pair, applied
and locally SVD-compressed, and the resulting physical ordering is retained.
The physical-position-to-logical-site ordering is exposed consistently through
both `opt.qubits` (Quimb's name) and `opt.logical_order` (Pepsy's readout and
layout name).

```python
opt = pepsy.MpsOptimizer(state, gates, chi=64, mode="perm")
opt.run()
```

This is a single compression path, not a routing option that composes with
DMRG, SRC, or another Quimb compressor. The mapping views are updated only
after a successful gate. `mode="swap"` uses the same swap-and-split operation
but restores the ordering after each gate. The `perm` path currently accepts
ordinary gate events; use a normal compression mode for explicit sub-MPO stream
events.

For a compression-aware static layout, use a fixed compression mode with the
layout pilot:

```python
opt = pepsy.MpsOptimizer(state, gates, chi=64, mode="dmrg2")
plan = opt.select_layout_for_compression(run_kwargs={"n_iter": 8})
opt.apply_layout(plan, layout_report=False)
opt.run(n_iter=8)
```

Persistent layouts and `mode="perm"` are mutually exclusive: a layout is a
fixed physical order, while permutation mode changes the order after each
non-local gate.

These events represent already-factorized nonlocal operators:

```python
event = ("submpo", mpo, where)
# or
event = {"kind": "submpo", "mpo": mpo, "where": where}
```

`where` is a non-empty tuple/list of unique 1D MPS sites. The convenience
helper `MpsOptimizer.submpo_event(mpo, where)` builds the tuple form. In the
Quimb compression family these events are applied with `gate_with_submpo_` and
compressed to `chi`. DMRG also accepts multi-site sub-MPO events: it
canonicalizes the active region, aligns the MPO site tags, and keeps the
operator as a layered FIT target while using the DMRG SRC warm-up guess.
`svd`, `swap`, `perm`, and the exact modes reject sub-MPO stream events.
`mix` retains its gate-oriented unitary path.

Modes that use canonical MPS metadata require an open-boundary MPS. A cyclic
MPS has a nontrivial loop environment, so no single tensor norm can equal its
global norm under the open-chain mixed-canonical identity. Such inputs are
rejected before optimizer state is mutated. The `exact` modes do not consume
canonical metadata and can first contract a cyclic input; switching its
contracted result back to an MPS mode rebuilds an open MPS.

### Batched exact replay

Use `mode="exact-batch"` for opt-in gate fusion on a fully contracted state.
`mode="batch-exact"` is an equivalent spelling; both construction and
`set_mode("batch-exact")` normalize to `exact-batch`:

```python
from pepsy.optimizers import MpsOptimizer

optimizer = MpsOptimizer(state, gates, chi=256, mode="exact-batch")
optimizer.run()
vector = optimizer.to_dense()  # physical/logical site order, not storage order
```

This remains dense statevector evolution, not MPS truncation: `chi` and
`cutoff` do not truncate ordinary gate replay. It automatically includes
single-qubit gates in consecutive dense blocks with at most four qubits, and
combines consecutive diagonal gates into broadcast factors with at most twelve
qubits. A diagonal factor has at most 4096 entries, not a full-system diagonal
matrix. On large NumPy or CuPy qubit states, long diagonal runs can compact
repeated ZZ edges (including reversed endpoints) and diagonal one-qubit gates
such as RZ by multiplying their tiny gate coefficients per support. If the
compacted stream has one or two distinct value pairs, one graph-phase pass
can cover any number of sites. Two-value runs and GPU runs containing
one-qubit factors are selected only when the state size and avoided state
passes justify their setup cost.
Consecutive parity-preserving gates on the same pair (including RXX/RYY/RZZ)
can use one two-sector update. The planner keeps the ordinary
bounded blocks when these patterns are absent or a backend lacks the optional
kernel. Measurements, resets, caps, feed-forward, and trajectory events
end a gate segment. Large Torch CPU states can also
combine long runs of fixed diagonal and basis-permutation gates whose net
permutation is the identity. The compiler tracks parity and evaluates the
combined diagonal factor in the current tensor order. This temporary can be
as large as the statevector. `k_2q_batch` continues to configure DMRG only.

Each block produces a new state array without modifying aliased input arrays.
Dense contractions retain their natural tensor-index order instead of adding
a full-state transpose back after every gate. An already-contracted state
is not contracted again on the next replay. This reduces passes and avoidable
copies; it does **not** eliminate output allocation or internal contraction
packing, nor change the exponential statevector memory requirement.

For a large Torch CPU complex64 state with a supported one-qubit/diagonal
gate stream, `exact_batch_bounded_cpu=True` selects an explicit low-memory
replay policy. It materializes one contiguous dense layout, then applies
one-qubit and structured phase/parity gates in place through optional Numba
kernels. It rejects an unsupported block instead of silently allocating a
full-state fallback. The live dense array is reused across `run()` calls, so
previous references to `opt.p` reflect later evolution. The constructor still
protects its input when `inplace=False`. The policy does not support gradients,
other devices or dtypes, and is off by default. It changes floating-point
operation order and can trade some speed for bounded peak memory; compare against ordinary
`exact-batch` at a smaller matched size before a large run.

Dense fusion is enabled for ordinary qubit arrays on NumPy, Torch, and CuPy,
preserving backend, dtype rules, and device. Other backends, native Symmray
states, and qudits default to the existing `exact` kernel. Native Symmray
states can opt into [packed charge replay](#packed-symmray-exact-replay).
Only tiny gate matrices are inspected on the host for exact structural zeros;
small nonzero entries are never dropped. The structured CPU kernels use
optional Numba; without it, NumPy uses the original fused blocks. CuPy uses
small compiled kernels, while Torch stays on differentiable dense fusion.
Torch matrices carrying reverse gradients or forward tangents use dense
fusion even when currently diagonal, preserving off-diagonal derivatives.
During `torch.func.jvp` and `torch.func.grad`, ordinary exact-batch replay
also skips host inspection of fixed Torch gates. RZZ runs with many
distinct value pairs keep the existing diagonal blocks because a measured
unrestricted per-edge one-pass prototype was slower. Operators
are rebuilt on each replay so changed gate payloads and autograd graphs do
not become stale.

Floating-point associativity changes, so compare results within dtype-appropriate
tolerances rather than bitwise. Measurement/control handling uses the existing
MPS rebuild boundary, which preserves backend and site indices in both exact modes.
Like `exact`, this mode does not track canonical metadata, accept persistent
layouts, or provide automatic canonical normalization. The default mode and
the original `exact` gate kernel are unchanged.

### Packed Symmray exact replay

Use `mode="exact-batch-charge"` for native Symmray states and deterministic,
charge-preserving one- and two-site gates. Both packed modes use the same
total-charge representation. The implementation
fuses each contiguous interval into a charge index before contracting intervals
together. The resulting exact state stores amplitudes in its total-charge block.
`exact-charge` groups gates whose supports span up to two sites.
`exact-batch-charge` reuses the fusion-tree paths shared by successive gate
supports. It refolds unused branches before each contraction, opens paths
needed by the current gate, and returns a fully packed state at the end of
replay. Both modes preserve gate order.

This uses the array's native charge algebra. U1, U1U1, and Z2 work with
charge degeneracies and nonadjacent supports, including physical periodic
seam gates. Symmray applies the graded phases for fermionic arrays. `chi` is
accepted as usual and does not truncate the exact state. Memory and work
still grow with the represented charge-sector dimension. Control events,
sampled trajectories, and replay-time RDM diagnostics use the regular exact
paths. Flat and packed Symmray input storage is converted to native sparse
charge blocks before fusion, with the original numerical backend and dtype.

```python
opt = MpsOptimizer(symmray_mps, native_gates, chi=1, mode="exact-batch-charge")
packed = opt.run()
print(packed.stored_amplitudes, packed.norm())

# Keep spectator legs fused for a two-site seam measurement.
last = packed.L - 1
local = packed.to_tensor_network((packed.site_ind(last), packed.site_ind(0)))
energy = pepsy.measure_obs(local, seam_term, (last, 0))
```

The `run()` result and `opt.p` retain the fused state for subsequent gates.
`set_mode("exact-charge")` and `set_mode("exact-batch-charge")` share the
same packed state. Switching to `exact` or `exact-batch` opens the physical
legs. Switching to an MPS mode rebuilds the MPS and canonicalizes it.
`opt.to_dense()` gives the standard exact-mode physical-order readout and
`opt.p.to_tensor_network()` opens every site as a native Symmray tensor
network. Fusion can retain structural zeros in its charge block, so unpacked
arrays can have larger charge maps than a reference that omitted those
zeros. Compare physical amplitudes with common `index_maps` when needed.
Full readouts can allocate many charge blocks. For a local measurement,
pass the relevant site indices as shown above.

`MpsOptimizer.backend_info()` reports the backend, dtype, and device inferred
from every live MPS tensor; the same values are also available as the
state-derived `backend`, `backend_dtype`, and `backend_device` attributes.
Every numeric gate and every tensor in a sub-MPO is checked for matching backend and
device at construction, `set_gates`, `add_gates`, and `set_p`; non-NumPy
payloads must also match dtype, while NumPy-to-NumPy dtype promotion is
compatible. Symbolic gates are generated and converted internally as described
above. Dense JAX tracers can have unknown device metadata under `vmap` or
`grad`; backend and dtype checks still apply, and concrete device mismatches
are rejected whenever both placements are known. No array conversion is added
for traced inputs. A
mismatch raises a `TypeError` with the stream location and preparation guidance;
`MpsOptimizer` does not silently copy or cast user payloads. Use the same
explicit converter used to build the state, for example
`gate = to_backend(gate)`, before passing the gate stream to the optimizer.
Library-generated trajectory outcomes are prepared by the shot runner before
they are installed. Native Symmray MPS data reports `backend="symmray"` and
includes `array_backend` for the underlying NumPy, Torch, or CuPy charge-sector
blocks. Dense payloads cannot be promoted to native Symmray gates because that
would lose charge and fermionic metadata; construct those gates with the
matching Symmray convention instead.

Dense JAX replay, canonicalization, normalization and dense readout use scoped
`highest` matrix-product precision. This avoids reduced-precision accumulation
in Born probabilities and canonical transformations while keeping the state
dtype/device and restoring the caller's JAX setting on every exit.

Rebuilding an MPS after exact replay, including before a control event,
uses zero truncation cutoff and preserves its dense backend, dtype, device,
and physical index names. Coalesced controls prepare this MPS before reading
their branch probabilities, including under `strategy="auto"`. Dense
measurement/reset replay prepares fixed Pauli/Clifford constants once per
backend/device/dtype and builds projectors and bond-two MPO tensors with
Autoray operations on that backend. Constants are copied on-device before
use to protect the cache from mutation. Native Symmray retains its separate
metadata-aware route. Explicit random FIT perturbations use an Autoray
backend generator with `random.array`; a seed is reproducible within the
same backend, not necessarily across different backends.

With `finite_check=False`, ordinary Torch/JAX/CuPy unitary compression keeps
working norms, fidelity ratios, and cumulative log-fidelity on the backend.
Autoray handles the scalar arithmetic; diagnostic values are detached from
autograd, while enabled unitary normalization retains its numerical gradient
path and the state dtype. Torch/CuPy diagnostics use double-precision scalar
arithmetic, matching the previous Python ledger, except Torch on Apple Metal
uses float32 because that device does not support float64. JAX respects its
configured precision. Native Symmray states benefit when their norm reductions return
one of these backend scalars.

Double-precision ledger arithmetic does not remove roundoff already introduced
by complex64 contractions and decompositions. Replay respects the registered
`TorchLinalgConfig`; it does not install a global SVD policy during batching.
That public configuration defaults to the non-approximate CUDA `gesvd` driver,
while an unconfigured Torch environment can use Torch's native driver choice.
Small dense gate-to-MPO factorizations (at most 256 array entries) use a
double-precision operator workspace on supported backends, then cast the
factors back before state compression. MPS tensors keep their dtype/device;
state SVDs, their registered driver and the requested truncation are unchanged.
This resolves the three previously recorded complex64 ledger comparisons.
Metal and larger operators keep their original path. JAX eager factorization
restores its temporary x64 context; traced operators with x64 disabled retain
the caller's precision so the backward pass remains valid. See the
[precision and memory audit](../../development/notes/2026-10-05-mps-precision-memory.md).

Optional checks and profiling are disabled by default: `finite_check=False`,
`fit_overlap_diagnostics=False`, `quality_check_every=False`, `timing=False`,
and `timing_sync_device=False`. Disabled timing performs no profiling clock
reads, timing-record allocation, or timing-related accelerator synchronization.
Norm and infidelity bookkeeping remains active independently of these options.

`norm_events` can contain backend scalars. `get_norm_events()` and
`norm_diagnostics()` explicitly return Python-valued diagnostics; requesting
them or displaying progress can synchronize the device. A zero-norm flag is
accumulated on-device and checked once before ordinary replay returns, rather
than reading each compression norm. Zero norms still raise from `run()`;
`finite_check=True` keeps immediate per-step validation. FIT adaptive stopping,
measurement/branch decisions, nonunitary exponent normalization, and explicit
synchronized timing retain their necessary host boundaries. This does not
remove synchronization inside upstream SVD/truncation implementations.

Canonical metadata and observable readout are deliberately separate. Internal
mid-circuit `measure`, `reset`, and Kraus paths pass the live `info_c` mapping
through Quimb's canonical routines, so moving the centre during state
evolution remains tracked. For post-run diagnostics, evaluate observables on
`opt.p.copy()` rather than on the live `opt.p`: Quimb's
`local_expectation_canonical` moves an MPS centre in place. If lower-level code
has intentionally touched the live state, call
`opt.sync_canonicalization()` before resuming a canonical-mode replay; it
re-discovers the centre, canonicalizes to one site, and refreshes
`info_c["cur_orthog"]`.

Streams may also include control events. `("measure", pauli, where[, outcome])`
collapses onto a Pauli eigenvalue and records `(pauli, where, outcome, prob)`.
For dense MPS states, a multi-site Pauli measurement uses a bond-two windowed
sub-MPO for the projector `(I + outcome * P) / 2`, so the measurement does not
form a dense `2**k`-by-`2**k` operator. In DMRG modes, that sub-MPO becomes an
exact lazy FIT target on the endpoint span and the normal `guess-src` warm-start
is reused. Native Symmray and fermionic states retain their metadata-safe dense
projector path.
`("reset", where[, basis])` resets each target to the `+1` eigenstate of
`basis` (`"Z"` by default, so the legacy form resets to `|0>`); the internal
measurement is not recorded. `("measure_reset", basis, where[, outcome])`
measures each target in `basis`, records the result, then resets it to the
`+1` eigenstate. The aliases `("mrx", where[, outcome])`, `("mry", ...)`, and
`("mrz", ...)` are accepted. `("cap", where, vec[, absorb])` contracts one
physical leg with `vec`, absorbs it into the selected neighbour, and shortens
the MPS by one site. Later events use the shortened chain's labels: sites
above the removed site shift down by one. Caps preserve the raw contracted
norm rather than normalizing or performing a partial trace. They invalidate
the next unitary segment's norm baseline without changing accumulated
compression fidelity; `cap_history` records the structural operation.

Classical feed-forward is represented by `("if", record, bit, action)` (the
aliases `"conditional"`, `"condition"`, `"feed_forward"`, and
`"feedforward"` are accepted). `record=-1` refers to the latest measurement;
nonnegative records are absolute measurement indices. Measurement eigenvalue
`+1` is computational bit `0`, and `-1` is bit `1`. The action is one ordinary
bundled gate, control event, or sub-MPO event, for example:

```python
stream = [
    (qu.hadamard(), 0),
    ("measure", "Z", 0),
    ("if", -1, 1, (qu.pauli("X"), 1)),
]
```

Mapping form accepts `kind`/`type`/`event`, `record`, `bit` (or `value`), and
`then` (or `action`). The same event is evaluated per noisy trajectory and per
coalesced leaf, so the selected action follows that shot's measurement record.
Conditional gates inherit the ordinary segment's validated replay options,
including `n_iter`, the named DMRG block schedule, FIT guess, sweep directions,
cutoffs, normalization, and diagnostic controls. Selected conditional controls
follow the same cap/reset/measurement handling as unconditional events.

### Shot-aware replay

`MpsOptimizer` also owns shot replay. The constructor snapshots the initial MPS
and raw stream, including `TrajectoryEvent` objects and stochastic entries such
as `("x_error", p, q)`. Ordinary `run()` calls retain the single-state return
value. A noisy stream is automatically sent through trajectory replay, and an
explicit `shots > 1` requests an ensemble for any stream:

```python
simulator = pepsy.MpsOptimizer(
    initial_mps,
    [("h", 0), ("x_error", 1e-3, 0), ("measure", "Z", 0)],
    chi=64,
    mode="direct",
)
result = simulator.run(shots=10_000, strategy="auto", seed=7)
```

Each trajectory starts from the constructor state, so repeated shot runs are
independent. `strategy="independent"` stores one optimizer per shot, while
`strategy="coalesced"` or `"auto"` shares deterministic prefixes and preserves
branch multiplicities in the returned `NoisyResult`. Ordinary replay options
such as `n_iter`, `cutoff`, `fit_rtol`, and `timing` now apply to every shot
when passed directly to `run`. `run_kwargs={...}` remains supported and its
explicit values override the corresponding top-level per-trajectory options.
Mode selection and the shot RNG remain parent-level controls.

The defaults `strategy="auto", workers="auto"` select execution from the
stream, shot count, initial state and backend without trial runs:

| Workload | Automatic execution |
| --- | --- |
| Branch histories fit `max_branches` | Share prefixes with coalesced replay |
| Fixed mixtures dominated by one outcome | Also try coalescing when the expected occupied-history upper bound uses at most half the branch budget |
| Many possible state-dependent branches or broad mixtures | Independent replay |
| CUDA, CuPy, or another accelerator device | One local worker |
| Coalesced or small CPU workload | One local worker |
| Large independent NumPy/Torch CPU workload | Up to four workers within the available CPU and numerical-library thread budget |

The CPU parallel heuristic requires at least four shots, eight stream entries
and an initial bond dimension of 64. Unknown CPU thread budgets/backends use
one worker. These are conservative scheduling heuristics, not a guarantee of
the fastest setting for every circuit. They do not change the backend, device,
dtype, compression mode, `chi`, cutoff, or retention policy. Numeric `workers`
and an explicit `strategy` remain overrides; `parallel_backend="serial"`
forces one worker.

Importance-sampled streams use structural branch bounds rather than physical
mixture probabilities. Planning does not evaluate proposal callbacks. Dynamic
controls and Kraus probabilities are also treated conservatively. For local
`MpsOptimizer.run(strategy="auto")`, a selected coalesced run checks a
conservative upper bound before sampling the next split. If it could exceed
either branch cap, completed prefixes are preserved and their remaining shots
finish one at a time. This also covers `error_model` and threaded local runs;
the continuation itself is serial. No sampled histories are discarded.
Retaining final states still requires memory for all shots. Explicit
`strategy="coalesced"` keeps its strict cap error. MPI automatic execution
still chooses independent shots.

Continuation can begin before an actual overflow. It preserves the sampling
law, weights and control histories, but changes seeded draw ordering relative
to restarting independently. The returned result stays count-aware
(`coalesced=True`), with count-one leaves after continuation; the final number
of retained leaves can exceed `max_branches`. Diagnostics expose
`continued_from_cap`, `continued_shots` and a descriptive `fallback_reason`.

For local MPS runs, `result.diagnostics` includes `planned_strategy`, `workers`
(the selected worker budget), `execution_reason` and `fallback_reason`.
`result.coalesced` reports the representation actually returned. These extra
diagnostic fields are optional and may be `None` for other runners.

Local shots default to `memory_budget="auto"`. Torch CUDA and CuPy query the
state's device and include reusable allocator cache; Torch/CuPy allocator
limits are respected. JAX uses allocator statistics when available. Half of
the reported available bytes form the budget. CPU and unsupported queries
leave the existing branch/shot policy in place. An integer supplies a byte
budget (including on CPU); `None` disables this planner.

The planner estimates MPS storage allowing bond growth up to `chi`, bounded
by physical dimensions, and never underestimates the initial tensor storage.
Exact modes use a dense-state estimate. It reserves eight estimated states
for active work plus 32 MiB for probability batching, then two state copies
per live branch for parent/child overlap. The resulting capacity tightens
`max_branches` and automatic worker counts. Explicit numerical settings and
retention are preserved. Independent `retain="all"`/`"final"` results must fit
all shots; `retain="none"` needs only the active workers. An insufficient
budget raises `MemoryError` before independent replay, including after a
coalesced-cap fallback. Explicit coalesced runs retain the branch-cap error.

Diagnostics add `memory_budget_bytes`, `estimated_state_bytes`,
`memory_max_branches` and `memory_reason`. This is a conservative planning
estimate, **not an allocator reservation or an OOM guarantee**: allocator
fragmentation, other processes, large operator/compression workspaces, cached
payloads and retained autodiff graphs can exceed its allowance. MPI memory
planning is not implemented; explicit MPI byte budgets are rejected. MPI's
existing chunk/retention controls remain available.

Dense Kraus probability evaluation reuses one canonical amplitude block and
batches outcomes through Autoray on the MPS backend, including Torch CUDA and
CuPy. Outcome batches are bounded to limit temporary array growth; the state
and projected tensors stay on-device. Sampling reads the small outcome norm
vector and the existing base-norm scalar. See the
[trajectory probability contract](noise.md) for rare-weight and normalization
semantics. This applies to both independent and coalesced replay.

Coalesced replay also automatically batches one-site Kraus probabilities across
compatible live branches on Torch CUDA and CuPy. Branches must share backend,
device, dtype and prepared block shape. Batches use at most 32 parents and a
conservative 32 MiB temporary-workspace target; larger or incompatible blocks
use the existing per-parent path. This target excludes retained MPS states,
operator caches, allocator reserves and autograd storage. Total retained-state
memory still depends on `max_branches`, `shots` and `retain`.

The sampler reads one small parent-by-outcome norm array per batch, plus the
existing per-parent state-norm guards. State-dependent proposal callbacks use
per-parent evaluation to preserve their ordering. Exact/native-symmetry,
multi-site and CPU probabilities retain their existing implementations.
`result.diagnostics.max_kraus_parent_batch` reports the largest parent batch
used, defaulting to one for per-parent execution.

On Torch CUDA/CuPy, coalesced `mode="swap"` replay also batches a deterministic
segment containing one ascending adjacent two-site gate across compatible
parents. Gate contractions and SVD run through Autoray; each parent keeps its
own cutoff-selected rank and `chi` limit, without rank padding. The usual
optimizer replay maintains norm diagnostics, stabilization, gradients, tags
and canonical centers. The caller's Torch SVD configuration is preserved.
Groups are limited to 32 parents and a conservative 32 MiB workspace target.
Only the small rank vector is downloaded for truncation.

`result.diagnostics.max_gate_parent_batch` reports the largest gate batch.
Other modes, nonlocal/reversed gates, multi-gate segments, CPU/JAX/native
symmetry, active layouts, normalization, timing/finite/quality checks and
multi-worker execution keep their ordinary gate path. No numerical mode is
changed to obtain batching. Speed depends on matrix size and backend; this
path is most useful for small compatible matrices.

With `stabilize_unitary=True`, trajectory replay stabilizes unitary gate
segments and disables that restoration only while applying a selected Kraus
operator. The Kraus branch retains its physical norm for compression
accounting, then is normalized before the next segment. Its Born probability
does not count as compression loss. This also applies to the deprecated
`fit_stabilize_unitary` alias.

Use `retain="all"` (the default) for final states plus replay metadata,
`retain="final"` for final states without concrete streams and records, or
`retain="none"` when only the shot count/side effects matter. The latter keeps
no optimizer states in the result and therefore cannot be used to evaluate
observables afterward. `dmrg2` is the normal variational production backend;
`direct` is the default compression path for explicit sub-MPO events, while
DMRG schedules retain multi-site sub-MPOs as layered FIT targets. `svd`, `swap`,
and the other DMRG schedules use the same
trajectory contract and should be benchmarked for the workload. `mix` remains a
gate-oriented/unitary mode, while the exact modes also support state-dependent
Kraus branches by evaluating copied dense TensorNetwork leaves. Shot
replay uses a frozen persistent-layout template when one is installed, but
still requires a fresh identity-order optimizer for an already-permuted `perm`
state.

For MPI, use the same optimizer-level API by passing `mpi=True` (or an
explicit communicator). On CPU, `workers="auto"` divides the available CPU
allowance across local MPI ranks; accelerator states use one local worker per
rank. MPI keeps `strategy="auto"` as independent replay for rank-invariant shot
seeds. `workers=1` forces serial execution inside each rank.
`progress="auto"` shows one aggregate rank-zero shot bar only in an
interactive terminal; child optimizer bars are suppressed during distributed
execution:

```python
result = simulator.run(
    shots=1_000_000,
    mpi=True,
    workers="auto",
    progress="auto",
    seed=7,
    retain="none",
)
```

Launch the program with `mpiexec -n 4 ...`; `mpi=True` uses the already-launched
communicator and does not create MPI processes itself. Each shot is initialized
from the optimizer's constructor snapshot, so repeated seeded ensembles are
stable and do not mutate the template optimizer.

`MpsOptimizer.run` also defaults to `collect_diagnostics=False` for MPI shots:
rank diagnostic records and their profiling clocks are disabled. Set
`collect_diagnostics=True` explicitly to collect MPI rank summaries and timing.

The practical shot-mode matrix is:

| mode | trajectory status |
| --- | --- |
| `direct` (default) | Quimb direct compression; `mpo` and `quimb` are compatibility aliases |
| bare `<method>` / `quimb-<method>` | explicitly selected Quimb 1D compressor |
| `svd`, `swap` | supported ordinary replay paths; benchmark truncation cost |
| `dmrg`, `dmrg2`, `dmrg3` | opt-in variational compressed replay with the selected FIT schedule |
| `mix` | unitary FIT plus an explicit MPO fallback for Kraus gates; no controls/leakage |
| `exact`, `exact-batch` (`batch-exact` alias) | exact unitary, mixture, control, and state-dependent Kraus replay |
| `perm` | fresh identity-order shots only; persistent layouts use the normal MPS modes |

The charge modes `exact-charge` and `exact-batch-charge` use the single-state
`run()` entry point for deterministic native Symmray gates.

Bare Quimb method names and their `quimb-<method>` qualified forms are passed
to Quimb's native 1D compression dispatcher. The legacy `mpo-<method>` names
remain accepted as aliases. The bare `fit` name is reserved for DMRG; use
`quimb-fit` when selecting Quimb's one-site FIT compressor.
This includes bare `mode="sdc"`, `mode="sdc-oversample"`, `mode="sdcr"`, and
`mode="sdcr-oversample"`, which normalize to the corresponding `quimb-*`
modes. They are version-gated through Quimb's compressor registry and never
silently fall back to another method. Base `sdcr` is rank-controlled by
`max_bond` and uses a relative cutoff for its randomized environment stage;
cumulative cutoff modes are not valid for that stage.
Oversampled methods retain Quimb's two-stage structure: an intermediate larger
bond followed by a direct sweep to `chi`. `fit-projector` disables only the
optional simple-update pre-gauge, which is singular on exact product-state
bonds; its projector guess and variational FIT remain native. If `run()`
receives `cutoff_mode="auto"` (now the default), ordinary Pepsy paths use
`rsum2` while Quimb compressors keep their native defaults. In particular,
`dm` keeps `rsum1`. Passing a concrete string explicitly overrides that
method default. `None` remains a compatibility alias for `"auto"`.

For dense MPS, `mode="quimb-src"` applies each gate with Quimb's Successive
Randomized Compression, while `fit_init_strategy="guess-src"` uses SRC to
build the disposable DMRG/FIT initial guess.

For native sparse Symmray two-site gate streams, `direct`, `src`,
`srcmps`, `zipup`, and `dm` all use the graded auto-swap/SVD path.
On NumPy and Torch, the default and explicit `guess-src` use
**SRC with charge-conserving random MPS sketches** (the SRCMPS variant).
Forward graded contractions form random sampling environments, and a backward
graded QR sweep forms the projectors.
With `dmrg2`, the guess is followed by two two-site FIT sweeps by default.
Those sweeps use native SVD to adjust sector ranks. The remaining sweep
budget is spent in one-site refinement.

The rank control `chi` is shared across charge sectors, with
`sum(D_q) <= chi`. At capped bonds, graded norm environments measure the
target's weight in each charge sector. These weights guide the reserved
connected charge path and the order in which the remaining sketch dimensions
are assigned. NumPy and Torch sketches retain block dtype/device,
U1/U1U1 indices and fermionic dummy modes, with locally owned seeded RNGs.
The guess changes only the active interval and keeps the exact target separate.
`cutoff` and `cutoff_mode` do not select SRC rank; `rel`, `abs` and cumulative
modes all use the same QR algorithm. Target preparation and subsequent FIT
splits retain their own cutoff policies and may use native SVD.

Diagnostics identify `guess_backend="symmray-srcmps"`,
`random_initialization["method"]="srcmps"`,
`random_initialization["projector_method"]="qr"`, and
`svd_guess_used=False`. The historical randomized-SVD native MPS route was
removed. At small `chi`, one-site FIT retains the sketch's sector allocation;
two-site FIT can change it during its ordinary local SVD updates. Neither
variant guarantees better finite-bond accuracy than direct compression.
The SRC sketch cap is strict. Subsequent Symmray global SVDs retain whole
degenerate multiplets and can exceed `chi`; that existing downstream policy
also applies to native direct compression. During [blocked Ising
annealing](blocked_mps.md#evolution-and-compression), the specialized
star compressor enforces a hard global cap across both parity sectors.

Native sketches currently support NumPy and Torch with virtual OBC. GPU
execution is covered by conditional tests but was unavailable on the validation
machine. Unsupported sketch backends raise explicitly. Unknown low-precision
native canonical centers are established with graded QR instead of dense
Gram-matrix identity scans.

The equivalent
`fit_init_strategy="guess_src"` spelling is accepted as a compatibility alias
and is normalized internally to `guess_src`. Set `compression_seed` for reproducible randomized
MPO replay; `fit_init_seed` controls randomized disposable FIT guesses. The
Quimb method spelling is `srcmps` (without a hyphen); `src-mps` is not a
separate compressor or alias.

Explicit sub-MPO events also honor `compression_seed`. When the selected
Quimb compressor lacks a seed argument, Pepsy seeds Quimb's generator
under a lock for a seeded call and omits the keyword entirely.

For one left-to-right one-site sweep starting from SRC, construct the
optimizer with `mode="dmrg"` and call
`run(n_iter=1, fit_min_iter=1, fit_rtol=None, fit_sweep_sequence="R",
fit_init_strategy="guess-src", fit_init_seed=17)`. For a single event,
check `get_fit_diagnostics()` for `guess_method="src"`, `guess_used=True`,
`fallback=False` and `one_site_refinement_sweeps=1`.

Older Quimb SRC implementations generate NumPy-only noise. Explicit non-NumPy
SRC replay requires a newer backend-native compressor. For ordinary dense
MPS FIT warm starts, Pepsy warns and uses direct compression on those builds;
the exact FIT target and final accuracy settings are preserved.

The MPS variational modes have three schedules:

| Mode | FIT updates |
| --- | --- |
| `dmrg` | One-site refinement from the initialized guess, throughout every sweep. |
| `dmrg2` | Two-site warm-up (two sweeps by default), then one-site refinement. |
| `dmrg3` | Three-site warm-up (two sweeps by default), one two-site transition sweep, then one-site refinement. |

`dmrg1` has been removed; use `dmrg`. The historical `fit` spelling remains
an alias of `dmrg`. `dmrg` fixes `fit_block_size=1` and rejects values two or
three; select `dmrg2` or `dmrg3` for block updates. The one-site FIT refinement
has no two-site or three-site SVD updates. Target preparation and initial-guess
construction may still use SVD and may open bond support up to `chi`.

All phases share the `n_iter` budget. With eight fixed sweeps, the schedules
are `1,1,1,1,1,1,1,1`, `2,2,1,1,1,1,1,1`, and `3,3,2,1,1,1,1,1`.
`fit_adaptive_sweeps` sets the `dmrg2`/`dmrg3` warm-up length and has no effect
on one-site `dmrg`. Tolerance comparisons reset whenever the block size changes.
Three-site updates shorten to two-site updates for an adjacent two-site window.

### Native fermionic replay derivatives

Native Torch `dmrg2` unrolls its FIT sweeps through the gate stream and
keeps the autograd connections when copying its guesses and rollback states.
For complex circuits, use the stabilized `TorchLinalgConfig` during the
forward and backward calls. The differentiation follows the rank allocations
selected during the forward sweep.

Native Symmray `direct` and `dmrg2` with JAX support `jit` at
`cutoff=0` and `target_cutoff=0` on Symmray versions with shape-based block
SVD budgets. These splits allocate the total `chi` across charge sectors
using their block dimensions. With a binding `chi`, this can retain a
different set of singular directions from global spectral truncation.
Native JAX `dmrg2` uses a direct guess by default at zero cutoff.
An automatic fit tolerance runs the fixed `n_iter` schedule.

To differentiate a replay, construct its optimizer inside the transformed
callback and return a JAX scalar, such as the real part of `measure_obs`.
Use `include_hamiltonian=False` on `Fermion.strang_gate_stream` when
constructing gates with live model couplings in that callback. Native
`exact-batch` uses graded exact replay and supports the same gate parameters.

### Implicit Torch FIT derivatives

For Torch-backed dense MPS replay, set `fit_differentiation="implicit"` on
`MpsOptimizer` to differentiate the converged local FIT fixed point:

```python
optimizer = pepsy.MpsOptimizer(
    state, gates, chi=chi, mode="dmrg2",
    fit_differentiation="implicit",
)
optimizer.run(cutoff=0.0)
loss = torch.real((optimizer.p.H & optimizer.p).contract(all))
loss.backward()
```

The default is `"unrolled"`, preserving ordinary replay. Implicit mode
performs a two-sweep `dmrg2`/`dmrg3` rank-opening phase (and the `dmrg3`
two-site transition), then converges one-site `RL` cycles. Backward solves
the fixed-point adjoint with GMRES; the block warm-up is treated as a warm
start. This path can require many more forward sweeps, raises if either solve
fails, and currently requires `k_2q_batch=1` and `cutoff=0.0`. Dense Torch
arrays and `fit_sweep_sequence="RL"` are required; layered Torch gate targets
use the paired projector split so exact zero gate-Schmidt values do not pass
through a square-root SVD gauge. Native Symmray, MPS shot batching, and
higher-order gradients are unsupported. Set a finite
iteration/tolerance policy through
[`make_torch_fit`](../fitting/local.md#functional-torch-fitting) when using
the lower-level API directly.

FIT holds the exact target separate from its disposable initial guess. The
default initialization is `guess-src` (`fit_init_strategy=None` or `auto`).
Supported strategies include `direct` (current MPS), `random` (fixed-rank
perturbation), `random_expand` (active bond expansion), and `guess-<method>`
(compressed guess). Explicit guess methods apply even at the bond ceiling.
The underscore spelling remains accepted for compatibility. `fit_init_seed=0`
seeds randomized guesses; `fit_init_rand_strength=0.0` applies only when an
explicit dense random strategy is selected.

Guess methods include `direct`, `dm`, `zipup`, `zipup-first`,
`zipup-oversample`, `src`, `src-first`, `src-oversample`, `srcmps`,
`srcmps-first`, `srcmps-oversample`, `fit`, `fit-zipup`, `fit-projector`,
`fit-oversample`, `sdc`, `sdc-oversample`, `sdcr`, and `sdcr-oversample`.
The successive methods require a Quimb build with the corresponding compressor.
Native Symmray/fermionic `guess-src` uses charge-conserving SRCMPS sketches
and graded QR projectors; other Quimb-specific guess methods retain their
native direct fallback.
The legacy `fit_mpo_guess=False` switch disables the default `dmrg3` guess;
use `fit_init_strategy` to select an explicit policy.

Two-site FIT grows only visited bonds through its middle-bond SVD, up to
`chi`; three-site FIT uses two direction-aware splits. These block updates
preserve native backends and do not pad the whole MPS. Dense open-chain
ceilings are `2, 4, 8, ..., chi, ..., 8, 4, 2`, also limited by the current
outside-window bonds.

`mode="mix"` uses a disposable `guess-direct` state followed by one-site FIT
against the exact target. Its block size and guess policy are fixed, both
before and after reaching `chi`. Failed transactions roll back before the
direct/MPO fallback. Native guesses preserve charge sectors and grading.

`fit_layer_size` aliases `k_2q_batch` and counts two-site circuit gates in a
target block. This is independent of how many MPS tensors FIT updates at once.
Standalone one-site gates are applied directly; intervening one-site gates can
be absorbed into a batched target. `fit_max_span="auto"` also limits spatial
width; `None` restores unrestricted gate-count batching. If a batch fails,
becomes non-finite or exceeds `chi`, rollback restores the pre-batch state and
canonical metadata before MPO fallback. Interrupts restore and re-raise.

All modes respect the sweep budget and convergence controls for adjacent
windows. Explicit `fit_single_pair_fast_path=True` enables a single exact
two-site update in `dmrg2`/`dmrg3`. It never converts `dmrg` to a block update.
`fit_three_site_sweeps` remains a deprecated alias of `fit_adaptive_sweeps`.

For ordinary DMRG and mixed DMRG, `n_iter` is a maximum rather than an
unconditional sweep count. `fit_min_iter`, `fit_rtol`, and `fit_patience`
control adaptive stopping from FIT's final retained-center norm change. The
public `MpsOptimizer.run` defaults are `n_iter=8` and `fit_rtol="auto"`.
DMRG defaults to `fit_single_pair_n_iter=None`, which inherits `n_iter` for
each replay. Unless explicitly overridden, adjacent two-site windows have
the same sweep budget as longer windows, including in named `dmrg2`.
Setting a positive pair cap makes a window spanning exactly two adjacent
MPS sites use at most `min(n_iter, fit_single_pair_n_iter)` sweeps, while
larger windows retain the full `n_iter` budget. This depends
on the complete window span, not `fit_block_size` or the number of gate
endpoints. A non-adjacent two-qubit gate uses the larger budget; batched
gates use their combined spatial span. Both layered and materialized targets,
measurement windows, and shot replay preserve this control.

```python
opt.run(
    n_iter=8,                       # longer windows
    fit_single_pair_n_iter=5,        # explicitly lower the adjacent-pair cap
    fit_single_pair_fast_path=False,
    fit_rtol="auto",                 # either budget may stop early
)
```

Change the pair cap to another positive integer, or omit it/pass `None` to
inherit `n_iter`. This cap is ignored outside DMRG modes. Opt-in FIT timing records
include `requested_sweeps` for each window's effective budget.

The automatic tolerance selects `1e-3`, `1e-5`, or `1e-9` for 16-,
32-/complex64-, or higher-precision data. Pass an explicit numeric tolerance
to choose another threshold, or `fit_rtol=None` for fixed iterations.
`fit_patience` counts same-phase sweep-norm samples in the
convergence window, so the default `fit_patience=2` stops after one stable
comparison between two one-site samples; `fit_min_iter` still sets the
minimum completed-sweep count. The old
`mix_fit_min_iter`, `mix_fit_rtol`, and `mix_fit_patience` spellings remain as
deprecated aliases. A legacy value replaces the canonical default for old
call sites; a conflicting non-default canonical value fails instead of
silently choosing a policy. FIT computes only the terminal canonical-center
norm once per sweep. Its native finite checks reduce active tensor blocks and
transfer those flags together with the optional tolerance norm as one compact
vector. Adaptive rank-growing windows require `n_iter >= 2`; a
shorter request raises before fitting, except for the adjacent two-site exact
fast path. One-site `dmrg` accepts any positive `n_iter`; it has no
reserved growth phase.
At least two adaptive block sweeps are required whenever the active window
needs rank growth, regardless of `fit_rtol`; an adjacent two-site interval is
a structural special case whose only pair is
the complete variational problem. The default
`fit_single_pair_fast_path=False` honors the window's budget and `fit_rtol`; set it to
`True` to stop after one effective-tensor SVD, even when `fit_rtol=None`.
This shortcut requires a two-site FIT block, as selected by
`dmrg2` or an adjacent `dmrg3` window; it does not change one-site FIT into a
two-site update.
It does not allocate or scan a second MPS. Ordinary DMRG raises on a detected
non-finite sweep. Non-unitary MPS DMRG keeps the dtype-aware automatic
tolerance because convergence uses relative norm change; use `fit_rtol=None`
to request fixed sweeps. With `finite_check=True`, mixed DMRG and its
direct/MPO exact or fallback transactions validate the retained
canonical-center norm and represented exponent before commit. Default replay
skips that validation; enable
`quality_check_every=N` when periodic full finite-data and canonical-gauge
checks are needed. Transactional MPO fallbacks are norm-checked only when
`finite_check=True`. Torch and CuPy quality checks process one tensor at a time, combine
scalar results on the device, and transfer one Boolean to the host.

`run(finite_check=False)` disables runtime non-finite detection by default
in every MpsOptimizer mode, including DMRG/DMRG2/DMRG3, mixed, MPO/direct/SRC/SDC,
swap/permutation/SVD, and exact replay. This is an optional diagnostic
feature, not a requirement for normal optimization. Leave it off to avoid
extra validation work and possible accelerator synchronization.
FIT array scans, scalar non-finite
convergence checks, mixed commit validation, and unitary norm-consistency
validation are opt-in. `finite_check=True` enables these checks and a final
tensor-data scan in every mode, and emits one performance warning per replay.
Nested FIT calls share that warning instead of warning again for every gate.
Standalone FIT calls still warn when their checks are enabled. Shot workers
inherit the flag unless `run_kwargs["finite_check"]` overrides it.
Convergence and norm accounting still calculate/read the required scalars,
which can synchronize an accelerator. Input validation, zero-divisor guards,
and explicitly requested quality/overlap diagnostics retain their own policies.
Backend linear algebra can still raise its own numerical errors.

Dense DMRG SRC guesses copy tensor metadata across the chain but allocate
independent array data only inside the active endpoint span. When the actual
guess owns its active arrays, rollback retains the untouched original MPS
instead of copying it again. Direct guesses that alias the live state still
receive an isolated rollback copy before FIT. Exterior arrays are read-only
shared inputs; Quimb canonicalization
replaces arrays in the private copy. Active copies retain `left_inds`, backend,
dtype/device, and Torch autograd connections. Native Symmray/fermionic and
unrecognized array backends retain full deep copies. The public standalone
`guess(..., inplace=False)` contract is unchanged.
During a replay, the copy helper classifies each network/array type once and
reuses that decision across backend-preserving updates. The cache is cleared
on replay exit (including failure), invalidated by `set_p`, and never reused
by standalone helper calls. SRC selection also skips rank-ceiling checks
that only affect random initialization policies.

Physical rank ceilings are also cached within a replay; actual changing bond
dimensions remain independent of that cache. State replacement, cap events,
layout changes, mode changes, and explicit canonical resynchronization clear
cached metadata, and a changed `chi` or chain length forces new ceilings.
Mixed replay prepares each FIT window once and reuses its validated final
maximum bond for history and the next transaction. Quality checks invalidate
that maximum because repair may change dimensions.

Backend/symmetry classification uses weak references to actual networks,
propagated only through owned backend-preserving copies. It does not retain
discarded MPS states or assume that two different networks have the same
array kind. Standalone helpers inspect their current inputs afresh.

The expensive direct FIT-target overlap contraction is opt-in through
`fit_overlap_diagnostics=True`. Its result is reported in
`opt.get_fit_diagnostics()` as `fit_overlap_fidelity` and
`fit_overlap_infidelity`; the default `False` leaves those fields as `None`
while retaining the ordinary FIT convergence metadata. If enabled, the
contraction is performed after each successful DMRG FIT update, including
DMRG/DMRG2/DMRG3 schedules. Mixed-mode transactions retain the existing behavior of
omitting this target-overlap calculation.
If the optional contraction fails or returns NaN/infinity, both overlap values
remain `None` and `fit_overlap_error` explains the failure. This does not reject
the FIT update. The scalar check applies only to the requested overlap result;
it does not enable per-sweep `finite_check` scans.

The DMRG/FIT update follows the variational update described in
the [Ayral *et al.* PRX Quantum paper](https://doi.org/10.1103/PRXQuantum.4.020304):
the effective tensor is built from cached contractions on the left and right,
then the MPS is swept repeatedly. `dmrg2` forms a
local wavefunction with the two outer virtual legs and both sites' physical
groups, then splits its middle bond with `Tensor.split`. `dmrg3`
forms the analogous three-site tensor and splits it twice, absorbing singular
values toward the sweep direction. Both dispatch to configured dense SVD
drivers and, crucially, Symmray's native block SVD for U1, U1xU1, and fermionic
tensors. `fit_sweep_sequence="RL"` alternates canonical directions; `"R"`
preserves a one-way sweep for dense and native fermionic arrays. Fermionic FIT
keeps a conjugated native working MPS across the sweep sequence, includes the
actual outside graded overlap environments, applies dual-leg phase corrections
before each split, and restores the physical ket afterward. Thus `R`, `L`, and
`RL` are honored exactly without dense conversion or Jordan-Wigner
bosonization.

Reversed native gates can give both virtual boundary legs the same dualness.
FIT applies the parity correction to each dual leg independently, preserving
an exact initial guess through one-site updates in either sweep direction.
Native MPS initialization establishes the canonical center with a full graded
sweep rather than a dense identity scan without charge-index metadata.

The `dmrg`, `dmrg2`, and `dmrg3` schedules apply to native U1, U1xU1,
and Z2 fermionic states as well as ordinary arrays. `dmrg` uses one-site FIT, while `dmrg2` and `dmrg3` perform their fixed
block warm-up before one-site
refinement, with one intervening two-site sweep for `dmrg3`.
Ordinary dense MPS replay keeps the exact gate target `p_g` separate
from FIT's initial state. For a two- or three-site growth window,
`fit_init_strategy` selects the disposable guess: `direct` uses the current
MPS, `random` adds deterministic small noise without changing ranks,
`random_expand` adds noise while opening only under-capacity active bonds, and
`guess-<method>` uses an isolated Quimb replay with the selected compression
method. `fit_init_rand_strength` controls the random scale (default `0.0`),
and `fit_init_seed` controls reproducibility, including randomized Quimb
methods selected through `guess-<method>`. Because the default is
`fit_init_strategy="guess-src"`, no random perturbation or random bond
expansion is used unless a random strategy is selected explicitly.
FIT never copies the target into `fit.p` and never uses a target warm start.
Native nonlocal targets retain their graded auto-swap construction.
Native `guess-src` builds a separate SRCMPS projection of that target, using
random native environments and QR only, without an additional live-state
auto-swap warm start. Other initialization policies retain their graded
sector-growth preparation. No native policy uses dense random padding.

In this optimizer the fit is intentionally
restricted to the interval `[xmin, xmax]` touched by the current two-site gate
or batch. This is implemented by `FIT.run_gate`, the gate-window version of
`FIT.run_eff`; `run_eff` remains the default one-site full-chain boundary
solver but also has opt-in native block-2/3 updates, while PEPS
`fit_mode="two-site"` uses `run_gate` over the full boundary.
Using `run_eff` for each gate would refit unrelated sites and would no longer
be local DMRG compression. `fit_layer_size=N` explicitly forms the paper's
multi-gate/layer target before each restricted fit. With the default
`fit_target_strategy="auto"`, ordinary NumPy/Torch/CuPy gates remain as exact
spatially split operator layers: FIT contracts them lazily instead of growing,
copying, and repeatedly decomposing an intermediate target MPS. The gate SVD
has only the operator-Schmidt rank and does not apply the output `chi` limit.
`fit_target_strategy="mps"` selects the traditional materialized target;
`"auto"` also chooses that native routed representation for Symmray U1/U1xU1
and fermionic data. `target_cutoff=0.0` keeps either representation exact while
ordinary `cutoff` controls only the two-site output split, so target-
construction loss is not reported as FIT loss.

For a non-adjacent native fermionic gate, MPS DMRG uses Quimb's chi-capped
graded auto-swap algebra on the current native MPS to open charge sectors
before alternating least squares can project them out. This is a native
sector-support preparation, not a copy of the exact target into `fit.p`.
After that preparation, fermionic FIT follows the selected DMRG schedule:
`dmrg2`, for example, can switch from its two block warm-up sweeps to native
one-site refinement. The uncapped target remains separate. At
`target_cutoff=0.0`, routed target splits use the smallest
representable positive absolute cutoff, which removes structural zero singular
directions while retaining every representable nonzero value. This prevents
invalid duplicate dummy modes without introducing target truncation.

All unitary compressed modes (`dmrg*`, `mix`, `direct`, `swap`, `perm`, and
`svd`) default to `stabilize_unitary=False`. The retained approximation scale
therefore remains in the raw working MPS, making norm decay visible by default.
Canonicalization and QR only move that scale to the tracked orthogonality
center; they do not normalize the whole MPS or change the represented state.
Set `stabilize_unitary=True` when numerical scale control is more important
than observing raw norm decay. In that opt-in mode Pepsy restores the raw
working MPS to its pre-compression norm without accumulating the approximation
scale in `p.exponent`. Pass `non_unitary=True` for filters/Kraus/sub-MPO
streams. The old `fit_stabilize_unitary` spelling remains a deprecated alias.

Norm-survival bookkeeping is automatic; there is no
`track_infidelity` constructor or run flag for `MpsOptimizer`. Every retained
unitary compression records an event in `opt.get_norm_events()`. Its
`local_fidelity` is the clipped squared ratio of retained canonical-centre norm
to the expected pre-compression norm, while `fidelity_raw` preserves the
unclipped ratio. `opt.norm_diagnostics()` exposes the latest local value as
`local_fidelity` and the log-accumulated product as `cumulative_fidelity`, with
matching `*_infidelity` fields. These are compression fidelities measured from
norms, not directional target-state fidelities.

Measurement and reset Born weights refer to the state before collapse. Dense
MPS probabilities use projected amplitudes rather than reduced-density-matrix
subtraction, preserving rare X/Y as well as Z outcomes. For multiple sites,
an untruncated disposable Clifford circuit collects parity on one qubit using
only one- and two-qubit gates. Probability preparation therefore also avoids
an exponentially sized Pauli matrix. The selected collapse still uses the
requested compressor and bond-two projector described above.
Measurement, reset, and Kraus norm accounting keeps `p.exponent` separate from
the raw norms, including the norm returned by DMRG FIT. A common large positive
or negative exponent cancels before forming compression ratios. Event fields
`expected_norm_mantissa`, `expected_norm_exponent`, `observed_norm_mantissa`,
and `observed_norm_exponent` preserve the scaled values; display norms outside
float range become infinity or zero without invalidating the ratio.
Canonical controls reuse tracked center norms; caps keep their raw contraction
scale and establish a fresh baseline for subsequent unitary evolution.

In `opt.norm_diagnostics()`, `norm` and `state_norm` are the actual represented
live-MPS norm. `cumulative_norm` is different: it is the square root of the
accumulated retained-norm survival proxy. Thus the local and cumulative
fidelity fields describe compression survival, while `state_norm` describes
the current tensor-network state scale.

Canonical norm diagnostics use the tracked center tensor. For frequent polling,
use `opt.norm_diagnostics(include_history=False)`: it incrementally updates
summary statistics and omits the historical arrays. The default retains the
full report for compatibility and necessarily scales with the history returned.
Treat committed norm events as read-only when using incremental summaries.
Mixed rollback and state replacement invalidate the summary cache.

The device norm ledger uses cached Autoray namespaces when available, with
a dispatch fallback for older Autoray. Norm and log-fidelity values remain
on-device until their existing readout boundaries. Namespace caching reduces
Python dispatch overhead; it does not remove synchronization required by
measurement or convergence decisions, and does not enable optional timing
or finite checks.

Repeated gates reuse unchanged immutable active-support snapshots. Internal
dense trajectory clones preserve isometries in owned arrays without center
discovery or recanonicalization. Append-only history prefixes are shared during
coalesced construction, then detached before final leaves are exposed so their
public records remain independently mutable. Native/unknown array copies keep
the conservative isolation path.

DMRG additionally reports `fit_overlap_fidelity` and
`fit_overlap_infidelity` in `opt.get_fit_diagnostics()` only when
`fit_overlap_diagnostics=True`. Those values contract the final fitted MPS
against the disposable exact FIT target and are genuine target-overlap
diagnostics. They are specific to DMRG and must not be substituted for the
norm ledger used by the other modes. If a backend cannot perform that optional
contraction, the values are `None` and `fit_overlap_error` explains why; the
FIT update itself is not rejected.

For `non_unitary=True`, `direct` and DMRG modes automatically measure local
compression fidelity against the post-gate target. Read
`opt.get_nonunitary_diagnostics()` for `local_fidelity`, `local_infidelity`,
`fidelity_raw`, `where`, `method`, `scope`, and `error`. This latest-compression
record is separate from the unitary norm-survival ledger and resets on a new
run or `set_p`. Exact one-site gates add no compression record. Unsupported
modes or runs without compression return `None`.

Dense paths cancel the canonical exterior of the active interval. DMRG uses
its existing terminal FIT projection norm and one target-norm contraction;
direct uses a target-norm and cross-overlap contraction, plus the retained
center norm. Common represented exponents cancel before forming the ratio.
The diagnostic does not alter truncation, normalization, or the unitary path.
Native arrays retain a full-network fallback for graded contractions. Failures
leave unavailable values and an `error` message. No new contractions occur on
readout. These diagnostics cost extra work during non-unitary evolution.
For non-unitary FIT, `fit_overlap_diagnostics=True` reuses this record instead
of repeating the full-network contraction.

Measurement, reset, and state-dependent Kraus events are also recorded,
including `branch_probability`, `physical_boundary`, and `renormalized`. Their
expected norm includes the Born probability, so a normal physical branch has
zero compression infidelity. Renormalization closes the current raw-norm
baseline but does not erase the cumulative compression ledger. The same norm
contract is used by DMRG/DMRG2/DMRG3 and the MPO, SVD, swap/perm, and mixed backends.

Unitary compression also validates that the retained canonical-center norm
does not materially exceed its pre-compression norm. The raw overshoot remains
visible in `fidelity_raw`; only small dtype-scaled roundoff is accepted
for low-precision data (for example, `complex64` uses a bounded multiple of
float32 machine epsilon). A larger overshoot still raises because it indicates
broken canonical projection metadata rather than ordinary truncation loss.

`MpsOptimizer.run()` now defaults to `cutoff="auto", cutoff_mode="auto"`.
The cutoff selects `1e-3`
for 16-bit data, `1e-6` for 32-bit/complex64 data, and `1e-12` for 64-bit
data. Explicit numeric cutoffs are unchanged.
Set `quality_check_every=N` to record finite-data and canonical-gauge health in
`opt.get_quality_checks()`. Its default is `False`, so checks are disabled by
default; when enabled,
`quality_check_repair=True` re-canonicalizes if canonical coverage is lost.

Mixed-mode DMRG trials isolate only the active FIT window and the canonicalization
path leading to it. The exact target and direct-compressed initial guess are
separate disposable objects; neither replaces the committed state before FIT
succeeds. Untouched MPS tensors are shared until a successful trial is
committed, avoiding a full deep copy for every transaction while preserving
rollback safety for the active update. After a non-finite DMRG result,
`mix_sticky_nonfinite=True` (default `False`) keeps the remainder
of the current `run()` call on MPO rather than retrying an unhealthy FIT for
every gate. An ordinary exception still falls back only for its transaction.
The initial MPS must satisfy `p.max_bond() <= chi`. The mixed replay history is
stored in `opt.mix_history` and summarized in `opt.last_mix_summary`; entries
include logical `where`, execution `execution_where`, FIT iterations and
convergence, target bond, fallback sweep, and sticky-disable diagnostics. With
`progbar=True`, the progress bar shows the current backend, cumulative
MPO/DMRG/fallback counts, `~F` (the cumulative compression fidelity), and
`bond=current/chi`. `~F` is the cumulative compression fidelity measured from
retained norms, converted from the log-survival ledger only for display;
accumulation remains logarithmic and numerically stable.
The progress-bar descriptor shows only the active mode: `src`, `zipup`, and
other Quimb compression modes are displayed without the internal `quimb-` or
legacy `mpo-` prefix, while the `quimb` and `mpo` aliases display as `direct`.
Named DMRG schedules display as `dmrg2` or `dmrg3`; generic `dmrg`
and its `fit` alias display as `dmrg`.

To combine several replays in one display, pass a caller-owned progress bar:

```python
from tqdm.auto import tqdm

with tqdm(total=len(gates) * 2, desc="Two replays", unit="gate") as bar:
    opt.run(progbar=bar)
    opt.run(progbar=bar)
```

The display must implement `update(n)` and `set_postfix(mapping)`.
Use `MpsOptimizer.progress_style(mode)` for the native `colour` and `ascii`
options when constructing that display. It resolves compatibility aliases and
named DMRG schedules, returning an independent dictionary. Direct compression
uses dark red, other Quimb compressors use green, DMRG blue and exact replay purple.
Each mode sends its native gate advances and diagnostic fields to that display;
replay does not change its total, description or position, and never closes it.
The caller owns cleanup, including on failure. Boolean `progbar=True` retains
the standalone per-mode bars. `~F` measures retained compression survival;
it does not measure a downstream objective or target-evolution accuracy.

Replay timing is opt-in and does not print by itself:

```python
opt.run(timing=True)
print(opt.get_run_timing())
```

The copy-safe record contains replay wall time, event count, final bond,
backend signature, the normalized execution `mode`, the original named DMRG
`mode_alias` when applicable, and the latest `fit_diagnostics` snapshot.
When using `mode="mix"`, it also contains a copy of `last_mix_summary`,
including its elapsed time and backend decision counts.
Mixed runs leave `last_mix_summary["elapsed_seconds"]` as `None` when replay
timing is disabled, so the normal mixed path performs no profiling clock
reads. The measured replay interval begins after argument validation and any
temporary layout setup; it ends before temporary layout restoration and
before `get_run_timing()` makes its defensive result copy.
It also contains inclusive `stages` totals for the active compression-method
replay, such as `direct.replay` or `src.replay`, together with
`canonicalize`, `gate.apply`, `dmrg.target`, `dmrg.fit`,
`normalization`, `control.<event>`, and (when enabled)
`<method>.stabilize`. The internal MPO implementation is therefore not
exposed as the timing label. Stage totals can overlap with the method replay
total; use
them to identify the dominant work, not to add into a second total. DMRG and
mixed-mode timing also
expose
`fit_steps`: one record per completed or failed FIT sweep, including its FIT
call index, global record index, direction, block size, active interval, sweep
time, per-site/block update times, and phase-level sweep overhead. Timing
schema 3 reports `canonicalization_seconds` (including sweep gauge/QR
preparation), `fixed_environment_seconds`, `effective_seconds`,
`svd_seconds`, `writeback_seconds`, `moving_environment_seconds`, and
`sweep_overhead_seconds`. Per-site records additionally expose
`canonicalization_seconds` and `moving_environment_seconds`; the legacy
`environment_seconds` field remains the complete post-writeback environment
phase. `sweep_preparation_canonicalization_seconds` separates the preparation
part of the canonicalization total, while
`moving_canonicalization_seconds` identifies one-site gauge moves inside a
sweep. `MpsOptimizer.get_run_timing()["fit_totals"]` provides the same phase
totals across all FIT calls in the replay, while `fit_steps` retains the
per-sweep and per-site records. FIT phase fields are not one flat additive
list: `canonicalization_seconds` contains both sweep preparation and moving
canonicalization, while legacy `environment_seconds` contains the complete
post-writeback phase. An additive decomposition uses preparation
canonicalization, fixed environments, effective contraction, SVD, writeback,
moving canonicalization, moving environments, and sweep overhead exactly
once. Timing also remains independent of `collect_split_diagnostics`;
profiling an MPS run does not allocate per-SVD truncation dictionaries.

The diagnostic accessors are copy-safe: `get_quality_checks()`,
`get_normalizations()`, `get_norm_events()`, and `get_fit_diagnostics()` return
independent snapshots, so editing a returned list or record cannot corrupt
optimizer-owned state. `get_fit_diagnostics()` returns a copy of the last
DMRG/FIT record or `None` before a FIT update and for modes that do not use
FIT. The record
includes the iteration count, convergence reason, relative change, active block
size, and adaptive and one-site sweep counts. The record also includes `fit_overlap_diagnostics` so callers
can distinguish a disabled overlap calculation from a backend failure.

Ordinary runs retain no per-gate timer or timing-record overhead. Enabled
profiling moves its internally owned FIT records into the replay result and
copies them only when `get_run_timing()` is called. These are host wall-clock
measurements by default. Use
`run(timing=True, timing_sync_device=True)` for kernel-complete Torch CUDA,
CuPy, or JAX timings; the added barriers intentionally make profiling slower
and are recorded as `timing_sync_device=True` in both replay and FIT records.
The accelerator backend is detected once per timing session, so CPU timing
does not repeatedly scan the MPS. JAX barriers wait on each newly returned
stage result rather than an unrelated previously ready MPS leaf.

Simple-update gauge/core bookkeeping is not an `MpsOptimizer` mode. For
direct simple-update evolution, use the dedicated `pepsy.gate_simple` API (or
the PEPS simple-update APIs) instead.

`mode="swap"` applies non-local two-site gates through a swap-and-split path
and swaps the sites back after each gate. `mode="perm"` uses the same
swap-and-split path but leaves the swaps in place, tracking the current
physical-site-to-logical-site ordering in both `opt.qubits` and
`opt.logical_order`. This is useful for streams with little expected locality.
The returned `opt.p` remains an MPS in physical order; call
`opt.restore_qubit_order()` when a conventional logical site order is needed.

For repeated evolution, use `opt.apply_layout("quality")` once. This installs
the selected position-to-logical mapping in `opt.logical_order` and keeps the
MPS in that order across subsequent `run()` calls. A bond-one initial MPS is
relabelled without SVD swaps; an initially entangled MPS raises by default, or
can pay one explicit lossy reorder with `allow_lossy_reorder=True` and a caller
provided `cutoff`. The old `run(use_layout_finder=True)` path is retained only
for compatibility and performs the deprecated temporary reorder and swap-back.
Use `opt.logical_site(position)`, `opt.position(site)`,
`opt.remap_sample(config)`, and `opt.to_dense()` for logical readout.

Pauli control events use Quimb's `local_expectation_canonical` when available.
The optimizer passes its `info_c` dictionary, so canonicalization starts from
the tracked `info_c["cur_orthog"]` range, moves only as needed around the
observable support, and records the new range. A concrete tracked range avoids
an orthogonality-center scan. Older Quimb versions without the local evaluator
use a compatibility overlap contraction instead.

Normalization uses the same canonical-center contract as gate application. For a non-unitary run with `normalize_every` enabled, the optimizer reuses an authoritative one-site center inside the active span, normalizes that tensor, and stores the removed scale in `p.exponent`. Only a genuinely broad tracked center is collapsed to one site. Thus `p.norm()` restores the represented norm, while a copy with `exponent=0` exposes the normalized working data. For DMRG, a multi-gate batch is one replay step for this purpose. Non-unitary DMRG keeps the adaptive `fit_rtol="auto"` policy; the exact target norm need not be one because convergence is measured relatively.

Use `get_normalizations()` for scale events, `get_quality_checks()` for optional finite/canonical health records, and `get_fit_diagnostics()` for the latest DMRG/FIT convergence record. All exact modes skip canonical metadata. Switching back to an MPS mode rebuilds and canonicalizes the contracted state. Exact replay preserves operator scale directly. Automatic canonical normalization is available in the MPS modes.

For a logical gate stream whose site order has not been chosen yet,
`MpsOptimizer.LayoutFinder(gates, L=...)` or
`MpsOptimizer.gate_stream_layout(gates, L=...)` returns a 1D layout plan with
the optimized site order, old-to-new site map, internal mapped locations, and
span statistics. The finder implementation lives in
`pepsy.optimizers.mps.layout.MpsGateStreamLayoutFinder`, while
`MpsOptimizer.LayoutFinder` keeps the attached optimizer-facing API. The finder
builds a weighted interaction graph from gate and
sub-MPO supports, scores layouts with a Tensy-like scalar objective
`weighted_total_span + weighted_cut_congestion_l2 + tail_span_penalty`, and
uses degree/BFS/spectral/recursive candidates, periodic folded-block candidates,
and adjacent-swap refinement. Folded-block candidates are useful for periodic
grid-like streams because they remove the long wrap-around tail from an
ordinary row/column scan. If available, the refinement uses numba;
`order="quality"` also tries optional nevergrad candidates, and optional
KaHyPar recursive bisection when a config is provided with
`kahypar_config_path=...` or `PEPSY_KAHYPAR_CONFIG`. Event weights default to
`weight_mode="auto"`: angle metadata when present, otherwise a cheap
operator-Schmidt proxy for small dense two-site gates, falling back to count
weights. Pass `weight_fn(payload, support, event_type)` for explicit weights.

By default, the quality search keeps the original site order as an explicit
baseline and may use it to initialize the optional Nevergrad search. To test
the graph search independently of that baseline, pass `from_scratch=True`:

```python
scratch_plan = finder.run(
    order="quality",
    from_scratch=True,
    nevergrad_seed=0,
)
```

This still uses the gate-support interaction graph and deterministic
graph-derived candidates; periodic folded-block candidates may also use the
declared site labels. `input_stats` reports the omitted original order for
comparison. On symmetric graphs, different label-equivalent layouts can have
the same score, so a different order is not necessarily a better one.

For a prescribed baseline rather than a searched order, pass an explicit site
permutation as `order`. The returned plan is marked `selected_order="fixed"`
and keeps the original gate stream unchanged:

```python
zigzag = py.square_lattice_zigzag(6, 6)
fixed_plan = finder.run(order=zigzag)
```

For regular two-dimensional lattices, the MPS finder also accepts the shared
`OneDMap` geometric presets. Set `lattice_shape=(Lx, Ly)` on the finder (or
pass it through `MpsOptimizer.gate_stream_layout`) and choose
`"row-major"`, `"col-major"`, `"snake"`, `"snake-row-major"`,
`"folded-snake"`, `"folded-snake-row-major"`, `"hilbert"`, or
`"hilbert-row-major"`. The default logical label is `x * Ly + y`; pass
`lattice_site=lambda x, y: ...` for another site-label convention.
`"folded-snake"` is the periodic-boundary baseline, while the Hilbert modes
use the classical traversal on power-of-two squares and a complete
generalized rectangular Hilbert traversal elsewhere. Tree geometric presets
use the same `OneDMap` order, so an MPS/tree handoff does not silently change
the lattice traversal.

```python
finder = py.MpsOptimizer.LayoutFinder(
    gates,
    L=36,
    lattice_shape=(6, 6),
)
hilbert_plan = finder.run(order="hilbert")
```

`square_lattice_zigzag` scans x across each row and reverses direction on
successive rows. It is a deterministic comparison layout; it performs no
refinement or tensor work.

For compression-oriented selection, pass `objective="compression"`. This
uses operator-Schmidt load over every MPS cut crossed by each support, with
support span retained as a replay-cost tie-breaker. Exact small dense ranks
are used when available; opaque, native, and wide operators use a conservative
operator-space rank bound and are marked in `rank_bound_reasons` rather than
silently being treated as rank two. The default `objective="locality"` keeps
the faster span/congestion heuristic for backwards compatibility.

The layout score depends on gate supports and optional gate/event weights, not
on the initial MPS tensor values. The plan does not rewrite the gate stream. To
use a layout during replay, call `opt.run(use_layout_finder=True)` or pass a
layout order such as `opt.run(use_layout_finder="quality")`; the optimizer
temporarily permutes the working MPS and restores the returned MPS to the
original site order. Layout-aware replay prints a concise report by default;
pass `layout_report=False` to silence it.

When the current state matters, use the explicit pilot selector:

```python
plan = opt.select_layout_for_compression(
    pilot_candidates=4,
    pilot_steps=64,
)
opt.apply_layout(plan, layout_report=False)
```

The selector replays the best static candidates on independent copies using
the real MPS mode, `chi`, cutoff, backend, and dtype. It chooses by final bond
dimension and elapsed time, and returns per-candidate records under
`plan["pilot"]`. The original state, queue, and
layout are unchanged. Perform this before installing a persistent layout;
reordering an already-entangled MPS remains explicitly guarded because the
reorder itself can be lossy or expensive. Compression pilots reject
`mode="perm"`, conditional-cap events, and caller-supplied `layout`/
`use_layout_finder` options because the pilot must control one fixed layout
per trial.

For the paper-style transient ``chi`` objective, use an optimizer-backed
finder explicitly:

```python
finder = opt.layout_finder()
plan = finder.run(
    objective="replay",
    replay_candidates=4,
    replay_steps=64,
    replay_kwargs={"cutoff": 1e-12, "n_iter": 8},
)
profile = plan["stats"]["replay"]["profile"]
print(plan["stats"]["replay"]["peak_bond"])
```

This objective uses the static compression score only to bound the candidate
set, schedules each ordinary gate segment, then replays each candidate on a
private copy and records
`max_bond()`/`bond_sizes()` after every event. The reported peak is therefore
an actual replay measurement, not a claim about the static operator-cut
proxy. It is opt-in and non-mutating. The default
`replay_schedule="mountain"` preserves input order for events sharing a
logical site and reorders only disjoint gate/sub-MPO events. Measurement,
reset, and feed-forward events remain fixed barriers by default. The opt-in
`replay_schedule="measure-early"` policy moves a measurement or reset left
across only immediately preceding ordinary events on disjoint supports;
shared-site gates, feed-forward events, and caps remain barriers. This is a
generic safe subset of measure-early scheduling and does not require a
circuit-specific commutation oracle. Direct caps remain fixed barriers and
are replayed with their shortened-chain position map; conditional caps and
trajectory streams are still unsupported. An already-entangled initial state needs the explicit
`replay_allow_lossy_reorder=True` opt-in if its physical order must be
changed. The `objective="smart"` alias makes that private-copy reorder
explicitly as part of the smart initial-state pilot. The returned plan includes
`replay_event_order` and
`scheduled_stream`, and passing that plan to `run(layout=plan)` executes the
selected event order.

The finder can also compile a dependency-safe gate schedule for the existing
`set_gate_schedule` hook:

```python
schedule = opt.current_gate_stream_schedule(
    layout_order="quality",
    schedule_order="mountain",
)
trial = pepsy.MpsOptimizer(state.copy(), chi=64, mode="dmrg2")
trial.set_gate_schedule(schedule).run()
```

`"mountain"` preserves input order for events sharing a logical site and
only reorders disjoint ordinary gates. Direct caps are emitted as fixed
lifetime barriers; the compiler shifts later physical positions after each
removal and records `metadata["final_site_order"]`. Measurement, reset, and
feed-forward events remain in the stateful run path. Use
`MpsOptimizer.gate_stream_schedule(...)` for a standalone stream. The
compiled stream is physical-order data by design; use `schedule.site_order`
and `schedule.metadata["final_site_order"]` with
`to_dense(logical_order=False)` or `remap_sample` when reading a non-identity
scheduled layout.

The layout can be inspected graphically without changing the optimizer. The
finder returns a Matplotlib `(fig, ax)` pair. The original lattice and gate
connectivity remain a light grey background, while the colored arrow chain
shows the selected MPS permutation directly. The default plot is axis-free and
does not number the background lattice; use `show_site_labels=True` and
`show_axes=True` when those annotations are useful:

```python
finder = opt.layout_finder()
plan = finder.run(order="quality")
fig, ax = finder.plot(
    plan,
    site_coords={q: (q % 4, q // 4) for q in range(opt.p.nsites)},
)
```

`opt.plot_layout(plan, site_coords=...)` is the equivalent convenience wrapper.
Coordinates are optional; tuple-valued site labels are interpreted as `(x, y)`
automatically, and ordinary labels fall back to a 1D line. Install the
optional `viz` profile to enable plotting. A stream-order colorbar is not shown
by default; pass `colorbar=True` only when the MPS-position scale is useful.
The default plot contains visible `0` through `last` order labels but no title,
chain sentence, or other text. The styling follows Quimb's axis-free schematic
drawings while retaining Pepsy's ordinary `(fig, ax)` return value.
Pass `show_order_labels=False` to hide the position labels, or use
`show_chain_label=True` and `show_title=True` for additional annotations.

## Regional RDM errors

Enable `rdm_diagnostics=True` on `run()` to measure RDM errors at the end of
that call. Pass `rdm_regions` as logical site tuples. For example, use an
explicit list, an existing `DmtOptimizer.patches` list in the same logical
order, or all connected regions of size `ell` from
`square_lattice_dmt_regions(lx, ly, mapper=mapper, region_size=ell)`.

```python
regions = [(0, 1, 2), (0, 3, 4)]
opt.run(rdm_diagnostics=True, rdm_regions=regions, progbar=True)
report = opt.get_rdm_diagnostics()
print(report["rms_local_rdm_error"], report["max_local_rdm_error"])
```

For a region $A$, the error is $\|\rho_A - \rho_A^{\mathrm{ref}}\|_F$.
Both RDMs have unit trace and use `auto-hq` contractions. The report also
includes `region_errors` and `worst_region` in logical labels, including after
permutation replay or layout changes. With progress enabled, RMS and maximum
errors are shown alongside `~F` at completion.

The default reference uses circuit light cones to evaluate the unitary gates
in the selected replay order from the open-boundary dense qubit MPS at entry
to `run()`.
For accumulated error across multiple calls, advance an independent reference
under the same gate sequence and pass its state at each checkpoint as
`rdm_reference`.
Use a raw MPS in logical order or an optimizer whose logical layout is
tracked. A supplied reference is also required for sub-MPO and nonunitary
streams. The diagnostic applies to single-state replay with a fixed site set
and is disabled by default.
