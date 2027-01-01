# Symmetric & fermionic tensors via symmray

[`symmray`](https://github.com/jcmgray/symmray) is a minimal library for
**block-sparse, abelian-symmetric, and fermionic** arrays that look as much like
ordinary ndarrays as possible. It is `autoray`-compatible (blocks can be numpy /
torch / jax / cupy) and is designed to drop into
`quimb.tensor.TensorNetwork` objects — which is exactly what pepsy already uses.
That makes it the natural way to give pepsy PEPS/MPS workflows U(1)/Z2 symmetry
and fermionic statistics without rewriting the algorithms.

Reference implementation paper: Gao, Zhai, Gray, Peng, Park, Liu, Kjønstad, Chan
— *Fermionic tensor network contraction for arbitrary geometries*,
Phys. Rev. Research 7, 023193 (2025).

## Upstream audit and current opportunities

### 2026-12-30 · Graded density truncation

For [native MPO DMT](../../api/operators/mpo_dmt.md#symmray-charge-sectors)
the installed 0.5.0 supports the [graded array operations](https://symmray.readthedocs.io/en/latest/fermionic_arrays.html)
used here. Synchronize lazy phases before reading blocks. Use
`conj(phase_dual=True)` for a scalar expectation gradient with the two
open virtual legs. The adjoint of a whole MPO additionally exchanges
ket and bra and inverts virtual charges. The online guide identifies
a 0.5.1 development version. The index was inaccessible on this check.

**Adopt** the installed charge operations and block indices to filter
transfers in the protected marginal basis. **Prototype** the guarded
Hermitian average with a charge-wise direct sum. **Defer** changes
to Symmray or upstream SVD policies. See the
[tests](../../../tests/test_mpo_fermion_dmt.py) and
[numerical record](2026-12-30-fermionic-dmt.md#orbital-cuts-and-drift).

### 2026-12-30 · Native Hubbard blocks

Checked the [Symmray guides](https://symmray.readthedocs.io/en/latest/index.html),
[Abelian arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html),
[local operators](https://symmray.readthedocs.io/en/latest/fermionic_operators.html),
[linear algebra](https://symmray.readthedocs.io/en/latest/linear_algebra.html)
and [changelog](https://symmray.readthedocs.io/en/latest/changelog.html)
against installed Symmray 0.5.0. The online index identifies a 0.5.1
development build. The [dependency review](2026-12-29-blocked-mps.md#dependency-decisions)
still applies for Quimb 1.16.0, Autoray 0.11.0 and Cotengra 0.8.4.

**Adopt** native sparse fusion, graded contractions, global SVD truncation
and charge checks for [fermionic MPS blocks](../../api/optimizers/fermionic_blocks.md).
The [phase](https://symmray.readthedocs.io/en/latest/fermionic_arrays.html)
and [dummy-mode](https://symmray.readthedocs.io/en/latest/dummy_modes.html)
rules apply to both the state and the norm environments. Quimb's
`make_norm(return_all=True)`, `Tensor.gate` and pairwise `tensor_contract`
preserve the native arrays. Physical input uses `Fermion.local_fock_state`
and the total charge uses `spin_occupations=True`.

**Defer** eager per-sector rank allocation, randomized SVD and flat layouts
for this solver. Global truncation can keep a tied multiplet across the
requested rank. The [regressions](../../../tests/test_ccs_fermionic_mps.py)
check measured ranks, the four spinful symmetries and a Hubbard dimer
after converting the Jordan–Wigner DMRG state with `fermionic_state`.

### 2026-12-18: native fermionic compatibility

The primary validation stack used Symmray `0.5.0`, Quimb `1.16.0`,
Autoray `0.11.0`, and Cotengra `0.8.4`. The
[package metadata](../../../pyproject.toml) lists the declared dependency ranges.
The staged-source regression selection passed 780 tests with 92 skips.
All nine periodic 3×4 native Hubbard DMRG cases also passed.
With Quimb `1.15.0` and the same Symmray, Autoray, and Cotengra versions,
the focused graded patch, D2BP, PEPS simple-update, and NumPy SRCMPS suite
passed 45 cases with 16 optional skips.
On the primary stack, the CPU Torch `2.14.1` and JAX `0.11.2` selection
passed 27 cases covering exact and BP patch batches, Torch SRCMPS, and
the JAX fermionic model backend.

| Workflow | Layout and execution |
| --- | --- |
| Native PEPS evolution | Sparse U(1), U(1)×U(1), and Z₂ gates preserve grading. Compatible fixed-size flat Z₂ simple updates use `cutoff=0`. Reduced or unequal sector sizes and cutoff-based two-site splits use sparse arrays. |
| PatchContract | Exact sweeps retain grading on open outputs and across disconnected components. Native scalar batches run individual sweeps and stack their scalars. |
| PEPS, MPS, and irregular-graph D2BP | The 2-norm expansion consumes the original state and a region cover. Plain and relay BP preserve native sparse charge maps and uniform flat Z₂ indices. |
| Native MPS replay | `MpsOptimizer` uses sparse Symmray arrays. Native two-site gate streams use graded swap-and-SVD for `direct`, `src`, `srcmps`, `zipup`, and `dm`. On NumPy and Torch, `guess-src` builds a native random-MPS sketch and uses graded QR for FIT initialization. JAX traceable DMRG2 uses direct initialization at zero cutoff. |

When comparing native fermions with a Jordan–Wigner reference, specify the
site order explicitly. Quimb 1.16.0 defaults `fermi_hubbard_from_edges` to
interleaved spin modes. `order="blocked"` selects the previous ordering.
Pepsy accepts physical Fock occupations as `(n_up, n_down)`; its raw
Symmray U(1)×U(1) and Z₂×Z₂ charges use `(n_down, n_up)`.
[Quimb 1.16.0 release notes](https://quimb.readthedocs.io/en/latest/changelog.html#v1-16-0-2026-11-09).

**Adopt:** explicit graded phases for two-site diagonal gates, uniform
complete charge sectors for fixed-size flat SVD, native sparse conversion
for reduced charge axes, and graded QR for native SRCMPS initialization.
**Compatibility correction:** align only sparse BP charge maps and validate
flat message indices using their native dimensions and duality.
The [PEPS](../../../history/2026-12-18-peps-symmray-alignment.md),
[PatchContract](../../../history/2026-12-18-patch-contract-review.md),
and [MPS](../../../history/2026-12-18-native-src-fit-comparison.md)
validation records include the reference models and measured accuracy.

[Symmray block layouts](https://symmray.readthedocs.io/en/latest/block_layout.html) ·
[Graded array conventions](https://symmray.readthedocs.io/en/latest/fermionic_arrays.html) ·
[Symmray PEPS constructors](https://symmray.readthedocs.io/en/latest/tensor_networks.html)

### 2026-11-13: cross-domain development compatibility

The installed Symmray and Quimb revisions match their GitHub `main` heads
at review time. The [cross-domain audit](2026-11-13-upstream-domain-alignment.md)
checks VMC/gradients, fermionic PEPS/PEPO/MPS, trees, TreeMPO, and Pauli MPOs.
It records the empty BP correction fix and separates supported sparse/flat
paths from small CPU-only packed-layout prototypes.

### 2026-11-13: native gate exponentials and one-site FIT

Rechecked Symmray `0.5.1.dev2+g20035beb7`, Quimb
`1.16.1.dev1+g3371ff40c`, Autoray `0.11.1.dev17+g7a474cab3`, and Cotengra
`0.8.4.dev8+g646239731`. **Adopt:** public native zero-block filling before
matrix fusion/exponentiation, and upstream NumPy `stop_gradient` dispatch.
**Compatibility correction:** establish native canonical form without a dense
identity scan. Graded FIT now checks each environment leg's actual dualness.
The [dated repair record](2026-11-13-native-fermion-gates-fit.md) separates
the gate and FIT defects, current dependency checks, and replay validation.

### 2026-10-01: native tree factor sampling

Rechecked Symmray `0.4.1.dev7+g83fb22865`, Quimb
`1.15.1.dev66+ge927f06e1`, Autoray `0.11.1.dev3+g1b476b305` and Cotengra
`0.8.3.dev7+g1d7fd333f` in this device's selected environment. The
[tree factor audit and evidence](2026-10-01-tree-native-factor-improvements.md)
records public projection/copy/conjugation signatures, official upstream
sources and unavailable documentation pages. **Adopt:** existing lossless
native tree QR, graded centre norms and exact prefix sharing. **Compatibility
correction:** scalar extraction and graph-preserving native normalization.
**Defer:** dependency upgrades and new upstream algorithms. Earlier entries
describe their own environment/version audits and remain historical evidence.

### 2026-09-26: symmetric MPO builder extraction

The installed versions remain Symmray `0.4.1.dev8+gc45f91457`, Quimb
`1.15.1.dev66+ge927f06e1`, Autoray `0.11.1.dev3+g1b476b305`, and Cotengra
`0.8.3.dev7+g1d7fd333f`. Reused the same-task upstream review below and
rechecked installed `symmray.utils.from_dense`, `MatrixProductOperator`, and
`MatrixProductOperator.compress` signatures. Array construction still accepts
the existing index maps, duals, fermionic flag, and operator charge; compression
continues to receive the existing cutoff and maximum-bond options.

- **Compatibility shim:** lazy historical builder attributes in
  `tensors.symmetric` resolve to `operators._symmetric_mpo`. Both import orders
  and old pickle globals are checked with Symmray unavailable.
- **Defer:** dependency upgrades and new upstream algorithms. Native grading,
  Jordan-Wigner strings, compression policy, and backend conversion order are
  unchanged. Shared charge/basis/mapping helpers remain in `tensors.symmetric`.

### 2026-09-25: model, diagnostic, and MPS helper extraction

Rechecked the installed versions below: all four remain unchanged. Reused
the same-task Symmray audit and inspected the installed local-element builder,
`tensor_network_1d_compress`, `gate_nonlocal_`, and `gate_with_submpo_`
signatures. Reviewed the [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html),
[Cotengra changelog](https://cotengra.readthedocs.io/en/latest/changelog.html),
and [Autoray repository](https://github.com/jcmgray/autoray).

- **Compatibility shim:** lazy historical model and diagnostic attributes in
  `symmetric.py`; direct aliases for the relocated MPS helpers. Old serialized
  model and stream-plan class paths still resolve to the same classes.
- **Defer:** new upstream behavior and dependency upgrades. Existing Quimb
  cutoff/seed/interior-compression policies and native fermion conventions are
  retained. AST comparison confirms all 196 non-facade symmetry definitions,
  all 20 MPS top-level definitions (including the entire optimizer class), and
  all three previously extracted state classes are unchanged.

### 2026-09-25: state implementation extraction

Installed versions checked for this refactor: Symmray
`0.4.1.dev8+gc45f91457`, Quimb `1.15.1.dev66+ge927f06e1`, Autoray
`0.11.1.dev3+g1b476b305`, and Cotengra `0.8.3.dev7+g1d7fd333f`.
Inspected the installed edge-based and PEPS random-constructor signatures and
the native local-operator builders/charge-index maps. The state wrappers retain
their existing backend callbacks, physical sectors, charge patterns, and
constructor options; their class bodies are unchanged by AST comparison.

Reviewed the official Quimb and Cotengra changelogs, Cotengra documentation,
Autoray repository, and Symmray repository/metadata. Symmray's Read the Docs
index, array guide, and changelog were unavailable through the web reader;
installed source and the official repository supplied the capability boundary.
No upstream package or numerical policy was changed.

- **Compatibility shim:** historical `symmetric.SymMPS`, `SymPEPS`, and
  `_SymState` attributes resolve lazily to the extracted state classes. This
  preserves imports and loading old pickle class paths without an eager cycle.
- **Defer:** adoption of new upstream constructor, contraction, and conversion
  behavior. This is an ownership refactor, not a numerical upgrade.

### Earlier capability audit

This note is the human-readable companion to the native fermion skill. Before
changing native Symmray code, check the [latest
documentation](https://symmray.readthedocs.io/en/latest/index.html), the
[official changelog](https://symmray.readthedocs.io/en/latest/changelog.html),
and the installed package. Record what was checked here so a future agent can
tell verified behavior from a proposed design.

Audit date: **2026-08-31**. The shared Python 3.12 environment reports
`symmray 0.3.2.dev6+ga17699db6`. This is a development build, so a documented
feature still needs an installed-API probe and a focused regression before it
becomes a Pepsy dependency or changes a native execution path.

The most useful current upstream directions are:

| Symmray capability | Why it matters to Pepsy | Adoption status |
| --- | --- | --- |
| `.to(backend=..., dtype=..., device=...)` | Gives one public route for explicit block/backend conversion. | Adopt in a future adapter; never use it for silent coercion or densification. |
| Python Array API and Autoray dispatch | Reduces private NumPy/Torch/JAX type checks in generic tensor code. | Adopt for new backend-generic code. |
| `tensordot(mode="fused")` / `tensordot(mode="blockwise")` | Makes the performance/sparsity tradeoff explicit. Fused can fill missing blocks; blockwise costs more Python overhead. | Adopt as a documented policy choice and benchmark before changing defaults. |
| Pairing-capable local Hubbard builders and coordination arguments | Could simplify future pairing, BCS, and PEPO terms. | Prototype only after matching Pepsy basis order, operator order, and charges. |
| `to_pytree`/`from_pytree`, `from_blocks`, and native truncated linalg drivers | Useful for checkpointing, autodiff, and GPU work without flattening the network. | Prototype behind focused reconstruction and gradient tests. |

The practical lesson is that Symmray is becoming a better backend boundary,
not a reason to remove Pepsy's model-facing API. `Fermion` should continue to
own the simple user vocabulary while delegating graded algebra, charge
selection, phase tracking, and block operations to public Symmray APIs.

## Design and implementation guidance

When adding a native feature, keep the following boundaries visible:

1. **Metadata first.** Resolve local basis, symmetry, charge, duals, labels,
   and dummy modes before choosing a contraction or linalg route. A dense
   numerical match is not sufficient if these invariants are lost.
2. **Choose contraction mode deliberately.** Use `fused` for compatible,
   performance-critical block structures after measuring memory behavior. Use
   `blockwise` for sparse, mixed-backend, or metadata-sensitive operands. In
   both cases let Symmray prepare and synchronize fermionic phases.
3. **Keep conversion explicit.** A Pepsy `to_backend` callback or an explicit
   Symmray `.to(...)` call may move blocks. No native route should silently
   convert Torch/JAX data to NumPy or densify a block-sparse tensor.
4. **Separate native and compatibility representations.** Jordan--Wigner or
   bosonized objects remain useful for reference and selected hot paths, but
   they must not replace native graded terms or hide a phase mismatch.
5. **Adopt upstream features in small slices.** For each candidate, add one
   native-vs-dense check, one metadata check, and one backend check before
   wiring it into MPS, PEPS, or SymDMRG2.

## Maintenance loop

At the beginning of future Symmray-native work:

1. Read the docs and changelog links above and compare them with the installed
   `symmray.__version__`.
2. Inspect the installed implementation of any changed API, especially
   `fermionic_local_operators`, phase preparation, contraction modes, and
   linalg drivers.
3. Classify changes as **adopt**, **prototype**, or **defer**. Update this
   audit with the date and reason; do not treat a release headline as a code
   change request.
4. Run the closest Symmray/fermion regression and the repository lint gate.
5. Re-check MPS, PEPS/PEPO, and SymDMRG2 separately when the change touches
   contraction ordering, QR/SVD, backend conversion, or debosonization.

The 2026-08-31 MPO audit also confirmed that native Quimb contraction fuses
Symmray physical legs into packed charge sectors. Pepsy's MPO boundary now
passes explicit physical `index_maps` to Symmray when converting the fused
result to dense, restoring computational-basis order without changing the
native block representation. This adopts the installed public API and is
covered by an interior-support MPO regression.

This gives the agent a repeatable upgrade path while keeping design intent
readable for a human maintainer.

## 2026-09-01 paper and GPU VMC audit

The paper identifies static tensor shapes as the key requirement for GPU VMC.
Its flat finite-cyclic representation, branchless fermionic phase tables,
export-vmap-compile pipeline, and cached boundary-MPS reuse are implemented
in the authors' vmc_torch repository. General variable-sector U1 arrays are
explicitly outside the same flat GPU path.

Pepsy already uses flat Symmray Z2 arrays for the JAX-jitted NetKet fermionic
path, while U1, Z2Z2, and U1U1 retain sparse non-jitted fallbacks. Pepsy's
Torch path now adopts the compatible execution design through the opt-in
TorchPEPSAmplitude.export_and_compile method. It compiles exact amplitudes
and stable log amplitudes for a fixed walker batch, and pads changing
Metropolis proposal subsets to that batch before discarding auxiliary rows.

The intentional boundaries are: fixed-shape compilation is adopted for exact
dense and flat-Z2 Torch amplitudes; compiled boundary-MPS environment and
one-/two-row or one-/two-column geometry-class reuse is now an opt-in dense
Torch prototype; ordinary eager/vmap/serial paths remain the default; and
general U1/U1U1 flattening is deferred. The compiled boundary path uses
Quimb's `full-bond` environment mode because the current MPS compression
route exposes data-dependent SVD shape guards to `torch.export`; it therefore
needs numerical benchmarks before becoming a default.
The Python 3.12 audit environment reports Torch 2.6.0, Symmray 0.3.1, and
NetKet 3.22.3. Upstream APIs were probed and the design was adapted to
Pepsy's basis ordering, parameter pytree, and contraction fallbacks.

## Core objects

- **`AbelianArray`** — block-sparse symmetric array with four parts:
  1. `.indices` — a `BlockIndex` per axis (charge distribution + `dual` flag).
  2. `.charge` — overall charge selecting allowed sectors.
  3. `.blocks` — dict mapping each non-zero sector → a raw (numpy/torch/…) array.
  4. `.symmetry` — how charges combine / negate / which are valid.
- **`BlockIndex`** — `.chargemap` (charge → size) and `.dual` (bool).
  Convention: `dual=False` flows **outwards / +ve / ket-like**;
  `dual=True` flows **inwards / −ve / bra-like**.
- **`FermionicArray`** — subclass of `AbelianArray` implementing the
  graded/Grassmann approach: a parity per charge plus `dual` lets all fermionic
  swaps and sign phases be handled *locally*. Phases are tracked lazily
  (`.phases`) on transpose/fuse/conj/tensordot/trace/decompositions and applied
  via `phase_sync`. Odd-parity tensors use `label` + `dummy_modes` to keep global
  phases correct.

## Symmetries & linalg available

- Symmetries: `Z2`, `U1`, `Z2Z2`, `U1U1` (plus custom via `symmray.symmetries`).
- Linalg matches numpy where possible, with TN-specific drivers Quimb uses:
  `svd_truncated`, `eigh_truncated`, `qr_stabilized`,
  `svd_via_eig_truncated`, `svd_rand_truncated`, `qr_via_cholesky` — all accept
  an `absorb` kwarg controlling where singular/eigen values go. Configure
  native Torch PEPS autodiff through the canonical
  `register_torch_linalg(..., quimb_split_drivers=True)` call. Its QR/LQ path
  uses the zero-safe `phase(0)=1` convention, preserving exact splits for
  rank-deficient native fermionic blocks. A QR pivot at or below the shared
  scale-relative epsilon uses a regularized VJP, so near-singular blocks stay
  finite without suppressing the full local PEPS gradient; only an exactly
  zero block takes the zero-VJP convention.
- Key array ops: `conj`, `reshape`, `tensordot` (`mode="fused"` or
  `"blockwise"`), `trace`, `transpose`, plus `fuse` / `multiply_diagonal`.

## Ready-made constructors (integrate fast)

`symmray` provides quimb-`TensorNetwork` constructors and Hamiltonians:
- Networks: `PEPS_abelian_rand`, `PEPS_fermionic_rand`,
  `TN_abelian_from_edges_rand`, `TN_fermionic_from_edges_rand`.
- Hamiltonians: `ham_tfim_from_edges`, `ham_heisenberg_from_edges`,
  `ham_fermi_hubbard_from_edges`, `ham_fermi_hubbard_spinless_from_edges`.
- Local fermionic operators: `fermi_hubbard_local_array`,
  `fermi_hubbard_spinless_local_array`, number/spin operators, and builders
  `build_local_fermionic_array` / `build_local_fermionic_elements`.

## How it bridges into pepsy

- **Optional dependency:** add `symmray` as an extra in `pyproject.toml`
  (`[project.optional-dependencies] symmetry = ["symmray"]`) and gate tests with
  `pytest.importorskip("symmray")`.
- **Backend recognition:** `pepsy.backends` should treat symmray arrays as a
  valid autoray backend and **never silently densify** their block structure;
  route decompositions to symmray's linalg.
- **Tag bridge:** pepsy lattice tags (`X{i}`, `Y{j}`, `I…`) and leg conventions
  (`k…` for ket legs, `b…` for bra/operator-output legs) must map onto symmray's
  `dual`:
  - `k…` (ket, outward) ↔ `dual=False`
  - `b…` (bra, inward)  ↔ `dual=True`
- **Conjugation phases (fermions):** `.conj()` applies `phase_permutation` by
  default. If a network has *both* bra- and ket-like dangling legs (e.g. norms,
  cluster/infinite settings), the dangling dual legs of the conjugated network
  must be **explicitly phase-flipped** — this is the main correctness pitfall to
  cover with tests.

## What to validate

- Abelian (`Z2` / `U1`) PEPS norm `⟨ψ|ψ⟩` matches a dense contraction on a tiny
  lattice.
- Fermionic norm and a small Fermi–Hubbard energy match ED on a 2×2 patch,
  exercising `label`/`dummy_modes` phase tracking and the conjugation phase-flip.

For the repaired finite-chain Fermi-Hubbard MPO bridge, see
`fermionic_mpo.md`. The important convention is that a native
fermionic Symmray MPS must be bosonized into the same Jordan-Wigner gauge as the
bosonic MPO before direct MPO energy evaluation.

## Other libraries (for comparison)

`abeliantensors`, `yastn`, `pyblock3`, Google `TensorNetwork`, `grassmanntn`,
`TensorKit.jl`. symmray's distinguishing trait is the *local* graded-algebra
treatment of fermions plus tight `quimb`/`autoray` integration, which is why it
fits pepsy with minimal glue.
