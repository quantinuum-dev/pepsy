# Tensor constructors

## Haar states and real product states

`haar_random_state(L, ...)` draws one normalized, fully entangled complex
Haar vector of dimension `2**L`. Its default `L_max=20` guard is unchanged.
Larger explicit limits require a positive `max_dense_bytes` budget:

```python
from pepsy.tensors import haar_random_state

state = haar_random_state(23, L_max=23, max_dense_bytes=2**30, seed=7)
```

The preallocation estimate is six dense complex vectors. This guards this
constructor only; later MPS decompositions, exponential actions and replay
have separate workspace costs. A budget does not change the distribution,
dtype, seed or requested system size.

`hrs_to_mps`, `hrs_to_peps`, and `hrs_to_ttn` create ordinary products of
single-qubit Haar states when `fermion` is omitted. Like `haar_random_state`,
they require a complex dtype: a real cast would discard relative phases and
can change the norm. The same rule applies to explicit `haar_params`.
Complex seeded samples retain their existing values. Native `fermion=...`
random-state constructors retain their own dtype rules.

For a real product state, use the corresponding `ps_to_*` constructor:

```python
from pepsy.tensors import hrs_to_peps, ps_to_peps

haar = hrs_to_peps(2, 3, dtype="complex128", seed=7)
real_product = ps_to_peps(2, 3, dtype="float64", theta=0.31)
```

`ps_to_*` uses the local vector `[cos(theta), sin(theta)]`; it does not
sample the complex Haar ensemble. Older real-dtype `hrs_to_*` calls that
discarded phases now raise `TypeError` with this alternative.

Ordinary `ps_to_mps` builds its bond-one tensors directly, without seeding or
consuming a random generator. This also avoids shared-generator races during
parallel trajectory initialization. Its `seed` argument still controls the
separate Fermion-aware construction.

## Fermionic density operators

Use the same `Fermion` and physical occupations to initialize an MPS
and its bond-one density operator. Spinful pairs are always `(n_up, n_down)`.
A sequence follows chain order. Integer mappings are read by site index.
The optional `site_charge` uses native Symmray charge order.

```python
from pepsy.tensors import Fermion, ps_to_mps, ps_to_mpo, trace_mpo

f = Fermion(spinful=True, symmetry="U1U1")
initial = [(1, 0), (0, 1), (1, 0)]
ket = ps_to_mps(3, fermion=f, occupations=initial)
rho = ps_to_mpo(3, fermion=f, occupations=initial)
print(trace_mpo(rho))  # 1 even for an odd particle number
print(trace_mpo(rho, f.observable("number_down"), 1, normalize=True))
```

The native projector requires an open chain, `chi=1`, zero noise and
`theta=0`. Every local ket and bra leg retains the full charge map.
The default preparation follows `f.half_filled_occupations(L)`.
An explicit `to_backend` takes priority over the model's converter.

`trace_mpo(mpo, operator=None, where=None, *, normalize=False)` contracts
an open MPO with one tensor per site. Supply a local operator
with its outputs first and sites in operand order to obtain
$\mathrm{Tr}(\rho O)$. For a dense MPO a matrix is also accepted.
Spectators are traced locally. For fermions the parity correction on
the outgoing legs gives the physical trace, including in odd sectors.
The support may contain any distinct sites, including the four spin
orbitals of a pair transfer. All selected physical legs remain open until
the final contraction, so memory grows exponentially in the support size.
Normalization divides by $\mathrm{Tr}(\rho)$ and cancels the network
exponent before rescaling. See [Hubbard replay](../optimizers/mpo.md#native-hubbard-replay)
for protected evolution with `MpoOptimizer`.

## Lazy operator alignment

`tns_align(state, operator)` joins labelled tensor networks without flattening
them or mutating either input. State physical indices use `k...`; operator
outputs use `k...` and inputs use `b...`. The result retains the state's
physical output names. Both networks must carry their lattice/site tags.

`transpose=True` instead connects the state to the operator's `k...` legs,
applying the transposed operator. Use it only for an intentionally transposed
representation; it does not repair ordering errors in older gate streams.

## Explicit MPS-to-TTN conversion

`pepsy.tensors.mps_to_ttn` (also `pepsy.mps_to_ttn`) converts an existing
entangled MPS onto a `TreePlan`. Unlike `ps_to_ttn`, it preserves the input
state rather than creating a new product state.

```python
import pepsy as py

plan = py.TreePlan.from_order([0, 2, 4, 1, 3, 5], structure="balanced")
exact_tree = py.mps_to_ttn(p0, tree=plan, chi=None)
small_tree = py.mps_to_ttn(p0, tree=plan, chi=2)

engine = py.TreeOptimizer(
    gates, tree=plan, state=exact_tree, chi=60,
    mode="dmrg1", fit_n_iter=8, run=False,
)
engine.run()
```

Here `p0` is a six-site Quimb MPS and gate site labels retain their original
meaning. The leaf order chooses the tree geometry; it does not permute the
physical state. A plan with an optional physical root and arbitrary arity
is also supported. Omit `tree` for a balanced tree in MPS site order.

| Argument | Meaning |
| --- | --- |
| `chi=None` | Lossless QR conversion, up to floating-point roundoff. No cutoff, implicit normalization, or truncation. |
| `chi=k` | Cap every TTN bond at positive integer `k`, using sequential environment-aware density-matrix projections. |
| `optimize="greedy"` | Contraction-path policy. A Quimb/Cotengra optimizer can be supplied explicitly. |
| `max_intermediate_elements=2**26` | Raise `MemoryError` before a planned contraction intermediate or density matrix exceeds this many elements. `None` disables this guard. |
| `node_tag_id="N{}"` | Structural node tags; must not collide with the source tensor tags. |

The required rank of a tree bond is the Schmidt rank across that tree's
physical-site partition. Consequently, `chi < p0.max_bond()` can still be
exact, while `chi == p0.max_bond()` need not be. Exact TTN bonds can be
larger than the source MPS bonds. The finite-cap algorithm does not promise
the globally optimal TTN approximation or a monotonic fidelity curve as
`chi` changes.

Both paths leave `p0` untouched and preserve its physical index/site-tag
formats, source tensor tags, backend, dtype, device, extracted exponent,
and global phase convention. The result is canonical toward the root.
Finite-cap projections can reduce the norm; no renormalization conceals
that loss. Open and cyclic MPS are accepted, with one tensor per physical
site and labels `0 .. L-1`. Dense NumPy, Torch, CuPy, and JAX arrays are
supported. Symmray and fermionic MPS require a graded converter and are
explicitly rejected by this API.

There is no separate dense statevector handoff and the finite-cap path
does not construct the full exact TTN first. Unfavorable partitions or
large tree arity can nevertheless require large tensors or expensive
contractions. The resource guard limits individual planned arrays, not
total memory or QR/eigensolver workspace; it never silently changes `chi`.

For MPS/tree replay comparisons, perform conversion before starting the
replay timer. Check the initial conversion fidelity separately when using
a finite cap, so its approximation error is not attributed to replay.

## Explicit MPS-to-TreePeps conversion

For a lattice-embedded tree whose every site carries a physical index, use
`pepsy.tensors.mps_to_treepeps` with an explicit `TreePepsPlan`:

```python
peps_plan = py.TreePepsPlan.from_shape((2, 3), tree_order="row-major")
tree_peps = py.mps_to_treepeps(p0, plan=peps_plan, chi=None)
```

`chi=None` is lossless up to floating-point roundoff. A finite `chi` is an
explicit nested reduced-density projection and can be approximate; it never
silently relayouts an entangled state or normalizes it. The result is a real
`TreePeps` with its canonical region recorded at the plan root.
