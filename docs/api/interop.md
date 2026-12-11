# `pepsy.interop`

## Guppy circuits

Guppy definitions can be compiled to a Pepsy-compatible static stream when
they contain a straight-line sequence of standard quantum operations:

```python
from guppylang import guppy
from guppylang.std.quantum import cx, h, qubit
from pepsy.interop import guppy_gate_stream
from pepsy.optimizers import StabilizerMpsSimulator

@guppy
def circuit() -> None:
    q0 = qubit()
    q1 = qubit()
    h(q0)
    cx(q0, q1)
    q0.discard()
    q1.discard()

stream = guppy_gate_stream(circuit)
sim = StabilizerMpsSimulator(stream.n_qubits, stream).run()
```

The default `format="matrix"` is accepted by dense MPS, MPO, PEPS, and
stabilizer-MPS replay. `format="named"` uses Pepsy's named entries where
possible and is useful when inspecting a stabilizer stream. The returned
`GuppyGateStream` is a list, with `n_qubits`, `initial_bits`, and
`measurements` metadata attached.

`angle(x)` in Guppy is converted from half-turn units to radians. Guppy
`MeasureFree` becomes a Pepsy Z-measure event. The fixed-site MPS is retained,
because deleting a measured qubit requires an explicit Pepsy `cap` policy.

The adapter rejects branches, loops, calls, dynamic qubit allocation, dynamic
rotation angles, and unsupported HUGR operations. Such programs need a
trajectory/control-flow executor or should be decomposed into a static circuit
before conversion. It also emits ordinary dense qubit gates; it does not infer
native fermionic or U(1)/U(1)×U(1)/Z2 charge metadata. Native Symmray streams
must still be constructed with Pepsy's symmetry-aware gate builders.

## Gaugy BCH Hamiltonians

`bch_hamiltonian_mpo` converts the ordered BCH logarithm of a fixed splitting
to a Hermitian Quimb MPO. It requires a Gaugy installation with `bch_expansion`.
Pass Pauli exponentials in the same order that the circuit applies them to the
ket, with sites in the chain order. Include signed couplings and substep
fractions in the factors. The adapter applies `dt` through
$H_{\rm BCH}(dt)=i[\log U(dt)]_{\leq 3}/dt$ by default. For symmetric Ising
Strang steps, this includes the $dt^2$ terms in Eq. (S17).
[Digital quantum magnetism on a trapped-ion quantum computer](https://arxiv.org/html/2503.20870v3)

The example uses energy per site. It builds and places the observable MPO
once, measures the reference on the initial state, and reuses both in the fit.

```python
import quimb.tensor as qtn
from gaugy import PauliExponential

from pepsy.backends import infer_backend_converter_from_sample
from pepsy.fitting import DensityFit
from pepsy.interop import bch_hamiltonian_mpo

# psi is the normalized initial complex128 MPS. edges and gates use its chain order.
x_half = PauliExponential.from_pauli_terms(
    [((i,), "X", h) for i in range(psi.L)], prefactor=-0.5j,
)
zz = PauliExponential.from_pauli_terms(
    [(edge, "ZZ", J) for edge in edges], prefactor=-1j,
)
energy = bch_hamiltonian_mpo((x_half, zz, x_half), psi.L, dt=dt, order=3, edges=edges)
energy.multiply_(1 / psi.L)
energy.apply_to_arrays(infer_backend_converter_from_sample(psi[0].data))
e0 = float(qtn.expec_TN_1D(psi.H, energy, psi).real)
fit = DensityFit(chi, solver="dmrg", n_steps=4, observables=((energy, energy_weight, e0),))
for _ in range(n_time_steps):
    psi, info = fit.run(psi, gates=gates, reference_rdms=False, reference_max_bond=2 * chi, return_info=True)
```

The finite-order effective energy is approximately conserved by the
uncompressed circuit. Supply an existing MPO and its reference directly to
the same [DensityFit energy penalty](fitting/local.md#bch-energy-penalty).

### BCH MPO construction and validation

The adapter compiles the exact Pauli sum with dedicated term paths and
reduces the bonds with one canonical SVD sweep. The default
`compression_cutoff="auto"` uses a relative singular value cutoff of
$10^{-12}$ for double precision. Pass a numeric cutoff to control rank
selection or `None` to return the raw MPO. Set
`estimate_compression_error=True` to include relative Frobenius error in
`mpo.pepsy_numerical_compression_report`. The report also records the before
and after bond profiles.

For the periodic folded-chain Ising fixtures with $J=-1$, $h=2$, and
$dt=0.25$, the SVD bonds matched the operator Schmidt ranks at every cut
in the given site order.

| Lattice | Raw maximum bond | SVD maximum bond | Relative Frobenius error |
| --- | ---: | ---: | ---: |
| 4×4 | 76 | 27 | $1.1\times10^{-14}$ |
| 6×6 | 110 | 42 | $1.6\times10^{-14}$ |
| 8×8 | 142 | 54 | $3.2\times10^{-14}$ |

Dedicated paths with delinearization also reached these ranks. SVD was
faster on the 6×6 and 8×8 fixtures in the single-threaded assembly check.
The shared automaton changed the 4×4 operator by 36% in relative Frobenius
norm, and the tested `ham_tn` routes rejected the three-site $ZXZ$ terms.
[Comparison and GPU regression](../../history/2026-12-09-density-fit-bch-energy.md#mpo-rank-selection-follow-up)
