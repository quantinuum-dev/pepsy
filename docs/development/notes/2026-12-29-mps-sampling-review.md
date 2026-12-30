# MPS spin decoding and replay checks, 2026-12-29

The [earlier optimizer review](../../../history/2026-12-29-star-compression.md)
identified ten failures in the MPS backend and sampler tests. They also
occurred without the blocked simulator.

## Native spin order

**Adopt** the physical order defined by
[`Fermion.local_fock_state`](../../../src/pepsy/tensors/symm_fermions.py).
Symmray 0.5.0's `get_spinful_charge_indexmap(symmetry)` assigns
$(0,1)$ to the up state for U1U1 and Z2Z2. These native tuples
store down first. For U1, sector one holds up at offset zero and
down at offset one. Z2 groups empty and double before up and down.

The [decoder](../../../src/pepsy/sampling/mps.py) shared by MPS and tree
sampling now returns physical $(n_\uparrow,n_\downarrow)$ pairs for
all four symmetries. Raw samples still index the physical tensor leg.
[MPS tests](../../../tests/test_sampler.py) compare each spin column to
the diagonal of the corresponding native number observable. The
[tree tests](../../../tests/test_tree_sampler.py) check the original
product occupations with and without chunking. The odd-length U1U1
sector test explicitly translates its target occupations before
summing native charges.

## Norm tracking

**Adopt** the existing CPU LAPACK recovery checks in Torch 2.14.1.
The [transfer test](../../../tests/test_mps_gpu_backend.py) permits
boolean inspection only inside that finite-factor check on CPU and
retains Quimb's separate adaptive rank selection boundary. It exercises
all six modes on both CPU and CUDA, checking for one final status read.
The recovery check must never receive a CUDA factor.

The three-step complex64 test without stabilization gave these losses.
The second column comes from the optimizer. The third computes
$1-\|\psi_f\|^2/\|\psi_0\|^2$ with complex128 reductions on the
actual dense input and output of each replay.

| Backend | Recorded loss | Dense loss |
| --- | ---: | ---: |
| NumPy 2.5.5 | 0.104269627 | 0.104269328 |
| JAX 0.11.2 on CUDA | 0.104264684 | 0.104264441 |

The cross-backend difference was already present in the states.
Each ledger agreed with its own dense loss within $3\times10^{-7}$.
Tests compare all individual losses to CPU within $3\times10^{-6}$
and each unrestored total to its dense loss within $10^{-6}$.
Stabilized runs retain the cumulative CPU comparison. The replay
algorithm, dtype policy and upstream registrations are unchanged.
