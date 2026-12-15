# Exact observable and selected-region DMT protection

Implemented measurement-specific protection in the shared ordinary/Pauli
DMT kernel, retaining the existing protected-SVD and optimized splitting rules.

## Linear construction

At a canonical cut, decompose an observable MPO across its current bond:

$$
O=\sum_\mu O_{L,\mu}\otimes O_{R,\mu},\qquad
a_{\mu,\alpha}=\operatorname{Tr}(L_\alpha O_{L,\mu}),\qquad
b_{\mu,\beta}=\operatorname{Tr}(R_\beta O_{R,\mu}).
$$

For the embedded compression defect ΔM,

$$
\Delta\langle O\rangle=\sum_\mu a_\mu^T\Delta M b_\mu.
$$

Appending all a_mu^T rows to F_L, or all b_mu columns to F_R^T, gives
sufficient hard constraints. The implementation appends conjugate(a_mu)
to its left-vector columns, so their adjoint gives the required transpose;
the right columns contain b_mu without conjugation. Trace remains first.
Both methods reuse the original basis/rank/precision guards and bond cap.
These constraints can preserve more than the single expectation equation;
they do not establish the minimum χ among all scalar-constrained fits.

Ordinary matrix-unit covectors are `omega[(s,t)]=O[t,s]`. Raw Pauli cores
use `Tr(P_mu O)` and retain their per-site factor two. The real orthonormal
Hermitian initializer supplies its physical basis from the fitting layer;
the operator layer does not import fitting orchestration. Complex covectors
on real states use real/imaginary spans, preserving state dtype.

Observable cores and environments are normalized with logarithmic scales.
Each protected channel is independently normalized before rank revelation;
large reciprocal virtual gauge factors must not remove a small channel.
Direction construction and normwise guards operate at bounded scales, while
reported absolute errors restore observable and ordinary-state exponents.

## Ownership and replay

- `_dmt_observables` owns observable validation, coefficient covectors,
  changed-range environments, endpoint augmentation and scaled readouts.
- Workspace copies share immutable snapshot cores and own separate mutable
  environment arrays/lists. Every state write and QR gauge move invalidates
  the affected observable environments alongside identity environments.
- Ordinary optimizer calls refresh supplied MPOs even after raw NumPy writes.
  Persistent `PauliDMT` snapshots at construction or its transactional setter.
- Adjacent updates retain canonical reuse. Nonlocal observable-protected gates
  use the existing exact full-target route; the SWAP helper explicitly rejects
  protected observable workspaces. Interval transfer MPOs remain supported.
- Strict observable constraints reject relaxed fallback. Explicit empty regions
  are accepted with nonempty observables, selecting observable/trace-only
  protection. Legacy omitted-option behavior is retained.
- Sweep and interval reports contain fresh input/output observable errors.
  Bond reports contain local defects; multi-gate Pauli reports aggregate their
  maxima. Finite checks and precision policy remain separate from rank feasibility.

## Geometry and collective measurements

`select_dmt_regions` greedily selects candidate parents covering required
supports. `square_lattice_dmt_regions(required_supports=...)` uses connected
exact-ℓ candidates and records the supports in its canonical JSON cache key.
The MPO optimizer maps logical required supports through its installed layout.
This is not globally optimal set cover or minimum numerical-rank selection.

`PauliMPO.collective_z_squared(N)` builds `(sum Z/N)^2` in N cores of bond
at most three; its unnormalized option builds `(sum Z)^2`. It accumulates
N identities and twice every distinct pair without enumerating pair terms.
Selected vertical/diagonal RDMs alone do not determine this global observable.

See the [public protection guide](../../api/operators/dmt_protection.md) and
[independently checked example](../../../examples/dmt_measurement_protection.py).
Weighted variational penalties and a fully projected global DMRG method remain
separate. DmtOptimizer's new seed options protect the initializer, not every
later nonlinear fit update.

## Numerical/upstream audit

Classification: **adopt** the existing shared hard-subspace construction for
MPO channels; no third-party shim or dependency change.

Installed: Quimb 1.15.0, Autoray 0.11.0, Cotengra 0.8.4,
Symmray 0.5.1.dev5+g2105c828f, NumPy 2.5.2, Torch 2.9.1 and JAX 0.8.2.
Checked `PauliMPO.to_mpo(self)` and Quimb
`gate_sandwich_with_op_lazy_(self, A, *, inplace=True)`, and exercised native
reshape/transpose/einsum/QR/SVD through the actual supported backends.
Symmray and cyclic states/observable MPOs retain explicit capability guards.

Rechecked official [Quimb changes](https://quimb.readthedocs.io/en/latest/changelog.html),
[Autoray](https://github.com/jcmgray/autoray),
[Cotengra changes](https://cotengra.readthedocs.io/en/latest/changelog.html) and
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html).
The unchanged-environment [earlier audit](2026-12-14-dmt-review-fixes.md)
also covers Cotengra documentation and Symmray source. No newer API is required.

Validation and publication status are recorded in the
[session handoff](../../../history/2026-12-14-dmt-measurement-protection.md).
