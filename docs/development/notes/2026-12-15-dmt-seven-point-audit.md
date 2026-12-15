# Seven-point MPO DMT configuration audit

Verified the requested region, cache, protection, backend and error controls;
changed sandwich error measurement to default to false.

## Findings

| Requirement | Checked behavior and limits |
| --- | --- |
| 1. All connected ℓ-site regions | `square_lattice_dmt_regions(..., region_size=ell)` enumerates every connected subset of exactly ℓ physical sites, including straight, bent, branched and cyclic shapes. Nearest-neighbor physical edges define connectivity; periodic edges wrap the lattice. Explicit `required_supports` requests a selected cover instead of the complete inventory. |
| 2. Cached regions and cut selection | Canonical JSON keys separate geometry, size, mapping, storage order, boundaries and budget. Candidate inventories are reused across selected supports. Cut plans index only crossing regions and share immutable string plans. Numerical vectors and ranks are rebuilt after writes. `smallest` is the default smaller-half heuristic; `min_cover` minimizes physical-string count, while `rank_aware` scores a bounded set of covers using current virtual ranks. Neither promises globally minimum numerical rank. |
| 3. Protected MPO lists | `protected_observables=[O1, O2, ...]` or replay's `dmt_protected_observables` protects every supplied measurement through compression. At each lossy cut, native MPO endpoint environments add sufficient protected directions. `observable_side="auto"` selects the smaller added rank. This is one global list evaluated at each cut, not an explicit cut-to-list mapping API. Exact protection requires strict mode and sufficient chi. |
| 4. Specific regions | `regions=[(...), ...]` or `dmt_regions` accepts explicit storage-position sets, including disconnected sets. These replace the implicit chain triples. Geometry helpers can select connected parent regions covering requested supports; `opt.dmt_lattice_regions` accounts for installed logical/storage layout. `regions=()` with nonempty observables requests observable/trace-only protection. |
| 5. Canonical information | Owned canonical workspaces and stable `info_c` dictionaries survive matching replay/interval calls. One-site actions move the center only as needed and do not truncate; adjacent calls split only their bond. Norm-proxy samples use the known canonical center instead of a full norm contraction. Tensor identity/version, index order, dtype/device, exponent and option changes invalidate reuse. This is safe reuse, not a proof of minimum QR work: explicit full compression/sandwich rebuilds, and nonlocal observable replay retains the full-target route. Raw NumPy buffer edits require `sync_canonicalization()`. |
| 6. Native backend arrays | Dense NumPy/Torch/JAX tensor arithmetic uses Autoray dispatch or native array operations such as matmul. Geometry and physical-string matching use Python/NumPy/SciPy host metadata; rank/report decisions read scalars. Torch's optional SciPy factorization policies/fallbacks are configurable. The strict native test disables them and blocks numerical-array conversion and host matrix factorizations. Native Symmray DMT is explicitly unsupported. |
| 7. Optional efficient errors | Replay's `dmt_measure_errors=False` and ordinary manual methods' `measure_errors=False` leave RDM/global distance fields `None`. A single flag enables peak/RMS RDM Frobenius errors and global Hilbert–Schmidt distance together. Independent RDM-only/global-only switches are not exposed. Preservation verification is separate: manual compression/sandwich retain `check_regions=True`; replay/interval defaults are false. |

The owner APIs are [geometry and measurement protection](../../api/operators/dmt_protection.md)
and [MPO replay/manual updates](../../api/optimizers/mpo.md). The implementation
owners are [geometry](../../../src/pepsy/operators/pauli_dmt_geometry.py),
[cut plans and measurements](../../../src/pepsy/operators/_pauli_dmt.py),
[observable environments](../../../src/pepsy/operators/_dmt_observables.py), and
[canonical cache orchestration](../../../src/pepsy/optimizers/mpo/dmt.py).

## Corrected default and measurement cost

`MpoOptimizer.apply_mpo_sandwich` was the exception: it defaulted to
`measure_errors=True`. It now defaults to false as requested. A requested report
alone still does not enable error measurements. Existing numerical measurement
tests now explicitly pass `measure_errors=True`.

New call-guard regressions cover compression, sandwich, interval and replay,
with full preservation checks both on and off. They forbid the optional
RDM/global error routines, confirm all unmeasured fields are `None`, and forbid
regional scans as well when `check_regions=False`. Both sandwich variants
failed before the default repair; all eight cases pass afterwards.

With measurements enabled, errors refer to each current exact post-gate
target, not an uncompressed full-trajectory reference:

$$
{\color{blue}\epsilon_R}
=\left\|\operatorname{Tr}_{\bar R}
(\rho_{\rm out}-\rho_{\rm target})\right\|_F,\qquad
{\color{purple}\epsilon_{\rm global}}
=\|\rho_{\rm out}-\rho_{\rm target}\|_{\rm HS}.
$$

Strict full sweeps share their original/final RDM scans between measurement
and preservation verification. Overlapping regions share partial contractions
inside each scan. Global error uses a QR-canonicalized difference MPO without
a global dense operator or cancellation-prone overlap subtraction. Ordinary
full sweeps avoid repeating the optional RDM measurement at every bond.

## Native combined test

Four new Torch/JAX cases combine all connected three-site regions on a 2×3
lattice, a two-MPO observable list, genuinely lossy chi=48 compression and a
warm one-site replay. Both measurement choices are checked. They block
numerical array conversion through NumPy/Autoray and NumPy/SciPy matrix QR/SVD;
Torch explicitly uses native CPU SVD/QR with SVD fallback disabled. They then
forbid workspace/target reconstruction for the warm replay and verify stable
`info_c`, actual center, protected dense marginals/expectations and optional
error distances against independent readout. All four cases passed.

JAX `item()` internally calls `np.asarray` even for a 1×1 scalar trace result.
The guard therefore permits size-one reporting values while rejecting native
numerical arrays; this is a host scalar read, not a matrix contraction fallback.

Existing exhaustive connected-subset, cache-invalidation, minimum-cover,
rank-aware, physical-region, measurement and canonical-replay regressions are
included in the focused domain validation. Final results are recorded in the
[handoff](../../../history/2026-12-15-dmt-seven-point-audit.md).

## Example controls

```python
regions = opt.dmt_lattice_regions(mapper, region_size=ell)
result = opt.run(
    dmt_regions=regions,
    dmt_region_selection="min_cover",
    dmt_protected_observables=protected_mpos,
    dmt_measure_errors=False,
    dmt_check_regions=False,
)
```

Supply `dmt_regions=[(0, 3, 5), (1, 4)]` instead for specific storage regions.
Set `dmt_measure_errors=True` to collect both RDM and global distances. The
`dmt_check_regions` flag independently enables full preservation verification.
