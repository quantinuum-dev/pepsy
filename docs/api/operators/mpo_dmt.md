# Protected SVD for ordinary MPO tensors

Use `compress_mpo_dmt` to reduce ordinary ket/bra MPO bonds while preserving
local reduced operators. **Protected SVD remains the direct compression
method**; it does not invoke a gradient optimizer.

```python
import quimb.tensor as qtn
from pepsy.operators import compress_mpo_dmt

rho = qtn.MPO_identity(6) / 64
rho_small, report = compress_mpo_dmt(
    rho, max_bond=16, cutoff="auto", return_report=True,
)
```

The default protects every contiguous window of three sites (the whole chain
for lengths below three). Alternatively, pass `regions=[(0, 3), (1, 4)]` to
preserve those reduced operators. Region entries are **MPO positions**;
[`square_lattice_dmt_regions`](../optimizers/pauli_dmt.md#2d-regions-and-physically-local-gates)
builds physical neighborhoods for a 2D lattice mapped to an MPO.
Larger regions can require much larger protected bond budgets.
For **all connected ℓ-site regions**, use `region_size=ell`
in that helper. The [physical-region guide](pauli_mpo.md#physical-lattice-regions)
defines connectivity, periodic seams, storage mapping and enumeration budgets.
With explicit regions the default split is `"optimized"`. With implicit
chain triples it is `"protected-svd"`. Set `truncation` to override either choice.

[`complete_dmt_regions`](pauli_mpo.md#physical-lattice-regions) adds explicit
required supports to an inventory while eliminating contained requests.
Ordinary and Pauli DMT use the same geometry and numerical planning rules.
Repeated sweeps with the same normalized region inventory and selection reuse
the physical protection plan. Each sweep builds its protected vectors from
the current MPO.
The [robustness study](../../development/notes/2026-11-20-dmt-robustness.md)
records the scoped Accelerate QR workaround, exact-split shortcut,
rank-aware plan cache and matched convergence/positive-factor controls.

The original-paper path is `variant="density"`, `truncation="protected-svd"`,
and `constraint_mode="strict"`. The legacy `"paper"` spelling is an alias.
At a canonical cut, it protects the boundary
trace maps, subtracts the disconnected density baseline, and truncates the
remaining free connected block by SVD. The resulting MPO preserves each
selected reduced operator relative to the **input to that compression**.
[White et al., Sec. III](https://arxiv.org/pdf/1707.01506) describes the
one-dimensional construction.

| Entry point | Default cutoff | Default cutoff mode |
| --- | --- | --- |
| `compress_mpo_dmt`, `MpoOptimizer.compress_dmt`, DMT replay | `"auto"` | `"auto"` (`"rel"`) |
| `PauliMPO.compress_dmt`, `apply_gate_dmt`, `PauliDMT` | `0.0` | `"rel"` |

Pass `cutoff="auto", cutoff_mode="auto"` explicitly to the Pauli entry
points to use the same dtype-aware threshold as the ordinary MPO entry points.
Explicit `cutoff=0.0` requests zero-cutoff behavior in either basis.

For a dense Pauli gate, `apply_gate_dmt` and `PauliDMT.apply_gate`
cap only the bonds between the operands. First compress the input if every bond must
already obey `max_bond`. The first gate in `MpoOptimizer(mode="dmt")`
caps all bonds. With the default [interval update](../optimizers/mpo.md),
a fixed distant two-qubit conjugation compresses its span first. A full sweep
follows only if spectator bonds still exceed the cap.

## Variational density-MPO compression

`compress_mpo_dmt_variational` calls
[`DmtOptimizer.compress_mpo_variational`](../optimizers/dmt.md#variational-density-mpo-compression)
with `max_bond` as the optimizer's `chi`. Both entry points use the same
constrained global fit, per-region RDM bounds, and optional MPO expectation
targets.

## Trace protection without a Pauli basis

For matrix units $E_{st}=|s\rangle\langle t|$, the local trace is

$$
{\color{blue}t_{st}}=\operatorname{Tr}E_{st}=\delta_{st},\qquad
{\color{purple}\widetilde\rho_R}
=\operatorname{Tr}_{\bar R}\widetilde\rho
=\operatorname{Tr}_{\bar R}\rho.
$$

The implementation fuses the ket/bra pair, contracts this trace covector
outside protected regions, and uses the same guarded splitting kernel as
[`PauliMPO.compress_dmt`](pauli_mpo.md#protected-density-matrix-truncation-dmt).
It does not convert to Pauli coefficients or form a global dense matrix.
Only the protection vectors use an independent trace-aligned orthonormal
basis; the stored tensors stay in the matrix-unit basis.
Both bases span the same operator space. Degenerate residual singular values
can select different equally good bond approximations, so complete sweeps
need not produce identical tensors across bases.

## Symmray charge sectors

`compress_mpo_dmt` and [native Hubbard replay](../optimizers/mpo.md#native-hubbard-replay)
accept open Symmray MPOs with neutral site tensors and NumPy blocks.
This includes graded spinless and spinful fermions as well as ordinary
Abelian tensors. The physical legs must have matching charge maps with
a ket and a dual bra. The graded trace includes a parity correction on
the contracted ket so an occupied Fock projector has physical trace one.

The canonical sweep projects the requested regions in each charge sector.
Only the neutral sector has the disconnected density term. The sweep
compares residual singular values across charges in common units under
**one global bond cap per cut**. The methods allocate this cap differently.

- `protected-svd` reserves the left and right protected ranks, bounded by
  the sector dimension. A sector that fits its allocation passes through
  exactly. This can retain information that a single dense paper split
  would discard.
- `optimized` counts a resolved shared pivot once and projects out both
  fixed strips **before** comparing residual spectra. It uses the same
  Schur calculation as the spin solver. For one-site density protection
  this reserves one neutral channel across the entire bond. An unresolved
  sector can still require a conservative allocation. The final guarded
  solve and optional alternating refinements operate within each sector's
  allocation. The bond report names the overall policy.

Equal singular values at a cap can give different optimal subspaces in
different bases. Both methods can retain only one member of an adjoint
pair. Check Hermiticity separately when it matters for later evolution.
See the [one-cut comparison](../../development/notes/2026-12-30-fermionic-dmt.md#checking-the-two-standard-splits).

Use `constraint_mode="strict"`. Both standard methods and
`paired-optimized` accept noncontiguous regions. On uniform chains,
`region_selection="min_cover"` shares physical strings across regions.
`"rank_aware"` compares complete covers by protected rank and then
discarded norm. Neither option drops a region to fit the cap.
Relaxed constraints and density norm guards are unavailable.

For each cut, marginal protection keeps the charge transfers possible
on both halves of a requested region. On an up/down pair of spin orbitals
with separate particle numbers, only the zero transfer contributes to
that pair's density. A pair of up orbitals also allows opposite unit
transfers. This filter only affects the protected marginal basis. The
free spectrum and explicit observable channels still compete across
the full charge inventory.

Pass [native MPO observables](dmt_protection.md#symmray-observables) in
`protected_observables`. Use `regions=()` to keep only the requested
expectations and the density trace. With `measure_errors=True`, the
global Hilbert–Schmidt distance and `adjoint_defect` come from
charge-resolved difference MPOs. The latter measures
$\|\rho_{\rm out}-\rho_{\rm out}^\dagger\|_F$ in physical units.

### Paired density truncation

Use `truncation="paired-optimized"` for Hermitian densities with arbitrary
regions, including implicit triples. The optimized solver first reserves
the resolved protected border. It then maximizes the sum of squared
retained free singular values over sector prefixes that fit the remaining
budget and cutoff. Inverse charges take equal free ranks. Tied groups
within a charge stay together. An odd spare slot can keep a neutral
correlation even when another inverse pair would exceed the cap.

After each sweep the default policy checks the relative adjoint defect
against $\sqrt{\epsilon}$. If a truncated sweep fails, the solver retries
once from the original target, grouping within-sector gaps up to
$\epsilon^{1/4}$ times the largest free score at each cut. The report
records `adjoint_retry=True`. The same rank cap, protected constraints and
acceptance tolerance apply. A second failure raises before writeback.
`"warn"` records the violation and `"off"` disables this check.
Use Hermitian observables or protect a set closed under adjoint.
This check certifies neither positivity nor accuracy after later gates.
See the [Hubbard checks](../../development/notes/2026-12-30-fermionic-dmt.md#hermiticity-and-observable-protection).

Use `truncation="paired-stabilized"` to suppress accumulated roundoff
after an accepted lossy split. When the adjoint defect exceeds
$48\epsilon\max(\|\rho\|_F, |\mathrm{Tr}\,\rho|)$, the solver forms
$(\rho+\rho^\dagger)/2$ by a graded direct sum and recompresses with
the same cap and zero extra cutoff. It keeps a correction only if the
defect decreases, the relative displacement stays within
$\sqrt{\epsilon}$ and the trace, all protected regions and requested
expectations agree with the original target. These extra checks can be
expensive. An unsuccessful trial leaves the first accepted candidate
in place. A failed initial Hermiticity check still follows the policy
above. Setting `preservation_check="off"` disables stabilization.

`adjoint_correction_norm` gives the physical Frobenius displacement or
`None` when no correction was accepted. `bond_reports` describes the
first accepted sweep and `correction_bond_reports` the extra sweep.
The output bonds and full-state measurements describe the returned MPO.

With complex NumPy blocks, singleton regions and no extra observables,
`paired-stabilized` can also use part of a tied neutral singular space.
It selects Hermitian directions using the physical adjoint in the
isometric left basis, then checks the trace borders and SVD error.
The reported `neutral_tie_resolved` identifies such cuts. If the local
matrix elements cannot distinguish enough directions, the solver keeps
whole groups. The [XY control](../../development/notes/2026-12-30-fermionic-dmt.md#xy-spin-control)
describes the limited one-cut optimality result.

Choose `truncation="paired"` for a Symmray density with explicit one-site
or two-site regions. The replay spelling is `dmt_truncation="paired"`.
When truncating, this experimental method keeps the longest leading
part of the connected spectrum that retains equal counts in opposite
charge sectors and whole groups of numerically tied singular values.
It leaves protected directions intact. A bond may finish below the cap.
This method uses `region_selection="smallest"` and left endpoint
protection. Observable choices are `"auto"` (left), `"left"` and
`"scalar"`. Both paired methods are opt-in.

For a canonical center $M$, left and right trace vectors $a,b$ and
resolved trace $\tau=a^\dagger M b$, the neutral sector uses

$$
{\color{blue}A}=\frac{(M b)(a^\dagger M)}{\tau},\qquad
{\color{purple}C}=M-{\color{blue}A}.
$$

The rank-one term $A$ carries both half-chain marginals. In the other
sectors $A=0$. Each protected pair that crosses the cut adds its left
endpoint to the protected column space. The sweep keeps its projection
of $C$ and truncates the remaining connected correlations. See the
[derivation and numerical limits](../../development/notes/2026-12-30-fermionic-dmt.md).
The inverse-charge check tolerates spectral drift between distinct
charges. Within a self-inverse sector, pairing relies on numerical
gaps alone. A split can still amplify roundoff. This method does not
enforce positivity or repair a non-Hermitian input.

### Real Majorana MPO

`pepsy.operators.MajoranaMPO` stores an even operator as a real Symmray
coefficient MPS. It starts from at least two Fock sites, accepts matching
neutral NumPy Symmray gates and returns a new object after each gate.
One-site marginals and paired truncation are the defaults here.

```python
from pepsy.operators import MajoranaMPO
from pepsy.tensors import Fermion

f = Fermion(spinful=True, symmetry="U1U1")
rho = MajoranaMPO(f, [(1, 0), (0, 1), (0, 0)])
rho = rho.apply_gate_dmt(f.hopping_gate(0.2, t=1.0), (0, 1), max_bond=16)
pair = rho.expectation(f.eta_pair_operator(), (0, 1))
report = rho.compression_report
```

Use `rho.trace()` for the physical trace. The expectation is unnormalized.
To protect a particular pair during a split, pass e.g. `regions=[(0, 1)]`.
Larger regions require `truncation="protected-svd"` or `"optimized"`.
Only the current post-gate target is protected. Later gates can turn errors
in discarded correlations into errors on a protected region.

| Symmetry of the input gates | Native MPO blocks | Real coefficient blocks |
| --- | --- | --- |
| Total number or parity | U1 or Z2 | Z2 |
| Separate spin counts or parities | U1U1 or Z2Z2 | Z2Z2 |

Each local mask in `rho.masks` selects ordered Majoranas, with the least
significant bits selecting the two up-spin generators. There are four
labels for a spinless mode and sixteen for a spinful site. For $k$ selected
generators in chain order the basis string is

$$
B_S={\color{blue}d^{-L/2}}\,{\color{purple}i^{\lfloor k/2\rfloor}}
\gamma_{s_1}\cdots\gamma_{s_k},\qquad s_1<\cdots<s_k .
$$

Here $d$ is the local Fock dimension. Each string is Hermitian. Real
coefficients enforce Hermiticity even after a lossy split. A U1 rotation
mixes the two Majoranas of a mode. Number conservation therefore has no
separate diagonal block label in this representation. The native path
retains that finer structure. The real path uses float64 blocks, explicit
graded swaps and exact QR routing. Local transfers can be dense, and
intermediate bonds can exceed the final cap.

## Contract

- `protected_observables=[O, ...]` adds exact MPO-observable constraints to
  the protected subspaces. Use `regions=()` for observable/trace-only
  protection. [Measurement protection and selected regions](dmt_protection.md)
  explains side selection, stronger subspace constraints and replay options.
  Use `prepare_dmt_observables` for reusable snapshots of fixed measurements.
- Accepts dense NumPy, Torch or JAX `MatrixProductOperator` tensors on an
  **open chain**, with one tensor per site and uniform square local dimension
  $d$. Float32/64 and complex64/128 are supported. The
  [Symmray path](#symmray-charge-sectors) has separate backend requirements.
  Cyclic MPOs are explicitly rejected.
- The sweep and optional alternating least-squares refinement keep their
  numerical arrays on the input backend with a native linear algebra policy.
  Rank decisions and reports read scalar values. For Torch,
  `TorchLinalgConfig(svd_fallback="none")` disables the SciPy SVD fallback
  in Quimb's registered split drivers.
- `variant="density"` uses the connected-correlation construction and requires
  a numerically resolved nonzero trace. `variant="operator"` also supports
  traceless and non-Hermitian operators. Neither variant guarantees positivity
  or global Hermiticity: a complex SVD can select a non-Hermitian combination
  at a degenerate residual cutoff. Protected reduced operators retain their
  Hermiticity through the marginal constraints. Real Pauli coefficients remain
  useful when global Hermiticity must be maintained through such cuts.
- `max_bond` must accommodate the protected subspaces. An insufficient
  conservative budget raises `ValueError`; insufficient working precision
  raises `FloatingPointError` under the default verification policy. With
  `check_regions=True`, marginal checks remain active even when reports are
  not requested, unless `preservation_check="off"`.
- `cutoff="auto"` and `cutoff_mode="auto"` are the defaults, matching MPO
  DMT replay and `MpoOptimizer.compress_dmt`. Auto cutoff is `1e-12` for
  float64/complex128 and `1e-6` for float32/complex64. Auto mode chooses
  `"rel"`: a dtype-scale threshold relative to the **free residual's**
  largest singular value. It does not use the much larger protected part
  to judge small correlations. Explicit `cutoff=0.` retains zero-cutoff
  behavior. Quimb's
  `rel`, `abs`, `sum1`, `rsum1`, `sum2`, and `rsum2` policies act only on the
  free residual spectrum. Absolute cutoffs use physical Hilbert–Schmidt units,
  including Quimb's external exponent; squared-sum cutoffs use squared units.
  For tiny external scales, an unrepresentably large cutoff in stored-core
  units saturates at the largest finite float. Protected data remains retained.
  If the explicit relaxed fallback is used, its weighted and ordinary SVD
  seeds use `max_bond` with zero cutoff; the free-residual cutoff has no
  direct equivalent in that fallback.
- Returns a new MPO by default. `inplace=True` writes only after the selected
  verification policy accepts the candidate. Tensor/index order, tags, external exponent, array backend,
  dtype and device are retained. Exact Pepsy construction-history attachments
  are invalidated after numerical compression.
- `return_report=True` returns `(mpo, MPODMTReport)`. `MPODMTReport` and
  `MPODMTBondReport` share the Pauli schema. Ordinary MPO discarded weights
  and absolute constraint errors use physical Hilbert–Schmidt units;
  Pauli reports use coefficient units.
- `measure_errors=True` adds peak and RMS physical RDM errors and the global
  Hilbert–Schmidt distance for the full sweep. The two regional scans are
  shared with full preservation verification. With `return_report=False`,
  read the report from `mpo.compression_report` on the result.

For exact compiled nonlocal maps, use the public
[`MpoOptimizer.apply_transfer_mpo`](../optimizers/mpo.md#exact-interval-transfer-maps)
or [`PauliDMT.apply_transfer_mpo`](../optimizers/pauli_dmt.md#exact-interval-transfer-mpos).
Their reports include additive `update_errors` for checks without a bond split;
`preservation_errors` combines update-level and bond-level failures.

## Preservation verification policy

`preservation_check` controls post-compression verification in both ordinary
and Pauli MPO APIs. The protected constraints and requested bond cap remain
part of the truncation in every mode.

| Operation | Full-region check default | When full checks run |
| --- | --- | --- |
| Standalone compression, including `MpoOptimizer.compress_dmt` | `check_regions=True` | Original/final sweep comparison in strict mode |
| `PauliDMT` and `PauliMPO.apply_gate_dmt` | `check_regions=False` | After each gate when explicitly enabled |
| `MpoOptimizer.run(mode="dmt")` | `dmt_check_regions=False` | After each gate when explicitly enabled |

Replay uses cheap bond checks and relative density-trace checks by default.
Setting the full-check flag to `True` verifies every requested region,
including default contiguous triples. Strict standalone compression keeps
one full check against the original input and avoids rescanning all regions
after each bond. Relaxed full checks retain per-bond scans to measure their
requested density-error diagnostics. Protected truncation is unchanged.

| Value | Finite preservation defect above tolerance | Verification cost |
| --- | --- | --- |
| `"raise"` (default) | Raise before committing this candidate | Bond checks and enabled marginal checks |
| `"warn"` | Commit, warn once per check kind per workspace, record every failure | Same checks as `"raise"` |
| `"off"` | Not measured by these checks | Skip outer bond/trace checks and full marginal verification |

For gate-stream replay the option is `run(dmt_preservation_check="warn")`.
Read `report.preservation_errors` for measured failures, including their bond
or window and tolerance. Warning reports are retained in
`MpoOptimizer.get_dmt_reports()` even with `dmt_diagnostics=False`; standalone
outputs retain them in `compression_report`. Reports cover the latest call,
so aggregate them during a trajectory when a complete error log is needed.
`report.max_relative_trace_error` is `None` when no trace comparison was made.
`report.check_regions` records the resolved full-check setting. Density
standalone compression also retains scalar trace checks when full-region
verification is disabled. Raw standalone operator compression does not
classify a trace; Pauli operator evolution retains its `trace_guard` control.

`check_regions=False` skips only the full marginal verification and keeps
bond checks. `preservation_check="off"` also disables the gated trace monitor,
overriding `trace_guard`. Requested `diagnostics=True`/`return_report=True`
can still compute residuals for reporting. Support factorizations, adaptive
protected-basis construction, and guards needed to perform valid divisions
remain active; invalid inputs, unresolved density denominators, nonfinite
active matrices and insufficient protected budgets can still raise.
Changing verification policy does not improve numerical conditioning.

For lower-cost replay that records finite preservation failures:

```python
rho_t = opt.run(dmt_preservation_check="warn")
errors = [error for report in opt.get_dmt_reports()
          for error in report.preservation_errors]
# Opt into full-region verification for a validation run:
rho_t = opt.run(dmt_preservation_check="warn", dmt_check_regions=True)
```

The SVD optimizes the **free residual at one canonical bond** for the chosen
protected construction and rank budget. It is not a globally optimal MPO fit
under only the requested marginal constraints. The adaptive decomposition
and precision guards use host decisions; this compressor is not a fully
JIT-compiled or generally differentiable solver. Native Torch graphs are
retained. For autodiff, use `TorchLinalgConfig(stabilized=True).activated()`
from `pepsy.backends`: the projected residual has zero singular values and
native SVD backward formulas can produce NaNs. Even with the stabilized
policy, rank changes and degenerate truncation boundaries remain limitations.

For repeated Pauli-basis gate evolution, the persistent
[`PauliDMT`](../optimizers/pauli_dmt.md) driver remains available. This ordinary
MPO entry point performs one compression sweep. For gate-stream evolution,
use [`MpoOptimizer(mode="dmt")`](../optimizers/mpo.md#dmt-gate-stream-replay),
or call its `compress_dmt` method for the current state. The optional
`truncation="optimized"` refines individual bonds; these entry points do not
provide a full-MPO constrained variational fitter.

## Optional improved bond truncation

`region_selection="rank_aware"` compares several valid covers using their
state-dependent protected ranks. Contained region requests are derived from
their parent regions. This is a bounded search, not a global rank optimum.

For small bond caps, `constraint_mode="relaxed"` first tries exact DMT and
the Schur completion. If these cannot fit, a weighted SVD fallback
keeps the trace while allowing local-density errors. `constraint_weight`
controls the weight on protected directions (default 100); it is not a direct
plaquette-error penalty. Inspect `report.relaxed_bonds`,
`report.relative_density_error` for the whole compression, and
`report.max_relative_density_error` for individual splits. Relaxed replay
retains reports even without diagnostic collection. `check_regions=False`
skips repeated full-region checks while retaining bond and trace checks;
in that mode density-error report fields are `None`. Use
`dmt_check_regions=True` to enable those measurements in `MpoOptimizer.run`.
Routed gates still contract
regions for their trace and routing bookkeeping.
Very large weights that cannot be represented safely in the tensor dtype are
rejected before compression; use a smaller weight or higher precision.

```python
rho_small, report = compress_mpo_dmt(
    rho, max_bond=8, regions=regions, region_selection="rank_aware",
    constraint_mode="relaxed", check_regions=False, return_report=True,
)
print(report.relaxed_bonds)  # density errors are not measured in fast mode
```

The same options work with `PauliMPO.compress_dmt`, `PauliMPO.apply_gate_dmt`,
`PauliDMT`, and `MpoOptimizer.compress_dmt`. For gate replay use
`dmt_region_selection`, `dmt_constraint_mode`, `dmt_constraint_weight`, and
`dmt_check_regions`. Fast checks do not certify a full physical-region
contraction at every step. Enable full checks for accuracy investigations.

At fixed χ, exact preservation refers to the current post-gate approximate
state. Discarded longer-range correlations can affect future local densities;
compare trajectories at increasing χ to assess long-time accuracy. The
compressor does not guarantee global positivity. CuPy execution has not been
validated in the current environment.

`truncation="protected-svd"` explicitly selects the original split. The
optimized method accepts an alternating sweep limit.

```python
rho_small = compress_mpo_dmt(
    rho, max_bond=16, truncation="optimized", max_refinement_sweeps=8,
    regions=[(0, 1, 3, 4), (1, 2, 4, 5)], region_selection="min_cover",
)
```

In orthonormal protected/free coordinates, the candidate has the form

$$
{\color{purple}A(X)}=
\begin{pmatrix}{\color{blue}P}&{\color{blue}B}\\
{\color{blue}C}&X\end{pmatrix},\qquad
\min_{\operatorname{rank}A(X)\le\chi}\|X-D_0\|_F^2.
$$

The blue border is fixed. Schur completion counts rank in both off-diagonal
protected blocks, including for rectangular and singular corners. When the
ranks are numerically resolved and the completion passes the preservation
check, zero cutoff gives the fixed-border one-cut optimum. A resolved budget
failure reports the minimum rank of that border.

The optimized solver automatically tries a direct Schur completion on
eligible square density cuts larger than `max_bond`. Working in canonical
coordinates saves the initial Schmidt SVD and the paper seed's residual
SVD. This applies to double-precision NumPy and fixed Torch arrays in
either MPO basis. It requires zero cutoff or a relative cutoff (including
`"auto"`) that leaves the full residual rank available.

The solver checks the protected ranks, the gap at the truncation boundary,
the trace, the constraints and any density norm limit. When the actual
post-QR error matches the optimal discarded tail norm, the solver can
finish without alternating sweeps even if the sweep limit is positive.
The report records `schur` and `refinement_sweeps=0`.

If any check fails, the solver uses the original Schmidt coordinates and
compares the Schur completion with the paper seed when feasible. This retry
keeps the same rank reserve and protection tier. Nearly dependent protected
directions and nearly tied singular values across the rank cutoff trigger
this retry because two different compressed matrices can have almost
identical one-cut errors.

When a pivot is unsafe to invert, the solver counts the ranks of the fixed
rows and columns and subtracts their shared pivot rank. If that fits, it
tries a zero-filled free block and a completion using only well-conditioned
pivot directions (`border-svd`). The latter can free residual channels even
when the former fits. It compares feasible candidates with the paper seed
using the actual post-QR split error and keeps the best validated result.
The requested cutoff applies only to the residual. These constructions
can need more rank than the minimum. If no seed fits and the minimum fits,
strict mode raises `FloatingPointError` to signal the unresolved completion.
Guarded alternating updates can improve the seed or use spare rank after
a positive cutoff.
`max_refinement_sweeps=0` tries the SVD seeds only. The optimality guarantee
applies to an individual cut and its input. A sweep visits a sequence of
different intermediate targets.

Cutoffs govern the seed residual SVDs. Refinement can reuse the available
rank up to `max_bond`; it does not impose a final spectral cutoff or discard
protected data afterward. This is an optional accuracy tradeoff and can be
slower than paper DMT. Reports add `truncation_method` (`paper`, `schur` or
`border-svd`, optionally followed by `+als`) and `refinement_sweeps`.
`residual_rank=None` denotes optimized splits, where there is no unique paper residual rank.
`discarded_weight` is then the measured one-cut Frobenius error.

For explicit regions, `region_selection="min_cover"` minimizes the total
number of protected physical strings using a bipartite vertex cover. Every
requested cross-cut observable has at least one protected endpoint. Trace
directions remain on both sides. This shares protection across overlapping
plaquettes rather than choosing each smaller half independently. It does
**not** minimize state-dependent virtual ranks or guarantee a faster sweep;
the default `"smallest"` retains the original rule. Large requested regions
still require exponentially many physical strings.

These options also work on `PauliMPO.compress_dmt`, `apply_gate_dmt`, the
persistent `PauliDMT` constructor, and `MpoOptimizer.compress_dmt`. Replay
uses the names `dmt_truncation`, `dmt_max_refinement_sweeps` and
`dmt_region_selection` in `MpoOptimizer.run`.
See the [derivation and validation](../../development/notes/2026-11-17-dmt-refinement.md).

## Larger mapped squares

Use plaquette regions with a snake ordering and check the protected bond
budget at each chosen `chi`. The budget depends on both the state and region
inventory; a value that works on 4×4 need not work on 6×6 or 8×8. DMT rejects
an insufficient conservative budget and keeps the requested cap unchanged.

Region checks contract the kept sites from both ends with logarithmic scale
tracking. Overlapping protection patterns reuse local projections within
each active pair. These exact contractions reduce time and temporary storage
while retaining every marginal check and the native dtype/device.

Run a reproducible CPU sweep with a fixed rank-136 input across χ values:

```bash
python examples/mpo_dmt_benchmark.py --square 6 8 --chis 64 96 128 \
    --initial-rank 136 --operation compress --methods dmt --repeats 3
```

For interior gate replay use `--operation replay --schedule center`; set
`--initial-rank` to select the starting state complexity. The four-gate center
schedule includes long MPO spans; `--schedule layer` covers every lattice edge.
JSON rows include explicit numerical/budget rejections, actual bond cap,
density/trace defects, state storage and cumulative process peak RSS.
See the [large-square measurements](../../development/notes/2026-11-16-mpo-dmt-large-squares.md)
for tested inputs, precision limits and the remaining distant-gate cost.
