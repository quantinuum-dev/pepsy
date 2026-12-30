# 2026-12-29 — Overlapping coherent cores

Branch `develop` started at `0920f093`. The CCS edits are unstaged and
uncommitted. Nothing was pushed. Other DMT changes were present in the
working tree and are independent of this work.

## Findings

- [CoherentCoreSimulator](../docs/api/optimizers/ccs.md) reuses the lattice,
  intersection closure and dense CPU single-qubit kernel. The
  [implementation](../src/pepsy/optimizers/ccs/) adds independent Ising
  statevectors, both baths and three ZZ reconstructions.
- The [notebook](../examples/ccs_annealing.ipynb) and
  [runner](../examples/ccs_annealing.py) compare seed 0 with the vector
  markers in Figure 7. The 2 ns cylinder agrees with Table IV. Only the
  geometry was checked for the other cases. The original reference archive
  returned HTTP 403. See [measured results](../docs/development/notes/2026-12-29-coherent-cores.md).
- For the polarized 4×4 quench, the conditional two-strip result improved
  over the isolated result. The archived Pauli DMT scalar remained closer.
  Full rectangle covers gave frequent inverse-kernel failures.

## Validation

- The [new checks](../tests/test_coherent_core.py) include direct projection
  of a joint Hamiltonian, Pepsy exact-batch replay and all paper cover
  counts. With the installed Pepsy environment and optional dependencies
  on the worker path, the CCS and exact-batch selections passed 51 tests.
  Public API, package layout and import boundaries passed 83 tests.
- The initial shared environment lacked an installed Pepsy for isolated
  imports. Its older Autoray and incomplete Symmray caused six failures in
  existing exact-batch tests. The installed environment alone passed 31
  numerical tests and skipped 16 optional cases before the last four CCS
  checks were added. Appending optional modules only in the parent process
  left worker processes without Loky. Putting the installed environment
  first and optional modules second on the inherited Python path resolved
  all failures. No dependencies were modified.
- Checked the API example, notebook, Ruff, links and whitespace. No full
  repository suite, GPU CCS, blocked MPS-CCS or disorder averages.

## Replay and DMT compatibility follow-up

During this follow-up the shared `develop` branch advanced to `3a091be0`
with the DMT stream changes. The OC-CCS work remains uncommitted.

- [Replay](../docs/api/optimizers/ccs.md#replay-the-same-gates-as-dmt-and-mps)
  accepts NumPy product MPSs, ordered symbolic and dense gates, DMT
  region lists and a shared mapper. Chains, rings and grids have automatic
  covers. General circuits retain all intersections. A failed run preserves
  the previous live kets. Conditional baths still require a schedule.
- [Driver checks](../tests/test_ccs_replay.py) and the
  [offline example](../examples/ccs_replay.py) compare the same circuit
  across optimizers. The 4×4 quench and 64-spin seed-0 reruns are recorded
  in the [numerical checks](../docs/development/notes/2026-12-29-coherent-cores.md#shared-replay-checks).
- With the installed environment and optional modules available to workers,
  80 tests passed across both CCS modules, DMT stream, MPS exact-batch
  and selected DmtOptimizer queue and mapping cases. API, package layout
  and import boundaries passed 83 tests. Both guide examples, the offline
  script, Ruff and whitespace checks passed. The full suite was not run.

## 2026-12-29 — Mean-field environments

The shared `develop` branch advanced to `79ce419a` during this work.
The CCS files remain unstaged and uncommitted. No publication or
dependency changes.

- The [environment guide](../docs/api/optimizers/ccs.md#choose-a-mean-field-environment)
  covers frozen and reciprocal single-spin baths, supported gates,
  spin-flip symmetry and independent exterior states for each region.
  The default remains isolated. Conditional projection requires a schedule.
- The [measurements](../docs/development/notes/2026-12-29-coherent-cores.md#mean-field-checks)
  cover the tilted 4×4 quench on strips and three rectangle families,
  the symmetric seed-0 cylinder, dense reference evolution and convergence
  against an independent nonlinear solver.
- 121 tests passed across the three CCS suites, DMT streams, exact-batch
  and two DmtOptimizer replay cases. Public API, package layout and import
  boundaries passed 83 tests. The three guide snippets, the
  [offline comparison](../examples/ccs_mean_field.py), CLI help, local
  links, Ruff and whitespace checks passed. The full suite was not run.
- Only ZZ couplings have a mean-field reduction. Exterior clusters consist
  of single spins. GPU execution and hybrid approaches remain deferred.

## 2026-12-29 — Native backends and maintenance skill

On `develop` at `79ce419a`, the CCS work remains in the working tree.
No staging, commits, pushes or package installations. Separate DMT edits
were present and were left untouched.

- [Native CCS](../docs/api/optimizers/ccs.md#select-a-state-backend)
  accepts Pepsy converters and preserves NumPy or Torch CPU/CUDA state
  placement. Internal gates use MPS exact batches between bath operations.
  The specialized schedule integrator uses native arrays for its split
  steps and retains NumPy's compiled pair updates.
- [Reference comparisons](../docs/development/notes/2026-12-29-coherent-cores.md#native-backend-validation)
  include all four baths on the 4×4 torus and the isolated seed-0 64-spin
  cylinder on each backend. The Torch checks caught gradient loss in a
  validation copy, repeated eigenvalue derivatives and precision changes
  in symbolic rotations. These have regression coverage.
- The [CCS skill](../.github/skills/ccs-optimizer/SKILL.md) is routed from
  the maintainer, catalog and upload manifest. Both individual validators
  and the catalog validator passed. The backend guide snippets and the
  quench and annealing CLIs exercise the documented workflow.
- 185 tests passed across CCS, MPS exact-batch and packed replay, the DMT
  stream and two DmtOptimizer cases. Public API, package layout and import
  boundaries passed 83 tests. Ruff, local links and whitespace passed.
- GPU speed remains open. Host time metadata and scalar diagnostics can
  synchronize execution. The tests address first derivatives on smooth
  paths. No higher-order log derivative or full repository suite was tested.

## 2026-12-29 — Batched execution and CUDA validation

The CCS change for `develop` includes the preceding simulator, examples,
documentation and skill work. The validation checkout was built from
`79ce419a` plus the selected CCS files and changelog entry. It excludes
the unrelated DMT changes in the shared working tree.

- [Execution planning](../docs/api/optimizers/ccs.md#plan-memory-and-batch-execution)
  groups independent cores and estimates forward storage before allocating
  the states. Ordered conditional rotations and mean-field circuit replay
  keep individual solves. Matching isolated circuits share exact batches.
- Optional CuPy kernels use Torch's current CUDA stream. Trainable
  operands retain native array operations. Compact checks reduce transfers
  for schedule metadata, MPS norms and local spectra. Padded conditional
  rows at a zero transverse field exposed a NaN gradient, now covered by
  serial and batched finite-difference tests on CPU and CUDA.
- The [benchmark record](../docs/development/notes/2026-12-29-coherent-cores.md#batched-execution-on-the-64-spin-cylinder)
  separates batching and fusion timings, cross-backend agreement and a
  96 MiB budget check. The [7 ns result](../docs/development/notes/2026-12-29-coherent-cores.md#conditional-cylinder-at-7-ns)
  differs slightly from the plotted predictions. Mixed precision and
  parity-reduced storage have not been reproduced.
- 267 tests passed across CCS, MPS exact-batch and packed replay, DMT
  gate streams and two DmtOptimizer checks. The API, layout and import
  selection passed 83 tests. The base environment separately passed the
  102 nonoptional CCS cases. Ruff, the four guide examples, notebook
  schema, skill checks, local links and whitespace passed. The full
  repository suite was outside this focused validation.

## 2026-12-29 — Even-sector storage and mixed precision

The preceding CCS implementation reached `origin/develop` in `e79b3b14`.
The changes below are in the working tree. Concurrent DMT work is
independent of this validation.

- [Spin-flip symmetry](../docs/api/optimizers/ccs.md#use-spin-flip-symmetry)
  defaults to automatic selection for eligible Ising schedules. Dense
  ground preparation, ordered conditional flips, CPU and CUDA batches
  and Walsh readout use normalized complementary pairs. A trainable
  product state or frozen bias always takes the full-space path.
- [Mixed precision](../docs/api/optimizers/ccs.md#choose-propagation-precision)
  is opt-in. The simulator uses a physical size threshold and reports the
  propagation dtype per size. The CLI supports the paper's cutoffs on a
  single device. Automatic distribution across CPU and GPU remains open.
- A dense Torch ground-state derivative failed when excited levels
  coincided. The first-order rule now uses only gaps from the ground
  state. Tests check finite differences, analytic derivatives and
  degenerate excited levels. Higher derivatives remain unverified.
- [Seed-0 benchmarks](../docs/development/notes/2026-12-29-coherent-cores.md#precision-and-spin-flip-symmetry)
  include 2, 7 and 20 ns. The 7 ns discrepancy remains. At 20 ns the
  inverse kernel is indefinite and the log reconstruction violates a
  three-spin inequality. Neither result was regularized.
- The numerical selection passed 361 tests including Torch CPU and CUDA,
  MPS exact batches, packed replay and DMT streams. API, package and
  import checks passed 83 tests. The base environment separately passed
  141 nonoptional CCS tests. All five guide examples, Ruff, skill and
  catalog checks passed. The full repository suite was not run.

## 2026-12-29 — Paper and implementation review

Reviewed the working tree on `develop` at `6d4faa9d`. Concurrent DMT
work advanced HEAD to `06e7636e`. The CCS review and preceding symmetry
and precision edits remain unstaged. No new CCS commit or push.

- The [review record](../docs/development/notes/2026-12-29-coherent-cores.md#review-of-physics-and-numerical-safeguards)
  covers the original single-spin field approximation and the OC-CCS
  projection and reconstruction rules. Fixed low-field ground parity,
  shared-bath derivatives at zero splitting, forward dual preservation,
  singular CUDA spectra and duplicate region labels. Schedule planning
  checks storage before interpolating the requested prefix.
- A CUDA `torch.func.jvp` regression exposed a constant overlap tensor
  without accessible storage. Active transforms now avoid raw CUDA
  pointers and use scalar reads for control vectors. The regression
  and a separate frozen-field case passed on CPU and CUDA.
- [Cubic seed-0 runs](../docs/development/notes/2026-12-29-coherent-cores.md#cubic-benchmarks-at-20-ns)
  extend numerical checks to all five Figure 7 cases. The 7 ns
  discrepancy remains. Each 20 ns case had an indefinite inverse kernel
  and an unphysical log triple. The 20-seed means remain unverified.
- Updated the [CCS skill](../.github/skills/ccs-optimizer/SKILL.md),
  agent metadata, catalog and maintainer routing. Both skill validators
  and the 18-skill catalog passed. Replay agreed with full MPS and
  Pauli DMT on the example. The four-bath quench ran on NumPy, Torch
  CPU and CUDA. The guide snippets, notebook schema and links passed.
- The focused CCS, MPS exact replay and DMT selection passed 424 tests.
  A separate base run passed 156 nonoptional CCS tests. API, package
  layout and import boundaries passed 83 tests. Ruff and whitespace
  checks passed. The full repository suite was not run.

## 2026-12-29 — Cluster baths, device placement and ensemble validation

This pass began on `develop` at `06e7636e`. An unrelated DMT change
advanced the branch to `9c1679ee` during validation. This commit includes
the CCS changes since `e79b3b14` and the shared exact-batch derivative
guard. Concurrent DMT observable edits remain separate.

- `bath_clusters` partitions the self-consistent exterior into disjoint
  coherent groups. Schedule and replay agree on the tilted torus.
  Pairs and full rows raised the two-strip log MAE relative to single
  spins. See the [mean-field checks](../docs/development/notes/2026-12-29-coherent-cores.md#mean-field-checks).
- `gpu_min_size` controls optional CPU work from Torch CUDA schedules.
  Automatic placement respects the two forward budgets. A fixed threshold
  pins the assignment. Readout order, the target device and Torch gradients
  survive transfers. The default keeps the entire solve on one device.
- A combined test once lost the single-device log readout for a small
  symmetric trajectory. The failure did not recur in 45 paired trials.
  A finite log sum with invalid spectral output now retries a direct
  matrix exponential on the same backend. The fallback has an injected
  failure test and a diagnostic flag. The cause of the transient is unknown.
- At 7 ns the device split changed ZZ by at most 1.64e-13. The opt-in
  `cuda_fast_phase` changed the inverse error to 0.274255% and reduced
  the largest [Figure 7 discrepancy](../docs/development/notes/2026-12-29-coherent-cores.md#conditional-cylinder-at-7-ns)
  to 3.13e-5. It increased norm drift. Standard phases remain the default.
- The [ensemble runner](../examples/ccs_ensemble.py) saves each prediction,
  checks resumed inputs and keeps the first five diamond seeds separate.
  The MPS archive returned HTTP 403 from Zenodo. `--score-only` adds
  reference errors without rerunning any dynamics.
- [All 100 predictions](../docs/development/notes/2026-12-29-coherent-cores.md#disorder-ensembles)
  completed. The 85 paper instances reproduced all five published
  inverse counts. At 7 ns the three G1 counts were 5, 2 and 3. All
  15 additional diamond seeds failed inverse positivity. The compressed
  matrices matched raw output exactly. ZIP integrity and checksums passed.
  The CLI reproduced every diagnostics file from an extracted copy of
  the predictions with `--score-only --diagnostics-only --pdf`.
- On the final implementation, 477 focused tests passed across CCS, MPS
  exact batches, packed replay and DMT gate streams. This includes the
  split-device log gradient with coherent bath clusters. Separate runs
  passed 188 nonoptional CCS tests, 116 smoke tests and 83 API, layout
  and import checks. The full repository suite was not run.

### Publication checks

The same four test selections passed on an isolated export from
`9c1679ee` with just the changes in this commit. Ruff, both skill
validators, the catalog and local links passed. Replaying the diagnostics
from the ZIP reproduced all five summaries byte for byte. All 100 input
digests and all 241 saved matrices matched the original runs.

The generated archive stays in the local ignored directory
`store/oc-ccs-20261229/` with the extracted predictions and checksums.
The [MPS reference archive](https://zenodo.org/records/14063693) still
returned HTTP 403 on retry. The published inverse counts and seed-zero
checks do not establish the full mean errors.
