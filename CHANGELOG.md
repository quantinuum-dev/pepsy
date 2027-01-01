# Changelog

Release highlights. See the [migration guide](docs/development/api-migration.md)
before upgrading: 0.x minor versions may change APIs and defaults;
patch versions remain compatible.

[Full notes through 0.6.0](https://github.com/quantinuum-dev/pepsy/blob/1717c1b97b51919fb786ef2eb8116680d99002d8/CHANGELOG.md)

## [Unreleased]

- The [Schmidt bath](docs/api/optimizers/fermionic_ccs.md#schmidt-bath-control)
  uses the smaller Gram matrix in each charge sector. The
  [OTOC estimator](docs/api/optimizers/ccs_response.md#shared-history-otocs)
  limits Pauli labels to 1 MiB per draw and preserves seeded history order.

- [Embedded Hubbard evolution](docs/api/optimizers/fermionic_blocks.md#evolve-an-embedded-core)
  assigns separate MPS ranks to the center, interfaces and bath.
  [Self-consistent fitting](docs/api/optimizers/fermionic_blocks.md#fit-the-core-and-its-quantum-environment-together)
  updates the shared state after each step. Readouts include
  connected spin correlations. A pilot can place
  blocks under a split cost budget. The [Schmidt bath control](docs/api/optimizers/fermionic_ccs.md#schmidt-bath-control)
  requires full-sector memory. [Stochastic echoes](docs/api/optimizers/ccs_response.md#shared-history-otocs)
  support batched history evaluation.

- [Adaptive DAOE](docs/api/optimizers/mpo.md#adaptive-daoe) optionally
  bounds the physical change per filter in both MPO drivers.
  [Zero-damping extrapolation](docs/api/optimizers/pauli_dmt.md#zero-damping-extrapolation)
  fits local observables across fixed positive damping strengths.

- [Native Pauli DMT](docs/api/optimizers/pauli_dmt.md#daoe-with-physical-2d-regions)
  supports scheduled DAOE with physical lattice constraints. Both MPO
  drivers can measure Pauli weight distributions, separate filter damping
  from recompression and reject excessive norm growth during that sweep.

- [MPO DAOE](docs/api/optimizers/mpo.md#daoe-on-a-mapped-lattice) applies
  scheduled Pauli-weight damping with SVD or DMT compression. Mapped
  square lattices can protect just the three-site L-shaped regions.

- [Wider Hubbard densities](docs/api/optimizers/fermionic_ccs.md#wider-one-body-densities)
  let overlap, spin bath and fixed hybrid readouts use a separate interval
  width for occupations while retaining the original double occupancies.

- [MPO replay](docs/api/optimizers/mpo.md#norm-and-run-diagnostics) fixes
  distant native fermionic gates and norm checks for layered targets.
  [Hubbard MPS](docs/api/optimizers/fermionic_blocks.md#choose-the-block-backend)
  accepts NumPy and Torch CPU/CUDA converters. [Stochastic echoes](docs/api/optimizers/ccs_response.md)
  preserve product phases at input precision and rank deep circuits in log space.

- [Mobile spin baths](docs/api/optimizers/fermionic_ccs.md#mobile-spin-bath)
  extend open Hubbard cores with spin-selective hopping. The experimental
  [gradual MPS crossover](docs/api/optimizers/fermionic_blocks.md#gradual-mps-crossover)
  blends connected correlations over a range of distances. Both options
  are opt-in and leave the standard paper benchmarks unchanged.

- [Adaptive Hubbard readout](docs/api/optimizers/fermionic_blocks.md#select-rank-and-distance-automatically)
  selects a rank and covariance switch per step, with optional full-sector
  fallback. [XY response and stochastic OTOCs](docs/api/optimizers/ccs_response.md)
  add an MPS benchmark, Gaussian reference and correlated cluster histories.
  Product phases and bare SWAPs preserve bath coherence. Both Hubbard
  solvers share [readout comparisons](docs/api/optimizers/fermionic_ccs.md#compare-two-readouts).
  The spin and fermion result types are available in `pepsy.optimizers`.
  The [validation record](docs/development/notes/2026-12-30-ccs-adaptive.md)
  includes small-system and matched ladder comparisons.

- [Protected PEPO updates](docs/api/optimizers/pepo.md#protected-svd)
  support real `PauliPEPO` and ordinary qubit PEPOs, weighted Pauli
  coefficients, SU or BP norm environments and frozen pair or trace protection.
  [Weighted SVD](docs/api/optimizers/pepo.md#weighted-svd) provides an
  unconstrained baseline. Both modes offer independent trace and small-system
  dense diagnostics. Protected splits support an optional norm growth
  limit. Fixed virtual-slice reality checks, signed trace BP
  initialization, parallel seam validation and loss of accuracy at small weights.
  [Adaptive protection](docs/api/optimizers/pepo.md#adaptive-protection)
  bounds the extra local error relative to weighted SVD and reports each
  relaxation. Optional local BP scheduling verifies convergence with a
  full sweep.
  [Plaquette correction](docs/api/optimizers/pepo.md#plaquette-correction)
  contracts the neighboring squares jointly and refines weighted and
  protected splits with SU or BP closure, larger patches or the full
  norm. [Single-layer pair protection](docs/api/optimizers/pepo.md#single-layer-pair-protection)
  uses cached boundary MPSs or the exact exterior. Optional SU gauges
  can supply trace and norm messages without a BP solve.

- [Fermionic CCS](docs/api/optimizers/fermionic_ccs.md) can diagnose
  negative covariance eigenvalues and group hopping gates by spin before
  rounding packed states. [MPS convergence checks](docs/api/optimizers/fermionic_blocks.md#check-bond-convergence)
  can repeat the highest rank with a tighter cutoff.

- Native [Hubbard replay](docs/api/optimizers/mpo.md#native-hubbard-replay)
  supports per-gate observables, adaptive charge-channel protection and
  opt-in `paired-stabilized` truncation. Marginal protection now skips
  transfers forbidden on the other side of a cut. With singleton
  protection, complex densities can use Hermitian directions inside
  tied neutral singular spaces. The physical MPO
  trace accepts ordered supports including four-orbital pair transfers.

- [Native Symmray DMT](docs/api/operators/mpo_dmt.md#symmray-charge-sectors)
  supports strict MPO-observable protection, scalar solves across charges
  and shared region covers. The opt-in `paired-optimized` split balances
  inverse charges under one rank cap and checks output Hermiticity.
  Native error reports include `adjoint_defect` when measured.

- Fixed [Symmray DMT](docs/api/operators/mpo_dmt.md#symmray-charge-sectors)
  rank allocation for `optimized`. Resolved sectors now share the pivot
  and compete on their Schur residuals. Stabilized protected projections
  for multidimensional pivots and fixed distance reports when a charge
  disappears at one endpoint of a virtual bond.

- [Fermionic MPO DMT](docs/api/operators/mpo_dmt.md#paired-density-truncation)
  adds an opt-in paired split for Symmray density MPOs with one-site or
  two-site protection. `pepsy.operators.MajoranaMPO` supports real
  parity-blocked coefficients and graded gate replay from Fock states.

- [Simultaneous patch compression](docs/api/optimizers/peps.md#simultaneous-patch-compression)
  adds `PepsOptimizer.run_patch` for an entire PEPO step or an ordered gate
  layer. PEPO steps default to [grouped-site BP](docs/api/bp.md#grouped-site-bp).
  `PatchContract.contract_bonds` computes all requested environments with
  separate PEPS and PEPO factors. Batched ALS fits every map before the
  final site contractions. SU and D2BP also support contracted targets.
  [Sliding windows](docs/api/boundary/sweeps.md#sliding-windows) accept
  multiple shapes in one cover, including cross-orientation intersections
  and periodic axes. Layered BP supports transported warm starts, bounded
  retries, connected regions, shared tree contractions and an optional
  second fit with frozen projected neighbors. Queued gates on a direct
  periodic bond now retain grouped BP and its warm starts and retries.

- [Blocked MPS batches](docs/api/optimizers/blocked_mps.md#batched-torch-simulations)
  can send small SVD panels to the CPU together with `svd_device="cpu"`.
  The King benchmark runners add `--balanced-blocks` to choose a layout
  for each instance from the couplings alone.

- [Fermionic coherent cores](docs/api/optimizers/fermionic_ccs.md) simulate
  spinful Hubbard circuits by conserved particle numbers. Overlap and
  fixed-parent bath expansions share one circuit with MPS, [fermionic
  blocks](docs/api/optimizers/fermionic_blocks.md), PEPS and MPO replay.
  `FermionicMpsSimulator` reads all mode pairs from one charge-resolved MPS.
  Determinant sectors support optional CuPy CUDA execution and complex64
  propagation. The [Hubbard loop example](examples/ccs_hubbard_loops.py)
  computes perimeter and short-walk corrections to staggered spin.
  The [Table III scorer](examples/ccs_hubbard_table.py) compares 60-site
  trajectories against the public TDVP reference.
  [Long-time checks](docs/development/notes/2026-12-30-fermionic-convergence.md)
  cover MPS rank and layout sensitivity, optional covariance reconstruction,
  and width-18 scaled FP16 and INT12 sector storage on CUDA. The 6×6
  [perimeter rule](docs/development/notes/2026-12-30-hubbard-perimeters.md)
  now reproduces the three Appendix D values at printed precision.
  The [hybrid chain readout](docs/api/optimizers/fermionic_blocks.md#combine-overlap-and-mps-correlations)
  combines short-range sector moments with MPS covariances at larger
  separations. Overlap projection can now preserve every site's double
  occupancy. The scorer compares both inputs with the combined result.
  A [Julia example](docs/api/optimizers/patchwork_hubbard.md) checks
  Patchwork Propagation against exact Fock-space evolution.

- [MPO DMT](docs/api/optimizers/mpo.md#native-hubbard-replay) protects
  local reduced operators on neutral Abelian and fermionic Symmray MPOs
  with NumPy blocks and one bond cap across sectors. Use
  [`ps_to_mpo` and `trace_mpo`](docs/api/tensors/constructors.md#fermionic-density-operators)
  for native Fock projectors and physical traces, including odd occupations.

- [Ising simulators](docs/api/optimizers/ccs.md#share-one-anneal-with-mps-mpo-and-peps)
  share product PEPS inputs, nonuniform grids and gate export.
  [Blocked annealing](docs/api/optimizers/blocked_mps.md#continue-as-a-qubit-mps)
  can resume as a qubit MPS with logical site labels. Both King runners
  expose the cutoff, single-instance CPU SVD and cylinder ring search.

- [MPS and tree sampling](docs/api/sampling/samplers.md) decode spinful
  U1, U1U1 and Z2Z2 samples in physical `(n_up, n_down)` order while
  preserving the original Symmray tensor indices and raw sample codes.

- [BlockedMpsSimulator](docs/api/optimizers/blocked_mps.md) runs imaginary-time
  preparation and real-time Ising schedules on one MPS of disjoint blocks.
  Its direct star compressor shares a strict bond cap across optional
  Symmray parity sectors, records discarded weight per bond and makes
  preparation overlaps optional. It supports weighted block ordering,
  adaptive ranks, batched Torch compression and double-precision readout.
  The [MPS ensemble runner](examples/ccs_mps_ensemble.py) saves resumable
  predictions. The OC-CCS CUDA kernel scales diagonal energies during
  the final rotation pass for eligible batches.

- [CoherentCoreSimulator](docs/api/optimizers/ccs.md) replays Pepsy's
  ordered gate queues and simulates Ising schedules on overlapping cores.
  Both paths support isolated cores and frozen or self-consistent ZZ mean
  fields. Self-consistent baths can retain coherent groups of exterior
  spins. Schedules also support conditional projection. The simulator
  accepts product MPS inputs and DMT region maps, returns Z and ZZ
  measurements, and reports positivity failures and overlap diagnostics.
  [NumPy and Torch backends](docs/api/optimizers/ccs.md#select-a-state-backend)
  support complex64 and complex128, with CPU and CUDA execution on Torch.
  Internal circuit segments share MPS exact-batch replay. Torch retains
  first-order reverse and forward gradients through gates, environments
  and reconstructed observables. CCS and MPS exact-batch replay now
  support fixed gates alongside trainable rotations under `torch.func.jvp`
  and `torch.func.grad`. Singular local ZZ matrices retain the linear
  result even when a nonlinear reconstruction fails.
  [Execution plans](docs/api/optimizers/ccs.md#plan-memory-and-batch-execution)
  batch compatible cores within a forward memory budget and check the
  requested schedule prefix before interpolating fields. An optional
  CUDA kernel fuses transverse rotations with the diagonal Ising phase.
  Eligible Ising schedules automatically use the
  [even spin-flip sector](docs/api/optimizers/ccs.md#use-spin-flip-symmetry)
  to halve ket storage. Opt-in mixed precision propagates selected cores
  in complex64 and reconstructs observables in double precision. Torch
  CUDA schedules can distribute sizes across CPU and GPU with separate
  memory estimates. The [ensemble runner](examples/ccs_ensemble.py)
  saves predictions and reports coverage for paper comparisons.

- [Dense gates in Pauli DMT](docs/api/optimizers/pauli_dmt.md#dense-gates-on-distant-sites)
  support one site or any ordered pair in both `PauliDMT.apply_gate` and
  `PauliMPO.apply_gate_dmt`. Distant gates automatically use interval transfers.
  `compile_gate` prepares a reusable weighted Pauli transfer MPO. Fixed
  `rzz(theta)` tensors compile analytically without a gate SVD.
  `PauliDMT` accepts the [same ordered gate stream](docs/api/optimizers/pauli_dmt.md#replay-a-gate-stream)
  as the MPS and MPO optimizers for one- and two-qubit conjugations.
  Bundled symbolic MPS rotations and native Torch MPO angles now
  follow the same backend conversion as positional symbolic gates.
  All three optimizers accept a single bundled gate and one-element site
  tuples, and reject boolean gate positions. Pauli-string `rot` gates
  preserve trainable Torch angles. Pauli DMT checks
  compiled transfers for overflow before replacing or extending the queue.
  [Ordinary MPO replay](docs/api/optimizers/mpo.md#dmt-gate-stream-replay)
  now defaults to interval transfers for fixed distant two-qubit conjugations
  including nondiagonal gates. Use `dmt_update="canonical"` for SWAP routing.
  Both MPO bases can carry verified identity channels directly through
  QR/LQ. Fixed ZZ intervals can use [block QR/LQ](docs/api/optimizers/pauli_dmt.md#exact-interval-transfer-mpos)
  and skip redundant square center factorizations on double-precision
  CPUs. The [optimized density split](docs/api/operators/mpo_dmt.md#optional-improved-bond-truncation)
  skips two large SVDs on eligible cuts and retries in Schmidt coordinates
  for nearly dependent protected directions, near ties at the rank cutoff
  or other failed numerical checks.

- [Scalar observable protection](docs/api/operators/dmt_protection.md#scalar-observable-protection)
  preserves selected MPO expectations by correcting the retained DMT
  center. Ordinary and Pauli replay accept this opt-in method. Interval
  checks reuse valid observable environments.

- [Pauli DMT trajectory summaries](docs/api/optimizers/pauli_dmt.md#monitor-a-trajectory)
  retain split errors, trace checks, rank use, sampled RDM extrema and
  positivity loss across timesteps. Loss labels leave the evolution
  unchanged. Long density chains use binary scaling during preparation.
  With unresolved pivots the optimized splitter compares feasible border
  completions. NumPy normalization avoids extra complex temporaries.

- [Pauli DMT](docs/api/optimizers/pauli_dmt.md#protect-regions-in-priority-order)
  now reports failed numerical preservation separately from insufficient
  rank during tier selection. A direct border SVD can preserve optional
  regions when the Schur pivot is unsafe to invert. Complex normalization
  handles representable subnormal centers. Rectangular rank-aware retries reuse the
  split SVD. Overlapping regions with small covers can avoid sparse flow
  overflow, and weighted purity samples accumulate scales in double precision.

- [Pauli DMT](docs/api/optimizers/pauli_dmt.md#reserve-rank-for-residual-correlations)
  can reserve residual rank when selecting optional protection tiers.
  [`plan_dmt_layout`](docs/api/optimizers/pauli_dmt.md#choose-a-2d-storage-order)
  compares 2D storage orders using gate spans and protected string counts.

- [Pauli DMT](docs/api/optimizers/pauli_dmt.md#sample-physical-density-matrices)
  adds sampled physical RDM and purity checks, explicit Pauli weighting and
  optional strict region tiers. The planner groups equivalent supports and
  caches structural projection plans per workspace.

- [Pauli DMT](docs/api/optimizers/pauli_dmt.md#track-compression-at-the-canonical-center)
  adds opt-in `track_overlap=True` for per-split Hilbert–Schmidt errors,
  squared overlaps and running totals using only the canonical center.

- [MPS compression](docs/api/optimizers/mps.md) now handles seeded and
  unseeded SRC on explicit sub-MPO events with older Quimb compressors
  that forward unknown keywords to tensor contraction.

- [BP-guided Frontier](docs/api/boundary/sweeps.md#bp-guided-frontier-experimental)
  adds deterministic K-state pruning for pairwise scalar networks and
  PEPS squared norms in `PatchContract`. Choose BP, Gram or real parity
  coordinates, reverse-environment ranking and optional patch reordering.
  [Block BP and Gram](docs/api/boundary/sweeps.md#disjoint-block-bp-and-gram)
  contract disjoint patches and fuse parallel bonds before BP. Set
  `max_block_entries` to limit each dense block output.
  Existing nonnegative Frontier defaults are unchanged.

- [Two-site PEPS full update](docs/api/optimizers/peps.md#two-site-full-update)
  starts truncated fits from simple update and clips negative eigenvalues
  of the Hermitian norm environment before reduced ALS. Use
  `full_update_kwargs={"psd_project": False}` for Hermitian averaging alone,
  or `run(warmstart_method="compress")` for the SVD guess. Native PEPO
  defaults are unchanged.

- [Analytical Ising PEPS tVMC](docs/api/vmc.md#analytical-ising-peps-time-evolution)
  adds dense open grids with holes and nonuniform bonds, corrected row sampling,
  independent regularization checks and optional MPI or CUDA fitting.
  Resume completed midpoint steps from atomic checkpoints, monitor effective
  energy sample counts and set optional energy and held-out error limits.
  Batched joins reuse row environments during sampling. Optional adaptive
  sampling extends chains using effective counts and split R̂ for spin observables.
  Optional bond balancing, spectral filtering, paired validation errors
  and relative update limits condition the fit. The full 10 × 10 example
  preset defaults to preflight.
  `VMC.sample()` forwards backend sampling options. Analytical `fit()`
  accepts retained chain batches directly, and `measure_samples()` shares
  flip ratios across named observables. The analytical adapter now reserves
  `"energy"` for the Hamiltonian like Torch and NetKet.

- [Open PEPS patches](docs/api/boundary/sweeps.md#open-peps-environments)
  estimate density matrices, cut virtual links and reduced gate environments
  with frozen SU or D2BP boundaries. `ReducedEnvironmentUpdateProblem.from_patches`
  feeds the same environment to the existing ALS solvers.

- [Batched simple update](docs/api/bp.md#simple-update-schedules) fuses
  shared bonds by default and compiles direct JAX sweeps with on-device
  stopping. [SU patches](docs/api/boundary/sweeps.md#simple-update-boundaries)
  track scale through contractions and signed intersections.

- [Simple-update patch boundaries](docs/api/boundary/sweeps.md#simple-update-boundaries)
  add `boundary="su"` for closed networks. Compute weights once per call
  or reuse a core and its separate weights without a BP solve.
  [Batched SU](docs/api/bp.md#simple-update-schedules) groups disjoint
  bonds for dense NumPy, Torch and JAX splits.

- [PatchContract](docs/api/boundary/sweeps.md#complex-cmi-boundaries) scales
  complex CMI projections per shared assignment and preserves the original
  cover weights. Scalar BP prunes trees only after convergence and retains
  their signed contributions in sums. Reduced bond updates keep Torch QR
  splits on the input device after NumPy use on older Autoray versions.

- NetKet spin PEPS now use boundary MPS when given `chi` alone. Compatible
  dense JIT boundaries default to
  [`dm-jacobi`](docs/api/vmc.md#configuration-dependent-density-matrix-compression)
  with configuration-dependent compression and differentiated subspaces.
  Uncapped calls still default to exact contraction. Use `contraction="exact"`
  for an exact reference or `contraction_opts={"method": "mps"}` for Quimb.

- **Packed exact MPS replay:** `MpsOptimizer` adds `exact-charge` and
  `exact-batch-charge` modes. Native Symmray U(1), U(1)×U(1), and Z₂ states
  keep amplitudes in fused charge blocks. Charge-preserving gate streams include
  nonlocal and periodic-seam gates with native fermionic phases.
  The batched charge path reuses shared fusion paths and folds unused branches
  before each gate to limit the number of active charge blocks.

- **PEPS real-time VMC:** Torch direct TDVP defaults to analytic gauge
  projection only for exactly contracted dense PEPS. Projection with a
  compressed dense contraction is an explicit option. NetKet TDVP restores
  the last yielded stop and its sampler state after an integration failure.
  VMC setups expose `make_tdvp_driver()` and `to_peps()` on both backends.
  NetKet accepts a time-dependent Hamiltonian on an existing setup.
  Add phase transport and connected two-time correlations for finite-state
  checks, with a sampled periodic TFIM pump–probe example. NetKet gains a
  centered sample-space TDVP solve, physical-slice derivatives and direct
  gauge projection for exact dense PEPS, and a Born-batch bridge for
  amplitude-based phase and probe estimates. The connected transverse probe
  can be prepared and fitted directly from a PEPS using a layered operator target.

- `pepsy.boundary.FrontierOptimizer` adds experimental K-state sweeps to
  `tn.contract(all, optimize=opt)` for closed nonnegative NumPy networks.
  `PatchContract(boundary="frontier", ...)` shares the vectorized engine,
  with explicit patches and diagnostics. Both support Cotengra order search,
  deterministic top-K selection, reweighted sampling and local lookahead.

- **Patch contractions:** `pepsy.boundary.PatchContract` reuses ordered or
  connected region plans for exact, CMI and BP-closed contractions. It
  supports aligned exact batches and concurrent independent region jobs.
  `from_sliding_windows` builds cached patch schedules from lattice coordinates
  with configurable stride and optional connected-support coverage checks.
  Per-run reports count region contraction jobs and expose their Cotengra FLOP and
  peak-memory estimates. Torch and JAX batch exact sweeps and compatible BP
  regions with `vmap`, reusing JAX `jit` kernels and reporting batch widths.
  Exact Symmray scalar batches preserve graded contractions and stack the
  resulting scalars. Exact sweeps keep graded dispatch after a disconnected
  component closes to a scalar. `contract_bp` applies the same patch cover
  to 1-norm or 2-norm loop-cluster contractions and returns the estimate,
  reusable messages, and BP diagnostics. Both patch factories accept an
  explicit boundary. Dense scalar patches also accept `boundary="uniform"`
  and `boundary="bp-one-step"` for all-ones messages and one parallel D1BP
  update from all ones. Fixed-cover CMI sweeps accept aligned batches, use
  native Torch and JAX mapped contraction kernels, and support tracing the
  whole sweep with JAX on prevalidated inputs. Connected-region plans check
  shared-index incidence before reuse. Scalar BP can cap the region family
  before solving messages and shares preset contraction paths across matching
  regions. NumPy contractions reuse site boundary reductions within each run.
  Sliding windows also accept irregular graphs and explicit tensor orders.
  Exact and CMI sweeps can cap materialized frontiers. Adaptive CMI batches
  score covers together and group lanes by their chosen cover. CMI preserves
  shared hyperedges across cuts, isolates local support auxiliaries and checks
  support values by default. Batch exponents follow individual contraction
  dtype promotion on the input device. Both patch factories share bounded
  geometry caching with positional remapping across equivalent networks and
  incremental connected-region discovery across cutoffs. Complex CMI
  contracts phase-sensitive conditional Schmidt projectors with the same
  single-network and batched entry points, including fixed-cover JAX tracing.
  Exact and CMI sweeps can also limit estimated live contraction entries per
  dispatch using `max_peak_entries`, including mapped batch lanes.

- **Sliding PNE:** `pepsy.bp.sliding_partitioned_expand` evaluates bounded
  sliding slabs without a BP fixed point. It accepts explicit product-mode
  seam projectors and reports completed widths, estimated work, and budget
  stops. The full-width endpoint recovers the exact closed scalar contraction.

- **Native fermionic PEPS and D2BP:** prepare definite Fock product states
  and preserve graded density-gate phases. Plain and relay D2BP handle
  sparse charge maps and uniform flat Z₂ messages. The 2-norm cluster
  contraction includes the BP boundary messages, including on MPS clusters.
  Simple update keeps compatible fixed-size flat gates and selects sparse
  Symmray storage for reduced sectors or cutoff-based splitting.

- **Native fermionic MPS:** physical occupations use `(n_up, n_down)`,
  while native U(1)×U(1) and Z₂×Z₂ charge tuples use `(n_down, n_up)`.
  The block-sparse `guess-src` initializer uses charge-preserving random
  MPS sketches and graded QR on NumPy and Torch. Target-sector weights guide
  capped sketch ranks. One-site `dmrg` refines within the chosen ranks.
  `dmrg2` starts with two two-site sweeps by default and uses native SVD to
  adjust ranks before one-site refinement. For native two-site gate streams,
  `mode="src"`, `"srcmps"`, `"zipup"`, and `"dm"` use the same graded
  swap-and-SVD replay as `"direct"`.

- **Native fermionic derivatives:** Torch keeps the autograd graph through
  DMRG2 guesses and rollback copies. At zero cutoff, JAX can trace and
  differentiate supported native direct and DMRG2 replay. JAX DMRG2 uses
  direct initialization on that path. See the
  [native derivative settings](docs/api/optimizers/mps.md#native-fermionic-replay-derivatives).

- **Native spinless fermions:** use shared graded monomial ordering for
  pairing and Majorana Hamiltonian terms and their evolution gates.

- **Fermionic compatibility:** validated with [Symmray 0.5.0](https://github.com/jcmgray/symmray/releases/tag/v0.5.0)
  and [Quimb 1.16.0](https://github.com/jcmgray/quimb/releases/tag/v1.16.0).
  A focused compatibility suite also passed with Quimb 1.15.0.
  Flat Z₂ support here covers PEPS and exact patch contractions.
  `MpsOptimizer` replay was validated with sparse Symmray arrays.
  See the [compatibility and validation notes](docs/development/notes/symmray.md#2026-12-18-native-fermionic-compatibility)
  for test coverage by version and the Quimb Jordan–Wigner ordering change.

- **DMT RDM preparation:** share diagonal gate factor arrays and the exact
  input MPS norm across unitary patch cones. Trace only the requested exterior
  environments for those targets.

- **DMT diagonal gate contractions:** cancel patch-local gates from the final
  commuting diagonal block in RDM target purities. Closed MPS overlaps and
  replica traces use shared spin indices for diagonal gate factors.

- **DMT contraction term reports:** gate budget plans can include each closed
  tensor-network path with its log10 FLOPs and log2 peak live tensor bytes.
  Scalar patch estimates report both purities and the cross trace.

- **DMT Trust-Krylov diagnostics:** opt in to global, RDM, and MPO loss
  terms for each retained iteration. Whole-batch planning checks whether
  one fit can replay the entire gate stream within the contraction budget.

- **DMT scalar RDM defaults:** stateful DMT uses closed Cotengra trace
  contractions by default for full-chain tensor-network targets. Exact MPS
  and density-MPO gate batches build per-patch light cones for explicit
  supports, connected regions, and sliding covers.

- **DMT input normalization:** normalize owned MPS inputs to unit norm and
  density MPO inputs to unit trace before constructing evolution targets.
  Scaled native chain contractions avoid extreme-amplitude overflow without
  changing bond ranks or caller tensors. Candidate normalization stays inside
  the loss; general nonunitary MPO targets retain normalized readouts.
  Normalize before converting to fit precision and redistribute very small
  trace factors to keep MPO cores finite.
  Supplied references and evolution MPOs with extreme core scales are
  prepared before conversion to the fit dtype.
  Evolution MPO scaling also accounts for products of core magnitudes across
  the chain.

- **Dense MPS gate batching** combines long diagonal and basis-permutation
  runs on large Torch CPU statevectors when the net permutation is the identity.

- **MPS regional RDM diagnostics** report RMS and worst-region Frobenius
  errors at replay checkpoints. Enable them with `rdm_diagnostics=True` and
  supply logical regions through `rdm_regions`.

- **Exact DMT gate budgets:** size post-handoff MPS batches with
  `gate_batch_max_log10_flops` and `gate_batch_max_peak_bytes`. Reuse the
  schedule for matching fixed layouts and report the estimated cost of each fit.
  Scalar patch fits plan replica contractions and cache their own schedules.
  `DmtOptimizer.plan_gate_batches()` estimates the queued or supplied gate
  stream without evolving the MPS or starting a fit.
  Batch costs include the base-10 logarithm of FLOPs and the base-2 logarithm
  of peak tensor bytes.
  `BudgetedDmtOptimizer` plans fixed-layout MPS and MPO gate streams, orders
  commuting two-site diagonal blocks by chain span, and backs off over-budget
  batches. `plan_step` returns the gate batches for one supplied step and
  a log10 FLOP budget. It accepts a log2 peak byte budget and reuses affordable
  batch sizes to limit contraction searches. The budgeted class plans with
  log10 FLOPs 8.5 and log2 peak bytes 25 by default. Exact replay accepts
  `gate_batch_cost_scope="gates"` to budget gate contractions while fitting
  the full loss. Its gate-contraction budget can
  compare commuting gate orders by FLOPs, with full RDM costing available
  through `cost_scope="fit"`.
  Auto ordering can group mapped gates by physical orientation and periodic
  seam and screen large gate streams before validating their budgets.
  Exact scalar RDM targets share environments by backward light cone.
  `plan_step(plan_path=...)` saves per-batch estimates and the selected
  overlap paths. A matching whole-batch fit can reuse the estimated path.
  `layout_cache_size` retains compiled JAX objective and gradient functions
  across a repeated SciPy batch schedule.
  Budgeted plans take the canonical center, OneDMap, connected region size
  and boundary conditions alongside the patch cover. The planner probes
  more batch widths and prefers fewer feasible fits. `run_plan` replays
  the reported batches, validates the gate stream and RDM geometry,
  and retains the schedule's compiled layouts.
  The planner now uses a fixed open-chain norm contraction, retains all
  automatic order trials on warm repeats, and offers an exact partition
  search for short streams. Replaying a newly saved plan checks the
  fit precision inferred from the state and observable MPOs.
  An infeasible search reports both requested limits and the blocking
  contraction estimate.
  Over-budget overlaps can retry with independent FLOP and peak-tensor
  searches using CMA-ES or Optuna. Path search uses trial counts and
  saves the selected overlap path. Replay uses the planned norm path
  for the density-MPO candidate and accepts a log2 peak tensor limit.

- **DMT interval replay** now defaults to `dmt_update="interval"` in
  `MpoOptimizer.run`. Supported distant diagonal gates on NumPy, Torch and CuPy
  use a joint ket/bra transfer, including the first gate and gates with
  protected observables. Use `dmt_update="canonical"` for the previous
  schedule. Unprotected correlations can differ at finite bond dimension.
  Large protected windows now build string plans on demand at active cuts.

- **DMT gate update defaults:** `MpoOptimizer.apply_mpo_sandwich` and
  `apply_transfer_mpo` default to zero local alternating refinement sweeps,
  matching gate-stream replay. Pass a positive `max_refinement_sweeps` to
  enable them. Exact and relaxed split attempts reuse the same Schmidt data
  within each bond update.

- **DMT patching:** `DmtOptimizer(..., patching={...})` fits larger local
  sliding patches covering every requested connected ℓ-site support for
  density MPOs and pure MPSs. Configure shapes, stride, greedy selection and
  a term-count limit; invalid covers raise. Scalar losses include exact MPS
  gate targets without dense RDMs. Reports expose coverage counts, and the
  protected initializer keeps the original small-region constraints.
  Direct MPS compression through `fit_step(state)` also uses scalar targets.
  Scalar MPS fits keep exact circuit patches with a separate global reference.
  Automatic loss selection supports explicit RDM targets, gate windows, and
  warm-up sweeps. Whole-block circuit fits keep automatic observable targets
  tied to the evolution when supplied a separate global reference.
  Squeeze unit axes before closed contractions to support long product states.

- **DMT throughput:** reuse fixed observable weights with
  `pepsy.operators.prepare_dmt_observables`; keep bounded compiled variants
  and correctly invalidated workspace environments. Ordinary inputs still
  refresh per call. Remove redundant normalization and batch scalar checks
  and cut-balancing order reads on NumPy/Torch/JAX.

- **DMT error measurements:** `MpoOptimizer.apply_mpo_sandwich` now defaults
  to `measure_errors=False`, matching compression, interval updates and replay.
  Pass `True` to collect RDM/global distances; preservation checks are separate.

- **DMT observable fixes:** combine state/observable exponents before restoring
  expectation-error units; report unrepresentable absolute diagnostics without
  an overflow exception. Use native matrix products for observable environments
  and reuse automatic side-selection ranks within each cut. Balance extreme
  reciprocal observable-channel gauges before normalization; reject remaining
  normalization underflow instead of silently losing protected measurements.
  Normalize subnormal complex observable cores without an overflowing
  intermediate reciprocal.

- **DMT selection cache:** reuse connected candidates across measurement
  support selections. Empty supports skip enumeration and its cluster budget.

- **Measurement-aware DMT:** select connected ℓ-spin regions covering chosen
  supports with `required_supports` or `select_dmt_regions`. Add exact ordinary
  or Pauli MPO measurements with `protected_observables`, including observable-
  only compression and post-gate/interval protection. This is distinct from
  finite variational observable penalties. `PauliMPO.collective_z_squared`
  builds the collective measurement with bonds at most three.

- **DMT cut planning:** cache immutable single-cut string plans across routed
  2D updates using the actual crossing inventory, cut and selection settings.
  Protection vectors and numerical ranks still refresh with the current state.

- **Connected-region DMT (API change):** `square_lattice_dmt_regions(...,
  region_size=ell)` now selects every connected ℓ-spin region, default ℓ=3.
  The former `kind` selector and plaquette default are removed. Geometry
  inventories are cached automatically with canonical JSON keys including
  boundaries, mapping, storage order and size. `MpoOptimizer.dmt_lattice_regions`
  follows the same contract. Optimized truncation reuses protected bases and
  fixed target checks within each cut.

- **DMT fixes:** saturate absolute-cutoff conversion for tiny external MPO
  scales, and retain the selected scalar or dense loss when enabling a
  larger-reference accuracy report.
  Require Autoray 0.9.1 or newer so cached native SVDs cannot bypass an
  activated stabilized Torch policy.

- **MPO DMT replay:** `dmt_max_refinement_sweeps` defaults to zero. Set a
  positive limit to enable alternating refinement of optimized splits.

- **MPO DMRG:** use two-site updates for oversized `dmrg1` bonds, and apply
  `target_cutoff` when factoring gates in batched materialized targets.

- **DMT refinement:** use `refine_objective="fidelity"` with `local_slack`
  to refine the normalized global overlap of a density MPO under the
  first-stage RDM bound. Use `refine_solver="ccsaq"` for NLopt CCSAQ or
  `refine_solver="gauss-newton"` for matrix-free pure MPS fidelity refinement.
  MMA and CCSAQ reuse traced Torch contractions for scalar MPS RDM targets.
  `refine_solver_options` exposes a wall-time limit and value-only inner trials.
  `refine_solver="mma-ccsaq"` shares one refinement budget across both solvers.
  `refine_solver="cobyla"` adds derivative-free constrained refinement.

- **MPO replay:** dense gate pairs `(U, Y)` apply `U @ O @ Y†` in every
  mode. A bare `U` applies `U @ O @ U†`. The full-MPO DMT sandwich now
  uses the same direction. Sub-MPO compression preserves custom physical
  indices and site tags, handles lower gates on rectangular MPOs, and
  computes norms for gates acting on more than two sites. Both DMT
  optimizers build full-MPO targets with
  Quimb's native lazy sandwich. DMT compression initializes the existing
  CuPy namespace compatibility hook for native CuPy inputs.
  [Migration guide](docs/development/api-migration.md#unreleased-mpo-gate-convention).

- **DMT planning:** reuse protected physical strings across sweeps with fixed
  region geometry.

- **Connected DMT regions:** select a fixed size in mapped `DmtOptimizer`
  fits with `ell`. `MpoOptimizer.dmt_lattice_regions` uses `region_size`
  and defaults to connected triples.

- **DMT refinement:** retain the best accepted split when an optional Torch
  pseudoinverse fails to converge.

- **Density MPO sandwiches:** guard the Frobenius norm of trace-one density
  targets by default. At zero cutoff, fitting bonds use QR/LQ. Relaxed
  retries reuse the Schmidt decomposition. Pass `density_norm_guard=True`
  to require unit trace.

- **DMT RDMs:** reuse normalized partial contractions across overlapping
  regions during verification and error measurement.

- **Direct MPO DMT:** expose `"protected-svd"` as the name for the original
  split, with `"paper"` as an alias. `MpoOptimizer.dmt_lattice_regions`
  maps periodic connected supports through the active MPO layout.
  `dmt_measure_errors=True` reports local RDM and global Hilbert–Schmidt
  errors for each complete gate update.

- **Variational DMT:** `DmtOptimizer.compress_mpo_variational` refines density
  MPOs against the full target with optional fixed MPO expectation penalties
  and independent RDM bounds.

- **Pauli DMT:** add opt-in physical RDM and global Hilbert–Schmidt
  distances for each bond split and complete transfer interval.

- **Lattice MPO DMT:** select optimized truncation by default for explicit
  regions. Add periodic plaquettes and connected triples through
  `square_lattice_dmt_regions(..., periodic=True)`.

- **MPO DMT:** use a generalized Schur completion in optimized splits. It
  accounts for both off-diagonal protected ranks, handles singular and
  rectangular borders, and finds the fixed-border one-cut optimum at zero
  cutoff when the numerical ranks are resolved.

- **DmtOptimizer:** evaluate implicit observable penalties and bounds on
  the evolved state when an independent global reference is supplied.

- **DmtOptimizer:** extend exact and compressed gate batches, fidelity-gated
  DMRG replay, scalar patch losses, gate-window fits, and canonical center
  control to density MPOs. Density replay uses normalized Hilbert–Schmidt
  fidelity and preserves unit trace.

- **DmtOptimizer:** add the opt-in `initial_guess="dmt"` for full-chain
  density MPO fits. The protected SVD seed preserves configured marginal
  regions, including mapped 2D plaquettes, before variational fitting.

- **DmtOptimizer:** add stateful gate-stream replay with the MpsOptimizer
  constructor and queue conventions. `mode="gate-exact"` adds a configurable
  gate-count limit per batch, exact layered global contractions, and
  diagonal-aware RDM light cones. `mode="gate-compressed"` uses fidelity-based
  batches of capped replay targets by default. `pepsy.fitting.DensityFit`
  remains available for stateless fitting.

- **DmtOptimizer:** default to bond-capped DMRG replay before the batched
  RDM fit. Track the fidelity product across runs and retry the first gate
  that would reach 0.9995 with the selected RDM mode. An evolution MPO uses
  the same carry with an SRC seed and three one-site sweeps. Check its
  single-precision fidelity near the floor in double precision and defer
  a requested capped global reference to the RDM fit.

- **DmtOptimizer:** use a fixed bond layout and a normalized canonical
  center at MPS RDM fit boundaries, independently of the solver. Configure
  a persistent center with `center_site` or use the midpoint by default.
  Stabilize candidate and reference shapes for reuse of compatible JAX
  compiled programs and Torch eager contraction programs.

- **PEPS TDVP:** add an experimental driver for deterministic real-time
  evolution of small dense open-boundary PEPS from local Hamiltonian terms,
  with frozen boundary maps, matrix-free CG, and explicit midpoint steps.
  Torch uses explicit tangent and adjoint contractions by default when
  installed for NumPy input. JAX provides the autodiff reference.
  Optional diagonal bond balancing uses equivalent PEPS coordinates for each
  solve and returns the velocity in the input coordinates. Torch reports
  CG iterations and metric actions per solve. Its optional profile mode
  records contraction timings and virtual-bond gauge leakage. Optional
  full bond-Gram balancing handles mixed virtual gauges. Large weakly shifted
  Torch solves use a low-rank sketch preconditioner by default.

- **DMT TDVP:** evolve an open MPS from a Hamiltonian MPO with a joint
  fixed-rank tangent solve, patch RDM rate penalties, and explicit midpoint
  integration. Select explicit contractions or autodiff for the patch Jacobian.
  Handle Hamiltonian MPO bond names that collide with MPS physical indices.
  Report when a requested lattice patch size yields no connected patches.

- **DmtOptimizer:** fit a pure MPS to a layered MPO step using global overlap,
- **Native fermionic MPS SRC guesses:** replace the randomized-SVD replay
  substitute with charge-conserving random MPS sampling environments and
  graded QR projectors (SRCMPS). Remove its deterministic-SVD cutoff fallback;
  SRC uses the total `chi` budget, independently of `cutoff_mode`, including
  `"rel"`. Preserve U1/U1U1, NumPy/Torch precision/device, window boundaries,
  and exact-target separation. Report `symmray-srcmps` in diagnostics. Restore
  unknown low-precision native canonical centers with graded QR rather than
  dense Gram scans.

- **DensityFit:** fit a pure MPS to a layered MPO step using global overlap,
  geometry-aware patch density matrices, and selected observable penalties.
  Reuse ordinary FIT, Cotengra contraction paths, compiled JAX host-solver
  derivatives, and the native JAX L-BFGS scan across compatible steps.
  Keep recent tensor layouts available across adaptive batches. Share
  partial left and right contractions across MPS patch readouts by default.
  Default to the scalar Frobenius objective for pure MPS gradient and DMRG
  fits with evolution-derived tensor-network targets and no warm-up. Keep
  two-copy networks closed and reuse the Torch L-BFGS contraction program
  across compatible fits with fresh targets.
  `rdm_loss="dense"` selects matrix readouts explicitly.
  Batch matching scalar contractions with `torch.vmap` and `jax.vmap` by
  default on CPU and accelerators. Default L-BFGS fits to 500 steps in
  complex128 and apply the fit's loss and gradient tolerances to both native
  solvers. Compile JAX L-BFGS readouts on the first fit for a layout.
  Restore mixed canonical form after each pure MPS fit at a gate-local or
  chain-midpoint center. Pass `center_site` to select the center explicitly.
  Evaluate bounded RDM errors from sliced residuals to resolve small
  differences, keep the retracted TDVP center normalized, and propagate an
  explicit zero `ftol` to Torch L-BFGS's inner change threshold.
  Default RDM-first refinement to NLopt MMA with a SciPy `trust-constr`
  fallback and a `refine_solver` override.
  Add a 1D transverse-field Ising
  comparison against global FIT and exact propagation, with trust-region
  refiners and optional Hessian-vector product budgets. Add a local-first
  fit with a density-error budget for fidelity recovery. Default weighted fits
  to trust-NCG with a 100-iteration cap and expose `ftol` and `gtol`.
  Cache JAX readouts
  and pass changing nonzero loss weights as numerical inputs. Add explicit
  patch density and MPO expectation bounds with a feasibility check, plus
  a same-circuit comparison with the Julia Patchwork implementation. Refine
  the RDM fit with a nonlinear short-patch error bound and a global or
  larger-patch objective. Accept previous-state seeds and connected lattice
  supports. Add optional cached one-site RDM warm-up sweeps for MPS and MPO
  fits. Fit Hermitian, unit-trace density MPOs directly or after a layered
  conjugation step. Use squared Hilbert–Schmidt distance for the global MPO loss and
  reuse the MPS optimizer with JAX or Torch autodiff. Fit directly to supplied
  density MPO patch targets and constrain short-patch error during larger-patch
  refinement. `IsingLightCone` computes exact targets for the symmetric Ising
  circuit from a density MPO. Share boundary and trace transfers across its
  patches and reuse exact Cotengra contraction expressions across steps.
  Accept independent local RDM targets and a global reference for MPS fits,
  with an explicit global weight and local-only/global-only modes. Add
  `CircuitLightCone` for unitary gate lists on MPSs, MPS support to
  `IsingLightCone`, and `build_mps_reference` using existing gate/MPO replay.
  Evaluate light-cone targets natively with NumPy, Torch or JAX, retaining
  dtype/device and state derivatives, including JAX JIT. Initialize missing
  native stop-gradient dispatch through the existing backend converter APIs.
  Use a persistent 256-trial Cotengra path search by default for light cones
  and report total log10 FLOPs and peak log2 live tensor bytes per evaluation.
  Reduce exact MPS Ising light-cone costs by absorbing onsite rotations and
  contracting diagonal boundary phases in separate ket and bra layers.
  Keep previous-density-MPO seeds independent of target scale, handle
  auxiliary site-tag collisions, and validate evolution-derived local
  targets when a separate reference is supplied. Support observable-only
  refinement and match JAX Hessian tangent dtypes in SciPy `trust-constr`.
  Normalize MPS and density-MPO overlaps before forming squared distances,
  bound MPS fidelity by one, isolate colliding MPO bond names, and skip the
  solver when every objective term is disabled. Batch RDM validation and
  Hermitian-basis conversion on the array backend, reuse overlapping
  one-site window layers, and refine feasible fits under explicit bounds.
  Search 256 trials in parallel with Pepsy's default DensityFit contraction
  planner and persist the resulting paths across runs.
  Keep weighted observable targets on the exact MPO-applied MPS when using
  a capped reference for global overlap.
  Accept `OneDMap` for coordinate supports, unitary `gates=` in `DensityFit.run`,
  and an optional capped global reference from either evolution input.
  Default gate references to one-site DMRG replay with `guess-src` initialization.
  Optionally use one capped MPS for both the gate-step overlap and patch
  RDM targets. Default its cap to four times the fit cap and report local
  replay compression fidelities for DMRG and direct replay. An optional
  larger-cap replay reports the change in overlap and patch RDM targets.
  Default full gate lists in `DensityFit.run` to adaptive batching with a
  local and cumulative replay fidelity floor of `0.999995`. Use
  `gate_batching="whole"` to fit once or `reference_rdms=False` for exact
  circuit patch targets. Default to closed scalar patch contractions on
  gradient and DMRG fits with shared MPS references.
  Check single-precision replay near the fidelity limits using double-precision
  overlaps. Establish a canonical starting norm for whole-block and adaptive
  replay on NumPy and CuPy.
  Optionally schedule disjoint and exactly diagonal gates on the MPS chain.
  Preserve custom MPS site tags when replaying gates on three or more sites.
  Initialize the variational MPS by directly compressing its global MPS reference.
  Support `guess-zipup` and `guess-src` for FIT initialization before the RDM solve.
  Add joint one-site DMRG sweeps for gate and MPO evolution of pure MPSs.
  Reuse patch windows across DMRG centers, batch their contractions, and
  support trace-constrained fitting of density MPOs.
  Add opt-in gate-window RDM fits that update only the canonical MPS
  window and cache exterior contractions. Select touching patches or retain
  the full configured patch loss.
  Support fixed MPO expectation targets and their weighted penalties in both
  autodiff and one-site DMRG fits. Build effective Hamiltonian MPOs from
  Gaugy's ordered BCH expansion with `pepsy.interop.bch_hamiltonian_mpo`
  and select their bond ranks with a canonical SVD sweep by default.
  Prepare CuPy targets and seeds on CUDA and use Torch or JAX autodiff via DLPack.
  Default the first-stage solvers to `ftol=1e-12` and `gtol=1e-9`.

- **Lattice-DMT transport benchmark:** add the decoupled-chain Fig. 2 physics
  from arXiv:2610.40776, traceless energy-operator evolution, physical-path versus
  chain protection, independent sparse typicality and exact small references,
  plus a provenance-labeled PDF curve fixture. Keep TEBD/TDVP distinctions explicit.

- **Public DMT interval maps:** add transactional `apply_transfer_mpo` to
  ordinary `MpoOptimizer` and native `PauliDMT`, with canonical reuse,
  exact post-action targets, interval/full controls and update-level warning
  reports. Add double-precision Torch lattice comparisons. Expose explicit
  forward-only CPU `cpu_qr="scipy_pivoted"` through `TorchLinalgConfig`, and
  avoid subnormal complex QR phase overflow without clipping pivots.

- **DMT robustness:** isolate macOS 26 Accelerate real-QR heap corruption and
  use scoped exact pivoted QR in managed DMT/native Pauli paths. Skip unused
  region maps for exact zero-cutoff splits, cache immutable rank-aware plans,
  and add `complete_dmt_regions` for explicit physical-support coverage.
  Add matched timestep/bond studies and a separate positive-factor research
  control; the latter does not preserve DMT's exact marginal constraints.

- **DMT protection assembly:** share normalized partial contractions across
  overlapping protection strings within each bond update, in ordinary and
  Pauli coordinates. Keep numerical vectors local to the current tensors and
  gauge; document inherited subregions and conservative protected-rank budgets.

- **Stabilizer MPS on Torch CPU** recovers complex QR and SVD factors for
  ill-scaled inputs, including mixed-scale batches and native SVD convergence
  errors. Phase extraction handles subnormal and large finite QR pivots.
  Finite-bond DMRG uses a direct FIT warm start when Quimb cannot generate
  backend-native SRC tensors.

- **Stabilizer measurement branches** now expose weighted measurement records
  and reusable conditional states for fixed-fault MPS and tree circuits.
  Preserve the simulator's compression settings and support NumPy diagnostics
  on the default exact-cooling and tree norm-tracking paths.

- **No-error trajectory branches:** record exact identity outcomes of fixed
  stochastic mixtures without applying an ordinary gate. This prevents an
  unnecessary finite-bond MPS compression on Pauli no-error draws; independent
  and coalesced replay now match the clean path when no fault occurs.

- **Canonical metadata parity:** add independent, stable `info_c` dictionaries
  to `PauliMPO` and `PauliDMT`, with the same center/synchronization convention
  as `MpoOptimizer`. Reuse validated native gauges, record QR/SVD/DMT centers,
  invalidate on managed changes and retain correct metadata after failures.

- **Cached canonical DMT replay:** default to `dmt_update="canonical"`,
  retaining owned cores and trace environments across run calls and exact
  one-site actions. Keep `info_c` stable and invalidate caches on detected
  tensor, metadata or option changes. `dmt_update="full"` remains an explicit
  reference route; protected-SVD and dtype defaults stay unchanged.

- **DMT interval prototype:** reuse canonical/trace workspaces for affected
  transfer-MPO intervals; add real-Pauli 6×6 benchmarks, independent trace
  guarding, chi/cost comparisons and explicit large-chi failure records.
  Keep the protected splitting rule unchanged.

- **Tensor-network error mitigation:** collect randomized Pauli shots from
  noisy MPS gate streams and reuse a middle-out mitigation MPO across shot
  batches and observables. Validate explicit single-precision gates with a
  dtype-aware unitarity tolerance. Support dense Torch trajectory replay,
  mitigation MPO compression, and shot scoring on CUDA.
  Require backend-native SRC for CUDA MPO fits that use SRC warm starts.

- **Noisy MPO queues:** accept named unitary gates and local noise in the MPS
  tuple syntax. Fit dense two-site channels as exact local layers in DMRG,
  keeping the exterior MPO bonds compatible with the active fit window.
  Apply the same FIT initialization policy to gates and two-site channels,
  with SRC as the default warm start. Symmray MPOs use a seeded native
  randomized SVD warm start, with full sector spectra for cumulative cutoffs.

- **MPO channel diagnostics:** measure the exact Kraus target trace before
  compression so trace lost to truncation is reported separately. Trace the
  physical legs locally before planning the dense virtual contraction.

- **Full-update boundary FIT:** forward `boundary_kwargs['fit_contraction_opt']`
  to the variational boundary fit so its contraction planner can be selected
  independently of the outer norm contraction.

- **ALS random restarts:** opt into SVD plus random trials with
  `random_restarts=1, restart_seed=...` in reduced loop-cluster ALS,
  prepared replay (including batches), and `PepsOptimizer` full-update
  controls. Select by the actual residual in the same frozen environment;
  report per-trial outcomes and total iterations. Defaults retain one trial.

- **2D DMT accuracy benchmarks:** add complete square-lattice Ising gate
  schedules with continuous-time and uncompressed-circuit references,
  bond/timestep sweeps, ordinary variational MPO comparisons, independent
  preservation audits and positivity diagnostics in complex128.
  Extend local exact references through 4×4 without global densities;
  add t=20 shape/runtime comparisons and exact rank-two Ising target probes.

- **DMT check costs and API:** replay now defaults to cheap bond/trace checks
  (`check_regions=False`, or `dmt_check_regions=False`). Full-region replay
  verification remains opt-in and now also covers Pauli's default triples.
  Strict standalone sweeps retain one final full-region check while avoiding
  redundant per-bond scans. Density trace checks stay active on all paths;
  reports expose the resolved `check_regions` setting. Update the DMT skill
  with verification, larger-window and independent benchmark workflows.

- **Larger DMT windows:** index crossing regions once during workspace
  preparation, preserving protection strings and cover ordering while avoiding
  repeated full-inventory scans. Add complex128 four-/five-site preservation,
  exact-dynamics accuracy and large-chain/bond profiling benchmarks.

- **DMT verification policy:** add `preservation_check="warn"` to continue
  after finite preservation errors and retain their measured defects, and
  `"off"` to skip outer verification. The library default remains `"raise"`;
  MPO replay uses `dmt_preservation_check`. Ising benchmark CLIs default to
  warning mode and expose the supported Torch CPU SVD driver selection.

- **MPS numerical references:** keep NumPy two-site gates exact before
  zero-cutoff `direct` state compression, and avoid unavailable NumPy
  stop-gradient dispatch in norm and overlap diagnostics. Add an L=16 Ising
  DMT/MPS comparison with exact state-vector references and independent
  protected-density audits, CPU Torch complex128 runs, positivity traces,
  and direct comparisons with digitized White et al. Fig. 7/8 references.

- **Experimental PEPO mixed SVD seeds:** optionally combine discarded singular
  directions with feasible factors and accept only protected objective improvements.

- **Experimental PEPO weighted DMT:** minimize weighted regional errors using
  single-layer maps while retaining the selected hard regional constraints.

- **Experimental PEPO DMT ALS:** add guarded equality-constrained alternating
  factor refinement, with SVD factor bases and per-region feasibility checks.

- **PEPO DMT feasibility:** retry early gradient stops when regional residuals
  exceed tolerance, preflight map allocation, and allow optional objective
  refinement to be skipped for lower-cost constrained replay.

- **PEPO density gate replay:** add `PepoOptimizer` with local SVD,
  simple-update and boundary-MPS full-update modes. Experimental small-system
  DMT uses exact or boundary-MPS single-layer regional maps for NumPy PEPOs,
  with bounded per-run map reuse and exterior-update invalidation.

- **DMT precision and API guidance:** reject relaxed-mode weights whose metric
  cannot be represented in the tensor dtype, and clarify cutoffs, optional
  region checks and the scope of bond-local variational refinement.

- **DMT region and small-bond options:** add rank-aware protection-cover
  selection, reuse maximal-region contractions for contained regions, and an
  explicit trace-preserving relaxed fallback with density-error reporting.

- **Optional DMT refinement:** add `truncation="optimized"` for guarded
  compatible-border SVD and equality-constrained alternating bond refinement,
  accepting only feasible improvements over the paper seed. Add
  `region_selection="min_cover"` to share physical-string protection across
  overlapping mapped regions. Expose both in ordinary/Pauli MPO compression,
  Pauli gate evolution and ordinary MPO replay; retain the fast defaults.

- **MPO DMT replay:** add `MpoOptimizer(mode="dmt")`, `compress_dmt` and
  optional per-gate reports for computational-basis MPOs and mapped 2D regions.
  Build exact gate targets before protected truncation, retain transactional
  updates and suppress inapplicable norm-survival fidelity estimates. Add
  dense/product-mixture references and 2D CPU benchmarks. Correct legacy
  Autoray backend-string namespace collisions with a capability-gated shim.
  Default ordinary-MPO compression cutoffs to dtype-aware `"auto"`; reuse
  canonical cores and trace environments for adjacent gate updates after
  the initial protected sweep, retaining mandatory marginal checks.
  Reduce large-square checking costs with balanced log-scaled region
  contractions, strided trace reductions and per-pair projection reuse;
  add fixed-input 6×6/8×8 chi sweeps with explicit budget rejections.
  Route later nonlocal MPO gates with exact forward swaps and protected
  return swaps, checking mapped physical regions and restoring the final cap.
  Bound density-routing trace roundoff against the actual gate target and
  retain native gradients without forcing unit trace.

- **JAX L-BFGS precision and restoration:** keep internal coordinates and
  line-search buffers in a common precision while preserving objective input
  and result dtypes. Fix mixed-precision compilation failures, rounded loss
  caches and stale equal-loss best states; reject nonfinite initial parameters
  and trial points that overflow the original parameter dtype.

- **Native JAX L-BFGS and ordinary MPO DMT:** add
  `GradientOptimizer(solver="jax-lbfgs")` using Optax zoom line search,
  compiled device-side iteration chunks, complex coordinates, cached values
  and counted trial evaluations. Add `compress_mpo_dmt` for dense open
  ket/bra MPOs, sharing protected SVD with Pauli DMT and preserving default
  three-site or explicit-region reduced operators without a basis conversion.

- **1D/lattice DMT performance and API:** use matrix products for canonical
  gauge moves and cheaper intermediate region scaling while retaining all
  preservation checks. Add a workflow guide and reproducible CPU profiling
  example covering compression and persistent evolution.

- **Pauli DMT gradients:** use native matrix exponentials for trainable Torch
  Hamiltonians, avoiding NaN eigenvector gradients for degenerate generators
  such as `ZZ` while retaining per-call gate reuse.

- **Lattice Pauli DMT:** reuse normalized identity environments and use
  matrix multiplication for regional checks, reducing repeated contractions
  without disabling per-split preservation validation.

- **Lattice Pauli DMT:** accept configurable physical-region site sets and
  generate square-lattice plaquettes or connected triples; protect their
  reduced operators during DMT compression and adjacent gate updates. Map
  permuted MPS storage positions with `site_order`.

- **Pauli DMT:** add explicit density/connected and raw-operator protected
  compression through `PauliMPO.compress_dmt`, adjacent local
  `apply_gate_dmt`, and `pepsy.optimizers.PauliDMT` second-order evolution.
  Reuse Quimb decompositions and Autoray backends; preserve three-site partial
  traces through truncation, with separate support/residual diagnostics,
  compact reconstruction and persistent trace/canonical environments.
  Rescale small centres/norms, retain protected Schmidt support, and verify
  standalone sweep marginals with log-scaled environments; reject insufficient
  precision rather than returning an unchecked local error.
  Use directional final QR, reuse unchanged SVD/prepared gates locally, and
  carry the canonical centre through serpentine parity sweeps.
  Support dtype-aware `cutoff="auto"` and Quimb cutoff modes on the
  unprotected spectrum, with physical-norm units for absolute policies.
  Avoid refactoring a fully protected bond for positive cutoffs and detect
  excessive per-gate trace defects for resolved nonzero-trace inputs.

- **Pauli MPO / DAOE:** add exact Pauli-weight damping through
  `PauliMPO.apply_daoe`, preserving native cores and separating filtering from
  SVD compression. Expose reusable `PauliDampingMPO` objects with explicit
  dimension-four Quimb MPO export, independent diagonal-core copies, scalar
  factor queries and `PauliMPO.apply_damping`. Fix even-chain native
  subtraction/commutators, real-core complex promotion, dtype/device-aware
  constants and gradient-preserving
  dense readout. Keep in-place channels native, invalidate stale gate/channel
  reports and reject noninteger gate sites. Partial-SVD diagnostics now include
  the uncomputed spectrum via reconstruction residuals. A scalable DAOE
  evolution driver remains future work.

- **Native BP open-rho sweeps:** treat empty Symmray correction blocks as
  zero trace instead of attempting an invalid dense conversion. Coverage
  includes U1, U1U1, Z2, and Z2Z2.
- **Native fermionic gate exponentials:** retain identity on zero-generator
  charge sectors before fusion, fixing generic spin/interaction gates and
  Etienne replay without changing Hubbard Hamiltonian coefficients.
- **Native one-site FIT:** correct each virtual environment leg's parity
  independently after reversed gates. Native MPS initialization also avoids
  dense identity scans that lack charge-index metadata.

- **Full-update boundary default:** two-site full update now uses direct
  boundary compression. Select `fit_mode="dmrg"` for the previous default;
  finite-cap environments and numerical results can differ.

- **Full-update gate ordering:** `PepsOptimizer` now defaults to smart ordering
  for two-site full updates. Pass `gate_order="input"` to retain the previous
  default, and submit separate runs for source/depth barriers.

- **CUDA full-update synchronization:** collect SVD-rank and norm-metric
  diagnostics in small grouped transfers, reuse an evaluated initial loss,
  and classify fixed CUDA gates in bounded batches for smart/row/column
  ordering. Keep exact gate-dependency checks and ALS stopping criteria.
- **Full-update SU warm starts:** use Quimb's public single-index diagonal
  multiplication so retained weights work on Quimb builds without the
  plural-index helper.

- **Full-update iteration default:** `PepsOptimizer` now defaults to a
  maximum of 20 pair-solver iterations instead of 50. Explicit
  `full_update_kwargs['max_iterations']` retains precedence.

- **Optional joint cluster updates:** ordinary and prepared PEPO cluster
  streams accept explicit `both` entries or opt-in `fuse_pepo_legs=True` to
  fit adjacent opposite-leg gates on one bond together. No reordering or
  pairing across call/source barriers; separate updates remain the default.
  Prepared replay records physical actions and joint fits separately.

- **Gate-dependent PEPO reduction:** one-sided cluster and full updates keep
  only the acted physical leg in reduced QR/LQ factors and trace the untouched
  leg on Q into the environment. Joint upper/lower fits retain both legs.
  `prepare_reduced_bond_pair(which=...)` exposes this grouping; its omitted
  selector preserves the full-physical compression layout. Finite-bond fit
  results can change; source gate order, scale and gauge extraction are retained.

- **Prepared cluster selection:** `PreparedLoopClusterUpdate` accepts
  `cluster_mode`, `base_radius` and `fillin`. Graph distance one with fill-in
  gives the rotated twelve-site 4×3 bulk patch, including correct edge clipping
  and batch read footprints. The package default remains the six-site patch.

- **Loop-cluster replay overhead:** `materialize_physical=False` skips unused
  physical-network snapshots in reduced gates, gate streams and prepared
  replay; existing defaults retain them. Dense ALS results expose the scalar
  `target_norm` already computed during solving for diagnostic reuse, without
  caching mutable problem tensors or changing ALS/stopping/gauge policy.

- **Independent cluster batches (experimental):** opt into
  `PreparedLoopClusterUpdate(..., batch_size="auto")` to discover compatible
  disjoint ready clusters from gate/lattice dependencies and current workspace;
  integer caps retain consecutive grouping. Batch patch contractions and Torch
  ALS while preserving per-pair conditioning,
  rank, stopping, gauges, exponent bookkeeping and source barriers; sequential
  replay remains the default. Preparation and final gauge extraction remain
  sequential, and AOT is unsupported with this option.

- **Prepared cluster replay:** `pepsy.bp.PreparedLoopClusterUpdate` binds
  dense Torch PEPO gate layouts and six-site Cotengra contraction programs,
  with fresh tensor/gauge values, bounded caches and rank-growth rebuilds.
  Preserve source barriers, gate order, pair truncations and ALS policy.
- **Reduced-update gradients:** clone Torch targets and SU gauges without
  detaching; Autoray's generic Torch copy detached singular-value derivatives
  from reconstructed operators, despite preserving forward values.

- **Dense Torch cluster ALS:** opt into `solver="torch"` for batched physical
  RHS contractions and certified Cholesky solves with the reference spectral
  fallback. Optional `torch_backend="aot_eager"` captures array contractions
  and backward, with separate charts for autocast state/dtype; eager remains
  the default. Preserve QR/LQ and stopping policy.
- **External reduced environments:** preserve gradients when a raw Torch
  environment is supplied; unwrap labeled tensors without using array
  `.data`. Raw NumPy/backend environments also retain their array types,
  with labeled Quimb views constructed when needed by its ALS solver.
- **Local cluster diagnostics:** optional normalized complex-overlap fidelity
  on reduced ALS results and `pepsy.bp.LoopClusterUpdateTracker` for scalar
  records across streams. Products of local fidelities are heuristic, not
  global fidelity. `gate_loop_cluster(strip_exponent=True)` performs
  amplitude-preserving per-pair RMS bookkeeping; unused full result snapshots
  are no longer retained across the stream.

- **Local SU gauge correction:** include full exterior SU weights in the
  endpoint QR/LQ and small-core SVD. Bare reduced-factor spectra preserved
  states but produced incorrect boundary gauges for later updates. Add
  independent PEPS/PEPO Schmidt-spectrum and zero-cluster SU regressions.
- **Contraction-plan cache:** retain tensor operand order in cache keys;
  a tree reused after operand permutation could contract the wrong network.

- **Hermitian-only reduced environments:** `psd_project=False` skips spectral
  diagnostics as well as clipping; `raw_min_eigenvalue` is then `None`.
  Hermitianization remains enabled for exact, SU-cluster and loop-cluster
  problem builders.

- **Loop-cluster GPU replay:** preserve dense Torch tensors, gates and SU
  gauges in `gate_loop_cluster`. Torch exposes `to_dense()` even for dense
  tensors; it must not trigger NumPy/CPU conversion. Add actual-device checks
  for PEPS/PEPO one-/two-site gate streams.

- **BP cluster evolution:** expose Quimb graph-distance/loop-union base-patch
  selection and fill-in through reduced gate/compression APIs. Loop-union
  cutoff four selects the centered six-site patch, with cached Cotengra
  paths and fresh contractions. Add dense PEPO upper/lower gate streams,
  preserve SU weights across physical-input streams, retain native charge
  spaces, and keep Torch/CuPy local ALS solves in their array backend.

- **BP reduced updates:** replace whole-network SU regauging with local
  QR/LQ and small-core SVD extraction of the active bond gauge. Preserve
  exterior gauges, spectator tensors and fitted amplitude. Loop-cluster gate
  streams initialize missing gauges as identities. Legacy `regauge_opts`
  sweep controls are deprecated.

- **Reduced full-update work:** reuse the initial SVD factors and balance
  ungauged ALS results with QR/LQ and a bond-sized SVD. Keep native Torch/CuPy
  local ALS solves dense when Quimb's automatic threshold would choose a
  SciPy LinearOperator. Source-barrier replay can retain checked environments
  through the existing `set_gates()` and `run()` interface.

- **FU boundary initialization:** default to `reuse-direct` and four boundary
  DMRG iterations. Direct compression seeds cold cuts; existing fitted MPS
  initialize later refits. Explicit initialization and iteration controls
  retain precedence; seeded `guess-src`/`reuse-src` remain selectable.

- **Joint PEPO leg updates:** opt into `run(fuse_pepo_legs=True)` to apply
  upper/lower gates on the same bond to one exact target and fit it once.
  Align reversed sites and retain both original gate positions. Reuse SVD/SU
  starts, reduced/full pair solvers, cached boundaries and strip/layer refinement.

- **PEPO scheduling and SU reuse:** reorder explicit upper/lower qubit gates
  with row/column/smart traversal and preserve same-leg dependencies and
  fusion order. Retain SU weights across full-update gates/runs, refreshing
  only the active bond. Report boundary-MPS absorption and cache reuse steps;
  direct boundaries retain separate BRA/KET compression.

- **Native PEPO full update:** support upper/lower-leg gate streams with
  shared QR/LQ reductions, ALS and pair L-BFGS, retaining both operator legs.
  Preserve PEPO amplitudes by default and measure target Frobenius norms;
  PEPS normalization defaults remain unchanged. Validate direct and DMRG
  boundaries against dense operator references. Add opt-in SU pair warm
  starts for PEPS/PEPO and pass their factors through the shared dense ALS
  solver. Independent norm/fidelity diagnostics remain off by default in FU.

- **Full Haar vectors:** allow an explicit `L_max>20` with a positive
  `max_dense_bytes` preallocation budget. The historical default size guard
  and seeded complex Haar distribution remain unchanged.

- **Native JAX MPS sampling:** add device-resident dense `MpsSampler` draws,
  probability/amplitude queries, integer or JAX-key seeding, scale-safe cached
  environments, and opt-in sampled-probability/amplitude derivatives. Native
  detection and explicit `backend="jax"` support nonuniform open chains;
  NumPy result conversion remains explicit.

- **Torch SVD backward:** allow `TorchLinalgConfig.svd_gap_rtol` to select
  the relative stabilized gap threshold while preserving the `1e-6` default.
  The direct JAX `svd_jax` call likewise accepts `gap_rtol`. Narrower
  thresholds require independent gradient checks near degeneracies.

- **Prepared dense SU:** add `operators.PreparedSimpleUpdate` for reusable
  Torch PEPO gate schedules, disjoint-site/network batching, and optional
  AOT-eager forward/backward capture. Check per-member truncation decisions
  and replay adaptively on rank changes; preserve SU weights and scale.
  `apply_many` batches compatible ready updates across independent schedules
  without padding them with identity gates or changing per-plan cutoffs.

- **Torch QR backward:** reuse saved forward factors on nonsingular stabilized
  charts and avoid batch-mask gathers for single-matrix adaptive pullbacks.
  Preserve rank-deficient fallbacks, FX capture, dtype, and truncation policy.

- **Bounded dense CPU runs:** add opt-in Torch complex64 exact-batch gate
  replay with in-place one-qubit/structured kernels, and chunked final Z
  sampling. These avoid state-sized gate and CDF temporaries for supported
  streams while preserving physical site order. Earlier references to the
  optimizer's dense state reflect later in-place replay.

- **Local energy readout:** add canonical and shared-environment routes to
  `MpsEnergyOptimizer`, plus joint energy/observable `measure()` calls for
  MPS, tree, and Gibbs classes. Dense readout reuses support density matrices;
  optional Torch einsum/vmap batches compatible final contractions with
  bounded chunks. Native arrays retain graded fallbacks. Gibbs keeps canonical
  readout by default; existing MPS energy objectives keep their exact default.

- **Gibbs MPS:** add normalized local `energy()` readout without constructing
  a density MPO, using a reusable Pepsy contraction optimizer; reject
  nonfinite inverse temperature and step size early. Default to second-order
  evolution with thermal increments `beta_step=0.05`, retaining explicit `dt`
  in purification-time units. Add `evolve()` for one trajectory with
  intermediate measurements, every N steps or at explicit beta targets;
  default to `measure_every=5`, reuse equal gate batches and fuse between
  measurement boundaries. Energy readout reuses the known canonical center
  on a copy and caches its contraction optimizer and bound operators.
  Explicit `n_steps` still takes precedence over the default step size.
- **Non-unitary MPS diagnostics:** automatically measure local compression
  overlap in direct/DMRG replay and expose it as Gibbs `local_infidelity`.
  Dense paths cancel the canonical exterior and reuse FIT's terminal norm;
  native arrays retain a graded full-network fallback. Keep unitary
  norm-survival behavior unchanged.

## [0.6.0] - 2026-10-23

- **PEPS:** full updates, strip ALS, full-PEPO fitting, adaptive boundary caps,
  and optional gauge QR.
- **Autodiff:** functional JAX/Torch FIT, dense implicit gradients, and
  improved QR/SVD derivatives. Native Symmray implicit FIT remains unsupported.
- **Dynamics:** Torch and NetKet PEPS TDVP, with solver diagnostics and
  restartable TFIM examples.
- **Operators:** reusable cluster plans, compact MPO/PEPO channels, and
  structural MPO compression.
- **Changed defaults:** one-site MPS/tree DMRG, PEPS sweep/boundary policies,
  dense tree factor sampling, PEPS proposal sampling, and dtype-aware gate
  cutoffs. MPS `dmrg1` was removed; use `dmrg`.
- **Fixes:** gradient stopping and state restoration, boundary scaling,
  backend/device preservation, measurement probabilities, and parallel
  trajectory initialization.

See [0.6.0 migration](docs/development/api-migration.md#upgrading-from-050-to-060)
for reproducibility controls and API guides.

## [0.5.0] - 2026-09-25

- **Environment:** Python 3.12+ and higher dependency minimums.
- **Added:** Gibbs MPS, native tree FIT/DMRG, more compression methods,
  state-aware layouts, and differentiable boundary/operator workflows.
- **Changed:** direct MPS replay by default, revised FIT schedules,
  term-compressed Hamiltonian builders, and lazy public imports.
- **Removed:** MPS `mode="su"`, `routing="perm"`, and composed permutation
  modes. See [0.5.0 migration](docs/development/api-migration.md#upgrading-from-041-to-050).

## [0.4.1] - 2026-08-27

- Added stabilizer and PEPS sampling engines, MPI shot ensembles, Guppy
  interoperability, and graph-aware MPO/PEPO expansions.
- Added simulator planning, boundary FIT diagnostics, and optional
  accelerated contraction search.
- Improved truncation controls, backend preservation, normalization, and
  fermionic ordering; deprecated legacy API aliases.

## [0.4.0] - 2026-07-27

- Removed obsolete flat modules and the duplicate `pepsy.extensions`
  namespace. Advanced APIs use `pepsy.experimental`.
- Updated documentation to use maintained public APIs and examples.

## [0.3.0] - 2026-07-24

- Added native fermionic tree evolution, TreeOptimizer, symmetric-tensor
  workflows, and public trajectory/stabilizer/VMC APIs.
- Organized public namespaces and corrected norm, gauge, and truncation
  bookkeeping.

## [0.2.0] - Baseline

Initial package-version baseline; earlier changes were not recorded.
