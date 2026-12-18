---
name: dmt-optimizer
description: 'Use, implement, or validate Pepsy DmtOptimizer and legacy DensityFit for MPS gate streams, density MPO evolution, exact patch RDMs, BCH observables, contraction paths, and constrained fits.'
---

# DmtOptimizer

Use the [DMT optimizer API](../../../docs/api/optimizers/dmt.md) for stateful
replay and the [fitting guide](../../../docs/api/fitting/local.md#densityfit-for-pure-mps-and-density-mpos)
for loss, solver, and density MPO options. Compose [tensor-fitting](../tensor-fitting/SKILL.md)
for the shared FIT initializer and [mps-optimizer](../mps-optimizer/SKILL.md)
for shared stream formats, reference replay, and chain layouts.
Use [mpo-dmt](../mpo-dmt/SKILL.md) for protected MPO truncation by SVD.

## Gate-stream API

- Construct `DmtOptimizer(p, gates, chi=..., mode=...)` from
  `pepsy.optimizers`. Call `run()` to replay on the current `p`. Use
  `set_gates` or `add_gates` to change the queue. Each successful run commits
  the output MPS and leaves the queue available for repeated evolution.
- The stream uses MpsOptimizer's unitary matrix pairs and symbolic gates.
  `run(mpo=W)` supplies a separate MPS or density MPO evolution step. Use
  `fit_step(state, ...)` or legacy `DensityFit.run(state, ...)` for an
  explicit input and `tdvp_step(state, hamiltonian, dt)` for TDVP.
- `optimizers/dmt/optimizer.py` owns the live state and gate queue.
  `optimizers/dmt/_fit.py` owns target construction, batching, and solver
  orchestration. Reuse `optimizers/mps/_streams.py` for symbolic parsing.

## Targets and site order

- Diagnose target construction, candidate initialization, and the final
  fit separately. The layered MPO action defines exact local targets.
  A capped global MPS reference is independently approximate.
- Resolve physical coordinates into one chain order before applying gates
  or enumerating patches. Preserve the declared order within every gate
  support and RDM key. Callers supply the ordering of existing MPS and
  MPO tensors.
- Exact gate replay builds layered tensor-network targets from backward
  light cones. For the symmetric step, sign both angles according to the
  Hamiltonian used. Validate against that same discrete step.
- Check the candidate's bond cap, state normalization, and reported loss
  independently. A density MPO uses trace normalization and Hermitian
  coordinates. Fixed-rank compression can produce negative eigenvalues.

## BCH energy MPOs and observable penalties

- Use `pepsy.interop.bch_hamiltonian_mpo` for an ordered product of Gaugy
  Pauli exponentials. Pass factors in ket-application order with signed
  couplings, substep fractions, and site labels in the state's chain order.
  The adapter inserts `dt`. For symmetric Strang steps, BCH degree 3
  gives the effective Hamiltonian through $dt^2$.
  [Gaugy BCH adapter](../../../docs/api/interop.md#gaugy-bch-hamiltonians)
- Use the default canonical SVD of the exact Pauli term paths. When
  comparing builders, check the resulting operator before comparing bond
  dimensions. Use `compression_cutoff=None` for the raw MPO and
  `estimate_compression_error=True` to measure the relative Frobenius error
  of a compressed build. Check operator Schmidt ranks in the same chain
  order when assessing bond optimality. [MPO builder comparison](../../../docs/api/interop.md#bch-mpo-construction-and-validation)
- Build the MPO and measure its normalized initial expectation once for
  a fixed splitting and step size. Reuse both in `observables=((mpo, weight, reference),)`
  for MPS or density MPO fits. For a per-site penalty, scale the MPO by
  $1/N$ before measuring the reference. Report the weight, energy scale,
  and RDM and global errors alongside drift. Existing observable MPOs use
  the same fit argument directly. [BCH energy penalty](../../../docs/api/fitting/local.md#bch-energy-penalty)
- Start BCH checks with `tests/test_gaugy_interop.py`. Use a dense ordered
  logarithm or independent coefficients to check the formula, and compare
  normalized expectation values to check changes in the fit.

## Contraction order

- Fix the network and ordered outputs before searching. For a qubit
  MPS patch, keep its ket sites in declared order, followed by the bra
  sites in the same order. For the Ising diagonal factors, a traced
  exterior spin has one shared ket/bra physical label.
- Compare contractions from two paths against dense evolution and partial
  trace on a small state. Include an entangled complex state and a reversed
  or nonconsecutive patch. Check dense loss and overlap for changes to
  fit readouts, as well as each RDM's Hermiticity and trace.
- Assess path quality on the intended layout and rank shapes. Keep
  output order and dimensions fixed across the comparison. Report tree
  FLOPs and peak live bytes for the tree used to execute the expression.
  Measure cold planning separately from warm contraction, and report
  process or device peak memory separately from the tree estimate.
- Gate replay uses the fitter's planner. Standalone cones use
  their own defaults and cache unless given `contraction_opt`. Reuse
  paths by index structure and shapes, and refresh evolving tensor data.
  Record the planner, budget, layout, and cache state with performance claims.

## Solver work and validation

- Stateful MPS RDM fits default to a fixed bond profile, chain-ordered
  cores, and mixed canonical form at the midpoint before and after solving.
  Use the configured `center_site` across runs or a per-run override.
  Keep this policy independent of the solver. SciPy is the default. For
  optional one-site sweeps, normalize the center on entry and move it by
  QR as the active site advances. Startup replay uses native ranks unless
  a fixed layout was requested explicitly. Keep window gauge changes inside
  the active span.
  [Canonical RDM updates](../../../docs/api/optimizers/dmt.md#canonical-rdm-updates)
- Separate time steps from optimizer iterations. For trust-region fits
  count value/gradient calls and Hessian-vector products. For joint DMRG
  count directional passes and retries. Its history records accepted passes.
  Track warm-up and constrained refinement separately.
- RDM-first refinement defaults to NLopt MMA with autodiff gradients and
  uses SciPy `trust-constr` when NLopt is unavailable. Compare both from
  the same RDM-fitted seed and bound, with matched solve time. Count MMA
  objective evaluations separately from trust-region iterations and retain
  the best feasible candidate.
  [4×4 comparison](../../../docs/development/notes/2026-12-11-density-fit-mma-refinement.md)
- Use the [cost formulas](../../../docs/api/fitting/local.md#one-step-contraction-cost)
  for bond and patch scaling. Use the linked benchmark note when measured
  work is needed. Compare fidelity to the same reference when comparing runs.
- Start with the relevant cases in `tests/test_dmt_optimizer.py`, `tests/test_density_fit.py`,
  `tests/test_density_fit_targets.py`, `tests/test_ising_lightcone.py`,
  or `tests/test_lightcone_backends.py`. For changed numerical behavior,
  run the affected selection with `python -m pytest -q -o addopts=''`
  and include the appropriate dense and backend checks.

## Scalar patch losses and gate batching

- Pass `rdm_loss="scalar"` explicitly in every `DmtOptimizer` and
  `BudgetedDmtOptimizer` call that fits RDMs. Supply tensor-network targets
  and use `warmup_sweeps=0`. Exact gate replay builds layered light cones
  for explicit `patches`, connected supports from `ell`, and `patching`
  covers.
- `mode="gate-compressed"` adapts batch boundaries to the local and
  cumulative capped replay fidelity floors, both 0.999995 by default.
  `mode="gate-exact"` uses consecutive batches capped at eight gates by
  default. Set `gate_batch_size` to change the cap. Within each exact batch
  the global contraction includes every gate, and each patch uses its own
  backward light cone. Use `gate_batching="whole"` for one fit.
  On the compressed path, `reference_rdms=False` selects exact patch
  targets for a whole-block fit.
- Stateful batched replay starts with `MpsOptimizer(mode="dmrg")` at `chi`
  and tracks the cumulative retained fidelity across calls. When a trial
  reaches 0.9995 or below, retry it with the selected DMT mode from the
  last accepted state. The carry becomes `None` at the switch. Explicit
  targets and hard bounds enter DMT directly. `mps_min_local_fidelity` can
  impose an additional floor. For a supplied evolution MPO, use an SRC
  seed, three one-site sweeps, and normalized layered overlap. Share the
  carry between gate and MPO calls. Check single-precision MPO overlaps near
  the floor in double precision. Build a capped global MPS reference from
  the MPO after the switch when the DMT fit requests one.
  [Fidelity-gated replay](../../../docs/api/fitting/local.md#fidelity-gated-mps-replay)
- Keep $W|\psi\rangle$ layered. Evaluate the Frobenius loss from the two
  purities and cross trace. Trace within each copy outside the patch and
  exchange bra connections inside it. Use `contract(all, optimize=...)`
  with the fitter's Cotengra optimizer for each closed scalar contraction.
  Reuse fixed target purities and traced exteriors within the fit. In DMRG,
  use directional boundaries and open only the active bra core for a
  gradient. Keep external MPO expectations
  as a single five-layer contraction and retain separate global, patch, and
  observable weights.
- For `density_tolerance` and the short-patch `local_slack` bound, subtract
  normalized patch blocks before squaring. Slice the layered contractions
  to limit open outputs to 4096 entries. Include a near-zero complex64
  mismatch in hard-bound tests.
- For Torch L-BFGS, reuse the traced operations chosen by Cotengra across
  compatible evolution fits. Bind fresh targets at each fit and prepare
  target-only intermediates outside optimizer closures. Check the loss and
  gradient against dense partial traces on a small complex case.
- Batch replica contractions only when index connectivity, operand order,
  and shapes match. Retain the scalar Cotengra path and use `torch.vmap`
  or `jax.vmap` on the fit's device. Keep sliced trees on their scalar
  paths. Measure compile and warm value-and-gradient time separately.
- Reuse one `DmtOptimizer` for repeated steps. Pass target tensors and weights
  as runtime inputs so native JAX L-BFGS can reuse its compiled line-search
  scan and first-fit readouts across compatible fits. Start each fit with
  fresh optimizer state.
- DMT L-BFGS defaults to 500 steps in `complex128` with `ftol=1e-12`
  and `gtol=1e-9`. Use `dtype=None` to infer precision from the inputs.
  For native Torch, `max_iter` controls the inner iterations. Either the
  relative loss check or gradient tolerance can end the outer solve.
  Count objective evaluations when comparing line searches.
  [Batched L-BFGS measurements](../../../docs/development/notes/2026-12-11-density-fit-batched-lbfgs.md)
- Count both the number of connected supports and their MPS chain spans.
  Fixed-rank sitewise work grows with span. The eight-layer target purity
  can carry $(\chi\kappa)^4$ elements across a virtual cut. Report cold path
  search and warm fit times separately along with bond ranks, peak memory,
  line-search settings, and the change in loss.
- If Torch L-BFGS stalls with `initial_guess="previous"`, compare a
  normalized right-canonical copy at the same rank and verify the initial
  physical loss. Measure step size and inner iterations on that seed.
  [Square-lattice measurements](../../../docs/development/notes/2026-12-11-density-fit-scalar-grids.md)
