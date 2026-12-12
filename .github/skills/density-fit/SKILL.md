---
name: density-fit
description: 'Implement, review, or profile Pepsy DensityFit workflows for MPS and density MPO evolution, exact patch RDMs and scalar losses, BCH and observable MPOs, contraction paths, and weighted or constrained solvers.'
---

# DensityFit

Use the [fitting API](../../../docs/api/fitting/local.md#densityfit-for-pure-mps-and-density-mpos)
for supported inputs and solvers. Compose [tensor-fitting](../tensor-fitting/SKILL.md)
for changes to the shared FIT initializer and [mps-optimizer](../mps-optimizer/SKILL.md)
for changes to reference replay or chain layouts.

## Targets and site order

- Diagnose target construction, candidate initialization, and the final
  fit separately. The layered MPO action defines exact local targets.
  A capped global MPS reference is independently approximate.
- Resolve physical coordinates into one chain order before applying gates
  or enumerating patches. Preserve the declared order within every gate
  support and RDM key. Callers supply the ordering of existing MPS and
  MPO tensors.
- The integrated gate route uses the generic light cone. Supply panels
  from a reused `IsingLightCone` for its commuting ZZ contraction. For
  the symmetric step, sign both angles according to the Hamiltonian used.
  Validate against that same discrete step.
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
- Integrated `gates=` uses the fitter's planner. Standalone cones use
  their own defaults and cache unless given `contraction_opt`. Reuse
  paths by index structure and shapes, and refresh evolving tensor data.
  Record the planner, budget, layout, and cache state with performance claims.

## Solver work and validation

- Return normalized pure MPS fits in mixed canonical form. Move the center
  to the rightmost site of the last accepted gate, or the chain midpoint
  for an MPO step, unless the caller supplies `center_site`. Keep window
  gauge changes inside the active span. Recenter between joint solves and
  after the final solve so an L-BFGS history uses consistent coordinates.
  During one-site sweeps, move the center with the active tensor.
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
- Start with the relevant cases in `tests/test_density_fit.py`,
  `tests/test_density_fit_targets.py`, `tests/test_ising_lightcone.py`,
  or `tests/test_lightcone_backends.py`. For changed numerical behavior,
  run the affected selection with `python -m pytest -q -o addopts=''`
  and include the appropriate dense and backend checks.

## Scalar patch losses and gate batching

- The default `rdm_loss="auto"` selects scalar contractions for pure MPS
  gradient and DMRG fits with an evolution MPO or shared MPS reference and
  `warmup_sweeps=0`. Set `rdm_loss="dense"` to benchmark matrix readouts.
- Pass the full gate list to `DensityFit.run` for adaptive batching. Each
  new gate must preserve the local and cumulative replay fidelity floor
  of 0.999995. Use `gate_batching="whole"` for one shared reference or
  `reference_rdms=False` for exact circuit patch targets.
- Start with `mps_cumulative_fidelity=1.0` to try ordinary bond-capped DMRG
  replay before DensityFit. Carry the returned value across applications.
  Switch on a local fidelity below 0.9999 or a product at or below 0.9995.
  Retry the rejected gate or MPO step from the accepted state. For a supplied
  evolution MPO use an SRC seed, three one-site sweeps, and its normalized
  layered overlap. [Fidelity-gated replay](../../../docs/api/fitting/local.md#fidelity-gated-mps-replay)
- Keep $W|\psi\rangle$ layered. Evaluate the Frobenius loss from the two
  purities and cross trace. Trace within each copy outside the patch and
  exchange bra connections inside it. Each network is closed and uses the
  fit's Cotengra planner. Reuse fixed target purities and traced exteriors
  within the fit. In DMRG, use the directional boundaries and open only the
  active bra core when computing a gradient. Keep external MPO expectations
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
- Reuse one `DensityFit` for repeated steps. Pass target tensors and weights
  as runtime inputs so native JAX L-BFGS can reuse its compiled line-search
  scan and first-fit readouts across compatible fits. Start each fit with
  fresh optimizer state.
- DensityFit L-BFGS defaults to 500 steps in `complex128` with `ftol=1e-12`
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
