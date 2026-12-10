---
name: density-fit
description: 'Implement, review, or profile Pepsy DensityFit workflows for MPS and density MPO evolution, exact patch RDMs, BCH energy MPOs and observable penalties, contraction paths, and weighted or constrained solvers.'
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

- Separate time steps from optimizer iterations. For trust-region fits
  count value/gradient calls and Hessian-vector products. For joint DMRG
  count directional passes and retries. Its history records accepted passes.
  Track warm-up and constrained refinement separately.
- Use the [cost formulas](../../../docs/api/fitting/local.md#one-step-contraction-cost)
  for bond and patch scaling. Use the linked benchmark note when measured
  work is needed. Compare fidelity to the same reference when comparing runs.
- Start with the relevant cases in `tests/test_density_fit.py`,
  `tests/test_density_fit_targets.py`, `tests/test_ising_lightcone.py`,
  or `tests/test_lightcone_backends.py`. For changed numerical behavior,
  run the affected selection with `python -m pytest -q -o addopts=''`
  and include the appropriate dense and backend checks.
