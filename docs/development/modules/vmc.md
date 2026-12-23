# VMC module map

## Analytical spin backend

The [`VMC` constructor](../../../src/pepsy/vmc/api.py) imports the selected
builder and passes the same problem and sampling recipe to all three
backends. With `backend="analytic"`, [`analytic.py`](../../../src/pepsy/vmc/analytic.py)
maps dense open PEPS to row-major tensors, validates retained batches and
advances the [midpoint driver](../../api/vmc.md#analytical-ising-peps-time-evolution).
[`_analytic_operators.py`](../../../src/pepsy/vmc/_analytic_operators.py)
compiles real X, Z and ZZ Hamiltonians and named observables against the
same column order. [`_analytic_parallel.py`](../../../src/pepsy/vmc/_analytic_parallel.py)
coordinates collective errors and assigns repeated strings to their first
sampling rank. Its inverse lookup restores every draw in chain order.

`_analytic_boundary.py` owns stage-local projected boundaries, row proposals
and environments. `_analytic_fit.py` builds the weighted sample metric,
distributes CPU columns or fits on one CUDA device and compares ridge shifts.
`_analytic_regularization.py` applies the diagonal PEPS bond balance to
the tangent coordinates, filters the sample spectrum and selects shifts
using paired validation chains. `_analytic_sampling.py` extends chains
and records mixing diagnostics. `_analytic_checkpoint.py` verifies
settings and restores completed midpoint steps.
The distributed paths receive a communicator from the caller.

## NetKet bridge

`netket.py` owns packing, configuration adapters, amplitude factories, and
NetKet setup/driver orchestration. Within its amplitude factories:

- Spin and fermion adapters map their own input configurations to physical
  indices. The fermion adapter also owns the ordering phase.
- `_make_eager_config_evaluator` builds the shared non-JIT evaluator: select
  physical indices, contract one network, then format the amplitude as a
  scalar, logarithm, or mantissa/exponent pair.
- JIT factories retain native JAX indices and `vmap`. The eager evaluator's
  Python integer conversions must not be moved into a traced path.
- `_make_jax_scaled_contractor` handles Quimb contractions in both JIT factories.
  Each adapter retains its configuration mapping, phase and output format.
- Compatible dense spin boundaries default to
  [`dm-jacobi`](../../api/vmc.md#configuration-dependent-density-matrix-compression).
  `_jacobi_boundary.py` maps Quimb indices to padded arrays, selects the
  physical configuration, compresses the two halves, and joins them into
  a mantissa and base-10 exponent. It owns the differentiated eigenspace
  rule. Cap-only spin calls select boundary contraction. Automatic selection
  checks the layout and numerical capabilities before tracing the evaluator.

The evaluator captures only the supplied ansatz and contraction settings;
it does not own sampler state, observables, or optimizer updates. JAX/NetKet
remain optional and are resolved by the existing requirement helpers.

`make_netket_tdvp_driver` reuses the upstream QGT and ODE machinery.
`NetKetTDVPDriver` synchronizes accepted integrator parameters into the setup
after native Runge--Kutta stages. The Ising builder and Flax amplitude model
support real/imaginary coordinate trees; the existing inverse packer rebuilds
their complex tensor leaves for `to_peps`. The default reverse-mode QGT avoids
JVPs through custom-VJP compression. See the [time-evolution API](../../api/vmc.md#netket-peps-time-evolution).

## Torch implementation

The Torch VMC package keeps the public surface in
`pepsy.vmc.torch.__init__`. The implementation is organized by responsibility:

- `_common.py`: shared configuration normalization, shape validation, device
  resolution, edge helpers, and the opt-in cheap-kernel compiler fallback
- `_graded.py`: physically-owned optional Symmray graded-contraction helpers
- `amplitude.py`: physically-owned PEPS amplitude models, boundary reuse, and
  connected-configuration batching
- `sr.py`: physically-owned log derivatives and stochastic reconfiguration
- `tdvp.py`: fixed-shape real-time integration, analytic dense-PEPS gauge
  vectors, projected direct TDVP, holomorphic uncentered minSR and explicit
  real/imaginary coordinate dynamics for truncated amplitudes
- `metadata.py`: physically-owned PEPS/Fermion layout, basis, and sector
  inference
- `connections.py`: physically-owned operator-to-connection compilation
- `proposals.py`: symmetry-preserving proposal kernels, Metropolis sweeps, and
  move diagnostics
- `sampler.py`: stateful Metropolis and BP sampler state
- `local_energy.py`: physically-owned Hamiltonian connection builders,
  local-energy estimators, weighted statistics, and adaptive diagnostics
- `results.py`: physically-owned result records and progress helpers
- `driver.py`: native Torch VMC measurement and optimization driver
- `fermion.py`: fermion-specific metadata, initialization, and setup façade
- `importance.py`: sampler-agnostic proposal normalization and importance
  measurement

The package retains `_core.py` as a compatibility and cross-workflow dispatch
module while the responsibility paths are stabilized. Result records,
metadata inference, operator compilation, local-energy/statistics helpers,
PEPS amplitude models, graded/Symmray contraction helpers, stochastic
reconfiguration, proposal/sampler state, the native driver, and fermion setup
now have physically-owned modules. `_common.py` owns the shared leaf helpers;
`_core.py` keeps compatibility imports and cross-workflow dispatch. New code
should use the public symbols from `pepsy.vmc` or `pepsy.vmc.torch`, and the
proposal entry point `TorchVMCDriver.measure_from_proposal(...)`.

Within `driver.py`, retained-sample measurement has three preparation stages:
`_resolve_measurement_source` validates provenance and distributed ownership,
`_measurement_configurations` preserves chain axes while moving configurations
to the model device, and `_measurement_amplitudes` reuses or refreshes parent
amplitudes. Weighting, observable connections, and result assembly remain in
`measure_samples`. Both sampling estimators use `_run_sampling_sweeps`; each
caller owns its cumulative counters, profiling dictionary, and progress bar.

`TorchPEPSAmplitude.connected_amplitudes` documents parent/target row shapes,
site encoding, device/dtype, ordering, and amplitude ownership. The boundary
subclass adds cache and diagnostic mutation, fallback/chunking behavior, and
the cache lifetime required when starting a new autograd graph. See the
[connected-amplitude contract](../../api/vmc.md#connected-amplitude-contract)
for a small measurement example.

The boundary implementation separates compiled group dispatch
(`_reuse_compiled_connections`), parent/window cache construction
(`_connected_boundary_context`), and eager/alternative-axis evaluation
(`_reuse_eager_connections`). Worker threads return values or bounded error
strings; the caller writes caches, output rows, and diagnostics. The public
method retains diagonal reuse, group selection, and final batched fallback.

`estimate_observables` uses `_make_observable_estimates` for both modern and
legacy sampling. This helper assembles result records using the existing
statistics kernels, without changing sample axes, shared amplitudes, or
adaptive stopping rules.
