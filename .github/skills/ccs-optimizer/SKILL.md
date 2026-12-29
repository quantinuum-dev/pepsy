---
name: ccs-optimizer
description: 'Run, debug or extend Pepsy OC-CCS and CoherentCoreSimulator for overlapping core covers, exact statevector replay, Ising anneals, mean-field or conditional baths, Z and ZZ reconstruction, and cross-backend validation.'
---

# Overlapping coherent cores in Pepsy

Start with the [CCS guide](../../../docs/api/optimizers/ccs.md) and
[implementation](../../../src/pepsy/optimizers/ccs/). Use the
[MPS optimizer skill](../mps-optimizer/SKILL.md) for changes to the shared
gate grammar or exact-batch engine. Use [DMT](../dmt-optimizer/SKILL.md)
for a comparison involving mapped DMT gate streams.

## Reproduce the physical problem

1. Match the product preparation, lattice edge order, periodic seams,
   chain map, time units and observable before comparing results.
   `region_weights` uses physical labels. Each region's first site is
   bit zero internally and the leading axis in public `state` snapshots.
2. Use `hamiltonian=` and `(time_ns, Gamma_GHz, B_GHz)` rows for a fresh
   anneal. The transverse sign is negative. `ising_gates` exports the
   physical RX/RZZ step before boundary projection. Circuit replay retains
   both core and bath states across calls. Stage them together on success.
3. Keep all nonempty intersections in the counting calculation. Only
   spin-flip symmetric schedules with independent components allow the
   automatic split. A shared conditional neighbor can connect components.
4. Check the reconstruction explicitly. Circuits default to linear and
   schedules to inverse. `z_sq` averages the entire selected ZZ matrix.
   Preserve positivity failures in `result.failures` and report coverage
   when comparing errors. Never silently regularize the inverse or log.

## Respect the environment

- `isolated` drops cuts. `mean-field` freezes exterior Z.
  `self-consistent` evolves a separate one-spin product exterior per core.
  Both ends read Z from the same incoming ZZ layer. The default longitudinal
  fields vanish for symmetric named Ising preparations. Exercise feedback
  with tilted spins.
- `conditional` needs a schedule. Keep both the bath energy shift and the
  transverse overlap. A shared exterior site contributes once per core.
- Use `iter_exact_batches` on internal circuit segments. Stop at bath
  operations and restore logical axes before evaluating moments. Preserve
  the symbolic RZZ generator angle across a cut. A dense matrix only
  determines the principal phase.

## Verify backend and gradients

Resolve the converter once using Pepsy's backend helpers. Check
`backend_info()`, the actual ket and readout devices, and the real precision
paired with the complex state. Use `sim.to_backend` for caller-supplied
dense gates. Keep statevectors, bath kets and reconstructed arrays on the
state device. A detached validation copy cannot carry gate gradients.

Compare a full core with exact-batch, then a reduced cover with the same
schedule or a dense projection. Include finite differences and repeated
positive eigenvalues when changing differentiable reconstruction.
Use the [validation record](../../../docs/development/notes/2026-12-29-coherent-cores.md)
to identify the data and metric of a paper benchmark.

## Check execution plans

Compare `batch_size=1, cuda_fusion=False` with automatic execution at
identical readouts. Check `execution_plan` before allocating large covers.
Include the circuit's final readout and leave room for autograd and
allocator workspaces. Confirm the reported batch sizes and `fused_layers`
on CUDA. Test with CuPy unavailable, trainable fields, mixed core sizes
and ordered conditional baths. Equal core size alone cannot establish
that local circuits have the same ordered gates. Synchronize the target
device around timings and record warm-up and peak allocated bytes.

After activating the repository environment, run the relevant checks.

```bash
python -m pytest -q -o addopts='' tests/test_coherent_core.py tests/test_ccs_*.py
python examples/ccs_mean_field.py --backend numpy
```

Use `--backend torch-cpu` or `--backend torch-cuda` for the corresponding
device checks. Report skipped devices and separate measured agreement from
performance claims.
