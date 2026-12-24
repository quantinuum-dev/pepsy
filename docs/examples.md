# Examples

Start with a tutorial, or use the repository's MPS magnetization notebook.

## Walkthroughs

| Task | Guide |
| --- | --- |
| Prepare and contract a PEPS norm | [First contraction](tutorials/contract_norm.md) |
| Interpret contraction diagnostics | [Fidelity diagnostics](tutorials/fidelity_diagnostics.md) |
| Combine simple update and belief propagation | [Simple update and Relay-BP](tutorials/bp_simple_update_relay.md) |
| Set bond dimensions and sweep counts | [Choose parameters](howto/choose_parameters.md) |
| Configure an optimization solver | [Tune sweep solvers](howto/solver_tuning.md) |
| Preview and resume sampled PEPS time evolution | [Analytical tVMC](howto/tvmc.md) |

## Repository example

The [examples directory](https://github.com/quantinuum-dev/pepsy/tree/develop/examples)
contains the MPS magnetization example:

- [MPS magnetization notebook](https://github.com/quantinuum-dev/pepsy/blob/develop/examples/MpsMagnetization/mps_simulator.ipynb).
- [Analytical Ising wall](../examples/analytic_ising_wall.py) supports the
  98-spin benchmark and the [full 10 × 10 dry-run preset](../examples/analytic_ising_10x10.args)
  with [sampled PEPS time evolution](api/vmc.md#analytical-ising-peps-time-evolution).
- [Sparse MPS Frontier](https://github.com/quantinuum-dev/pepsy/tree/develop/examples/sparse_frontier)
  extends K-state sweeps with reusable interval patterns and compares
  incremental compression, BP loops and boundary MPS in 2D and 3D.
- [Scalar patch-window series](../examples/patch_window_series.py) compares
  compact and elongated sliding covers with exact contractions on networks
  with directional domains, frustrated bonds, or a hole.
- [1D/2D-region DMT benchmark](../examples/pauli_dmt_benchmark.py), with
  [workflow and profiling instructions](api/optimizers/pauli_dmt.md).
- [Ordinary MPO DMT replay/compression benchmark](../examples/mpo_dmt_benchmark.py),
  with [gate-stream usage](api/optimizers/mpo.md#dmt-gate-stream-replay) and
  independent local-density checks outside timing.
- [Selected measurement protection](../examples/dmt_measurement_protection.py),
  combining connected regions with an exact collective Z² MPO and independent
  pair-RDM checks. [Protection API](api/operators/dmt_protection.md).
- [Lattice-DMT energy transport, Fig. 2 physics](../examples/dmt_lattice_fig2.py),
  with [measured scope and reference conventions](development/notes/2026-11-20-dmt-lattice-fig2.md).
- [Lattice-DMT Heisenberg spin transport](../examples/dmt_heisenberg_lattice.py),
  with CPU convergence checks for spin and current profiles and fourfold symmetry.
- [Periodic Heisenberg spin transport](../examples/dmt_heisenberg_pbc.py),
  with four-thread CPU Torch and per-split RDM and Hilbert–Schmidt costs.

For operator construction, use the [API reference](api/index.md). For
qMERA workflows, use the examples in the [qMERA API guide](api/optimizers/qmera.md).

Larger workflows and experiment scripts are maintained separately in
`pepsy_examples`.
