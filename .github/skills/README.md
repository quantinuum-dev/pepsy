# Pepsy agent skills

Each skill has a required `SKILL.md` and `agents/openai.yaml`, with optional
`references/` and `scripts/` subdirectories. Repository scope and environment
selection are defined in [`AGENTS.md`](../../AGENTS.md), not in each skill.

Start with [`pepsy-maintainer/SKILL.md`](pepsy-maintainer/SKILL.md) for a
cross-cutting task. The repository-level
[`agent-bundle.yaml`](agent-bundle.yaml) is the upload map for the Pepsy
Maintainer Workspace Agent; it separates stable references, core skills, and
optional domain skills. Keep the skill directories flat and upload
`SKILL.md` plus any `references/**`; `agents/openai.yaml` is local UI metadata,
not ordinary agent context. Include `scripts/**` when the selected package's
upload entry provides executable checks.

Read [`SKILL_POLICY.md`](SKILL_POLICY.md) before adding, renaming, merging,
deprecating, or removing a skill. It defines the selection workflow, package
contract, lifecycle, and quality gate. Run the catalog validator after any
catalog or skill-package change.

Use skills for the subsystem being changed. Read their linked references only
when the task needs them. Notes and plans may contain historical versions,
benchmarks, or unimplemented proposals; verify these against current code and
tests. Machine-specific paths belong in the device-local override, which must
not be uploaded. The maintainer's numerical-contract reference carries the
shared Torch/CTMRG safeguards previously embedded in the root guide.

## Core workflows

For Markdown and planning tasks, follow the
[writing policy](../../docs/development/markdown_policy.md) and use the
[documentation ownership map](../../docs/development/README.md#document-ownership)
and [plan index](../../docs/development/plans/README.md). Maintain these routes in
the existing router instead of adding a duplicate writing skill.

- [MPS optimizer](mps-optimizer/SKILL.md) covers gate replay, blocked Ising
  star compression, `dmrg` one-site refinement, named `dmrg2`/`dmrg3`
  schedules and native SRCMPS guesses.
- [Tensor fitting](tensor-fitting/SKILL.md)
- [DmtOptimizer](dmt-optimizer/SKILL.md) for DMT gate streams, mapped RDM
  targets, BCH energy MPOs, and fit solvers.
- [Tree optimizer](tree-optimizer/SKILL.md): tree replay, default one-node DMRG, unitary stabilization,
  device-aware FIT environments, opt-in CPU thread limits, and bounded histories.
- [qMERA energy optimizer](qmera-energy-optimizer/SKILL.md)

## Domain workflows

- [Coherent cores](ccs-optimizer/SKILL.md) covers `CoherentCoreSimulator`,
  `BlockedMpsSimulator`, OC-CCS and MPS-CCS ensembles, batched star MPOs,
  Ising baths and ZZ readouts, `FermionicCoreSimulator`, `FermionicMpsSimulator`,
  Hubbard hybrids, `xy_response`, `OtocCoreSimulator`, stochastic echoes
  and CPU/GPU placement.

- [MPO DMT](mpo-dmt/SKILL.md) covers ordinary and Pauli MPO replay, dense gate compilation, protected
  density-matrix truncation, rank reserves, 2D layouts, region caches and tiers, weighted diagnostics,
  verification and independent accuracy and performance checks.
- [Belief propagation](belief-propagation/SKILL.md)
- [Patch contraction](patch-contraction/SKILL.md) for sliding covers,
  exact and CMI sweeps, fixed-point BP overlap reduction and
  [BP-guided K-state pruning](patch-contraction/references/bp-frontier.md).
- [Direct PEPS sampling](peps-sampler/SKILL.md)
- [PEPS TDVP](peps-tdvp/SKILL.md) for deterministic real-time evolution,
  frozen-boundary velocity solves, and exact quench comparisons.
- [Pepsy tVMC](pepsy-tvmc/SKILL.md) for sampled PEPS evolution, analytical
  Ising fits, adaptive sampling, checkpoints and convergence checks.
  See the [usage guide](../../docs/howto/tvmc.md) for preflight and restart examples.
- [Fermion operators](pepsy-fermion-operators/SKILL.md)
- [Variational Monte Carlo](pepsy-vmc/SKILL.md) for Torch and NetKet/JAX
  internals, configuration-dependent compression and energy optimization.
- [Stabilizer tensor networks](stabilizer-tensor-networks/SKILL.md)
- [Tree stabilizer optimizer](tree-stabilizer-optimizer/SKILL.md)
- [SymDMRG2](symdmrg2/SKILL.md)

When adding a skill, follow the same layout and add it to this catalog. Keep
shared repository rules in `AGENTS.md`; keep skill-specific procedures here.

All user-facing skills also carry `agents/openai.yaml` metadata so the catalog
and invocation chips stay consistent. The maintainer router and Tree
Stabilizer skill compose the domain skills rather than duplicating their
shared invariants.
