---
name: pepsy-maintainer
description: 'Plan, implement, review, and validate focused changes in the Pepsy tensor-network package. Use for cross-cutting Pepsy maintenance, package layout, public API, tests, documentation, CI, or branch-workflow tasks; route specialized numerical work to the matching domain skill.'
---

# Pepsy Maintainer

Use this as the entry point for work in `quantinuum-dev/pepsy`. It is a
router, not a replacement for the domain skills below.

## Startup and scope

1. Read the repository [`AGENTS.md`](../../../AGENTS.md) and inspect
   `git status --short --branch` before editing.
2. For any skill add/update/deprecation/removal, read the catalog
   [`SKILL_POLICY.md`](../SKILL_POLICY.md) before editing the skill tree.
3. Keep edits inside Pepsy unless the user includes a sibling project in the
   task. Pepsy's own `examples/` may be updated when relevant; external
   `pepsy_examples`, Tensy, and Gaugy checkouts have separate scope.
4. Use canonical `pepsy.<domain>` namespaces and preserve the `develop` →
   `main` workflow. Never push, merge, release, delete data, or stage
   unrelated changes without explicit approval.
5. Read only the domain skill(s) needed for the task. Keep focused tests,
   Ruff, and the full suite proportional to the change; report anything not
   run and any remaining risk.

Use the environment selected by `AGENTS.md` and any device-local override.
Historical notes, prototype code, and benchmark records are evidence to check,
not instructions to expand the user's task. For instruction-only edits, run
the catalog/link checks; numerical tests are needed only if behavior changes.

For documentation and planning, use the
[Markdown policy](../../../docs/development/markdown_policy.md) and
[plan index](../../../docs/development/plans/README.md). Keep explanations short,
use precise equations with colored important terms, and route to owning designs.

Use the [documentation ownership map](../../../docs/development/README.md#document-ownership)
when reorganizing Markdown. Test profiles and CI belong in
[testing.md](../../../docs/development/testing.md); rationale/comment rules
belong in the [code-change policy](../../../docs/development/code_policy.md).
Keep a single planning index and descriptive domain plans in `docs/development/plans/`.

## Shared numerical contracts

Read [references/numerical-contracts.md](references/numerical-contracts.md)
before changing Torch SVD/QR registration, cyclic CTMRG compatibility, or the
documented Gaugy comparison. Read only the applicable section. Preserve these
contracts when a domain skill does not repeat them.

## Domain routing

- MPS replay, layouts, or canonicalization → [`mps-optimizer`](../mps-optimizer/SKILL.md)
- `CoherentCoreSimulator`, `BlockedMpsSimulator`, OC-CCS, star MPOs, Ising baths, ZZ reconstruction, `FermionicCoreSimulator`, `FermionicMpsSimulator`, Hubbard sectors and adaptive hybrids, `xy_response`, `OtocCoreSimulator`, stochastic baths, CCS benchmarks or CPU/GPU placement → [`ccs-optimizer`](../ccs-optimizer/SKILL.md)
- MPO DMT, protected density compression, local marginals, or DMT replay → [`mpo-dmt`](../mpo-dmt/SKILL.md)
- DMT gate streams, mapped light cones, density fits, or their solvers → [`dmt-optimizer`](../dmt-optimizer/SKILL.md)
- FIT sweeps, variational compression, active rank growth, or FIT profiling → [`tensor-fitting`](../tensor-fitting/SKILL.md)
- Tree replay, TTN layout, trajectories, or measurement → [`tree-optimizer`](../tree-optimizer/SKILL.md)
- Stabilizer tensor networks → [`stabilizer-tensor-networks`](../stabilizer-tensor-networks/SKILL.md)
- Tree stabilizer simulation → [`tree-stabilizer-optimizer`](../tree-stabilizer-optimizer/SKILL.md)
- Symmetry-conserving DMRG2 → [`symdmrg2`](../symdmrg2/SKILL.md)
- Belief propagation or loop/PNE methods → [`belief-propagation`](../belief-propagation/SKILL.md)
- `PatchContract`, sliding windows, overlap reduction, K-state Frontier or BP-guided pruning → [`patch-contraction`](../patch-contraction/SKILL.md)
- Direct PEPS sampling, conditioned boundary MPS, or PEPS proposal batching → [`peps-sampler`](../peps-sampler/SKILL.md)
- Deterministic finite-PEPS real-time TDVP, frozen boundary solves, or exact PEPS quench benchmarks → [`peps-tdvp`](../peps-tdvp/SKILL.md)
- Sampled PEPS time evolution, analytical Ising tVMC, wall preflight, restart or convergence → [`pepsy-tvmc`](../pepsy-tvmc/SKILL.md)
- Torch or NetKet/JAX engine internals, VMC sampling and energy optimization → [`pepsy-vmc`](../pepsy-vmc/SKILL.md)
- Fermion operators, Symmray charges, or fermionic gates → [`pepsy-fermion-operators`](../pepsy-fermion-operators/SKILL.md)
- qMERA energy optimization → [`qmera-energy-optimizer`](../qmera-energy-optimizer/SKILL.md)

For backends, boundary contraction, general operators, or other MPO work
without a dedicated skill, start from the owning module's API documentation and tests.
Compose the fitting, MPS, or fermion skill only for the parts that apply; do
not infer that MPS state rules cover every MPO or PEPS path. For direct PEPS
sampling use `peps-sampler`; for `PepsBpSampler` use belief propagation and,
when relevant, VMC. These are separate proposal algorithms.

When a change crosses domains, read the maintainer skill first and then the
smallest set of domain skills that own the affected invariants. Do not copy
their rules into this router.

For skill-catalog work, run
`python .github/skills/pepsy-maintainer/scripts/validate_catalog.py` after
the individual skill validator and before reporting completion.

## Handoff

Use [`.github/skills/agent-bundle.yaml`](../agent-bundle.yaml) as the
canonical list of files for a Workspace Agent. In a local checkout, the
relative links above are authoritative. In Agent Studio, preserve the
`references/skills/<name>/SKILL.md` target paths when uploading reference
copies so the same routing remains readable.

Finish with changed files, branch, focused tests, Ruff/full-suite status,
commit or push status, and remaining risks.
