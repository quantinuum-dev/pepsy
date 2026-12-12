# 2026-12-12 — DMT canonical layout and solver reuse

Branch `develop` started at `80cd5ac`. The DMT changes are in the working
tree. This updates the solver policy from the
[canonical sweep handoff](2026-12-12-dmt-canonical-sweeps.md).

Pure-MPS RDM fits keep a fixed bond profile with the same canonical center
on entry and return. Set `center_site` on the optimizer or override it for
one run. SciPy is the default fit solver. The DMRG-SRC startup and its
fidelity test continue to govern the handoff. Exact gate batches use a
fixed-layout source for the layered global objective, including the first
fit after startup replay.

The [stateful tests](../tests/test_dmt_optimizer.py) passed 17 cases. The
joint DMRG, gate window, exact gate, and warm-up selection passed 28 cases.
The fixed-layout and canonicalization selection passed 15 cases. Its
stateful tests used two distinct MPOs and checked dense RDM and overlap
readouts. JAX reused the solver trace and Torch reused the eager
contraction program. Public API and package layout passed 57 cases. The
skill validators, relative Markdown links, Ruff, and whitespace checks
passed. The full suite was outside this validation.

## Final review

With variable bond ranks, both stateful gate modes now use the midpoint.
Joint gradient fits pack a unit-norm canonical seed. One-site DMRG
normalizes on entry to its sweep. The infeasible-fit error keeps the
wording used by existing DensityFit callers.
[Canonical-center checks](../docs/development/notes/2026-12-12-dmt-canonical-sweeps.md).

The focused CPU selection passed 357 tests. Its 11 CUDA cases all passed
in a separate CuPy run, and the smoke profile passed 114 tests. Two
repeated exact-gate steps on CuPy also matched dense
evolution and reused the loss layout for both Torch and JAX L-BFGS. The
four-site JAX Ising example completed its exact RDM audit. The repository-wide
run was stopped after 522 tests passed and 63 were skipped.
