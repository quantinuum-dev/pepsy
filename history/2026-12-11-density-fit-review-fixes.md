# 2026-12-11 — DensityFit review fixes

- Scope — Fix TDVP input checks and the replay diagnostics from both class reviews.
- Branch and baseline — `develop` at `ca91896`.

[`tdvp_step`](../src/pepsy/fitting/density.py) aligns the copied Hamiltonian
MPO's site tags and isolates virtual bonds that collide with MPS physical
indices. For lattice-selected patches, it reports when an active density
loss has no connected patches of the requested size.

Both reference replay paths use a full canonical sweep when starting
from a NumPy or CuPy MPS. This avoids a biased norm baseline after fitting
or after a gauge change. Single-precision adaptive replay rechecks
uncertain norm ratios against the exact gate target in double precision.
Initial cap loss uses the same overlap precision. The
[adaptive replay note](../docs/development/notes/2026-12-11-density-fit-adaptive-gates.md#fidelity-near-working-precision)
records the numerical rationale and original measurements.

The regressions cover both TDVP derivatives, empty lattice patch
selection, zero-budget exact replay, and whole-block fidelity under a
small gauge rescaling. CuPy runs resolve a $1.5\times10^{-6}$ loss from
either a dense gate or a sub-MPO. The initial cap test resolves a
$2\times10^{-7}$ loss. Torch and JAX CPU probes resolved the same
$1.5\times10^{-6}$ loss and returned `complex64` MPSs.

The DensityFit, TDVP, MPS layout, MPS normalization, public API, and
package-layout selection passed 305 tests with three JAX CUDA skips under
the CPU profile. Those three CuPy preparation tests passed on the CUDA
profile. Ruff and the Git whitespace check passed.
