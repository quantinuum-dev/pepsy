# 2026-12-15 — Regional DMT with simple-update gauges on a 4×4 PEPO

- Scope and status. Added an uncommitted [open-boundary TFIM experiment](../examples/pepo_dmt_ising_4x4_su.py) on `develop` at `8c1a449`. The example uses the existing Pepsy gate and DMT APIs.
- Preparation and target. Apply one real-time Strang step to the all-plus density with `gate_simple`, using $J=1$, $h=0.7$, and $\Delta t=0.25$. Apply one further ZZ gate on the central edge $((1,1),(1,2))$. Its untruncated PEPO bond has dimension 16. Both compression paths use bond dimension 4 and the same incoming SU weights.
- Regional constraints. Put the full exterior weights on the active pair before calling `PepoOptimizer(mode="dmt")` with its exact single-layer environment. Protect the three-site L $((1,1),(1,2),(2,1))$. QR and SVD extract the new gauge locally. Reinserting the weights reproduced the fitted pair to $1.22\times10^{-15}$ in Frobenius norm.
- Dense reference. The L-region Frobenius error fell from $7.20\times10^{-4}$ with plain SU to $1.40\times10^{-15}$ with protection. The maximum error over all nearest-neighbor RDMs rose from $6.18\times10^{-4}$ to $8.16\times10^{-4}$. The experiment evaluates one lossy bond update with an explicitly contracted environment.
- Validation. The example, 12 focused PEPO tests, Ruff, and `git diff --check` passed.

## Long-time trajectory

The [trajectory driver](../examples/pepo_dmt_ising_4x4_trajectory.py) measures
all 52 connected triples after each of 20 periods through $t|J|=5$. A direct
fit of all 52 triples on the first lossy gate at $D=4$ stopped at a maximum
relative residual of $5.45\times10^{-3}$ with a budget of 100 evaluations.
The trajectory cycles one hard triple per bond through the triples that
contain that bond. Failed fits use plain SU and are counted in the CSV.
The plain and rotating runs share the exact statevector gate schedule.

At tolerance $10^{-9}$ the rotating run accepted 140 of 456 fits and reached
49 distinct triples. Its final raw RMS RDM error was $0.258$, compared with
$0.336$ for plain SU. Its trace error was $0.643$, compared with $0.188$ for
plain SU.

At tolerance $10^{-7}$ the rotating run accepted 428 of 456 fits and reached
all 52 triples over the trajectory. The largest relative residual of an
accepted fit was $5.22\times10^{-15}$. At $t|J|=5$, the raw RMS error was
$0.162$, the maximum raw error over the 52 triples was $0.193$, and the trace
error was $0.186$. The trace-normalized RMS error was $0.197$, compared with
$0.437$ for plain SU. Trace normalization was applied to the readout.

The driver stores both PEPOs, their SU weights and exponents, the exact
statevector, and the CSV position after each period in a numeric checkpoint.
The checkpoint round trip preserved arrays, axis order and weights.

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python examples/pepo_dmt_ising_4x4_trajectory.py \
    --steps 20 --chi 4 --tolerance 1e-7 --output /tmp/pepo-4x4-trajectory.csv
```

## Environment and Patchwork follow-up

The [proposal and five matched bond probes](../docs/development/notes/2026-12-15-pepo-dmt-environment-and-patchwork.md)
compare SU weights, two adjacent plaquettes, loop corrections and the full
norm environment under the same hard RDM constraint. They also compare a
matched exact-metric refit with soft Patchwork and statevector targets,
using a 5% compression-error budget. The separate Julia trajectory covers
all 52 triples through $t|J|=5$. Six NumPy reduced-PEPO tests passed, and an
independent untruncated gate check verified the new single-layer map.
