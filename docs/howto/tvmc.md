# Prepare and check a Pepsy tVMC calculation

Time-dependent variational Monte Carlo (tVMC) estimates a PEPS velocity
from sampled spin configurations. This guide uses the analytical Ising
backend. Start in the Pepsy repository root with the
[installed environment](../installation.md) active.

For agent-assisted work, use the [Pepsy tVMC skill](../../.github/skills/pepsy-tvmc/SKILL.md).
State the requested action, geometry, endpoint and permitted resources.

> Use `$pepsy-tvmc` to prepare the full 10×10 wall through t = 1. Report
> the chain split, memory estimates and checkpoint plan. Do not launch.

## Preview the wall

**Preparation only.** Run this once with ordinary Python. The
[preset](../../examples/analytic_ising_10x10.args) includes `--dry-run`.
Keeping it last also protects a preview when overriding settings.

```bash
python examples/analytic_ising_wall.py @examples/analytic_ising_10x10.args --dry-run
```

Check the printed JSON against the intended problem. If the destination
already exists, pass a new `--out` path before the final `--dry-run`.

| Setting | Full-grid pilot |
| --- | --- |
| Geometry | Open 10×10, 100 sites, 180 edges, 36,992 complex parameters |
| Model | Pauli Ising, `J=-1`, `h=-1`, PEPS D = 4, boundary cap χ = 48 |
| Time | Prepared at 0.10, then 18 midpoint steps of 0.05 to 1.00 |
| Training | 128 chains × 16–32 retained draws = 2,048–4,096 per stage |
| Validation and held-out | 16 chains **each**, 256–512 draws per group per stage |
| Fit controls | Two balancing sweeps, relative singular cutoff 10⁻⁵, one paired standard error for shift selection, 10% relative update limit |
| Endpoint | 128 fresh chains × 32 draws = 4,096 measurements |
| Output | `store/ising-10x10-pilot/D4_s20261230/`, checkpoint every completed step |

The [wall script](../../examples/analytic_ising_wall.py) alone defaults to
98 spins and 176 edges. The preset adds `--full-grid` to include both
corners. Keep these geometries separate when choosing a reference.
The script supports D = 2 and D = 4. The general API also accepts
nonuniform virtual dimensions.

Preflight builds the model and driver, checks the destination and prints
settings. It skips MPI and CUDA initialization, sampling, evolution and
result writes. `ranks` is null. `mpi4py_discoverable` tests package
discovery only. At the draw cap, the two estimates cover one full design
matrix before partitioning (2,890 MiB) and one Gram matrix (256 MiB).
Allow additional memory for derivative caches, eigenvectors and workspaces.

**Stop here for a preparation-only request.** Report the settings and
any missing dependency. A successful preview leaves runtime, peak memory
and convergence unverified.

## Set up a different PEPS

Use `AnalyticIsingVMC` for dense open spin-½ PEPS with uniform couplings.
The convention is $H=J\sum_{\langle ij\rangle} Z_i Z_j-h\sum_i X_i$,
so the wall uses a **positive** X term. For site-dependent real X, Z
and ZZ coefficients use [`VMC(..., backend="analytic")`](../api/vmc.md#analytical-ising-peps-time-evolution).
Keep the coefficients' signs as written in the symbolic Hamiltonian.

This small example constructs a driver without drawing samples or
advancing time. The random PEPS is a setup example independent of the wall.

```python
import quimb.tensor as qtn
from pepsy.vmc import AnalyticIsingVMC, SamplingConfig

peps = qtn.PEPS.rand(2, 2, bond_dim=2, dtype="complex128", seed=7)
model = AnalyticIsingVMC(peps, J=-1, h=-1, device="cpu")
sampling = SamplingConfig(n_chains=8, n_samples=64, seed=17)
driver = model.make_tdvp_driver(
    dt=0.01, sampling=sampling,
    validation_chains=2, heldout_chains=2,
    diag_shift=(1e-4, 1e-3, 1e-2),
)
print(model.n_sites, model.n_params, driver.time, driver.steps)
```

`n_samples` counts **all** chains. Here each chain has eight draws.
Four chains train the fit and two each validate and test it. For a state
with zero amplitudes, pass `initial` to the driver with one supported
±1 spin string per chain in `model.sites` order.

| Goal | Call | Effect |
| --- | --- | --- |
| Collect chains | `batch = model.sample(sampling)` | Draws spins at the current parameters |
| Measure a retained batch | `result = model.measure_samples(batch)` | Reuses draws and returns total energy and uncertainty |
| Inspect a fixed fit | `velocity, report = model.fit(batch)` | Solves once with the default shift and leaves parameters unchanged |
| Advance the state | `start, midpoint = driver.step()` | Samples twice and publishes one complete step on success |
| Recover the evolved PEPS | `model.to_peps()` | Returns a copy in the original layout |

For a shift comparison, use a batch already drawn at the same parameters.
Split its eight chains along the second axis. This fit leaves time unchanged.

```python
x = batch.configs
velocity, report = model.fit(
    x[:, :4], validation=x[:, 4:6], heldout=x[:, 6:],
    diag_shift=(1e-4, 1e-3),
)
print(report["shift"], report["solve_residual"], report["heldout_error"])
```

Use validation to select the shift. Keep the held-out draws independent.
See the [fit options](../api/vmc.md#analytical-ising-peps-time-evolution)
for balancing, spectral filtering, paired validation and update limits.

## Run the wall when requested

**This command starts evolution.** Use it only for an authorized run
with the chosen CPU allocation, an MPI runtime and the `mpi` extra.
The example uses 16 ranks and one BLAS thread per rank. The destination
for each bond dimension and seed must be new. Place `--no-dry-run` after
the preset to enable execution.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mpiexec -n 16 python -m mpi4py examples/analytic_ising_wall.py \
  @examples/analytic_ising_10x10.args --no-dry-run
```

`--mpi` in the preset enables the communicator. The launcher sets the
rank count. With `--device cuda` and CUDA-enabled Torch, rank zero builds
the Gram matrix and computes the velocity on one GPU. Contractions and
sampling remain on CPU. Compare complete stage times for the same
inputs before choosing hardware.

## Resume a completed step

Use a compatible analytical `stepNNNN.npz` from a completed step, one
seed and one D. Keep the original numerical settings and a fresh output
path. This example **only checks** a restart if step 10 already exists.

```bash
python examples/analytic_ising_wall.py @examples/analytic_ising_10x10.args \
  --resume store/ising-10x10-pilot/D4_s20261230/step0010.npz \
  --out store/ising-10x10-resumed --steps 18 --dry-run
```

Expect `start_step=10` and `end_time=1.0`. The total of 18 includes the
ten completed steps. An authorized continuation uses the same launcher
and restart options with `--no-dry-run` replacing the final `--dry-run`.
Keep the device, libraries and MPI layout fixed for reproducibility.
For incompatible settings compare the original `settings.json` with
the requested configuration. Preserve the source checkpoint. A readout
file or a snapshot from another backend cannot restore this driver.

## Interpret the results

Inspect both stages in `steps.jsonl`. Their times are the start and
midpoint. Use `readout.json` for fresh measurements of the final accepted
state. The wall logs energy per site. The Python measurement returns
total energy. Divide both total energy and its standard error by the
number of active sites for comparisons.

| Observation | Next check |
| --- | --- |
| Mixing target missed | Inspect the lowest effective sample size (ESS), largest split R̂ and move rate. The preset requires ESS ≥ 1,536 and split R̂ ≤ 1.05 on training spin observables. Strict failure stops the stage. |
| Tiny `solve_residual` and large `heldout_error` | Compare training and held-out errors on disjoint chains. Vary sample count at a fixed state before retuning shifts. |
| No usable shift | Inspect the exception and rejected shifts for factorization, residual or update-limit failures. Keep the last completed checkpoint. |
| Energy drift despite a good fit | Compare fresh readouts at common physical times. Vary timestep, sample count, χ and D separately and repeat across seeds. |

The pilot uses one seed. Its thresholds are starting choices. For a D
comparison record that this wall prepares D = 2 with one Strang step and
D = 4 with two. See the [historical checks](../development/notes/2026-12-23-analytic-ising.md)
for the earlier geometry and the distinction between fit and trajectory accuracy.
