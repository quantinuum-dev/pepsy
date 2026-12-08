# DensityFit contraction audit

`DensityFit` uses bounded zip-up and full-chain FIT to initialize a dense
open-boundary MPS against a layered MPO–MPS target. Patch reductions use
shared left and right environments with open physical legs on the requested
sites. The refinement differentiates the normalized scalar objective with
respect to the candidate tensors.

## Upstream checks

- **Adopt.** Installed Quimb 1.15.0 provides `gate_with_op_lazy`,
  `make_norm`, `make_overlap`, chain environment sweeps and bounded zip-up.
  A four-site probe reproduced a dense nonconsecutive reduction to about
  $3\times10^{-16}$. A single site uses a direct local contraction because
  the installed zip-up path expects a virtual carry tensor. [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html)
- **Compatibility shim.** The installed Autoray 0.8.4 predates the declared
  0.9 minimum. Its string namespace cache can dispatch a JAX contraction
  through NumPy after a NumPy contraction has initialized the cache.
  DensityFit uses Pepsy's existing capability-gated namespace fix.
  [Autoray](https://github.com/jcmgray/autoray)
- **Adopt.** Existing Cotengra 0.8.4 dispatch contracts the dense layered
  network. The new code adds no contraction dependency. Cotengrust 0.2.1
  was installed. [Cotengra documentation](https://cotengra.readthedocs.io/en/latest/)
  · [Cotengra changelog](https://cotengra.readthedocs.io/en/latest/changelog.html)
- **Defer.** Native symmetry and fermionic density fits need their own
  graded contraction and autodiff validation. This path accepts dense
  NumPy, JAX and Torch open-boundary networks. Symmray 0.5.1.dev5+g2105c828f
  was installed. [Symmray tensor types](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
  · [Symmray repository](https://github.com/jcmgray/symmray)

The numerical validation used JAX 0.8.2, Torch 2.9.1 and SciPy 1.18.0 on CPU.
Tests cover dense fidelity and patch errors, global observable errors,
geometry-aware indices, fixed rank, the ordinary FIT baseline, and repeated
steps with Pepsy's higher-order MPO and both SciPy solvers.

## Reusable contraction paths and JAX derivatives

The default `DensityFit` instance owns one Pepsy Cotengra planner with
16 serial path trials. Both environment sweeps and the fit use that planner.
The right norm sweep stops at the earliest patch end. JAX host solvers cache
the gradient and Hessian-vector product by tensor layout and receive fresh
numerical targets as dynamic arguments. The tensor topology, patch sites,
physical index conventions, dtypes, weights and planner identify the layout.

On representative 10-site, bond-2 layered networks, the planner found an
overlap tree with 10,548 modeled operations and a largest intermediate of
64 elements. Greedy used 21,876 and 256. The target norm tree used 77,664
and 512, compared with 211,808 and 2,048 for greedy. These are contraction
tree estimates for the scalar networks.

## 1D transverse-field Ising quench

Run [the comparison](../../../examples/density_fit_tfim.py) from the Pepsy
checkout with its development environment active.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python examples/density_fit_tfim.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python examples/density_fit_tfim.py --bond 4
```

The chain starts in $|0\rangle^{\otimes 10}$ and evolves with
$H=-\sum_i Z_i Z_{i+1}-1.05\sum_i X_i$ for ten steps of $\Delta t=0.2$.
Both fits use the order-three step MPO with bond dimension eight. DensityFit
adds consecutive three-site RDMs with weight four and up to eight L-BFGS-B
steps. Magnetization, energy per site and the central four-site $Z$ string
are readouts. The reference applies the same MPO to a full state vector.
Independent sparse exact-Hamiltonian propagation measures time-step error.
The two references have infidelity 0.01131 at $t=2$.

| Bond cap | Fit | Three-site RMS error | Magnetization error | Energy per site error | Four-site error | Infidelity |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 2 | Global | 0.37219 | 0.06254 | 0.07354 | 0.16151 | 0.53894 |
| 2 | Global + local | 0.28915 | 0.05593 | 0.07907 | 0.12325 | 0.51934 |
| 4 | Global | 0.08109 | 0.00046 | 0.00805 | 0.02958 | 0.04289 |
| 4 | Global + local | 0.07211 | 0.00024 | 0.00375 | 0.02433 | 0.04216 |

These are final-time errors relative to the full state evolved with the same
MPO. Across all ten steps, the three-site RMS errors averaged 0.13923 and
0.11540 at bond two, and 0.01344 and 0.01201 at bond four, in global and
global + local order. The bond-two run's mean magnetization error rose
from 0.01111 to 0.01551.

The median bond-two global + local step over steps three to ten took
638 ms in the earlier implementation with greedy paths, 54 ms with cached
derivatives and greedy paths, and 66 ms with cached derivatives and the
reusable planner. Ordinary global FIT took 34 ms with the reusable planner.
The first global + local step took 2.7 s with the reusable planner. It
includes JAX compilation and new path searches. Across these runs the
reusable layout was hit on all eight steps after the initial bond growth.
The lower modeled contraction costs did not reduce wall time for this
small chain when compared with greedy at the same compilation policy.

## Larger Ising runs with JAX trust regions

The larger examples use the same quench at $\Delta t=0.05$. Above 12 sites,
the reference uses sparse Hamiltonian propagation between readouts and
avoids forming a dense step MPO. The solver callback uses JIT-compiled JAX
gradients and Hessian-vector products and reuses the compiled layout once
the bonds stop growing.

```sh
python examples/density_fit_tfim.py --length 16 --bond 8 --steps 60 --dt .05 \
  --report-every 10 --refiner both --refinement-steps 4
python examples/density_fit_tfim.py --length 16 --bond 8 --steps 60 --dt .05 \
  --report-every 10 --refiner trust-ncg --refinement-steps 4
python examples/density_fit_tfim.py --length 20 --bond 16 --steps 60 --dt .05 \
  --report-every 15 --refiner trust-krylov --refinement-steps 3 --max-hessian-products 64
python examples/density_fit_tfim.py --length 20 --bond 16 --steps 60 --dt .05 \
  --report-every 15 --refiner trust-ncg --refinement-steps 3 \
  --max-hessian-products 64 --trust-radius .002
```

The table reports errors against exact Hamiltonian propagation at $t=3$.
The local penalty has weight four. Fitting times are sums over all 60 steps
on CPU and include initial compilation. Runs overlapped, so timings are
indicative.

| Sites | Bond cap | Fit | Infidelity | Three-site RMS error | Four-site error | Fitting seconds |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 16 | 8 | Global FIT | 0.17507 | 0.14287 | 0.10966 | 14.18 |
| 16 | 8 | L-BFGS-B | 0.17383 | 0.13143 | 0.10580 | 16.64 |
| 16 | 8 | Trust-Krylov | 0.16101 | 0.12263 | 0.09369 | 84.67 |
| 16 | 8 | Trust-NCG | 0.16100 | 0.12270 | 0.09375 | 38.82 |
| 20 | 16 | Global FIT | 0.00097650 | 0.00600282 | 0.00174581 | 20.12 |
| 20 | 16 | L-BFGS-B, up to 8 iterations | 0.00097766 | 0.00576164 | 0.00168573 | 24.14 |
| 20 | 16 | Trust-Krylov, 64 products | 0.00097650 | 0.00600286 | 0.00174576 | 36.66 |
| 20 | 16 | Trust-NCG, 64 products, radius 0.002 | 0.00096258 | 0.00559210 | 0.00157692 | 38.08 |

The last-step trust-Krylov refinement increased the individual compression
infidelity from 0.00395 to 0.00406 on its own incoming state. Its accumulated
trajectory still had lower global infidelity than global FIT. For the
longer 16-site run with local weight one at $t=4.5$, global FIT and
trust-Krylov had infidelities 0.79972 and 0.78893, and four-site errors
0.26441 and 0.21560. The local gain persisted as the global state error grew.

At 20 sites the uncapped trust-region runs spent several minutes in their
inner Hessian-vector iteration and were interrupted. The 64-product limit
completed the full trajectory. The limit applies to each outer call to the
optimizer, so it resets on every MPO time step. With the smaller initial
radius, trust-NCG improved all three table errors. Its energy error per
site rose from 0.0013633 to 0.0014639, while the magnetization error fell
from 0.00010634 to 0.00007981.

### Prioritizing three-site density matrices

The 20-site trust-NCG run was repeated with `--density-weight 16` and `64`.
The bond cap, time step, trust radius, and Hessian-vector product budget
were fixed. The table gives errors against exact Hamiltonian evolution at
$t=3$.

| Local weight | Global infidelity | Three-site RMS error | Held-out four-site error |
| ---: | ---: | ---: | ---: |
| 0, ordinary FIT | 0.00097650 | 0.00600282 | 0.00174581 |
| 4 | 0.00096258 | 0.00559210 | 0.00157692 |
| 16 | 0.00096145 | 0.00484939 | 0.00118217 |
| 64 | 0.00109469 | 0.00406308 | 0.00078487 |

At weight 64, the final warm start's weighted density term was 1.97 times
its one-step infidelity against the MPO target. After refinement it was
0.51 times the infidelity. Compared with weight four, weight 64 lowered
the three-site RMS error by 27% and the held-out error by 50%, and raised
global infidelity by 14%. Weight 16 retained a global infidelity close to
weight four and improved both local measures.

### Local fit with a density budget for global recovery

Repeat the weight-64 setup with `--local-slack .05`. The first optimizer
minimizes only the three-site density error. A line search back toward the
ordinary FIT tensors accepts candidates within the specified fractional
increase in mean squared density error. The search keeps the feasible
candidate with the best global fidelity.

| Fit | Global infidelity | Three-site RMS error | Held-out four-site error |
| :--- | ---: | ---: | ---: |
| Weighted, 64 | 0.00109469 | 0.00406308 | 0.00078487 |
| Local first, zero slack | 0.00341824 | 0.00335002 | 0.00111926 |
| Local first, 5% slack | 0.00321273 | 0.00343264 | 0.00113309 |
| Local first, 25% slack | 0.00281111 | 0.00362978 | 0.00115636 |
| Local first, 75% slack | 0.00230302 | 0.00395450 | 0.00119041 |

The table compares final states at $t=3$ against exact Hamiltonian evolution.
On the final MPO step, 5% slack reduced the local reference's one-step
infidelity from $1.7435\times 10^{-4}$ to $1.6067\times 10^{-4}$. The density
error rose 4.81%. With 75% slack, one-step infidelity fell from
$1.7475\times 10^{-4}$ to $8.9115\times 10^{-5}$ and the density error rose
74.51%. The local-first trajectories had lower three-site errors than the
weighted fit. The weighted fit gave lower global and held-out errors.

### Adding an observable to the fit

The same step can target a selected MPO expectation alongside the patch
density matrices. In the 10-site Ising chain, the measured observable was
the product of $Z$ on the four central sites. With bond cap two, time step
0.05, and patch weight four, `--four-site-weight 256` reduced the observable
error on the final compression step from 0.002185 to 0.000125. The error
against the full same-MPO trajectory at $t=2$ went from 0.17941 with
observable weight zero to 0.17111 with weight 256. The step error uses the
current post-MPO target and the trajectory error includes earlier steps.

```sh
python examples/density_fit_tfim.py --length 10 --bond 2 --steps 40 --dt .05 \
  --report-every 10 --density-weight 4 --four-site-weight 256
```
