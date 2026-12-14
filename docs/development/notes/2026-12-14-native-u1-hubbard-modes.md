# Native U1 Hubbard compression: measured comparison

Follow-up: the [native SRC repair](2026-12-14-native-src-fermion-fix.md)
fixes the randomized Torch failure recorded below. These comparison tables
retain their original pre-repair settings and results.
The later [native SRCMPS/QR implementation](2026-12-14-native-src-qr.md)
removes that randomized-SVD substitute and records new exact and ladder checks.

**All three replay modes converge in the small exact checks; variational FIT
improves several truncated ladder cases, while direct replay is faster on CPU.**
The explicit Torch randomized-guess route has a reproducible dtype failure in
the installed stack. No package algorithm, default or dependency was changed.

## Scope and conventions

Pepsy `develop` baseline `b5998da7`; sibling examples `main` baseline `7d47ed6`.
The new downstream runners are
[Hubbard/JW validation](../../../../pepsy_examples/experiments/fermi_hubbard/Superconducting-pairing/benchmark/check_mps_modes.py)
and [generated Etienne replay](../../../../pepsy_examples/experiments/fermi_hubbard/Superconducting-pairing/benchmark/check_etienne_mps_modes.py).
Results/logs are under `/tmp/pepsy_hubbard_modes/`, outside both repositories.
All changes remain uncommitted and unpushed.

These are **gate-compression** modes, separate from the Hamiltonian
ground-state solver `SymDMRG2`. Every MPS has an **open virtual chain**;
OBC/PBC below describes the physical Hamiltonian. Cyclic MPS compression was
not tested. Gates, targets, FIT guesses and output tensors retain native U1
fermionic arrays. Small final-state readout alone is densified for the oracle.

The Strang benchmark reuses the example's `build_fermion_strang_stream`:

$$
H={\color{blue}-t\sum_{\langle ij\rangle,\sigma}
(c^\dagger_{i\sigma}c_{j\sigma}+\mathrm{h.c.})}
 + {\color{purple}U\sum_i n_{i\uparrow}n_{i\downarrow}}
 -\mu\sum_i n_i.
$$

It uses `t=1`, `U=4`, `mu=.1`, snake order, half filling, and a checkerboard
occupation product followed by staggered Sx rotations of magnitude `.37`.
Only total N is fixed: this input mixes spin-resolved sectors. The simple
graph has one bond per undirected pair, including length-two periodic axes;
alternating edge orientations exercise reversed native gates. The initial
state is not a ground state or the paper's variational preparation.

Unless specified otherwise: complex128, one BLAS/OMP thread, cutoff `1e-12`,
`cutoff_mode='rsum2'`, `target_cutoff=0`, eight fixed FIT sweeps
(`fit_rtol=None`), no unitary norm stabilization or normalization. Observables
and fidelities are normalized. Raw norms and bond caps are recorded separately;
truncated runs do not claim norm conservation. Fidelity means

$$
F=\frac{|\langle {\color{blue}\psi_{\rm ref}}|
{\color{purple}\psi_\chi}\rangle|^2}
{\langle\psi_{\rm ref}|\psi_{\rm ref}\rangle
 \langle\psi_\chi|\psi_\chi\rangle}.
$$

## Small exact checks

The independent SciPy oracle builds fermionic bilinears with explicit Fock
parity in the fixed-total-N sector; it does not reuse native gate matrices or
Pepsy compression. Its circuit order matches the native Strang schedule.
Native fully contracted replay also agrees with that oracle to floating-point
precision. Current public local readout is ordered `(empty, up, down, up down)`;
the oracle explicitly aligns native physical sectors, including absent sectors.

Final fidelity to the **same Trotter circuit**, NumPy CPU, `dt=.2`, three steps:

| Lattice | chi | direct | dmrg | dmrg2 |
| --- | ---: | ---: | ---: | ---: |
| 2x2 OBC | 2 | .373592 | .437503 | .439121 |
| 2x2 OBC | 4 | .670379 | .747444 | .747444 |
| 2x2 OBC | 16 | 1 - 7.6e-13 | 1 - 7.6e-13 | 1 - 7.6e-13 |
| 3x2 PBC | 4 | .305281 | .483795 | .520771 |
| 3x2 PBC | 16 | .847253 | .960132 | .963587 |
| 3x2 PBC | 64 | 1 - 6.1e-12 | 1 - 6.3e-12 | 1 - 7.1e-12 |

At 3x2/chi=16, absolute energy-density errors were `.03751`, `.005152`,
`.004577`; replay times were `.177`, `1.593`, `1.516` seconds respectively.
Times are illustrative local CPU measurements, not accelerator benchmarks.
Torch CPU gives the same convergence and similar variational fidelities;
finite-chi direct results can differ across SVD backends.

Compression and Trotter errors remain separate. For 3x2, exact circuit versus
continuous-time infidelity is `.00461188` at dt=.2 and `.000271656` at dt=.1
for the same final time .6. Converging chi does not remove this error.

### Actual generated Etienne workflow

The second runner uses `build_state_prep_pickle`,
`EtienneNativeReplay.build_neelx/build_gate_stream`, then one native Strang
pulse at dt=.1, `t=1`, `U=8`, `mu=0`, Peierls angle `.23`. It retains the
generator's periodic multibonds. This is a **generated source workflow**,
not replay of original author-supplied boundary files or a paper-table claim.
The reference here is native exact replay, not an independent JW prep oracle.

| Lattice / gates | chi | direct | dmrg | dmrg2 |
| --- | ---: | ---: | ---: | ---: |
| 2x2 / 76 | 4 | .691777 | .816887 | .810518 |
| 2x2 / 76 | 16 | 1 | 1 | 1 |
| 4x2 / 152 | 16 | .883838 | .956020 | .964024 |
| 4x2 / 152 | 64 | .991469 | .998571 | .998935 |
| 4x2 / 152 | 256 | 1 - 2.65e-12 | 1 - 8.4e-13 | 1 - 9.9e-13 |

DMRG2 is not uniformly better than one-site DMRG; the 2x2/chi=4 case is one
counterexample. Native output and requested bond caps held in all completed runs.

## Larger systems: convergence evidence, not exact solutions

For the 24-site OBC chain, dt=.1, three steps, the reference is direct chi=32:

| chi | direct F | dmrg F | dmrg2 F | largest absolute energy-density difference |
| ---: | ---: | ---: | ---: | ---: |
| 4 | .997313315 | .997313315 | .997313315 | 1.70e-4 |
| 8 | .999785082 | .999785077 | .999785080 | 9.24e-6 |
| 16 | .9999999738 | .9999999738 | .9999999738 | 2.97e-9 |

A separate direct chi=32 versus chi=64 run agrees to displayed floating-point
precision for fidelity, energy, doublon density and staggered Sz. This supports
the short-time chain reference, without making it an exact many-body solution.
At chi=16, direct took `.35` seconds versus `5.95`/`5.75` for FIT; adjacent
chain gates gain little from extra variational sweeps in this case.

The 6x2 PBC ladder at time .4 and 4x4 PBC square at time .2 remain appreciably
truncated at the tested caps. For 6x2/chi=64 versus direct chi=128, fidelities
were `.929521`, `.947544`, `.949388`. For 4x4 at time .1, dt=.05,
chi=64 versus direct chi=128, they were `.993931`, `.995799`, `.995887`.
The latter energy-density differences were `.000604`, `.000430`, `.000448`.
These higher-bond references are **not certified converged**. Small energy
differences alone do not establish accurate full states or all observables.

## Defaults and the SRC guess

- `MpsOptimizer(..., mode='direct')` is the current constructor default.
  The example helper's older `evolve_mode='mpo'` is a direct alias.
- `dmrg` performs one-site FIT. `dmrg2` uses two two-site warm-up sweeps,
  then one-site refinement, within the same eight-sweep budget.
- Their default `fit_init_strategy=None` resolves to `guess-src`. This is
  a disposable guess; the exact gate-applied target remains separate.
- Native U1 does **not** call dense Quimb SRC. With a relative/absolute
  cutoff it uses Symmray `svd:rand`; with a positive cumulative cutoff such
  as default `rsum2`, it uses deterministic native SVD. Diagnostics in the
  completed default runs report `guess_src`, `symmray-svd`,
  `fallback_reason='cumulative_cutoff'`, and no FIT fallback.

NumPy's relative-cutoff native randomized guess executes and reaches the
small exact result. At 2x2/chi=4, its one-site FIT fidelity was `.677761`
versus `.747444` with the deterministic cumulative-cutoff guess; this single
seed comparison does not support a universal accuracy benefit from randomness.
Torch CPU `guess-src` with `cutoff_mode='rel'` fails for
both FIT modes at chi=4 and 16. The traceback ends in installed Quimb
`svd_rand_truncated`, `y = x @ omega`, with complex128 versus float32 operands.
The default cumulative-cutoff path and explicit `guess-direct` both execute;
the latter also reaches the small exact result with relative cutoff.
This failure was recorded, not patched or silently bypassed in the benchmark.

**Recommendation:** retain direct as the CPU default; select dmrg2 explicitly
when accuracy at a fixed limited chi justifies the cost, and compare dmrg too.
Use cumulative-cutoff defaults or explicit `guess-direct` on this Torch stack.
GPU speed/accuracy and actual cyclic-MPS behavior remain untested.

## Environment, upstream audit and validation

Python 3.12.14, Pepsy 0.6.0, NumPy 2.5.2, SciPy 1.18.0, Torch 2.9.1,
Quimb 1.15.0, Autoray 0.8.4, Cotengra 0.8.4, Cotengrust 0.2.1,
Symmray 0.5.1.dev5+g2105c828f. Neither Torch CUDA nor Apple MPS is available.
Autoray 0.8.4 is below Pepsy's declared >=0.9 requirement; results describe
this actual environment, not certification of a fully supported dependency set.
No environment packages were installed or changed.

Consulted [Quimb changes](https://quimb.readthedocs.io/en/latest/changelog.html),
[Autoray](https://github.com/jcmgray/autoray),
[Cotengra changes](https://cotengra.readthedocs.io/en/latest/changelog.html),
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
and [Symmray source](https://github.com/jcmgray/symmray), then checked installed
signatures, dispatch and actual tracebacks. Classification: **adopt** existing
native/default routes for this benchmark; **defer** dependency changes,
randomized Torch compatibility repairs and GPU recommendations. No new shim.

- `tests/test_mps_fermions.py tests/test_fermion_gate_cache.py -m 'not slow'`:
  **166 passed, 30 deselected**. This includes NumPy/Torch native checks;
  it does not cover the newly exposed full-stream randomized Torch failure.
- Both new runners execute their small smoke cases; benchmark Ruff and
  package `ruff check src tests` pass. Git whitespace checks pass.
- Full package suite, GPU and production-time large-lattice convergence were
  not run. Finite-chi comparisons do not establish universal mode ordering.

From the sibling examples root, with the session-selected environment and
local Pepsy source on PYTHONPATH:

```sh
python experiments/fermi_hubbard/Superconducting-pairing/benchmark/check_mps_modes.py \
  --lattice 3,2 --periodic --chis 4,16,64 --steps 3 \
  --output /tmp/pepsy_hubbard_modes/3x2_pbc.json
python experiments/fermi_hubbard/Superconducting-pairing/benchmark/check_etienne_mps_modes.py \
  --lattice 4,2 --chis 16,64,256 \
  --output /tmp/pepsy_hubbard_modes/etienne_4x2.json
```

Use `--lattice 24,1 --dt .1 --steps 3 --chis 4,8,16 --reference-chi 32`
for the chain; `--lattice 4,4 --periodic --dt .05 --steps 2 --chis 16,32,64
--reference-chi 128` for the square. `--backend torch --cutoff-mode rel
--guess guess-src` reproduces the recorded failure; `--guess guess-direct`
selects the tested workaround. Failed trials are saved and return exit code 1.
