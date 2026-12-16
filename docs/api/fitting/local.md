# `pepsy.fitting.local`

Import the solver from its owning namespace:

```python
import quimb.tensor as qtn
from pepsy.fitting import FIT

target = qtn.MPS_computational_state("01")
fit = FIT(target, p=target.copy(), range_int=(0, 1))
fit.run_gate(n_iter=2, max_bond=2, rtol=None)
compressed = fit.p
```

The target and guess describe the same physical sites and index spaces.
MPS tensors have one physical index per site; MPO tensors have input/output
indices. Their virtual bond dimensions can differ. FIT follows the arrays'
backend and dtype, including native symmetry tensors. The constructor's
`backend` argument is compatibility metadata, not an array-conversion request.

All chain FIT sweep methods return `None`; read the result from `fit.p`.
`inplace=False` copies the guess, while `inplace=True` updates the supplied
guess. `copy_target=True` protects the supplied target. With `False`, FIT
can reindex and retag that target during setup. Fitting preserves absolute
scale and does not normalize the result.

The imperative class also provides `fit.as_functional(backend=...)` to build
the fixed-point wrapper from its target, guess, active interval, and contraction
settings. Choose `backend="jax"` for a full-chain JAX wrapper or
`backend="torch"` for Torch; the returned wrapper snapshots the inputs and
does not mutate `fit.p`.

<a id="densityfit-for-pure-mps-and-density-mpos"></a>

## DMT fitting for pure MPS and density MPOs

Use [`DmtOptimizer`](../optimizers/dmt.md) to replay a gate stream or MPO on
a live state. The stateless `DensityFit` examples below also apply to
`opt.fit_step(state, ...)` on a `DmtOptimizer`.

The fit compresses a time step $W|\psi\rangle$ into a normalized MPS at a
specified bond cap. The exact target for compression keeps the MPO and MPS as
separate layers. A bounded zip-up guess and ordinary FIT initialize the solve.
Autodiff then updates the candidate tensors at fixed ranks.

Each pure MPS fit starts in mixed canonical form and restores that gauge
after optimizing. The center tensor carries the normalization. A full MPO
step uses chain site `L // 2`. A gate batch uses the rightmost site of the
last applied gate, including the last accepted gate in an adaptive batch.
Pass `center_site=i` to `run` to select a zero-based chain site. For a fixed
gate window the site must be inside that window. `info["center_site"]`
reports the chosen center. During all-tensor L-BFGS updates the coordinates
stay fixed, and one-site DMRG moves its center with the active tensor.
Stateful `DmtOptimizer` defaults to a fixed MPS layout and a midpoint center
between RDM fits. Set `center_site` on construction to keep a different
center across runs. These defaults apply independently of solver selection.
[Canonical RDM updates](../optimizers/dmt.md#canonical-rdm-updates).

Set `fixed_bond_layout=True` to give every fit solver the same candidate
bond profile. On an open $N$-qubit chain, bond $i$ has dimension
$\min(\chi,2^i,2^{N-i})$ for $1\leq i<N$. Smaller ranks are zero-padded
without changing the represented state. The smaller end bonds let the
canonical QR sweeps keep those dimensions. This option defaults to the chain
midpoint for full-chain MPS fits and the active midpoint for gate windows.
Fidelity-gated DMRG replay keeps its existing acceptance thresholds, then
returns a state in the fixed layout. Internally capped references use their
replay cap. A supplied reference uses its own maximum rank.

Density MPO fits use the same rule with the local operator dimensions and
trace normalization. TDVP retains the input Schmidt ranks and returns the
result in the middle gauge when this option is enabled.

```python
import quimb.tensor as qtn

from pepsy.fitting import DensityFit

# H and O are FirstDegreeMPO objects. O is the observable to protect.
# psi is a dense open-boundary MPS.
W = H.exp(-1j * dt, order=3).to_mpo()
O_mpo = O.to_mpo()
lambda_global, lambda_rdm, lambda_ext = 1.0, 4.0, 2.0
fit = DensityFit(
    max_bond=32,
    patch_size=3,
    global_weight=lambda_global,
    density_weight=lambda_rdm,
    observables=[(O_mpo, lambda_ext)],
)
for _ in range(n_steps):
    psi, info = fit.run(psi, W, return_info=True)
    measured = qtn.expec_TN_1D(psi.H, O_mpo, psi).real
```

For the normalized post-step target $\phi$ and normalized candidate $v$,
the objective is

$$
\mathcal L(v)=
{\color{blue}\lambda_{\rm global}\bigl(1-|\langle\phi|v\rangle|^2\bigr)}
+{\color{purple}\frac{\lambda_{\rm RDM}}{|\mathcal A|}\sum_{A\in\mathcal A}
    \|\rho_A(\phi)-\rho_A(v)\|_F^2}
+\sum_j \lambda_{{\rm ext},j}\,|g_j-\langle v|G_j|v\rangle|^2.
$$

Set $\lambda_{\rm global}$ with `global_weight`, $\lambda_{\rm RDM}$ with
`density_weight`, and each $\lambda_{{\rm ext},j}$ separately with
`observables=[(G_j, weight_j), ...]`. For `run(psi, W)`, the automatic
reference for an external MPO $G_j$ is

$$
g_j = \frac{\langle\psi|W^\dagger G_j W|\psi\rangle}
           {\langle\psi|W^\dagger W|\psi\rangle}.
$$

DensityFit contracts the MPS and MPO layers together in one network. For
an MPO step on an MPS, $g_j$ uses that exact action even when the global
overlap uses a separate reference. Use `(mpo, weight, reference)` to
supply a fixed $g_j$, such as the initial energy for an entire trajectory.
`run` and `observables` accept
compiled Quimb MPOs and `FirstDegreeMPO` objects. Compile once when reusing
an operator across steps. To also protect an instantaneous rate of change,
add `H.commutator(O).scale(1j).to_mpo()` as another observable.

To prioritize the patches and the selected observable, increase both
`density_weight` and the weight in `observables`. The contributions to the
weighted loss are `fit.global_weight * (1 - info["fidelity"])`,
`fit.density_weight * info["density_error"]`, and `info["observable_error"]`.
The observable diagnostic already includes its weight.
The MPS fidelity uses the normalized overlap amplitude before squaring and
is bounded by one. The raw state norm still needs to be finite and positive.

By default $\mathcal A$ is the set of
consecutive `patch_size` windows. For a lattice ordered as an MPS, pass
physical patches mapped to zero-based MPS indices via `patches`, for example
`patches=[(0, 1, 4), (1, 2, 5)]`. Alternatively, pass a `ClusterLattice` as
`lattice` with `lattice.sites` in the MPS or MPO site order. This enumerates
all connected supports of `patch_size` sites in that geometry, including bent
and branched shapes when the lattice admits them. The contractions reuse left and right
environments and cache the post-step targets for that call. The returned
diagnostics include fidelity, density error, weighted observable error and
loss before and after the autodiff refinement.

### Scalar patch contractions

The default `rdm_loss="auto"` uses scalar contractions for fits with
`warmup_sweeps=0` and an evolution MPO or shared tensor-network reference.
It also uses scalar contractions for direct fits of a density MPO.
For density MPOs, each reduced operator is a linear contraction that
selects the identity component at traced sites. The scalar terms join
two copies along the retained Hermitian coefficient indices.
This covers `solver="dmrg"` and gradient solvers. With Torch-backed tensors, use
`DensityFit(8, patch_size=10, solver="torch-lbfgs")`. Set `rdm_loss="dense"`
to form patch matrices. Set `rdm_loss="scalar"` to require tensor-network
patch losses.

$$
\|\rho_A-\sigma_A\|_F^2
= \operatorname{Tr}(\rho_A^2)+\operatorname{Tr}(\sigma_A^2)
  -2\operatorname{Tr}(\rho_A\sigma_A).
$$

Here $\rho_A$ is from the normalized $W|\psi\rangle$ or the shared MPS
reference, and $\sigma_A$ is from the normalized candidate $|v\rangle$.
Each trace uses two copies.
Outside $A$, join the bra to the ket within each copy. On $A$, join the
bra to the other copy's ket. This gives a closed network with no open RDM
indices. With an evolution MPO the target purity, cross term, and candidate
purity use eight, six, and four layers inside the patch window. With a shared
MPS reference, each term uses four layers. The target environments and
purities are computed once per fit. Each contraction uses the fit's
configured planner. On a cache miss the default Cotengra planner uses a
budget of 256 parallel trials without a time cap. Local targets from an
evolution MPO continue to use $W|\psi\rangle$ when the global overlap uses
a separate or capped reference.
Torch L-BFGS caches its contraction program across compatible fits by
default. Fresh targets enter the program at each step, and target-only
intermediates are computed once per fit. Unconstrained joint fits share
the program between loss checks and optimizer closures. By default,
`torch.vmap` and `jax.vmap` batch
matching closed replica networks over the same Cotengra path on CPU and
accelerators. A sliced contraction keeps its own path and memory bound.

L-BFGS fits default to `n_steps=500`. For native Torch and JAX this is the
outer iteration limit. The default tolerances are `ftol=1e-12` and
`gtol=1e-9`. Either tolerance can end the fit early. `ftol=0` disables the
relative loss check. Torch's `solver_options["max_iter"]` sets its inner
budget. Set `n_steps`, `ftol`, and `gtol` to override the defaults.
L-BFGS prepares and fits tensors in `complex128` by default. Pass
`dtype="complex64"` to request single precision or `dtype=None` to infer
precision from the inputs. The fit returns tensors on the input backend
and device in its working precision.
The [solver reference](../solvers/gradient.md#default-options-and-overrides)
describes the native thresholds and aliases.
The scalar formula can lose precision through cancellation near zero loss,
especially with single-precision tensors. For `density_tolerance` and the
short patches in `local_slack`, the fit subtracts matching blocks of the
normalized target and candidate before squaring the differences. The MPO
and MPS stay layered, and wide patches are sliced into outputs of at most
4096 entries per block.

Whole-block and adaptive gate fits build shared capped MPS references by
default. The adaptive mode builds one per accepted batch. Exact circuit
light-cone RDMs, supplied patch matrices and RDM warm-up use the dense path.
`reference_check_max_bond` materializes RDMs for its comparison report while
retaining the selected scalar or dense fit loss. See
[one-step contraction cost](#one-step-contraction-cost) for the trade-off
between patch width and virtual bond dimension.

### Joint TDVP with patch RDM rates

Use `DensityFit.tdvp_step` to evolve an open pure MPS from a Hermitian
Hamiltonian MPO `H`. By default, each stage solves all site velocities jointly
with matrix-free conjugate gradient and explicit RDM-rate contractions.

```python
fit = DensityFit(
    max_bond=8, patch_size=3, density_weight=4.0,
)
psi, info = fit.tdvp_step(psi, H, 0.025, return_info=True)
# Select derivative="autodiff" to use the same joint solve with autodiff.
```

Let $f=-i(H-\langle H\rangle)\psi$ and
$D_A(v)=\operatorname{Tr}_{\bar A}(|v\rangle\langle\psi|+|\psi\rangle\langle v|)$.
In orthonormal tangent coordinates $u$, ordinary TDVP gives $u_0$.
The map $K$ stacks the patch rates of $u$ scaled by $1/\sqrt{|\mathcal A|}$,
and $b$ stacks the same rates of $f$. Solve

$$
\min_u\,
{\color{blue}w_{\mathrm{ket}}\|u-u_0\|_2^2}
+{\color{purple}\lambda\|Ku-b\|_2^2},
$$

where $w_{\mathrm{ket}}$ and $\lambda$ are `global_weight` and `density_weight`.
The contraction backend applies $K$ from the mixed MPS layers and applies
its transpose with patch operator contractions. The autodiff backend uses
JAX or Torch to linearize the normalized patch readout. NumPy inputs use
JAX for autodiff and return NumPy arrays. CuPy autodiff uses the configured
`autodiff_backend` through DLPack. Both paths use a matrix-free
conjugate-gradient correction to $u_0$. Set `density_weight=0` for ordinary
TDVP. With a positive density weight, automatic lattice patch selection
raises an error if the lattice has no connected patches of the requested size.

Each explicit midpoint stage recomputes the targets at its own state.
MPS rank retraction preserves the input bond profile up to `max_bond`.
The retracted MPS is normalized at its rightmost orthogonality center.
Each stored bond must have full numerical Schmidt rank. Prepare any bond
growth before calling this fixed-rank step. Use
`cg_rtol` and `cg_maxiter` to control the solve. An unconverged correction
raises an error. `return_info=True` reports initial and final rate errors
and the solver residual for both stages. Use `run` for finite-step
DensityFit compression with observable penalties or fit constraints.

### BCH energy penalty

For a fixed Trotter step, build the effective Hamiltonian MPO once and
measure its normalized expectation in the initial state. Pass the operator,
weight, and fixed reference as `observables=((mpo, weight, reference),)`.
The MPS expectation is $\langle\psi|G|\psi\rangle/\langle\psi|\psi\rangle$
and the density MPO expectation is $\operatorname{Tr}(G\rho)/\operatorname{Tr}(\rho)$.
This penalty works with the autodiff and joint DMRG solvers.

For energy per site, take $G=H_{\rm BCH}/N$ before computing the reference.
The extra loss is $\lambda_E|{\color{purple}e_{\rm BCH}(s)}-{\color{blue}e_{\rm BCH}(0)}|^2$.
On $N$ sites, the equivalent squared total-energy weight is $\lambda_E/N^2$.
For example, the 4×4 run used $\lambda_E=100$ per site with global and
RDM weights 1 and 16. `info["observable_error"]` includes the weight.
[MPO construction and compression example](../interop.md#gaugy-bch-hamiltonians)

### RDM-first fit with constrained refinement

Use `local_slack=0` to minimize the short-patch RDM error first and then
use that state to start a second optimization over all tensors. With the
first-stage state $v_{\rm loc}$ and fractional slack $s$, the second stage
accepts only candidates within the original RDM error budget

$$
{\color{purple}E_{\rm loc}(v)}\le (1+s)E_{\rm loc}(v_{\rm loc}).
$$

The second solve defaults to NLopt MMA with autodiff objective and constraint
gradients. When NLopt is unavailable, the default uses SciPy `trust-constr`.
Set `refine_solver="mma"` to require NLopt MMA, `refine_solver="ccsaq"` to
select conservative quadratic models, or `refine_solver="cobyla"` for
derivative-free NLopt refinement. Use `refine_solver="trust-constr"` for
exact autodiff Hessian-vector products with SciPy. The default
objective is global infidelity for an MPS and squared Hilbert–Schmidt
distance for a density MPO. Set
`refine_objective="fidelity"` to minimize global infidelity on either
representation. For a density MPO, this minimizes one minus the squared
normalized Hilbert–Schmidt overlap.
`refine_patch_size` or
`refine_patches` selects a larger-patch RDM objective. Optional soft
observable penalties contribute to the second-stage score. With
`global_weight=0` and no refinement patches, weighted observables can
supply the entire refinement objective. The local fit is returned if the
second solve finds no feasible improvement.

RDM-first refinement reuses traced Torch contraction programs for pure MPS
fits with scalar patch targets. For NLopt, `refine_solver_options={"maxtime": 4.0,
"inner_gradients": False}` adds a wall-time limit and lets the solver request
forward-only values on inner trials. `maxtime` measures the NLopt solve in
seconds. `refine_steps` still caps objective callbacks, including value-only
calls, and the solver stops at whichever limit it reaches first. The default
uses gradients on inner trials.

`refine_solver="mma-ccsaq"` gives MMA half the evaluation budget and, when
set, half the wall-time budget. CCSAQ starts from MMA's best feasible iterate
and uses the remaining budget under the original stage-one RDM cap.

For pure MPS global infidelity as the sole refinement objective,
`refine_solver="gauss-newton"` uses SciPy `trust-constr` with a matrix-free
Gauss–Newton model. It contracts two copies of the normalized MPS projected
off the target and differentiates once with respect to each copy. This
computes the curvature product by tensor contractions with JAX or Torch.
A diagonal damping term of $10^{-4}$ regularizes the objective model.
The mean RDM constraint uses Gauss–Newton curvature when each patch density
fits within 4096 entries. Larger patches and explicit hard constraints
use their exact Hessian-vector products. The objective, gradients, and
feasibility checks use the original infidelity and RDM errors.

Fidelity refinement requires an active global term and uses the short-patch
RDM bound from `local_slack`. Choose fidelity refinement or a larger-patch
objective. Fidelity refinement reports both the squared
Hilbert–Schmidt distance and the overlap for density MPOs.

```python
from pepsy.fitting import DensityFit

U = H.exp(-1j * dt, order=3).to_mpo()
fit = DensityFit(
    max_bond=32,
    patch_size=3,
    initial_guess="previous",
    warmup_sweeps=2,
    local_slack=0,
    refine_patch_size=5,
    solver_options={"method": "trust-krylov"},
)
state, info = fit.run(state, U, return_info=True)
```

Omit `refine_patch_size` for global refinement. Use `refine_steps=0` for
the RDM-only fit. Otherwise the second stage uses `refine_steps` and
defaults to `n_steps`. This budgets objective evaluations for MMA and
iterations for `trust-constr`. `initial_guess="previous"` uses the input MPS or
density MPO at the requested cap. For a density MPO, the seed trace check
uses the scale of the input density operator. Ordinary FIT initializes a
layered evolution target. A separate global MPS reference initializes the
candidate by direct compression.
The first solve uses `density_weight` to scale the RDM error and honors
`solver_options`. Read `local_reference_density_error` and `density_error`
for the short-patch error after each stage, and
`local_reference_refinement_error` and `refinement_error` for the second
objective before and after refinement. `local_density_limit` reports the
enforced bound. `refinement_solver` reports the solver actually used.
`refinement_history`, `refinement_solver_reason`, and `refinement_accepted`
describe the second solve.
[4×4 MMA and trust-constr measurements](../../development/notes/2026-12-11-density-fit-mma-refinement.md)

### Joint DMRG-style sweeps

Use `solver="dmrg"` to optimize the weighted RDM, global, and observable losses by
alternating one-site sweeps on the input backend. Each update uses cached
overlap, patch, and observable environments. With scalar patch loss, the update
contracts a closed patch network for trial values and opens only the active
bra core for the analytic gradient. The dense path batches patches with
matching contraction shapes. Pure MPS updates take a projected descent step
at a unit-norm canonical center and move the center after each site.
DensityFit evaluates the full weighted
loss after every pass, including patches outside the updated sites. It retries a rejected
pass with smaller steps and keeps the last accepted state if the retries
fail. The sweep preserves the candidate's bond cap.

```python
fit = DensityFit(chi, patches=patches, density_weight=16, global_weight=1,
                 solver="dmrg", n_steps=2)
psi_fit = fit.run(psi, gates=gates, reference_max_bond=2 * chi)
```

For an MPO step, call `fit.run(psi, W)`. The target remains layered, and
the same sweep solver supports an independent `global_target`.
For a density MPO input, call `fit.run(rho, W)` or `fit.run(rho)`.
It fits RDM error and squared Hilbert–Schmidt distance using a real
Hermitian basis. At each center it minimizes the quadratic loss along a
projected direction on the unit-trace plane.

`n_steps` counts directional passes, so two passes make one forward and one
reverse sweep. `history` records the full loss of accepted passes. `ftol`
checks the accepted relative loss decrease. `gtol` is the threshold for
the projected gradients of the local updates. `solver_reason="sweep_rejected"`
indicates that the last pass exhausted its retries. Hard bounds and
`local_slack` use the autodiff solvers.

### FIT initialization for an MPO step

`fit_init_strategy="guess-zipup"` compresses the state target by zip-up.
`fit_init_strategy="guess-src"` uses successive randomized compression with
`fit_init_seed` (default `0`). Both refine the capped guess with `fit_sweeps`
two-site FIT sweeps before the RDM and global optimization. The strategy
selects FIT initialization explicitly, including with a separate reference.

```python
fit = DensityFit(chi, patches=patches, fit_init_strategy="guess-zipup", fit_sweeps=5)
psi_fit = fit.run(psi, W, global_target=target_qr)
```

Here `target_qr` is the exact QR-factorized MPS for `W @ psi`. Passing `W`
provides the layered target for the local RDMs. Omit `global_target` to fit
the layered MPO action directly. Density MPO inputs use the same seed
options in their Hermitian coefficient basis.

For `guess-src`, NumPy inputs prepare the guess and run FIT in NumPy, then
use JAX for autodiff. For JAX, Torch, and CuPy, Quimb must support native
SRC noise to use it on device. Older builds warn and use direct compression
for the guess before running the requested FIT sweeps.

### Optional one-site RDM warm-up

`warmup_sweeps=2` makes one forward and one reverse pass without growing bonds
before the full autodiff solve. The canonical center moves through the chain.
At each site the warm-up uses the RDM patches containing that site, with
cached left and right environments and shared cores across overlapping patch
windows. Pure MPS centers use a damped gradient step at unit norm. Real
density MPO centers take one matrix-free least-squares step with unit trace.
Changing one center can also affect patches that omit that site. Each pass is
accepted only if its full short-patch error stays the same or decreases.
The subsequent solve uses all configured patches and enforces any bounds.

`info["warmup_density_errors"]` contains the seed error followed by the
errors of accepted passes. `initial_density_error` then reports the error
at the start of autodiff. Set `n_steps=0` with the default refinement budget
to measure the warm-up alone.

### Explicit patch and expectation bounds

For explicit bounds, give the mean squared patch error limit and a
tolerance for each protected MPO expectation. With $\phi$ the normalized
post-step target and $E_{\rho}$ the mean squared Frobenius error above,
the energy and observable constraints can be written as

$$
{\color{purple}E_{\rho}(v)\le\epsilon_{\rho}},\qquad
|\langle H/N\rangle_v-e_0|\le\epsilon_E,\qquad
|\langle O\rangle_v-\langle O\rangle_{\phi}|\le\epsilon_O.
$$

```python
H_per_site = H.scale(1 / psi.L).to_mpo()
e0 = qtn.expec_TN_1D(psi.H, H_per_site, psi).real
fit = DensityFit(
    max_bond=32,
    patch_size=3,
    density_tolerance=1e-4,
    expectation_constraints=[(H_per_site, e0, 1e-3), (O_mpo, None, 1e-3)],
)
```

Compute `e0` once from the normalized initial state for a time-independent
Hamiltonian. With an evolution MPO, `None` takes the expectation from the
evolved state even when a separate reference supplies the global fit target.
If the seed exceeds a bound, autodiff searches for a feasible point and
checks candidates along the path back to the seed. With an active global
or soft-observable objective, a feasible candidate starts a constrained
solve of their weighted sum. The default for explicit bounds is
`trust-constr`. NLopt options include `refine_solver="mma"`, `"ccsaq"`, and
`"cobyla"`. The fit keeps the feasible candidate if the second solve
finds no improvement.
`n_steps` budgets each solve, and zero
checks the seed alone. A failed feasibility search raises `RuntimeError`.
Successful runs report `constraints_met`, the absolute `expectation_errors`
in input order, and the same refinement diagnostics as the RDM-first mode.
Explicit bounds and `local_slack` are alternative modes.

Set `density_tolerance_mode="per_patch"` to impose the same squared
Frobenius bound independently on each protected RDM. Successful fits report
`patch_errors` in patch order and the absolute errors for weighted
observables in `observable_errors`. For standalone compression with physical
units and an input-trace constraint, use
[`DmtOptimizer.compress_mpo_variational`](../optimizers/dmt.md#variational-density-mpo-compression).

The default contraction planner is a single reusable Cotengra optimizer from
[Pepsy's planner builder](../tensors/contractions.md#reusable-path-optimization).
Each cache miss uses `parallel=True`, `max_repeats=256`, and `max_time=None`
to search the full trial budget. Paths are stored under
`$XDG_CACHE_HOME/pepsy/cotengra/density-fit/parallel-256`, with `~/.cache`
as the fallback cache root.
Pass `contraction_opt` to reuse an existing planner or choose a strategy such
as `"greedy"`. Target preparation, the fit, and the environment sweeps use
the same planner.

Weighted fits default to SciPy `trust-ncg` with an initial trust
radius of `0.01` and a budget of `n_steps=100` iterations. DensityFit supplies
`ftol=1e-12` and `gtol=1e-9` to the selected first-stage solver by default,
including when switching methods between runs. Each solver applies its
[supported stopping rules](../solvers/gradient.md).
For the unconstrained SciPy trust-region solves, `ftol` stops on a decrease
between accepted iterates no larger than the tolerance times the maximum of
one and the magnitudes of the two objective values. `ftol=0` disables that
check. `n_steps=0` skips the first-stage solve.

Use `solver_options` to select another method such as `"L-BFGS-B"` or
`"trust-krylov"`, set `initial_trust_radius`, or cap Hessian-vector work with
`max_hessian_products`. Explicit solver tolerances and supported aliases
override the defaults. A top-level `ftol` or `gtol` takes precedence over the
corresponding solver option. `solver_reason` reports why the first-stage solve
stopped. NumPy inputs use JAX internally and return NumPy.
With `local_slack`, the first stage defaults to L-BFGS-B and the second
stage defaults to MMA with SciPy `trust-constr` as the optional-dependency
fallback. The first-stage objective determines the bound
for the second stage.
Dense JAX and Torch inputs retain their backend. Each call builds its
targets from fresh data, and the MPO and input MPS are fixed during autodiff.
The JAX SciPy and NLopt paths reuse compiled derivatives across compatible
fits. Native `jax-lbfgs` reuses its compiled value-and-gradient function
and line-search scan. The tensor layout, patch supports, dtype, device,
and static solver settings determine compatibility. The MPO tensors,
input MPS, observable tensors, target values, and weights enter the loss
as fresh data. Each fit initializes fresh L-BFGS history. Changing the
outer step budget reuses the same compiled scan.

Reuse the same `DmtOptimizer` or `DensityFit` instance across evolution steps.
It keeps four recent loss and target layouts so an adaptive batch can revisit
a previous rank profile. For native JAX L-BFGS the first fit compiles the solver and
JAX-backed readouts. Subsequent steps with compatible tensor layouts reuse
both sets of programs.
The candidate readout returns the real diagnostics in one transfer.
`reused_loss_layout` reports a hit in the loss layout cache. With
`fixed_bond_layout=True`, compatible native Torch L-BFGS fits also reuse
the traced full-chain weighted loss, including the dense RDM path. Torch
executes the traced contractions and L-BFGS with eager PyTorch operations.
Solver, dtype, device, patch, and MPO layout changes can require a new
program. Gate replay, the switch decision, and canonicalization between
fits run outside the compiled JAX solver.

Full-chain MPS fits share partial left and right contractions across
the candidate's patches. This computes the same normalized RDMs and can
reduce JAX compile time when many patches overlap. Set
`reuse_rdm_environments=False` for independent patch contractions.

The [1D Ising example](../../../examples/density_fit_tfim.py) compares the
fits with a common time-step MPO and exact Hamiltonian propagation. Set
`--four-site-weight` to include the central four-site correlation in the fit.
The [Patchwork comparison](../../development/notes/2026-12-07-density-fit.md#same-circuit-comparison-with-patchwork)
runs the authors' Julia propagation on the same gate circuit as DensityFit.

### Backend and CUDA placement

JAX and Torch states keep their backend and device through reference replay,
compression, target readouts, and autodiff. NumPy states use JAX internally
for the fit and return NumPy arrays. JAX uses full-precision matrix products
by default and honors an explicit JAX precision setting.

With a CuPy state, gate replay, light-cone and MPO target contractions, seed
compression, and optional RDM warm-up use CuPy on the input CUDA device.
`autodiff_backend="torch"` or `"jax"` selects the framework for the loss,
gradient, and Hessian-vector products. The default is Torch for host solvers
and JAX for a `jax-*` solver. Use a CUDA-enabled build of the chosen framework.
The prepared tensors cross to the solver through DLPack on that device.
The fitted state returns as CuPy on the same device. SciPy and NLopt still
manage their iterations on the host and exchange packed vectors and values
with the device callbacks. Use `solver="jax-lbfgs"` or `solver="torch-lbfgs"`
for device-resident first-stage optimizer updates.
For seed evaluation, `n_steps=0` with the default refinement budget keeps
the entire fit on CuPy.

```python
from pepsy.backends import backend_cupy
from pepsy.fitting import DensityFit

to_device = backend_cupy(device=0, dtype="complex128")
psi.apply_to_arrays(to_device)
gates = [(to_device(gate), sites) for gate, sites in gates]
fit = DensityFit(chi, patches=patches, autodiff_backend="jax")
psi = fit.run(psi, gates=gates)
```

Use the same CUDA device for the CuPy state, gates, supplied targets, and
operators. NumPy constants are accepted and converted to the input device.

### Mixed-state density MPOs

Pass an open-boundary Quimb `MatrixProductOperator` as the state to fit a
density operator. Use `DmtOptimizer(rho, gates, chi=...)` for a discrete
qubit circuit. For a stateless fit, `run(rho, W)` uses the layered target
$T=W\rho W^\dagger/\operatorname{Tr}(W\rho W^\dagger)$.
Pass `adjoint=True` for the adjoint action $W^\dagger\rho W$.
`run(rho)` fits $T=\rho/\operatorname{Tr}(\rho)$ directly. The unnormalized
target must have positive trace. The returned MPO has unit trace and is
Hermitian. Fixed-rank compression can produce negative eigenvalues.
The local basis uses the corresponding complex precision for real MPO inputs.

Set `initial_guess="dmt"` to initialize a full-chain density fit with the
protected SVD. The configured patches determine the protected regions,
including mapped 2D plaquettes. Explicit regions default to optimized
truncation. [Protected initialization](../optimizers/dmt.md#protected-dmt-initialization).

```python
fit = DensityFit(
    max_bond=32,
    patch_size=3,
    solver_options={"method": "trust-krylov"},
)
rho, info = fit.run(rho, W, return_info=True)
```

The global loss term is $\color{blue}{\|\rho_{\rm fit}-T\|_F^2}$, the
squared Hilbert–Schmidt distance. Read it from `hilbert_schmidt_error`
and `initial_hilbert_schmidt_error`. The global overlap contractions divide
each operator by its trace before contraction. The local loss uses the same
mean squared patch Frobenius error as for an MPS. The observable value for $G$ is
$\operatorname{Tr}(G\rho_{\rm fit})$. `local_slack` operates on the patch
error budget and reports `local_reference_hilbert_schmidt_error`.
`density_tolerance` and `expectation_constraints` also accept density MPOs.
With an evolution MPO, automatic observable references use the evolved state
even when the global loss uses a separate reference.

The MPO fit optimizes real tensors in a local Hermitian basis of dimension
$d^2$ per site. Both representations use the same `GradientOptimizer` and
support SciPy `trust-krylov` and `trust-ncg` with Hessian-vector products.
JAX JIT compiles the derivatives and reuses them across compatible layouts.
Torch uses native autodiff. Weighted fits of both representations default to
SciPy `trust-ncg`. A density MPO uses the first-stage defaults `ftol=1e-12`
and `gtol=1e-9`, with the override rules above.
With both weights set to zero and no active observable terms or constraints,
the fit returns the normalized initializer without calling the autodiff solver.

### Fit exact circuit RDMs directly

For an MPS or density MPO fit, `rdm_targets` takes a mapping from each configured
short and refinement patch to its Hermitian, trace-one density matrix. Order
the physical indices as specified by each patch. With no evolution MPO or
global reference, the input state supplies the seed and the loss is local.
Supply `local_slack` and a larger-patch cover for constrained RDM refinement.

`IsingLightCone` computes these targets for a symmetric Ising step from
an open-boundary NumPy, Torch, JAX or CuPy qubit MPS or density MPO. Supply the physical edge graph in state site
order. Each commuting $ZZ$ bond coupling two sites outside the patch cancels
after tracing. The plan reuses the patch geometry and boundary phase weights
at each step. For an MPS, it rotates the input cores once and contracts the
separate ket and bra layers with one diagonal factor per crossing bond.
On a bond from a kept site $i$ to a traced site $j$, the factor is
$\exp[-i\,\theta_{ZZ}\,{\color{purple}(z_i-z'_i)z_j}]$. The traced site shares
one physical label across ket and bra. The internal $ZZ$ phases and the final
onsite rotations act on the resulting patch matrix.

Reuse one `IsingLightCone` instance across steps. It shares trace intervals
and boundary transfers across patches in each call. Exact Cotengra expressions
are cached by the reduced network topology and operand shapes. Use
`cone.contraction_cache_info()` to inspect expression hits and misses.

For an MPS fit with a global term, pass the specialized Ising panels as
`rdm_targets` and replay the full gate list for the global reference.
Use the same angles and MPS site order for both. `rzz(2 * zz_angle)` uses
the rotation convention $e^{-i\,\theta_{ZZ} Z_i Z_j}$. Build `gates` in
execution order with the onsite half rotations on each side of the RZZ layer.

```python
from pepsy.fitting import DensityFit
from pepsy.operators import IsingLightCone

fit = DensityFit(chi, patches=patches, solver="jax-lbfgs",
                 initial_guess="previous", local_slack=0.05)
cone = IsingLightCone(psi.L, edges, patches, x_angle=x_angle, zz_angle=zz_angle,
                     contraction_opt=fit.contraction_opt)

for _ in range(n_steps):
    psi, info = fit.run(psi, gates=gates, rdm_targets=cone(psi),
                        reference_rdms=False, reference_max_bond=2 * chi,
                        return_info=True)
```

For the adjoint of this symmetric step, negate both cone angles and pass
`adjoint=True` with the original forward gate list.

Both light-cone classes default to 256 fixed random-greedy Cotengra trials
followed by two subtree refinements per new topology and shape. Paths persist under
`$XDG_CACHE_HOME/pepsy/cotengra/lightcone-rg256`, with `~/.cache` as the fallback
cache root. Pass `cache_dir=path` to select a folder or `cache_dir=False` to
keep paths in memory. An explicit `contraction_opt` manages its own cache.
See [Cotengra path caching](../tensors/contractions.md#reusable-path-optimization).

After evaluating a plan, `cone.contraction_stats()` reports `flops`,
`log10_flops`, `peak_memory_bytes`, and `log2_peak_memory_bytes` for that
layout. FLOPs sum across the Cotengra trees using Cotengra's working-dtype
convention. Peak memory is the largest live tensor estimate across the
sequential contractions, using the working dtype's byte width. The estimates
cover the norm and RDM contractions for an MPS and the RDM contractions for
an MPO. Array rotations, backend workspaces, and retained outputs are outside
the tree estimate.

```python
from pepsy.fitting import DensityFit
from pepsy.operators import IsingLightCone

short = ((0, 1), (1, 2))
large = ((0, 1, 2),)
cone = IsingLightCone(3, ((0, 1), (1, 2)), short + large,
                     x_angle=h * dt / 2, zz_angle=J * dt)
fit = DensityFit(16, patches=short, refine_patches=large, local_slack=0.)
rho, info = fit.run(rho, rdm_targets=cone(rho), return_info=True)
```

Pass a separately prepared seed as the first argument if needed. The solver
reports `density_error`, `local_density_limit`, and `refinement_error` against
the supplied RDMs. The output is Hermitian and trace one. Loss of positivity
can still occur in a fixed-rank density MPO.

### Exact gate targets

Pass `mode="gate-exact"` to `DmtOptimizer` for consecutive batches after the
[DMRG handoff](#fidelity-gated-mps-replay). `gate_batch_size` sets the maximum
number of gates per batch and defaults to eight. Each batch starts from the
preceding fitted MPS.

```python
from pepsy.optimizers import DmtOptimizer

opt = DmtOptimizer(psi, gates, chi=chi, patches=patches, mode="gate-exact")
psi, info = opt.run(gate_batch_size=4, return_info=True)
```

DensityFit attaches each batch's exact gate factors to its input MPS.
Two-site gates use an untruncated spatial split. Wider gates use an exact
operator factorization in chain order. The fitter contracts this layered
network for global fidelity and implicit MPO expectation targets using every
gate in the batch. The `max_bond` cap applies to each fitted MPS, so errors
can accumulate between batches. With `global_weight=0` and explicit observable references,
a local-only fit uses just the light cones unless you request a FIT seed.

Each patch RDM uses a backward light cone. Disjoint gates cancel, as do
diagonal gates acting on sites where the backward observable has only
diagonal factors. In a commuting RZZ layer, this keeps only the gates
incident to the active patch sites. The fit reports
`local_target_source="circuit_lightcone"` and, when global fidelity is
enabled, `global_target_source="layered_circuit"`. `rdm_loss="auto"`
uses dense patch RDMs on this path.

Each `info["batches"]` entry includes the original `gate_indices` in execution
order and the corresponding `fit` diagnostics. Fidelity measures agreement
with that batch's exact target. `adjoint=True` reverses the full execution
order before the gates are grouped. Use `gate_batching="whole"` for a single
exact fit. Supplying `rdm_targets` selects a whole-block fit because those
panels describe one target state. The contraction cost within a batch also
depends on the gates' supports and the input MPS bond dimensions.

`mode="gate-compressed"` selects the default capped replay policy.
Its adaptive batches are sized by [replay fidelity](#adaptive-gate-batches).

### Independent local RDMs and global MPS reference

Set `reference_rdms=False` with `gates=` to evaluate exact circuit RDMs for
a qubit MPS in one fit. Pass `reference_max_bond` to also replay the step
with `MpsOptimizer` and use its capped MPS as the global reference. Gate references default to
one-site DMRG with `guess-src` initialization. With no reference,
the gate-list fit uses local RDMs alone. `adjoint=True` reverses the gate list
and adjoints each gate. Supply one evolution input using `gates=` or `mpo=`.

Map lattice coordinates once for all steps with `DensityFit(mapper=...)`.
Integer site labels refer to positions on the MPS chain. A coordinate is a
tuple within the support, so a one-site gate at `(x, y)` uses `((x, y),)`.
The mapper resolves gate supports, patch supports, refinement patches, and
supplied RDM keys in their declared order. With `lattice=`, it sets the chain
order for the lattice's sites. Build the input state and any MPO with the
same ordering. An already built network supplies its chain indices and local
dimensions, with its physical ordering supplied by the caller.

```python
from pepsy.fitting import DensityFit
from pepsy.tensors import OneDMap

mapper = OneDMap(Lx, Ly, mode="snake")
fit = DensityFit(chi, mapper=mapper, patches=patches_xy, warmup_sweeps=2)
psi, info = fit.run(psi, gates=gates_xy, reference_rdms=False, reference_max_bond=2 * chi,
                    return_info=True)
```

`reference_max_bond` also works with `mpo=` on either state representation.
Use `global_target=` to pass a reference prepared separately. For automatic preparation,
`local_target_source` reports `circuit_lightcone` and `global_target_source`
reports `compressed_reference` when those targets enter the fit.

### One capped MPS for both targets

Use `gate_batching="whole"` to replay the full list and fit once. When
DensityFit builds its own targets, the normalized MPS
$\widetilde\phi_{4\chi}\approx U\psi$ supplies both the global and patch
targets. `reference_rdms=True` also selects that shared reference explicitly.

```python
fit = DensityFit(chi, patches=patches)
psi, info = fit.run(
    psi, gates=gates, gate_batching="whole", return_info=True,
)
```

The default replay is one-site DMRG with `guess-src` initialization. Use
`reference_mode="direct"` for direct replay. The cap defaults to `4 * chi`
and can be set with `reference_max_bond`. Both target sources report
`compressed_reference` when their loss terms are active.
The same objective is available for a prepared MPS via
`fit.run(psi, global_target=reference)`.

The `reference_replay` record contains the replay mode and cap,
`local_fidelities` (one retained-norm fidelity per compression event),
and their product in `cumulative_fidelity`. Ranks already within the
cap after replay give `final_cap_fidelity=None`. If an additional cap
compression occurs, that field gives its normalized overlap fidelity.
These diagnostics measure individual compression steps. The accuracy of
the final reference depends on its gates and input state.

Add `reference_check_max_bond=8 * chi` to the call above to replay the same
batch at a larger cap and report how much the targets change. The fit
still uses the original reference. In `info["reference_accuracy"]`,
`infidelity` is one minus the squared overlap of the two normalized
references. `density_error` is the mean squared Frobenius difference over
the unique patches used by the fit. `max_patch_error` and `worst_patch`
give the largest difference and its chain sites. The report also gives the
realized bond dimensions and requested comparison cap.

Compare the RDM disagreement with `info["density_error"]`, which measures
the fit's patch error against its target. The larger-cap check measures
sensitivity to the replay cap. Exact checks on affordable systems can
calibrate how that sensitivity relates to target accuracy.

### Adaptive gate batches

Pass the full gate list to `run`. For `gate-compressed`, the default
`gate_batching="auto"` uses adaptive batching and multiplies the local
retained-norm fidelities in the current batch. A trial gate ends the batch
if its compression misses the local fidelity floor or would raise $1-\prod_i F_i$ above
`max_batch_infidelity`. DensityFit fits a new bond-$\chi$ MPS to the
accepted prefix and retries the gate with a fresh batch budget.
For single-precision replay, retained-norm estimates near unity or either
limit are checked against the gate-applied state with a double-precision
normalized overlap. The checked fidelity enters the batch product and its
diagnostics. Initial cap compression also uses a double-precision overlap.
Losses within the numerical resolution of these measurements count as zero.

Each accepted reference supplies the enabled global overlap, patch RDMs,
and automatic weighted expectation targets for its batch. An observable
with an explicit expectation reference keeps that value across batches.
The `n_steps` limit applies to each batch fit.

```python
fit = DensityFit(chi, patches=patches)
psi, info = fit.run(psi, gates=gates, return_info=True)
```

`gate_batching="adaptive"` and `run_adaptive(psi, gates, ...)` select the
same batching explicitly. On the compressed path, `reference_rdms=False`,
supplied targets, gate windows, and larger-cap target checks default to one
whole-block fit. Gradient and DMRG solvers use [closed patch
contractions](#scalar-patch-contractions) by default for shared references.

The local compression fidelity and the product within each batch must
both reach `0.999995` by default. This sets `max_batch_infidelity=5e-6`.
The replay cap defaults to `4 * chi`. Replay uses one-site DMRG
with `guess-src` initialization in input order.
Use `reference_mode="direct"` for direct replay. `gate_order="mountain"`
uses the MPS frontier scheduler on the existing chain. Disjoint gates and
exactly diagonal gates may commute during scheduling. Other overlapping
gates retain their relative order. `adjoint=True` reverses the input gate
list and conjugate-transposes each gate before scheduling.

Each `info["batches"]` entry gives the accepted `gate_indices` in the
original input list, the `reference_replay` fidelities and the `fit` loss
information. `cumulative_infidelity` describes the accepted prefix.
`next_gate_fidelity` and `next_batch_infidelity` describe the rejected trial
and are `None` at the end of the stream. `info["gate_indices"]` gives the
full execution order. A gate that exceeds the limits even at the start of
a batch raises an error. If the input needs compression to reach the
reference cap, `initial_cap_fidelity` also enters the batch product. An
empty gate list leaves the state at its input bond dimension. Local replay
fidelity and the fit's fidelity to its batch reference both contribute to
the accuracy of the final MPS.
[One-step comparisons](../../development/notes/2026-12-11-density-fit-adaptive-gates.md)

### Fidelity-gated MPS replay

`DmtOptimizer` starts batched gate runs with one-site `MpsOptimizer` DMRG
replay at `chi`. It accepts gates while the product of the retained
fidelities stays strictly above 0.9995. The gate that reaches the floor is
retried from the last accepted MPS using the configured DMT mode. The
optimizer carries the fidelity product across `run()` calls and keeps
using DMT after the switch.

While replay is active, each MPO step uses an SRC seed and three one-site
DMRG sweeps at `chi`. The normalized overlap against the layered
$U|\psi\rangle$ enters the same cumulative product as the gate stream. Single-precision overlaps
near the handoff thresholds are checked in double precision. A rejected
trial retries the MPO with the configured DMT objective from the incoming
state. When requested, a capped global reference is built for the DMT fit.
On Quimb builds that generate SRC sketches on NumPy, only the seed
construction runs on the host. [Quimb SRC](https://quimb.readthedocs.io/en/latest/tensor/tensor-1d-compress.html#src)

```python
opt = DmtOptimizer(psi, gates, chi=chi, patches=patches, solver="jax-lbfgs", center_site=psi.L // 2)
for _ in range(n_steps):
    psi, info = opt.run(return_info=True)
```

Use `solver="torch-lbfgs"` with Torch tensors for the eager path. For a
supplied evolution MPO, call `opt.run(mpo=W)` in the same loop. The carry
`mps_cumulative_fidelity` reports the retained product and becomes `None`
after the switch. Use `mps_min_cumulative_fidelity` to set the cutoff or
`mps_min_local_fidelity` to add a per-gate floor. Passing
`mps_cumulative_fidelity=None` starts the optimizer in DMT.

The stateless `DensityFit.run` and `DmtOptimizer.fit_step` paths opt in with
`mps_cumulative_fidelity=1.0` and take the returned carry on later steps.
Their default per-gate floor when replay is enabled is 0.9999.

For density MPOs, the same controls track squared normalized Hilbert–Schmidt
overlap. The capped replay trial uses Hermitian coefficients and unit-trace
updates. A rejected gate or operator step is retried from its incoming MPO.

### Gate-window RDM fits

For a small unitary batch, `gate_window="touching"` fits only the state tensors
in the chain interval $G$ from the first to the last site acted on. It keeps
every configured patch $A$ with $A\cap G\ne\varnothing$, including patches
that cross either boundary. Sites between nonconsecutive gate supports are
part of the interval. The patch size and geometry come from the existing
`patches` or `lattice` and `patch_size` arguments.

```python
fit = DensityFit(chi, lattice=lattice, patch_size=4,
                 solver="scipy", solver_options={"method": "L-BFGS-B"})
for batch in gate_batches:
    psi, info = fit.run(psi, gates=batch, gate_window="touching", return_info=True)
```

DensityFit gauges the state around $G$ and compresses the gate-applied window
to initialize the bounded-rank fit. Set `initial_guess="previous"` to start
from the incoming window instead. Bonds at the window boundary or farther
out must already meet the cap after canonicalization. The joint gradient
solve holds the exterior cores fixed in this gauge and reuses their
contractions for each patch. Compatible patch contractions are batched by
their shapes and index roles. Batches with matching layouts reuse the
contraction plans and JAX loss code with fresh environments and targets.
Loss and gradient evaluations use tensor
contractions at fixed ranks. For MPS windows up to four sites, DensityFit contracts the
untruncated gate action in the canonical window to obtain exact RDM targets.
Wider MPS windows and density MPO windows use the gate light cone. Supplied `rdm_targets` override
automatic targets for the patches used in the fit.

Use `gate_window="all"` to keep the entire configured patch loss with the
same restricted tensor updates. A window fit can change the fitted
exterior RDMs through its boundary bonds. The all-patch loss scores those
changes as well. The returned `gate_window` is a half-open interval in MPS
site order. `window_patch_scope` and `window_patch_count` identify which RDMs
were included. `local_target_source="canonical_gate_window"` identifies a
direct exact window readout. This mode supports a weighted RDM objective with gradient
solvers. Use the ordinary fit for global references, observable terms,
constraints, warm-up, refinement, or DMRG sweeps.

### Joint RDM and reference loss

Keep accurate local targets separate from a compressed global reference:

$$
\mathcal L(v)=
{\color{purple}\frac{\lambda}{|\mathcal A|}
\sum_{A\in\mathcal A}\|\rho_A(v)-R_A\|_F^2}
+{\color{blue}\gamma\bigl(1-|\langle\widetilde\phi_\kappa|v\rangle|^2\bigr)}.
$$

$R_A$ are fixed target RDMs; $\widetilde\phi_\kappa$ is a normalized MPS
reference with cap $\kappa$, independently chosen from output cap $\chi$.
Both stay fixed during autodiff. Candidate RDM values are recomputed from
the changing tensors; only contraction structures and compiled code are reused.
Supplied panels are checked for finite entries, Hermiticity and unit trace
in batches on their input device. When the panel and solver share a backend,
the fitter keeps the matrices on device, including the Hermitian-basis
transform for density MPOs.

```python
from pepsy.fitting import DensityFit
from pepsy.operators import CircuitLightCone
from pepsy.optimizers.mps import build_mps_reference

# gates: unitary (array, sites) pairs, in execution order.
# patches: physical 2D supports mapped to the input MPS's site order.
cone = CircuitLightCone(psi.L, gates, patches, cache_dir="cotengra/ising_cones")
fit = DensityFit(chi, patches=patches, local_slack=0., warmup_sweeps=2)
for _ in range(n_steps):
    targets = cone(psi)
    reference = build_mps_reference(psi, gates, max_bond=2 * chi)
    psi, info = fit.run(psi, rdm_targets=targets, global_target=reference,
                        return_info=True)
```

`CircuitLightCone` accepts dense NumPy, Torch, JAX or CuPy qubit MPSs and numerical unitary
gates of arbitrary support. It removes gates outside each backward cone,
retains separate MPS ket and bra layers, and caches exact contraction
expressions by topology and shapes. `cone_gate_counts` reports retained
gates per patch. `IsingLightCone` additionally uses commuting-layer
cancellation for the symmetric Ising circuit. Neither evaluator builds a
full evolved MPS or density MPO. Cone contraction can still be expensive
with deep circuits or large patches.
Use Pepsy's `backend_numpy`, `backend_torch`, `backend_jax` or `backend_cupy`
converter as `to_backend`, applying it to the MPS and the replay gates:

```python
psi.apply_to_arrays(to_backend)
gates = [(to_backend(gate), sites) for gate, sites in gates]
```

`MpsOptimizer.to_backend(gate)` is also available for state-derived gate
conversion. Reference replay retains its usual requirement that state and
gate arrays match backend, dtype and device (NumPy permits dtype promotion).
For double-precision JAX arrays, create the converter and run within
`jax.enable_x64()`.

Light-cone contractions keep state arrays and returned RDMs on their input
backend/device, using the state's working precision and matching complex
precision when required. Fixed gate coefficients are snapshotted on their
input backend. Place gates on the same backend and device as the state to
avoid staging gate arrays through the host. Scalar validity checks leave
normalization factors differentiable.
Returned MPS RDMs restore Hermiticity and trace normalization after
floating-point drift. Compile plans from concrete gates before JAX
transforms; input-state gradients work with Torch and JAX, including JAX JIT.
Pass packed arrays to JIT rather than a Python tensor-network object:

```python
import jax

params, skeleton = qtn.pack(psi)
evaluate = jax.jit(lambda arrays: cone(qtn.unpack(arrays, skeleton)))
targets = evaluate(params)
```

`build_mps_reference` delegates replay to `MpsOptimizer`, restores site
order after permutation replay, enforces the requested cap and normalizes.
Gate streams default to one-site DMRG with `guess-src`. When Quimb's SRC noise is
unavailable on the replay backend, `MpsOptimizer` starts the DMRG sweeps
with a direct guess. The `mpo=` input defaults to `direct`. Use `mode` and
`run_options` to choose the compression policy. The input state is preserved.
The reference accuracy depends on the cap and compression settings.
References are detached fixed data, including for non-leaf Torch inputs.
Canceling stored positive scale factors are removed before normalization.
`return_info=True` returns the reference and the
[replay diagnostics](#one-capped-mps-for-both-targets).

For an affordable evolution MPO `W`, the existing layered route remains:

```python
reference = build_mps_reference(psi, mpo=W, max_bond=2 * chi)
psi, info = fit.run(psi, W, global_target=reference, return_info=True)
```

Here local targets come from uncompressed `W @ psi`; global agreement uses
`reference`. Omit `global_target` to use the layered target globally too.
With only a global reference, local RDMs are read from that reference.
Reading local RDMs from the evolution MPO requires its output to have a
finite, positive norm for an MPS or trace for a density MPO.
For an MPS evolved by an MPO, automatic weighted observable references
come from the uncompressed MPO action. Other automatic expectation
references are read from the selected global reference when supplied.
With supplied RDMs alone, use fixed references in `observables` or
`expectation_constraints`.
The candidate's site tags and physical index convention are preserved when
a differently tagged reference supplies its numerical initializer.
When aligning an auxiliary network to the input state, site tags take
precedence over colliding auxiliary tags on the working copy.
Lazy MPO application also renames auxiliary bonds that share a source
physical index name.

Without `local_slack`, both weighted terms are optimized together. With it,
the first stage minimizes local error and the second improves global
agreement under the local-error bound. `refine_patches` selects larger-RDM
refinement instead. A local-only fit skips global refinement when there is
no second objective. `global_weight=0` disables global loss contractions and
fidelity/Hilbert–Schmidt diagnostics. `density_weight=0` selects global-only
fitting when no patch constraints or warm-up are requested.

With a global MPS reference, the default `initial_guess=None` uses direct
compression of the reference to cap $\chi$. The seed then enters the weighted
RDM and global solve. `initial_guess="fit"` selects the FIT initializer,
with `guess-zipup` as its default strategy. `warmup_sweeps=0` is the default.
`initial_guess="previous"` uses the supplied input state instead. Autodiff
and one-site warm-up retain those actual ranks; a cap alone does not expand
a product-state seed. Supplied RDMs without a reference use the input seed.
`local_target_source` and `global_target_source` identify the two inputs in
the returned diagnostics. NumPy, JAX, Torch and CuPy inputs share the fit and
light-cone target evaluation. Native Symmray and fermionic light cones remain
outside these dense evaluators.

The [2D MPS example](../../../examples/density_fit_2d_targets.py) accepts
`--backend numpy`, `--backend torch`, `--backend jax`, or `--backend cupy`.
For CuPy, use `--autodiff-backend jax` or `--autodiff-backend torch` to select
the solver framework.

### One-step contraction cost

Let $N$ be the qubit count, $\chi$ the input and fitted MPS bond cap, $\kappa$
the evolution MPO bond cap, and $\chi'$ the optional global reference cap.
For each RDM patch $A$, let $\ell_A$ be its site count and $w_A$ the length of
its MPS chain interval. Write $Q=N+\sum_A w_A{\color{purple}4^{\ell_A}}$.

| Stage | Arithmetic for a streaming contraction | Peak frontier in elements |
| --- | --- | --- |
| Candidate norm and RDM readout | $O(Q\chi^3)$ | $O(4^{\ell_{\max}}\chi^2)$ |
| Layered MPO target norm and RDMs | $O(Q\chi^2\kappa^2(\chi+\kappa))$ | $O(4^{\ell_{\max}}\chi^2\kappa^2)$ |
| Candidate overlap with the layered MPO action | $O(N\chi^2\kappa(2\chi+\kappa))$ | $O(\chi^2\kappa)$ |
| Candidate overlap with a capped reference | $O(N\chi\chi'(\chi+\chi'))$ | $O(\chi\chi')$ |

The RDM rows describe `rdm_loss="dense"`. The table gives valid contraction
orders for pure MPSs. A chosen
Cotengra tree can have different work and peak storage. The frontiers
describe individual contractions. Peak step memory also includes saved
targets, environments, and solver intermediates. Each saved qubit RDM
uses $4^{\ell_A}$ complex elements.

With `rdm_loss="scalar"`, there is no $4^{\ell_A}$ RDM output. A
sitewise contraction of each trace takes work linear in the chain interval
$w_A$ at fixed virtual ranks and physical dimensions. For two copies with
effective bond dimensions $B_1$ and $B_2$, the frontier between sites has
at most $B_1^2 B_2^2$ elements. For target purity this can be as large as
$(\chi\kappa)^4$. Dense RDMs can therefore be cheaper for short patches
with large virtual bonds. Cotengra searches for a contraction tree for the
actual network and dimensions. Total patch work also depends on how many
supports the selected geometry enumerates.

The Ising light cone prepares exact patch targets independently of $\chi'$.
For equal-width patches of size $\ell$, fixing each of the $4^\ell$ ket/bra
assignments gives a serial path of $O(N\chi^3)$ per assignment and patch.
Cotengra chooses a tree that can reuse intermediate contractions across
those assignments. The final dense patch rotations cost $O(8^\ell)$ per
patch and sit outside the reported tree estimate. The optional global
reference separately incurs replay and overlap work at cap $\chi'$.

The repeated work in a warmed trust-region solve is approximately
${\color{blue}n_{vg}t_{vg}+n_Ht_H}$ for $n_{vg}$ value/gradient calls and
$n_H$ Hessian-vector products. Add target preparation, reference replay,
seeding, warm-up, and diagnostics to get the step time. `n_steps` limits
outer optimizer iterations. For joint DMRG it limits directional sweeps,
with additional work for retries.

Fix the ordered output legs before searching for a contraction path.
For an MPS patch, use all ket legs in the declared site order followed by
the corresponding bra legs. Compare the resulting RDM with a dense partial
trace, including a reversed or nonconsecutive patch. Compare tree FLOPs
and peak live bytes across planners on the same geometry and bond shapes.
Integrated `gates=` uses the fit's planner. Standalone light cones have
their own search defaults. The
[cost analysis and checks](../../development/notes/2026-12-09-density-fit-step-cost.md)
give the derivations, measured iteration counts, and Ising benchmarks.

## Functional JAX fitting

`make_jax_fit(target, p, ...)` reconstructs a fresh `FIT` on every call and
returns fitted Quimb-packed parameter arrays. Its immutable `FunctionalFIT`
wrapper retains topology and native metadata, accepts replacement target and
guess parameters, and works with `jax.jit` and `jax.grad`:

```python
import jax
import jax.numpy as jnp
from pepsy.fitting import make_jax_fit

jax.config.update("jax_enable_x64", True)
fit = make_jax_fit(target, guess, n_iter=2, block_size=2, checkpoint=True)

def loss(params):
    fitted = fit.to_network(fit(params))
    return jnp.real((fitted.H & fitted).contract(all, optimize="greedy"))

value, gradient = jax.jit(jax.value_and_grad(loss))(fit.target_params)
```

Construction snapshots numeric arrays and geometry: reusing or retagging the
caller's networks cannot change an existing wrapper. Replacement parameters
must keep their packed tree, shapes and dtypes. Stored target/guess log10
exponents are accounted for in the full-chain fit, preserving absolute scale.
Reconstruction clears old tensor isometry annotations because changed arrays
need not satisfy the caller's original gauge; topology and native charges
remain intact.

The default `differentiation="unrolled"` differentiates the requested finite
sweeps and the supplied guess. `checkpoint=True` uses `jax.checkpoint` to
recompute intermediates during backward. Prepare the open MPS/MPO guess at
the desired ranks before constructing the wrapper; cutoff is zero, topology
is static, and rank growth is rejected. Native Symmray arrays remain native
on routes supported by the existing FIT kernel.
Dense block splits use `pepsy:projector` to differentiate paired factors
through repeated retained singular values with a resolved truncation gap.
Its derivative contract requires gauge-invariant network losses.
Native splits retain the existing SVD chart limitations.

For a converged dense fit, select `differentiation="implicit"`. It converges
complete `RL` cycles, aligns right-canonical bond gauges, and differentiates
one accepted cycle through a real-coordinate adjoint solve:

$$
{\color{blue}(I-\partial_y F)^T\lambda=\partial_y L},\qquad
{\color{purple}\mathrm{d}L/\mathrm{d}\theta}
=\partial_\theta L+(\partial_\theta F)^T\lambda.
$$

This uses a custom VJP and public JAX GMRES, whose implementation uses
`lax.custom_linear_solve`. `lax.custom_root` requires forward-mode derivatives
of the sweep; the existing QR/SVD custom-VJP path does not provide them.
`fit.residual(target_params, fitted_params)` reports the aligned fixed-point
residual. Failed forward or adjoint convergence raises under JIT too.
`max_iterations`, `tolerance`, `adjoint_maxiter`, and `adjoint_tolerance`
control the two solves. Default tolerances follow array precision: 1e-9 in
float64 and 64 machine epsilons in float32.

Implicit mode treats the guess as a warm start with zero derivative. Its
first-order contract requires positive fixed ranks, resolved rank cuts, and
well-resolved invertible gauge-alignment overlaps. Alignment uses a composed
polar derivative that stays defined at repeated overlap spectra and returns
unitary forward factors. Implicit guesses must use a uniformly real or complex
parameter chart. Native Symmray implicit gauge alignment,
adaptive ranks, higher derivatives, and global-minimum guarantees are outside
this interface. Neither checkpointing nor a few sweeps establishes convergence.

For the imperative class API, `FIT(..., split_method="projector")` reports
the discarded Frobenius norm in split diagnostics so explicit adaptive bond
growth can respond to compression error. Adaptive ranks remain separate from
the fixed-topology functional wrapper.

`compress_jax_fit(tn, max_bond=chi, ...)` adapts the wrapper to Quimb's public
callable compression dispatch, including layered dense PEPS boundaries. It
contracts each target site exactly, preserves its outer legs/tags and stored
scale, and fits a zip-up guess without truncating the target. It supports
`bsz=1` or `2`, zero cutoff, reverse site order, and inplace reconstruction.
Its default `differentiation="auto"` uses checked implicit dense fitting;
native Symmray retains Quimb's finite-sweep FIT. Explicit native implicit
requests raise. `max_iterations` defaults to 100 complete cycles for implicit
or two directional sweeps for unrolled differentiation. NetKet's `dmrg` and
`dmrg2` aliases use this Pepsy-owned adapter.

## Functional Torch fitting

`make_torch_fit(target, p, ...)` provides a fixed-point adjoint for dense
Torch-backed MPS fits. Its eager forward converges a one-site `RL` FIT map;
backward applies one linearized FIT cycle and solves the adjoint with
matrix-free GMRES. A two- or three-site warm-up may open ranks before the
one-site fixed point; the warm-up is initialization and receives zero
gradient. Tensors outside `range_int` remain direct paths to the initial MPS.

```python
import torch
from pepsy.fitting import make_torch_fit

fit = make_torch_fit(
    target, guess, range_int=(1, 4), max_bond=chi,
    warmup_block_size=2, warmup_sweeps=2,
)
fitted = fit.to_network(fit())
loss = torch.real((fitted.H & fitted).contract(all, optimize="greedy"))
loss.backward()
```

The target and guess must use dense Torch arrays. This path supports first-order
target gradients, fixed-rank one-site refinement, and local windows. It works
when called through `torch.compile`, with a graph break around the Python-driven
FIT solve; use `fullgraph=False` (the default). JAX's functional path is traced
through `jax.jit`. Native Symmray storage, higher derivatives, and gradients
through rank changes are unsupported. Failed forward or adjoint residual
checks raise.

`MpsOptimizer(..., fit_differentiation="implicit")` opts Torch-backed
`dmrg`, `dmrg2`, and `dmrg3` replay into this path. DMRG2 uses its two-site
rank-opening warm-up before the implicit one-site fixed point; DMRG3 adds its
two-site transition. Forward work may exceed ordinary fixed-sweep replay.
This option requires `k_2q_batch=1`; ordinary replay remains the default.

## Controls shared by the fitting APIs

| Control or result | Chain `FIT` | `TreeFIT` |
| --- | --- | --- |
| Working state | `fit.p` | `fit.p` |
| Sweep-method return | `None` | The solver (`self`) |
| Active region | Constructor `range_int=(start, stop)`, inclusive | `run_gate(region)` with connected tree nodes |
| Iteration unit | One directional pass | Both inward/outward passes |
| Direction | `R`, `L`, or a sequence such as `RL` | `inward-outward` or `outward-inward` |
| Bond cap and cutoff | `run_gate` / `run_eff`: `max_bond`, `cutoff`; constructor fallback `cutoffs` | Constructor `max_bond`, `cutoffs` |
| Default gate stopping | `rtol="auto"` | `rtol=None` |
| Full-chain/tree default | One-site updates with fixed sweeps | One-node updates with fixed iterations |
| Optional stopping | Explicit `rtol` on `run_eff`; gate default is adaptive | Explicit `rtol` |

These existing contracts are retained. Read `fit.p` consistently in code that
uses both solvers. A matching keyword name does not make chain and tree
iteration counts interchangeable. See [tree FIT](../optimizers/tree_fit.md)
for tree-specific region and diagnostic meanings.

## Fitting a sum of target networks

Pass a non-empty list or tuple to fit the sum without building its combined
MPS/MPO bonds:

```python
from pepsy.fitting import FIT

fit = FIT([T1, T2, T3], p=guess, cutoffs=0.0)
fit.run_eff(n_iter=4, block_size=2, max_bond=chi, cutoff=0.0)
result = fit.p
```

At each update, FIT contracts the fitted bra with each target separately,
omitting the active fitted tensor(s), and adds the resulting effective
tensors. One shared local update/SVD follows. Thus cancellation happens
**before** truncation, and the bond cap applies to the combined result.
The fitted-state norm metric is shared; individual terms are neither
normalized nor separately compressed. For weights or subtraction, pass
`[T1, alpha * T2, -T3]`.

Each term must have the same physical outer indices and dimensions as
`guess`, compatible array backends/native symmetry spaces, and one site tag
per tensor. Terms can have different internal bonds and can be layered
networks with several tensors at each site. Use `retag=True` to infer site
tags where appropriate. Multi-site gate tensors must first be factored into
site-tagged layers, as for ordinary cached FIT. Nested lists are not accepted.

All three entry points accept sums. One-site sweeps retain the guess's
available rank; two-/three-site updates can grow bonds up to `max_bond`.
For a partial `run_gate()` window, set `range_int=(start, stop)` on the
constructor, and ensure the guess is canonical outside that interval
(for example, `guess.canonize(start)`). Sum fitting contracts each term's
actual outside overlaps, including coefficients there. The dense outside
fitted tensors are untouched; native fermionic fitting retains its existing
graded canonical-gauge preparation.

Cached environments are separate for each term and reused across compatible
sweep reversals, including transitions from three-site to two-/one-site
updates. Target tensor selections and their ordering are cached lazily for
each visited block. All terms share one freshly constructed fitted bra per
environment-site update. The cache retains references to target factors;
it does not allocate contracted target blocks. Fitted-state environments are
rebuilt at the start of each run, since the fitted state changes.
Their work/storage grows with the terms' individual
contraction costs, without allocating a direct-sum target bond. Normal fitting
does not compute target-target overlaps. Optional `verbose=True` fidelity
includes every cross term in the target norm. It evaluates only one triangle
of the Hermitian overlap matrix and caches that norm within the run. This
adds quadratic work in the number of terms once per run, with linear overlap
work per verbose sweep; normalized fidelity is undefined for a zero sum.
The diagnostic cache is reset between runs to avoid stale values or autodiff
graphs. Target structure and indices must remain fixed for a FIT instance.
Default ownership protects the supplied targets and guess. `fit.tn` and
`fit.prepared_target` are tuples for sum targets; `copy_target=False` transfers
ownership of each term just as for a single target.

## Choose a sweep method

`FIT.run_gate(finite_check=False)` skips per-sweep active-array finite scans
and scalar non-finite detection by default. These optional diagnostics are
not required for normal optimization. Enabling `finite_check=True` (or a
custom checking callback) emits a warning explaining the extra validation
work and possible accelerator synchronization. `MpsOptimizer` warns once per
replay and suppresses duplicate warnings from its owned FIT calls.
The optional scan is independent of timing and the
terminal scalar norm used for convergence. `MpsOptimizer.run(finite_check=...)`
forwards this policy to its FIT calls, including measurements and shot replay.

`FIT(target, p=guess, ...)` variationally fits an open-boundary MPS or MPO
guess to a target tensor network. There are three sweep entry points:

- `run()` is the simple full-contraction reference.
- `run_eff()` is the cached full-chain solver used by the default
  boundary/sampling path; it defaults to one-site updates and also supports
  opt-in native two- and three-site updates.
- `run_gate()` is the cached active-window solver used by MPS/MPO circuit FIT
  and by `fit_mode="two-site"` boundary contraction over the full interval.

Choose the entry point by the scope of the fit:

| Entry point | Scope | Typical consumer |
| --- | --- | --- |
| `run()` | Full chain, simple reference contractions | Debugging and compatibility checks |
| `run_eff()` | Full chain, cached one-, two-, or three-site environments | Boundary and sampling workflows |
| `run_gate()` | `range_int` only, one-, two-, or three-site updates | MPS/MPO circuit compression |

The distinction is deliberate: `run_eff()` must not replace `run_gate()` for a
local gate target, because refitting sites outside the active interval changes
the circuit-compression algorithm. The FIT implementation follows the same
high-level order in each path: own and validate the target/state, prepare
effective environments, update the requested sites, then record optional
fidelity or timing diagnostics.

Layered targets build tag selections only for sites visited by the solver;
`run_gate` therefore avoids duplicating unused exterior tag metadata. A later
`run_eff` or `run` can populate the remaining selections normally. Setup
classifies dense/native arrays in one pass and rejects layered targets from
the one-tensor-per-site shortcut by tensor count before scanning site tags.
Target index separation and native contraction ordering remain unchanged.
`prepared_target` provides an immutable full structural snapshot when
explicitly accessed; ordinary local fits do not build that snapshot or scan
unused chain boundaries.

Cached one-site sweeps retain the optimized site's QR isometry without
absorbing R into the next tensor, which the next effective update replaces.
This applies to NumPy, Torch, and JAX arrays with unchanged QR bond size,
including one-site refinement after larger-block sweeps. Shape-reducing QR
and native symmetry tensors retain ordinary canonicalization. The completed
sweep's state, canonical center, and norm have the same semantics as before.

Tree-shaped states use the companion `pepsy.fitting.TreeFIT` class. It keeps
the same target/guess ownership model and `run`/`run_eff`/`run_gate` vocabulary,
but caches a directed overlap environment for every tree edge and moves the
canonical centre along tree geodesics. Connected one-, two-, and three-node
local blocks are supported; untouched branch messages survive local updates.
The tree optimizer wrappers select it with `mode="dmrg"`, `"dmrg1"`, `"dmrg2"`,
or `"dmrg3"`.

```python
from pepsy.fitting import TreeFIT

fit = TreeFIT(target_tree, guess_tree, max_bond=chi, cutoffs=1e-12)
fit.run_gate(
    active_span,
    n_iter=4,
    block_size=2,
    adaptive_block_sweeps=2,
    sweep_sequence="RL",
)
updated = fit.p
diagnostics = fit.fit_diagnostics(overlap=True)
```

TreeFIT keeps the target fixed and does not normalize it. After each sweep it
reads one norm from the terminal canonical-centre tensor, just as MPS FIT does;
`local_norm_trace` and `sweep_norm_trace` contain those values, while
`local_norm_stripped_trace` preserves each `(mantissa, exponent)` pair. Its
`local_fidelity` is the clipped squared ratio of retained centre norm to the
target norm, and `local_infidelity` is the matching `1 - local_fidelity` value.
This is a local norm-survival diagnostic, not a directional target overlap.
`fit_diagnostics(overlap=True)` additionally performs the expensive full
target contraction and reports its genuine normalized value as
`target_fidelity`/`target_infidelity` (also available as the MPS-compatible
`fit_overlap_fidelity`/`fit_overlap_infidelity`); it never replaces
`local_fidelity`.
Optimizer-level cumulative compression fidelity remains the canonical
norm-survival ledger, accumulated in log form so large MPO/TreeMPO scale
factors do not overflow or get mistaken for discarded weight. `TreeFIT.run()`
is the FIT-compatible full-tree convenience call and delegates to the cached
`TreeFIT.run_eff()` engine;
`run_gate(region, ...)` remains the active-span entry point used by the
optimizers. TreeFIT accepts fused targets and correctly tagged layered targets.
Every target tensor must belong to exactly one structural node group; local
layer bonds stay within a group, while one or more bonds between groups must
follow the fitted tree edges. Ambiguous or untagged layer tensors are
rejected. The separate operator-state two-layer target can still use the
path-only `TreePeps` `sdc`/`src`/`zipup` compressor.

The tree optimizers construct their DMRG/DMRG-alias targets in this layered
form: the state and operator tree bonds remain separate, with only the
operator input and output physical legs joined. Fused targets remain accepted
for callers that already have one, and the direct path compressor retains its
own two-layer route.

`adaptive_block_sweeps=2` gives the same warm-up/refinement schedule as the
MPS FIT engine: two- or three-node updates for the warm-up, followed by
one-node sweeps. `adaptive_until_rank=True` keeps the larger block until the
active physical rank ceilings are reached. Tree optimizer `dmrg1` and `dmrg2`
use two-node warm-up blocks, while `dmrg3` uses three-node blocks; each named
mode then refines with one-node updates.

`retag=True` aligns structural node tags on the copied target with the fitted
tree while preserving tensor order and physical/site tags. Layered targets use
the same structural tags to assign every layer tensor to its node group.
`copy_target=False`
is available when an optimizer has created a disposable target and can transfer
ownership safely.

For circuit compression, set `range_int=(xmin, xmax)` and use:

```python
from pepsy.fitting import FIT

fit = FIT(
    target,
    p=current,
    range_int=(xmin, xmax),
    cutoffs=1e-12,
    environment_strategy="auto",
    # Keep the safe default for caller-owned targets. MpsOptimizer transfers
    # its fresh disposable target with copy_target=False.
    copy_target=True,
)
fit.run_gate(
    n_iter=4,
    block_size=2,
    sweep_sequence="RL",
    max_bond=chi,
    cutoff=1e-12,
    cutoff_mode="rsum2",
    single_pair_fast_path=True,
    collect_split_diagnostics=False,
)
compressed = fit.p
```

`block_size=2` is recommended for the usual DMRG compression. Each update
forms the two-site wavefunction with two outer virtual legs and both physical
groups, then calls Quimb `Tensor.split` across the middle bond. This permits
active rank growth and dispatches natively for dense NumPy/Torch/CuPy and
Symmray U1/U1xU1 fermionic arrays. `block_size=3` forms a three-site
wavefunction and performs two direction-aware native SVD splits, while
`block_size=1` retains the fixed-rank compatibility update. Three-site FIT is
useful when a larger local window is worth the extra SVD cost; it is not a
dense `from_dense` conversion.

For two- or three-site FIT on an active window spanning at least three sites,
`final_one_site_sweeps=1` adds a fixed-rank one-site polish pass after the
block sweeps. The pass reuses the canonical window and never touches sites
outside `range_int`; it is skipped for a two-site window. This is an explicit
direct-`FIT.run_gate` control. `MpsOptimizer` uses its separate adaptive
`fit_adaptive_sweeps`/rank-ceiling schedule and does not add this legacy polish
pass automatically.

Direct `FIT.run_gate()` defaults to `n_iter=8`, `block_size=2`,
`sweep_sequence="RL"`, `adaptive_block_sweeps=2`, `min_iter=2`,
`rtol="auto"`, and `patience=2`. Automatic tolerance is `1e-3` for 16-bit,
`1e-5` for float32/complex64, and `1e-9` for higher precision.
Split diagnostics default to `False`; callers that need them must enable
`collect_split_diagnostics=True`. `rtol=None` requests fixed sweeps.
Standalone FIT resolves `rtol="auto"` to a numeric tolerance for both unitary
and non-unitary targets. MpsOptimizer also retains automatic tolerance
during non-unitary replay.
With `block_size=3`, `two_site_transition_sweeps=1` inserts one two-site sweep
after the three-site phase, before one-site refinement. Set it to zero for
the previous direct handoff. The transition consumes the same `n_iter` budget.
The legacy `three_site_sweeps` control applies when `adaptive_block_sweeps=None`.
With
`adaptive_until_rank=True`, the block phase continues until all active bonds
reach their physical ceilings; rank stagnation is deliberately not an early
exit. Remaining requested sweeps use one-site FIT. One-site refinement
preserves the bond dimensions opened by the larger block and is cheaper than
repeating the larger SVD block.

The MPS optimizer's `dmrg` mode uses only one-site refinement from the
initialized guess and rejects larger `fit_block_size` values. The removed
`dmrg1` spelling raises a migration error. `dmrg2`
and `dmrg3` use exactly the configured two- or three-site block warm-up (two
sweeps by default); `dmrg3` adds one two-site transition sweep. Both then
refine with one-site FIT. The direct FIT
diagnostics `adaptive_sweeps_run` and `one_site_sweeps_run` count both
scheduled block sweeps and any explicit `final_one_site_sweeps` polish passes.
`adaptive_sweeps_run` includes the two-site transition: a completed default
DMRG3 warm-up therefore contributes three block sweeps in total. Timing
records expose each sweep's individual block size when timing is enabled.

For tolerance-controlled `run_gate`, `patience` counts same-phase retained-norm
samples, not norm differences. Thus `patience=2` needs two comparable
one-site samples and stops after their first stable relative change, subject
to `min_iter`. A phase change from block growth to one-site refinement resets
the convergence window. Each completed sweep reduces only its terminal
canonical-center norm; intermediate update norms are superseded by later
updates and are not computed. Consequently `local_norm_trace` contains exactly
one backend scalar per completed sweep, and `sweep_norm_trace` contains the
host values actually used by tolerance stopping.

`finite_check=True` reduces every dense tensor or native Symmray block in the
active interval to backend finite-status scalars. Those flags and the optional
rtol norm are transferred as one compact vector per sweep. A callable keeps the
general user-defined state-check behavior. Reusing one `FIT` instance clears
per-run norm/fidelity traces and split diagnostics before the next invocation;
`run`, `run_eff`, and `run_gate` all require a positive integer `n_iter`.
With finite scans disabled, tolerance stopping transfers just the terminal
norm scalar without allocating a stacked diagnostic vector. It retains the
same convergence calculations, but non-finite scalar detection is also
disabled by default. `finite_check=True` enables both tensor and scalar
checks; reads required for convergence are not deferred during warm-up.

Ordinary dense arrays and native bosonic or fermionic Symmray arrays reuse the
compatible partial overlap environments produced by the preceding
opposite-direction sweep. Fermionic FIT keeps the working state conjugated
across the complete sweep sequence, so the reused environments retain one
dual-leg convention.
A block sweep retains only the boundaries needed by another reversed sweep of
the same size. If the next reversed sweep changes to one-site refinement, FIT
extends that cache through exactly one terminal tensor after a two-site sweep,
or two terminal tensors after a three-site sweep. Both 2-to-1 and 3-to-1
transitions therefore avoid a complete fixed-side rebuild without constructing
unused terminal environments during block warm-up. The 3-to-2 transition
extends through exactly one terminal tensor and reuses the resulting cache.
Fresh sweeps construct only
the fixed boundaries that their active block can query. Explicitly generic or
mixed-backend bosonic Symmray fits retain the conservative rebuild policy;
automatic/native Symmray fits use the audited zero-copy cache.

The same native block updates are available for the full-chain path:

```python
fit.run_eff(
    n_iter=4,
    block_size=3,
    sweep_sequence="RL",
    max_bond=chi,
    cutoff=1e-12,
)
```

`run_eff(block_size=1)` remains the default compatibility path. All block
sizes honor the requested sweep sequence, which defaults to `RL` (left to
right, then right to left). Dense and native bosonic one-site sweeps reuse the
same opposite-direction environment cache as the block paths; conservative
mixed-backend and fermionic fixed-sweep compatibility routes retain their
audited rebuild behavior. The block-2 and block-3 variants visit the complete
chain, reuse cached environments, and grow only bonds reached by their native
SVD splits. To use DMRG-style block growth
followed by cheaper one-site refinement, set `adaptive_block_sweeps=2` (or
another positive count):

```python
fit.run_eff(
    n_iter=6,
    block_size=2,
    adaptive_block_sweeps=2,
    sweep_sequence="RL",
    max_bond=chi,
    cutoff=1e-12,
)
```

The first two sweeps use two-site SVD growth and the remaining sweeps use
one-site FIT. `block_size=3` behaves the same way with three-site updates.
The block-to-one-site transition extends only the terminal cached boundaries
needed by the reversed one-site sweep. Optional `rtol`, `min_iter`, and
`patience` controls use the terminal retained-center norm; `rtol=None` keeps
fixed-sweep behavior and adds no diagnostic transfer. When `rtol` is enabled,
`run_eff` requires at least two completed sweeps and defaults `min_iter` to 2,
so the first stopping comparison is always between two retained norms.
Detailed per-site timing remains a `run_gate(timing=True)` feature.

For an interval containing exactly one neighboring pair,
`single_pair_fast_path=True` marks structural convergence after one update:
the effective tensor and its SVD solve the entire active problem, so another
sweep only rebuilds the same environments. That terminal update constructs no
active-window environments; native fermionic outside-window environments stay
intact. The default is `False` on direct
`FIT.run_gate` calls and in `MpsOptimizer`, preserving fixed-sweep
compatibility. With a two-site FIT block selected, set it to `True` to make
DMRG windows of two sites perform one two-site update and advance to the next gate
without one-site refinement; `n_iter` and tolerance controls cannot add a
second sweep while the fast path is enabled. `collect_split_diagnostics=False`
omits per-SVD truncation dictionaries when only the fitted state and retained
norm are needed. Named `dmrg2` also requires an explicit fast-path request;
its default respects the sweep budget and convergence controls.

`sweep_sequence` uses Quimb direction names: `"R"` is left-to-right, `"L"` is
right-to-left, and `"RL"` alternates. Native fermionic `run_gate` executes the
requested sequence exactly and records the conjugated fitting convention in
`info["fermionic_sweep_sequence"]`. It canonicalizes once around the first
sweep center, contracts the real outside overlap environments rather than
substituting graded boundary identities, applies Symmray's dual-leg phase
correction before each local writeback, and resolves odd dummy-mode global
phases afterward. The physical ket is restored on both success and failure.
The same convention supports one-, two-, and three-site native `run_eff`
sweeps.

FIT never replaces its live `p` with a target copy. If dense MPS gate replay
needs rank growth, the caller can prepare a disposable copy of the current MPS
with small random entries on the active bonds below their attainable rank and
pass that copy as `p`. FIT then uses that state as its ordinary variational
initialization while the target remains the exact variational objective.
Native Symmray fits retain their graded local SVD/auto-swap sector rules and
should use native sector growth rather than dense random padding.

`environment_strategy="auto"` selects
`"mps-direct"` for an ordinary dense one-tensor-per-site target,
`"symmray-native"` when all target and fitted tensors are Symmray-backed, and
otherwise uses the general `"generic"` route. Non-fermionic Symmray inputs
use the native blockwise chain product; fermionic Symmray inputs stay on the
resolved native strategy but use Quimb's graph-planned direct tensor
contraction so contraction order, dummy modes, and graded phases remain
authoritative. It dispatches directly on the Symmray arrays and does not build
a temporary TensorNetwork. Neither route densifies the tensor arrays. The
explicit settings are mainly useful for profiling and regression comparison.
For a layered target, FIT resolves each active-window boundary bond by
inspecting tensors on the two neighboring site tags and caches the resulting
index name. It does not rescan the complete target index map during local
environment updates; no tensor data or backend array is copied by this cache.

`cutoff="auto"` chooses `1e-3` for 16-bit data, `1e-6` for 32-bit/complex64
data, and `1e-12` for 64-bit data. Numeric cutoffs retain their explicit
behavior.

When consecutive sweeps reverse direction, `run_gate()` reuses the canonical
form produced by the preceding block update instead of repeating the boundary
canonicalization pass. The first sweep and consecutive same-direction sweeps
still prepare their required gauge explicitly.

With `timing=True`, `get_timing()` returns completed and failed partial sweep
records, including a `timing_schema` version, direction, block size, active
window size, update count, environment strategy, block/site times, and
convergence status. Timing schema 3 adds sweep-level
`canonicalization_seconds`, `sweep_preparation_canonicalization_seconds`,
`fixed_environment_seconds`, `moving_canonicalization_seconds`,
`moving_environment_seconds`, and `sweep_overhead_seconds`. Every update also
reports `effective_seconds`, `svd_seconds`, `writeback_seconds`,
`canonicalization_seconds`, and `moving_environment_seconds`; the legacy
`environment_seconds` remains the complete post-writeback phase, and one-site
updates report `svd_seconds=0.0`. The sweep record aggregates each stage as
well as `elapsed_seconds`, making one-, two-, and three-site runs directly
comparable in benchmark output. Block records break out effective contraction,
SVD, writeback/terminal-norm, canonicalization, and moving-environment time. These
fields intentionally include named subtotals and compatibility overlaps:
`canonicalization_seconds` equals preparation plus moving canonicalization,
and `environment_seconds` includes moving canonicalization as well as the
moving environment. Do not sum every reported field. The non-overlapping
partition uses preparation canonicalization, fixed environments, effective
contraction, SVD, writeback, moving canonicalization, moving environments,
and sweep overhead once each.

Timing is independent of `collect_split_diagnostics`: clock recording does not
turn on native SVD truncation metadata. Add
`timing_sync_device=True` for device-complete Torch CUDA, CuPy, or JAX timing;
the backend is detected once, CPU data becomes a no-op, and JAX waits on the
new effective/split/writeback results associated with each timing boundary.
Normal runs never pay for clocks, timing records, or synchronization barriers.
FIT also exposes
`final_center_site`, `final_norm`, `final_direction`, and
`convergence_reason`, allowing an optimizer to reuse the known canonical
center without a redundant sweep.

Detailed per-site timing belongs to `run_gate()`. `run()` uses fixed sweeps;
`run_eff()` defaults to fixed sweeps and supports explicit `rtol` stopping
and block warm-up controls as described above. Gate-window options do not
change either full-chain solver implicitly. Boundary integrations can collect
coarse elapsed time and report the actual stopping policy and iterations.
