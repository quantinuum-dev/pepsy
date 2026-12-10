# 2026-12-10 DensityFit TDVP

- Scope — Joint MPS tensor velocities with explicit and autodiff patch-rate maps
- Branch and baseline — `develop` at `d1a7a2b`
- Commit status — Working-tree changes

`DensityFit.tdvp_step` takes a Hamiltonian MPO. Each midpoint stage projects
onto the orthonormal fixed-rank tangent coordinates and applies a global CG
correction initialized at ordinary TDVP. A mixed canonical block MPS encodes
the tangent ket. Rounding the ambient midpoint update restores the input bond
profile. [API and diagnostics](../docs/api/fitting/local.md#joint-tdvp-with-patch-rdm-rates)

The contraction backend uses exact mixed layers and applies the transpose with
local patch operators. The autodiff backend linearizes the normalized patch
readout in real coordinates. The patch target and gauge stay fixed during each
CG solve.

Five focused regressions passed. They cover both derivative backends against
an independent complex dense midpoint calculation, nonconsecutive and
reversed patches, second-order convergence at full rank, ordinary TDVP,
bond caps, and input preservation. Separate probes passed on Torch CPU and
CuPy CUDA, including CUDA autodiff via JAX DLPack.

The combined DensityFit, TDVP, public API, and package-layout selection
passed 182 tests with three CUDA/JAX cases skipped under the CPU JAX
profile. The final TDVP, public API, and package-layout selection passed
60 tests after the patch readout memory cleanup. Ruff and `git diff --check`
passed.

The saved 4×4 MPS at bond dimension 8 completed a contraction step with 96
three-site patches, density weight 4, and time step 0.025. The first-stage
joint cost fell from 0.12974156 to 0.12906585 in 13 CG iterations. Both stages
took 22.5 seconds together on the CPU contraction run. A cold JAX CUDA
autodiff run took 230.6 seconds and matched both stage losses to about
\(1.4\times 10^{-12}\). Installed probes used Quimb 1.15.0,
Autoray 0.8.4, Cotengra 0.8.5.dev2, JAX 0.11.2, and SciPy 1.17.1.

## Follow-up audit

On the same saved state, the first-stage quadratic CG solve used 14
nonzero system applications including residual verification and reached
a relative residual of \(8.64\times10^{-9}\). L-BFGS-B used 47
applications and stopped at \(1.15\times10^{-8}\). A stochastic Jacobi
estimate used 21 applications including its four probes.
Using `cg_rtol=1e-5` took nine CG iterations instead of thirteen on this
single stage. The objective differed by \(2.3\times10^{-15}\) and the
tangent velocity by \(4.1\times10^{-8}\) in Euclidean norm.

An audit reproduced gauge-dependent steps for equivalent zero-padded
product MPSs. The tangent construction now checks numerical Schmidt
rank on each stored bond using the mixed canonical overlaps. A product
MPS with its true rank-one bonds remains supported. A nonunitary
full-rank gauge transformation changed the evolved ket by less than
\(5\times10^{-16}\) in a four-site probe.

The post-audit TDVP, public API, and package-layout selection passed 61
tests. Ruff and `git diff --check` passed. CUDA CuPy outputs matched
between explicit contractions and JAX autodiff. The saved 4×4 MPS still
converged in 13 iterations at both midpoint stages, with all 15 bond ranks
preserved.

## 4×4 trajectories against direct gates

The periodic Ising test started every arm at the same archived direct-gate
checkpoint, step 4 at $t|J|=1$. It followed four outputs to $t|J|=2$ with
$\chi=8$, 96 connected three-site patches, and ket and RDM weights $(1,4)$.
The checkpoint reproduction matched the four archived collective spin
observables. An independently assembled sparse Hamiltonian checked the
Pepsy MPO action on this seed to $1.02\times10^{-15}$ relative error.

Exact Strang and exact continuous evolution start from that same seed.
Their first-output infidelity is 0.2476 at the outer step $\Delta t|J|=0.25$.
The matched Strang TDVP arm applies the two exact on-site half rotations
and uses `tdvp_step` for the full Ising interaction between them.
The continuous TDVP arm evolves the full Hamiltonian MPO. Its comparison
includes direct replay with 16 smaller Strang gate steps per output.
The exact 16-substep circuit ends within $7.58\times10^{-6}$ infidelity
of continuous evolution over this window.
The finite-step gate fit uses an exact circuit-evolved target from its
current state and starts each L-BFGS-B fit with the direct replay at
$\chi=8$. The gate fit reached its 400-iteration budget at each output.

The unmodified contraction implementation covered all four outputs at
$\delta t|J|=0.125$. The continuous first-output patch error fell from
0.06041 at that step to 0.004453 at $0.0625$. Finer trajectory runs used an
exact 16-qubit patch Jacobian and transpose in the benchmark process only.
Each run checked its two operators against production contractions at the
first stage. The remaining code, including CG, both midpoint stages, and
the bond-rank retraction, was the package implementation. The dense
benchmark is specific to this system size. The native and dense-readout
first-output runs at $\delta t|J|=0.03125$ agreed to $2.0\times10^{-15}$
across both references' error metrics, the four spin observables, and
energy per site. The native run took 137 seconds on CPU for that output.

The focused TDVP, DensityFit targets, public API, and package layout
selection passed 132 tests. Three CUDA/JAX cases were skipped under the
CPU JAX profile. Ruff for the affected files and `git diff --check`
passed. The audit used the existing TDVP implementation.

Final errors at $t|J|=2$. The patch measure is the mean squared
Frobenius distance over the 96 three-site RDMs. The fine gate and
TDVP runs use $\delta t|J|=0.015625$.

| Exact reference | Method | Patch error | Infidelity |
| --- | --- | ---: | ---: |
| Strang | Direct gates | 0.05395 | 0.4373 |
| Strang | Finite-step gate DensityFit | 0.01034 | 0.3544 |
| Strang | Ordinary TDVP on the ZZ segment | 0.02504 | 0.4394 |
| Strang | RDM-weighted TDVP on the ZZ segment | 0.01804 | 0.4377 |
| Continuous | Fine direct gates | 0.02685 | 0.4520 |
| Continuous | Ordinary TDVP | 0.02557 | 0.4752 |
| Continuous | RDM-weighted TDVP | 0.02118 | 0.4776 |

At $\delta t|J|=0.03125$, the weighted patch errors were 0.01933
for Strang and 0.02104 for continuous evolution. The continuous
infidelity changed from 0.5264 to 0.4776 on halving that step.
The weighted Strang arm's final collective-observable MAE was 0.04159
versus 0.04373 for gate DensityFit. These are four-output measurements
from a warmed seed.

[Local benchmark runner](../../pepsy_examples/DMT/store/tdvp_gate_audit.eIb8JN/benchmark.py) ·
[All rows](../../pepsy_examples/DMT/store/tdvp_gate_audit.eIb8JN/comparison.csv) ·
[RDM error plot](../../pepsy_examples/DMT/store/tdvp_gate_audit.eIb8JN/comparison.png)

### Saved joint site velocities

One production contraction step from the same seed used
$\delta t|J|=0.015625$, $(w_{\rm ket},\lambda)=(1,4)$, and
`cg_rtol=1e-8`. Each midpoint stage solved 1,406 real coordinates jointly
in 13 CG iterations. The relative residuals were $3.45\times10^{-9}$
and $3.30\times10^{-9}$. The mean squared patch-rate error fell from
0.043926 to 0.034162 at the initial stage and from 0.042357 to 0.032919
at the midpoint. Independent dense Schrödinger rates reproduced the
reported losses.

The archive contains all 16 weighted and ordinary tangent tensors for
each stage, along with the canonical cores, gauge bases, and exact and
predicted patch rates. Three sites have zero independent coordinates
in this gauge. The other 13 site tangent tensors changed when the RDM
term was included.

[Tensor archive](../../pepsy_examples/DMT/store/tdvp_gate_audit.eIb8JN/joint_b_solve/tangent_tensors.npz) ·
[Per-site CSV](../../pepsy_examples/DMT/store/tdvp_gate_audit.eIb8JN/joint_b_solve/site_velocities.csv)

### Joint correction to the finite-step target

A benchmark prototype predicts each Strang endpoint with direct gate replay
or ordinary midpoint TDVP on the $ZZ$ layer. It then fits the endpoint MPS
to the exact circuit action on that arm's incoming MPS. Every correction
solves all tangent coordinates together with damped Gauss–Newton and
conjugate gradient. Retraction restores the same bond ranks, and a line
search checks the actual infidelity plus four times the patch error.

For target ket $t$, let $P_t=I-|t\rangle\langle t|$ and let $r_\rho$
stack the patch RDM residuals with the same weights as $K$. In real tangent
coordinates, the correction solves

$$
\left(J^{\mathsf T}P_tJ+4K^{\mathsf T}K+0.05 I\right)\delta u
=-J^{\mathsf T}P_t\phi-4K^{\mathsf T}r_\rho .
$$

The prototype checked the objective gradient by finite differences. A native
contraction run and the dense Jacobian run agreed on the first correction
to about $10^{-15}$ in the objective. The trajectories use exact dense gate
targets on 16 qubits. They provide an accuracy comparison at this size.

| Predictor and corrections per output | Final patch error | Final infidelity |
| --- | ---: | ---: |
| Direct gates + 1 | 0.01310 | 0.3571 |
| Direct gates + 4 | 0.01106 | 0.3508 |
| Direct gates + 8 | 0.01067 | 0.3512 |
| Ordinary TDVP + 4 | 0.01075 | 0.3479 |
| Gate DensityFit | 0.01034 | 0.3544 |

All rows use the exact Strang trajectory and the original $\chi=8$ cap.
The gate DensityFit baseline used 400 L-BFGS-B iterations at each output.
With four joint corrections from direct gates, raising the inner CG
tolerance from $10^{-5}$ to $10^{-2}$ moved the final patch error by
$3.0\times10^{-6}$. The single-correction native CPU probe took five CG
iterations at the looser tolerance and nine at the tighter tolerance.

In the matched Strang TDVP trajectory at $\delta t|J|=0.03125$, raising the
RDM weight from 4 to 16 reduced the final patch error from 0.01933 to
0.01324 and increased total CG iterations from 570 to 903. At weight 4,
loosening CG to $10^{-2}$ reduced the count from 570 to 290. Final patch
error changed by $4.2\times10^{-6}$ and infidelity by $5.4\times10^{-5}$.

[Endpoint benchmark runner](../../pepsy_examples/DMT/store/tdvp_gate_audit.eIb8JN/endpoint_probe.py) ·
[Trajectory comparison CSV](../../pepsy_examples/DMT/store/tdvp_gate_audit.eIb8JN/endpoint_comparison.csv)
