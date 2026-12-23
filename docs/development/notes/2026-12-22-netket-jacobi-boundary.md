# Configuration-dependent PEPS tVMC on 98 spins

**One sampled midpoint step took 202.01 s on a repeat** on an RTX A5000.
Local energies took 132.23 s, or 65.5% of the step. The earlier 19.5×
speedup measured only a forward batch of 32 amplitudes.

## Numerical setup

The open 10×10 grid has 98 active spins and 176 bonds. The inactive sites
at (0, 9) and (9, 0) have fixed physical indices, unit virtual bonds and
no variational parameters. Starting from the zero-offset wall after two
gate steps, NetKet advanced $t=0.10$ to $0.15$ with midpoint stages at
0.10 and 0.125. The Hamiltonian has an Ising interaction and transverse field

$$
H = -{\color{blue}\sum_{\langle ij\rangle} Z_i Z_j}
    +{\color{purple}\sum_i X_i}.
$$

Each stage uses 64 fresh chains, 4 discarded draws per chain, 2 proposals
per draw and 16 retained draws per chain. The seed is 20261222, with
sampler seed 20261223. Independent whole-wall proposals use single-flip
probabilities recomputed at each stage and the Hastings correction. The
reported acceptance includes proposals that leave a configuration unchanged.

The [dense JAX method](../../api/vmc.md#configuration-dependent-density-matrix-compression)
uses complex128, $D=4$, $\chi=16$ and zero cutoff. Real and imaginary parts
of the 36,544 complex entries are separate variational coordinates. A
centered sample-space solve uses Cholesky with shift $10^{-4}$.

The benchmark adapts Pepsy's NetKet sample-space driver to the 98 active
sites. Sampling and derivatives call the Pepsy amplitude factory. Local
energies use the same two half-boundary kernels, recomputing affected
halves for all 98 flips. The benchmark groups identical projected halves
at fixed parameters and restores all sample multiplicities. Its grouping
and timing code is specific to this benchmark. Ordinary
`build_ising_vmc` uses the NetKet local estimator.

## Complete step timings

Times use device synchronization. Metric construction includes compilation
and Jacobian finiteness checks. Other time includes stage setup, checks,
statistics, integrator work and checkpoint writes.

| Seconds | First step | Repeat stage 1 | Repeat stage 2 | Repeat step |
|---|---:|---:|---:|---:|
| Sampling | 35.21 | 19.28 | 15.43 | 34.70 |
| Local energy | 132.43 | 66.67 | 65.56 | 132.23 |
| Log derivatives | 25.20 | 14.05 | 10.67 | 24.71 |
| Metric construction | 30.66 | 1.43 | 1.41 | 2.84 |
| Cholesky solve and velocity | 2.17 | 1.08 | 0.87 | 1.95 |
| Other | 6.06 | | | 5.57 |
| **Driver total** | **231.72** | | | **202.01** |
| Setup outside driver | 2.76 | | | 2.52 |

The second process reused the JAX compilation cache and included the
NetKet sample-axis fix for the initial column of the final contraction.
Some startup work can still occur inside either process. Both runs used
the same seeds. All draws, stage velocities and final parameters agreed
elementwise. The total time from setup through the step was 234.49 s
and 204.53 s respectively. This is a repeat of the same interval.

| Stage quantity | Stage 1 | Stage 2 |
|---|---:|---:|
| Distinct configurations of 1,024 | 605 | 637 |
| Distinct projected halves including flips | 20,971 | 21,182 |
| Acceptance | 97.34% | 97.07% |
| Real energy per site | −1.74210 ± 0.00075 | −1.74190 ± 0.00061 |
| Sample Gram dimension | 1,210 | 1,274 |
| Relative regularized residual | 4.32e−14 | 3.70e−14 |

The uncertainties use the standard error of 64 chain means. These are
stage estimates. No endpoint readout is included. Peak JAX usage was
6.49 GiB on the first run and 6.51 GiB on the repeat. Independent Quimb
contractions on the first sampled configuration
of each stage gave relative errors of 4.77e−11 and 5.84e−11 for the 98
flip ratios. The complex local-energy difference per spin was below
5.1e−12 in both checks. Agreement is measured at the same finite bond cap.
No conclusion about trajectory convergence follows from one step.

## Implementation and upstream check

The benchmark used Python 3.12, NetKet 3.22.4, JAX and jaxlib 0.11.2,
Quimb 1.15.0, Autoray 0.8.4 and Cotengra 0.8.5.dev2. The measured JAX and
Autoray versions fall outside the project's declared bounds. Dependencies
and installed packages were left unchanged.

- **Adopt** the existing Quimb packing and bond-index APIs. The layout
  reads tensor labels and handles permutations and unit bonds. See the
  [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html).
- **Prototype** the selected subspace derivative and explicit GPU Jacobi
  dispatch. The installed [JAX Hermitian solver](https://docs.jax.dev/en/latest/_autosummary/jax.lax.linalg.eigh.html)
  exposes an implementation selector. On this installation the default
  batched solver failed a relative residual threshold of $10^{-8}$ on
  98 of 384 complex 64×64 test matrices. Explicit Jacobi passed all 384.
  Keep the method opt-in and require explicit GPU solver support.
- **Defer** changes to global [Autoray](https://github.com/jcmgray/autoray)
  registration and [Cotengra](https://cotengra.readthedocs.io/en/latest/)
  contraction planning. The [Cotengra changelog](https://cotengra.readthedocs.io/en/latest/changelog.html)
  does not change the fixed-shape row algorithm used here.
- **Defer** native symmetric and fermionic support. The dense tensor
  padding and physical selection would need explicit sector and parity
  handling. See [Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
  and [Symmray source](https://github.com/jcmgray/symmray).
