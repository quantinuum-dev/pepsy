# DensityFit BCH energy targets

Baseline `develop` at `5ffce5e`. Work is in the Pepsy and Pepsy Examples
working trees.

- `pepsy.interop.bch_hamiltonian_mpo` compiles Gaugy's ordered Pauli BCH
  coefficients into a Hermitian Quimb MPO. The default includes degrees
  one through three of the logarithm.
- `DensityFit.observables` accepts a fixed scalar as the optional third
  tuple entry. The penalty participates in autodiff and one-site DMRG fits
  of pure MPSs and density MPOs. Observable sweeps reuse left and right
  environments and evaluate the complete loss before accepting each pass.
- The periodic 4×4 quench runner in Pepsy Examples builds the per-site
  energy MPO from signed gate angles and measures the initial reference
  before the trajectory. The paper notebook reads the drift from its CSVs.

Validation covers dense logarithms with symmetric and asymmetric factor
orders, all periodic 4×4 coefficients of Eq. (S17), and fixed complex
expectations on both state representations. The fitting, interop, and API
selection passed 178 tests. Torch CUDA and CuPy CUDA checks covered native
sweeps and Torch-backed L-BFGS-B fits on both representations. JAX CUDA
also passed a joint gate-based DMRG check. Ruff and whitespace checks passed.

Two steps of the periodic 4×4 quench ran on JAX CUDA using MPS bond cap 4,
all 280 connected four-site RDMs, and global/RDM weights 1 and 16. With
eight L-BFGS-B iterations per step, BCH energy weight 100 changed the
per-site drifts from −0.07151 and +0.00126 to −0.00490 and +0.00435.
Both fits used the same reference and the BCH MPO had maximum bond 76.
The RDM errors increased with the energy penalty on this fixture.
The paper notebook executed in a temporary copy and the energy drift plot
was checked against both runs.

## MPO rank selection follow-up

The adapter now uses a one-time canonical SVD on the exact Pauli term paths
with the dtype-aware relative cutoff. With cutoff $10^{-12}$, the periodic
folded-chain builds reduced maximum bonds from 76 to 27 on 4×4, 110 to 42 on
6×6, and 142 to 54 on 8×8. Each bond matched the rank of the corresponding
Pauli coefficient matrix. Relative Frobenius errors were $1.1\times10^{-14}$,
$1.6\times10^{-14}$, and $3.2\times10^{-14}$, respectively.

The `ham_tn` routes rejected the three-site terms. Direct shared automaton
construction reached the same compact ranks but changed the 4×4 operator
by about 36% in relative Frobenius norm. Shared `MPOBasis` assembly also
failed the operator check on this input. With dedicated term paths,
delinearization preserved the operator and reached the same ranks. SVD was
faster on 6×6 and 8×8 in the single-threaded assembly comparison.

The two-step 4×4 JAX CUDA repeat with bond 27 reproduced both per-site BCH
energy drifts within $5\times10^{-15}$ of the run with bond 76. The quench
settings record the cutoff, initial and final MPO bonds, and the measured
relative Frobenius error.

The API guides record the construction comparison and energy normalization.
The DensityFit skill points to those guides for BCH construction and
validation. The skill, catalog, and local link checks passed, and the
documented example ran for two gate steps.

[DensityFit API](../docs/api/fitting/local.md#densityfit-for-pure-mps-and-density-mpos)
[Gaugy interop](../docs/api/interop.md#gaugy-bch-hamiltonians)
[DensityFit skill](../.github/skills/dmt-optimizer/SKILL.md#bch-energy-mpos-and-observable-penalties)
