# 2026-12-10 — Shared RDM contractions in DensityFit

- Scope — Reuse partial left and right RDM contractions by default in full-chain MPS fits.
- Baseline — `develop` at `81001ba`.

[DensityFit](../src/pepsy/fitting/density.py) defaults to the shared
candidate readout used by the one-site DMRG solver. The layered target
reader and weighted loss retain their existing definitions. Use
`reuse_rdm_environments=False` for independent patch contractions.
New 5×5 runs use the shared readout and record it in the output settings.
Resumes and the pre-existing GPU sweep retain their saved readout.

The [focused regressions](../tests/test_density_fit_targets.py) passed for
weighted JAX fits and fresh target data on JAX and Torch. A separate layered
evolution-MPO probe matched the final state and preserved its input. The
runner resumed a copied legacy checkpoint and rejected a change in its readout.
The earlier opt-in version passed the DensityFit, target, public API and
package layout selection with 181 passed and three skipped. The
default-path regression compares the fitted MPS and loss with independent
contractions.

The 5×5 CPU smoke completed one Strang block at $\chi=16$ with
475 four-site patches and three L-BFGS-B iterations in 165 s, including
compilation. The initial loss matched the archived baseline within
$8\times10^{-17}$ and fell from $4.8267\times10^{-5}$ to $4.1425\times10^{-5}$.
The output preserved unit norm and bond cap. Fresh defaults, legacy
resumes, and the independent-readout flag were checked on copied settings.

The [compile study](../docs/development/notes/2026-12-09-density-fit-step-cost.md#shared-patch-contractions-on-the-55-ising-quench)
records the earlier CPU graph reduction and GPU baseline. CUDA timings for
the shared readout remain unmeasured.
