# Accuracy of capped DensityFit targets

A bond cap of $4\chi$ gave small target RDM errors on the sampled 4×4
quench. On the 5×5 quench its RDM error approached the fitted-state error
on the same step. The test evolves each saved incoming MPS for one complete
Strang block and uses the same incoming MPS for both replay caps. This
isolates target construction from errors accumulated by the trajectory.

## Exact one-step comparisons

The periodic Ising runs use $\Delta t|J|=0.25$. The 4×4 run uses the
bond-16 `block-400` checkpoints from the gate granularity study and the
96 connected three-site patches. For incoming $t|J|=1,1.25,1.5,1.75$,
$4\chi$ replay gave exact ket infidelities of 0.00535–0.00710 and mean
squared RDM errors of $1.24\times10^{-5}$–$2.42\times10^{-5}$ across
direct and DMRG replay. The latter was at most 2.4% of the saved
fit's error on the same step. At $8\chi$, mean squared RDM errors
were $7.35\times10^{-8}$–$1.20\times10^{-7}$.

The 5×5 inputs come from the bond-16 and bond-32 four-site DensityFit
sweeps in `pepsy_examples/DMT/store/densityfit_5x5_sweep.odb6y1`.
The exact ket comes from applying the two onsite X layers and the
diagonal ZZ layer to the dense incoming ket. The exact Ising light cone
supplies all 475 four-site RDMs. Three panels in each case agreed with
the dense partial trace within $3\times10^{-12}$.

| Incoming $t\lvert J\rvert$ | $\chi$ | Replay | Cap | Exact ket infidelity | Mean squared target RDM error | Mean squared saved-fit RDM error |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 2.00 | 16 | Direct | 64 | 0.15459 | $2.439\times10^{-3}$ | $2.734\times10^{-3}$ |
| 2.00 | 16 | DMRG | 64 | 0.14901 | $2.279\times10^{-3}$ | $2.734\times10^{-3}$ |
| 2.00 | 16 | Direct | 128 | 0.06436 | $5.668\times10^{-4}$ | $2.734\times10^{-3}$ |
| 5.25 | 16 | Direct | 64 | 0.12835 | $1.871\times10^{-3}$ | $1.821\times10^{-3}$ |
| 5.25 | 16 | DMRG | 64 | 0.12285 | $1.735\times10^{-3}$ | $1.821\times10^{-3}$ |
| 5.25 | 16 | Direct | 128 | 0.05184 | $3.850\times10^{-4}$ | $1.821\times10^{-3}$ |
| 2.00 | 32 | Direct | 128 | 0.07234 | $7.881\times10^{-4}$ | $1.027\times10^{-3}$ |
| 2.00 | 32 | DMRG | 128 | 0.06974 | $7.470\times10^{-4}$ | $1.027\times10^{-3}$ |
| 2.00 | 32 | Direct | 256 | 0.02346 | $1.172\times10^{-4}$ | $1.027\times10^{-3}$ |
| 5.25 | 32 | Direct | 128 | 0.03275 | $2.289\times10^{-4}$ | $5.030\times10^{-4}$ |
| 5.25 | 32 | DMRG | 128 | 0.03127 | $2.141\times10^{-4}$ | $5.030\times10^{-4}$ |
| 5.25 | 32 | Direct | 256 | 0.00983 | $2.758\times10^{-5}$ | $5.030\times10^{-4}$ |

For the 5×5 runs, the saved-fit error uses the next checkpoint scored
against the exact evolution of the incoming checkpoint. With the runner's
weights of $0.02$ for global and $0.98$ for RDM error, the $4\chi$ targets
underestimated that fixed candidate's loss by 24.0–29.1% across the four
incoming states and both replay methods.

## Comparing caps in DensityFit

Set `reference_check_max_bond` above the working reference cap to compare
the two normalized replay states and their patch RDMs. At $t|J|=2$ and
$\chi=16$, the direct bond-64 and bond-128 references differed by
0.09471 in ket infidelity and $6.8923\times 10^{-4}$ in mean squared RDM
error. The check measures sensitivity to the replay cap. In this case
the bond-128 target still had an exact infidelity of 0.06436.
[DensityFit API](../../api/fitting/local.md#one-capped-mps-for-both-targets)
