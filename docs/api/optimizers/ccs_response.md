# XY chains and stochastic echoes

Use two separate NumPy CPU workflows for the [XY response](https://arxiv.org/pdf/2612.17309#page=10)
and [scrambling](https://arxiv.org/pdf/2612.17283#page=3) experiments.
Both use complex128 amplitudes and zero-based site labels.
The result types `XYResponseResult` and `OtocResult` describe ordinary
dictionaries. Import these type hints from `pepsy.optimizers`.

## XY response

~~~python
from pepsy.optimizers import xy_response

run = xy_response(50, chi=32)
print(run["probes"], run["relative_rms"], run["max_error"])
~~~

For the open chain with $H=\sum_i(X_i X_{i+1}+0.5Y_iY_{i+1})+0.6\sum_i Z_i$,
the source at $j=\lfloor n/2\rfloor$ receives $B=\exp(-i\pi Z_j/4)$.
The two branches use the same ground-state preparation and the symmetric
even–odd–even circuit of Appendix C, with field half steps and $\Delta t=0.05$.

$$
\Delta Z_i(t)={\color{blue}\langle Z_i(t)\rangle_B}
              -{\color{purple}\langle Z_i(t)\rangle_0}.
$$

The polar factor of the odd–even Majorana coupling matrix determines a
definite-parity ground state. For a nearly degenerate edge mode, numerical
precision can select either parity. Adjacent Majorana rotations prepare
a site MPS with `preparation_rank=16`. A right-to-left compression sweep
applies the chosen cut policy before the perturbation. During evolution,
SVD at the orthogonality center limits the relative discarded squared
weight to `tail=1e-8` inside the core. Bath and interface bonds use `chi`.
The internal rank has no hard cap. Setting `tail=0` can be expensive.
XY moves the center by QR before a local split. It shares the
discarded-weight calculation with blocked MPS stars. XY accepts a tail
equal to the bound, so a zero bound discards only exact zeros. Star
truncation retains its strict inequality.

The default core follows the scaling experiment. Pass `core=(start, stop)`
to select a half-open interval or `(0, 0)` for uniform rank.
`probes` defaults to the far site $\lfloor 3n/4\rfloor$ and site $j+5$
when available. The time grid includes zero and ends at $0.16n$ rounded
to the nearest step unless `steps` is supplied. Arrays `response` and
`reference` have axes (time, probe). The Gaussian reference evolves the
same circuit without MPS truncation. The branch axis in `exact_branches`
is unperturbed then perturbed. A zero reference norm gives undefined
relative RMS (`NaN`).

`time` includes the initial point. `max_error` and `relative_rms` follow
the supplied probe order. `peak_bond` reports the largest rank across
both branches after preparation and the initial compression sweep.
This site-MPS implementation uses a different core representation from
the uncompressed central tensor in the paper.

~~~bash
python -m examples.ccs_xy --length 50 80 100 --save /tmp/xy
python -m examples.ccs_xy --placement --chi 8
~~~

## Shared-history OTOCs

The full-core solver has been checked against physical-frame echoes
through 16 spins. Reduced-core tests include 64-spin synthetic ladders.
The accuracy of reduced cores on hardware ensembles remains open.

~~~python
from pepsy.optimizers import OtocCoreSimulator

gates = [("H", 1), ("ry", 0.6, 0), ("rzz", 0.7, 0, 1),
         ("rz", 0.4, 0), ("iswap", 0, 2), ("rzz", 0.2, 2, 1)]
sim = OtocCoreSimulator(3, gates, probe=0, butterfly=2, core=(0,), bath_clusters=[(1, 2)])
out = sim.run(histories=16, seed=42, cut=3, pauli_pairs=16)
print(out["c2"], out["c4"], out["c4_diag"], out["c4_off"])
~~~

Use an all-zero input, a physical input probe $M=Z_i$ and a physical
output `butterfly` site or collection of sites carrying a product of Xs.
The [CCS gate syntax](ccs.md#replay-the-same-gates-as-dmt-and-mps) accepts
one-site unitaries and two-site diagonal gates, optionally followed by
SWAP. Reversed endpoints and asymmetric phases are retained.
`final_labels[site]` maps an output site to its moving label.
Supply `core` and disjoint `bath_clusters` in the **initial** labeling.
Omitted bath spins evolve as singletons. Alternatively, supply `core_size`
for a heuristic using chronological paths and the overlap of forward
and backward influence weights. The selector accumulates these weights
in log space to avoid overflow on long circuits. The default keeps all sites. The
`max_qubits=20` guard applies to each individual ket.

After moving SWAPs into the labels, a product of one-site phases acts
locally. Bare SWAPs and identities preserve all bath coherences.
The test for a product phase compares the magnitude of the two-by-two
phase determinant with eight machine epsilons at the input gate precision.
Use complex128 input to resolve weak contacts near the complex64 threshold.
At an entangling boundary contact the bath spin is measured in Z and its cluster
state is projected and normalized. The selected slice of the diagonal
gate acts on the core. Contacts between clusters measure both spins.
The conditional unitary $V_s$ and its adjoint share the entire history
$s$ in each echo. With $B_s=V_s^\dagger\widetilde B V_s$,

$$
C^{(2k)}=\frac1H\sum_s
\langle 0|({\color{blue}B_s}{\color{purple}M})^{2k}|0\rangle,
\qquad k=1,2.
$$

`samples` has one row per history with columns C2 and C4.
`contacts` records (zero-based gate number, moving bath label, Z sign).
One uniform coordinate per cluster is rescaled at every projection.
Scrambled Sobol sampling uses SciPy and a power-of-two history count
for nonempty baths. Choose `sampling="random"` for independent histories.
More histories reduce sampling uncertainty within this model. They
cannot restore interference between different measurement histories.

Supply `cut` as the number of physical gates before a Pauli insertion.
`pauli_pairs` draws independent uniform pairs per history for the direct
diagonal estimator in [Eq. 23](https://arxiv.org/pdf/2612.17283#page=10).
This samples on the conditional core. The paper's large-system
Pauli-pool approximation and nested control variates are separate methods.
`c4_off` is C4 minus the estimated diagonal. The seeded
[example](../../../examples/ccs_scrambling.py) checks full-core C2 and C4
against independent dense physical-frame powers on six spins.
Only runs with Pauli pairs return `c4_diag`, `c4_off` and
`diagonal_samples`. The last array contains one mean per history.
At fixed seed and history count, changing the number of Pauli pairs
preserves the bath draws.

Use `sim.run(histories=32, batch_size=8, seed=42)` to evolve up to eight
histories together on NumPy. The default batch size is one. The final
batch may be shorter. The same history supplies both echoes and all its
Pauli pairs. Kets and conditional phases scale with batch size. Returned
samples and contact records scale with the total number of histories.

The diagonal estimator draws at most 1 MiB of Pauli labels at a time.
It may use fewer histories per batch or split a single history's pairs
across draws to preserve the seeded order. This limit covers labels only.

The [ladder example](../../../examples/ccs_echo_scaling.py) estimates
standard errors over independent scrambles. It checks the full core
against a physical-statevector calculation unless `--no-reference` is set.
See the [results](../../development/notes/2026-12-31-ccs-embedding.md).

~~~bash
python -m examples.ccs_echo_scaling --size 16 --cycles 16
python -m examples.ccs_echo_scaling --size 64 --cycles 64 --widths 8 10 12 --seeds 2 --no-reference
~~~

See the [results and limitations](../../development/notes/2026-12-30-ccs-adaptive.md).
