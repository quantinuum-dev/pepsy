# 4×4 open Ising RDM fidelity

The product of stepwise RDM fidelities overestimated the mean final-time
fidelity at each tested MPS bond cap. It reproduced the ranking by bond cap.
Measured on Pepsy `2701676` with NumPy complex128 and Quimb 1.16.

## Circuit and measurements

The open 4×4 lattice has 24 bonds and 52 connected three-site regions.
The MPS uses snake row-major order. Starting from $|+\rangle^{\otimes16}$,
evolve under

$$
H=-J\sum_{\langle ij\rangle} Z_i Z_j-h\sum_i X_i,
\qquad J=1,\quad h=0.7.
$$

Each of 20 Strang periods applies $R_X(-0.175)$ on each site,
$R_{ZZ}(-0.5)$ on every bond, then the same field half-layer. The reference
is the exact statevector of those gates at $t=5$. The approximate arms use
`MpsOptimizer(mode="direct")`, zero cutoff and working-norm stabilization.
MPS RDM readout uses `auto-hq` in the period-based arms. Dense partial traces
independently check the first and final MPS readouts.

For region $A$, let $F_{A,k}$ be the squared Uhlmann fidelity between the
trace-one RDM of the compressed output after period $k$ and the RDM obtained
by applying that period exactly to the same incoming MPS. The accumulated
score is the mean over regions of $\prod_k F_{A,k}$. The direct score uses
the final MPS and the independently evolved statevector. The Frobenius
errors use those same final trace-one RDMs.

## Results at $t=5$

| Bond cap $\chi$ | RMS Frobenius error | Max Frobenius error | Direct mean fidelity | Mean fidelity product |
|---:|---:|---:|---:|---:|
| 4 | 0.3893 | 0.4501 | 0.6745 | 0.8136 |
| 8 | 0.3291 | 0.4356 | 0.8002 | 0.9276 |
| 16 | 0.1690 | 0.2239 | 0.9424 | 0.9766 |
| 32 | 0.1131 | 0.1390 | 0.9758 | 0.9922 |
| 64 | 0.0553 | 0.0668 | 0.9941 | 0.9984 |

The measured mean infidelity was 1.75–3.67 times the infidelity inferred
from the period-by-period product. In the separate per-bond replays,
the product and direct fidelities were 0.9527 and 0.8012 at $\chi=8$,
and 0.9947 and 0.9758 at $\chi=32$. At $\chi=8$, the literal
$1-\lVert\Delta\rho_A\rVert_F$ score gave 0.4637 by multiplication and
0.6733 by direct comparison.

## Independent audit

Sparse exponentials of separately constructed field and coupling
Hamiltonians agreed with the exact circuit statevectors to
$1.94\times10^{-14}$ in vector norm across all 20 periods. An independent
PSD-sandwich calculation reproduced the RDM fidelities at $\chi=8,32$
within $1.82\times10^{-9}$. Reconstructing the gate matrices with different
rounding shifted mean fidelities by up to 0.008 at $\chi=8$.

The exact Strang state at $t=5$ has global fidelity 0.9303 and RMS
three-site RDM error 0.0219 against the exact continuous-time state.
This measures the time-step error for $\Delta t=0.25$.

## Reproduce

Run from the repository root with the Pepsy environment active. Choose a
fresh output directory for the benchmark.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python examples/mps_rdm_fidelity_4x4.py /tmp/mps-rdm-itf4x4
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python examples/mps_rdm_fidelity_audit_4x4.py /tmp/mps-rdm-itf4x4
```

The [benchmark](../../../examples/mps_rdm_fidelity_4x4.py) writes per-region
and checkpoint CSV files. The [audit](../../../examples/mps_rdm_fidelity_audit_4x4.py)
writes its cross-checks to `audit.json`. Pass `--independent-gates` to
rebuild the replay gates and measure the rounding sensitivity.
