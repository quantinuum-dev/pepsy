# Direct compression of blocked Ising stars, 2026-12-29

[BlockedMpsSimulator](../../api/optimizers/blocked_mps.md) uses one open
MPS and the direct replay loop in [MpsOptimizer](../../api/optimizers/mps.md).
This comparison follows the [initial implementation](2026-12-29-blocked-mps.md).
The A5000 OC-CCS timing in that record describes a separate simulation.

## What changed

1. The [star compressor](../../../src/pepsy/optimizers/mps/_star.py)
   selects the largest singular values across both parity sectors.
   For sorted values $s_i$, a relative cutoff $c$ seeks the smallest
   positive $r$ with
   $\sum_{i>r}s_i^2 < {\color{blue}c}\sum_i s_i^2$.
   Zero cutoff keeps all available values before applying the hard
   cap $\chi$. At a tie, even charge has priority over odd charge.
   This can split a multiplet while preserving the total charge.
   The ordinary Symmray path retains whole tied multiplets.
2. Target overlaps are optional during imaginary time. The earlier
   native path contracted a target norm, an overlap and a retained norm
   per star, up to 10,080 whole-chain contractions in this case.
   Normalization and scale handling remain in `MpsOptimizer`.
3. [Gate construction](../../../src/pepsy/optimizers/ccs/_blocked_gates.py)
   reuses MPO templates and parity layouts. Each star updates its
   field-dependent leaves. The direct compressor applies that MPO to a
   canonical window, sweeps QR right, then SVD left. Reversing star
   order leaves both internal sweep directions unchanged. The optimizer
   owns the queue, canonical center and stabilization throughout.

## Cylinder, 64 spins, 2 ns

Each row uses seed zero, the example 24-block ring order, ADV1, Symmray
Z2, $\chi=32$, relative squared cutoff $10^{-7}$ and double readout.
The 60 preparation and 269 active real-time steps each apply 56 stars
with total span 168. This gives 18,424 star applications and 55,272
bond visits in **each** sweep direction. The comparison uses the
[2,016 Figure 7a reference pairs](2026-12-29-coherent-cores.md#8×8-cylinder).
Errors measure the relative Euclidean distance to those pairs.

| Compression | Preparation overlaps | Propagation | Seconds | Pair error | Minimum G1 |
| --- | --- | --- | ---: | ---: | ---: |
| Original Quimb | On | complex64 | 256.15 | 61.66812% | 0.053009 |
| Quimb | Off | complex64 | 178.80 | 61.66812% | 0.053009 |
| Star | Off | complex64 | 73.00 | 62.13133% | 0.051617 |
| Quimb | Off | complex128 | 192.99 | 62.13445% | 0.051616 |
| Star | Off | complex128 | 86.37 | 62.13445% | 0.051616 |

Each row is one wall-clock observation on a shared Xeon W-3375 using
NumPy with BLAS and OpenMP limited to one thread. Timing includes
construction, preparation, evolution and readout. The original row
uses an export of the pre-optimization code. The new default was
**3.51× faster** overall. With overlaps disabled in both runs, the
specialized path gave a further **2.45×** speedup over Quimb in single
precision. Individual timings are subject to machine load.

A second star run used a separate two-step preparation and two real
steps for warm-up, then timed the full schedule on a fresh simulator
after construction. It took 73.18 s and reproduced the ZZ matrix
elementwise. Star application consumed 52.91 s (72.3%), moving the
canonical center 4.63 s, building gates 3.07 s and installing queues
1.17 s. Preparation took 9.85 s including its share of those operations.
Readout took 0.95 s. The timed methods included lightweight counters.

- Disabling the preparation overlaps left every Z and ZZ entry unchanged
  in the Quimb run. Separate five-step preparation tests showed identical
  ZZ with the option on and off for both compressors.
- In complex128 the maximum difference between the two full ZZ matrices
  was $7.81\times10^{-13}$ or less. In complex64 the pair error rose
  by 0.4632 percentage points relative to the original calculation.
  The maximum single-to-double ZZ difference within each method was
  0.028389 for Quimb and 0.000233 or less for star. This indicates
  precision sensitivity at finite rank. Agreement at $\chi=32$ does
  not establish convergence to the reference at $\chi=1024$.
- The star run reached rank 32 and a maximum single-split discarded
  fraction of $9.66\times10^{-4}$. A hard cap can require more loss
  than the requested cutoff. Its final squared norm differed from one
  by $7.12\times10^{-6}$ in complex64. All five runs had maximum
  absolute Z below $2\times10^{-16}$.
- [Table IV](https://arxiv.org/pdf/2612.39709v2#page=18) reports
  42.95 s and 61.592% on a Core Ultra 7 265H, excluding compilation
  and warm-up. Our time is about 1.70 times that figure.

## Effect of doubling the bond budget

The same complex64 star run with `--chi 64` reached rank 64 and took
163.08 s. The pair error fell from 62.131% to **29.264%** at 2.23
times the runtime. The maximum discarded fraction at a single split
fell to $4.42\times10^{-4}$. The squared norm was 1.000004274 and
minimum G1 was 0.08730.

| Bond cap | Pepsy seconds | [Table IV](https://arxiv.org/pdf/2612.39709v2#page=18) seconds | Pepsy error | Table IV error |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 73.00 | 42.95 | 62.131% | 61.592% |
| 64 | 163.08 | 251.86 | 29.264% | 29.458% |

The order of the timings reverses at 64. The machines, timing boundaries
and possibly block orders differ. The authors' exact cylinder order
and the full MPS archive were unavailable. These two observed times
do not establish an implementation speed advantage or an asymptotic
scaling law. No ensemble result or $\chi=128$ comparison follows.

## Checks and device probe

[Regression tests](../../../tests/test_ccs_star_compression.py) cover
tied Bell-pair spectra at $\chi=1$ and 32 on NumPy, Torch CPU and Torch
CUDA. They check sector allocation, lost weight, isometries, normalization,
canonical metadata, repeated runs, gradients and optional overlaps.
The [dense reference tests](../../../tests/test_ccs_blocked_mps.py)
also compare full kets and Z and ZZ readout. On the earlier eight-spin
ring with 60 preparation and 269 active steps, the maximum untruncated
ZZ error was $4.31\times10^{-14}$ in complex128 and
$6.74\times10^{-6}$ in complex64. At cutoff $10^{-7}$ the complex64
error was approximately 0.00308 for dense and Z2 storage.

A separate complex64 run enabled checks on all 18,424 stars. The
maximum isometry, squared norm balance and center normalization errors
were $2.75\times10^{-6}$, $1.03\times10^{-6}$ and $3.22\times10^{-6}$
or less. The run took 87.39 s and gave the identical ZZ matrix.

To isolate the effect of precision we also applied ADV1 intervals
150 through 161 to a fresh plus state. The compressors selected the
same final bond dimensions at each step in complex128 and differed
by at most $2.43\times10^{-13}$ in the final ZZ matrix. In complex64
one bond had different ranks after interval 155. The maximum final
ZZ difference was 0.000617 or less. The observation supports checking
the entire matrix and the per-bond ranks when changing precision.

For a short device probe we started the 64-spin plus state at zero-based
ADV1 interval 150 and applied ten successive real-time steps at 0.005 ns.
All three reached rank 32 by the second step. Including gate construction
and replay, the median of the last five steps was 0.297 s on NumPy,
0.427 s on Torch CPU and 5.949 s on Torch CUDA. Torch used inference
mode and one CPU thread. The RTX A5000 was busy with another process.
We synchronized before and after each CUDA step and omitted readout.
These are shared-machine observations for a short segment. No isolated
GPU throughput or full-trajectory GPU speedup was measured.

At this rank the computation consists of many small dependent matrix
operations. CUDA also synchronizes to choose the dynamic rank from each
short spectrum. A useful next comparison would batch independent
instances on an idle GPU.

## Other MpsOptimizer modes

For the same ten intervals we compared NumPy complex128 replay using
identical cached star MPOs. Each method used a relative discarded
weight cutoff of $10^{-7}$ and a requested rank of 32. For `dm` the
density-matrix eigenvalues already encode squared singular values,
so the corresponding cutoff is `rsum1`. The comparison state was a
separate star run at rank 64. This is a finite-rank sensitivity test
on a short segment, independent of the Figure 7 comparison.

| Method | Median seconds per step over the last five | Maximum absolute ZZ difference from star at rank 64 |
| --- | ---: | ---: |
| Specialized star | 0.361 | 0.002029 |
| Generic direct | 0.749 | 0.002029 |
| Density matrix (`dm`) | 1.146 | 0.002029 |
| `zipup` | 0.771 | 0.008819 |

All four reached rank 32. Direct and `dm` agreed with the specialized
star result to $10^{-13}$ and $5.67\times10^{-12}$ respectively.
Only the two direct implementations are selectable in the simulator.
The other two were driven through `MpsOptimizer` with the same gates.
Variational fitting adds sweeps over a target and needs its own
accuracy and runtime comparison.

## Reproduction and dependencies

Use the [same inputs](2026-12-29-coherent-cores.md#reproduction) and
[runner](../../../examples/ccs_blocked_mps.py). For the earlier overlap
behavior add `--overlap-diagnostics` to `--compression quimb`. For
the split checks use `--diagnostics` with `--compression star`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for dtype in complex64 complex128
do
    for method in quimb star
    do
        python -m examples.ccs_blocked_mps "$DATA" --name cylinder --duration 2 \
            --chi 32 --symmetry --compression "$method" --dtype "$dtype" \
            --pdf "$DATA/paper.pdf" --output "$method-$dtype.npz"
    done
done
```

The [dependency review and installed versions](2026-12-29-blocked-mps.md#dependency-decisions)
still apply. Checked Quimb 1.16.0, Autoray 0.11.0, Cotengra 0.8.4 and
Symmray 0.5.0 against the installed dispatch and upstream sources.

- **Adopt** Quimb's stabilized QR and untruncated SVD for NumPy panels,
  registered Autoray QR and SVD for Torch, and native Symmray block
  storage. The per-sector factorizations precede global rank selection.
- **Compatibility shim** for the blocked reference only. Report a
  retained dimension above $\chi$ instead of silently returning an
  oversized state. The ordinary optimizer retains its multiplet policy.
- **Defer** batched CUDA factorization and alternative compression
  algorithms. No installed library or dependency requirement changed.
