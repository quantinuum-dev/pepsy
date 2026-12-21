# 2026-12-21 — Z₂ exact replay on CUDA

- Scope covers the existing packed Pepsy modes, GPU compilation, and
  numerical prototypes for a fixed-parity spinless ring.
- Baseline `48d6f09f` with the
  [fusion-path change](2026-12-21-packed-charge-path-reuse.md).
  The specialized kernels are benchmark prototypes.

## Workloads and verification

The main workload is an interacting spinless fermion ring with hopping,
pairing, nearest-neighbor density interactions, onsite chemical potentials,
and a reversed seam with complex phases. Two steps contain 14 gates per
site. Pairing changes particle number by two and preserves parity. Odd
parity was timed at 8, 12, 16 and 20 sites. Even parity was checked at 8
and 12 sites.

The reference applies the Jordan–Wigner creation and annihilation signs in
each fixed-parity Fock sector. Sparse matrix exponentials cross-check the
two-amplitude reference through 12 sites. The independent benchmark
aligns the measured Symmray spinless readout to increasing-orbital Fock
ordering by the reversal phase $(-1)^{N(N-1)/2}$. Ordinary Pepsy exact and
packed replay agree before this conversion. The convention was checked
across both parities and through the reversed seam.

A separate spinful Hubbard check used only total parity. At 6 and 8 sites
the CUDA `exact-batch-charge` state agreed with the appropriate
Jordan–Wigner reference by $3.73\times10^{-16}$ and $8.91\times10^{-16}$,
respectively, in state-vector norm.

## Algorithm references

[Singh, Pfeifer and Vidal](https://arxiv.org/abs/0907.2994) describe the
charge and degeneracy decomposition that underlies the native tensor
route. [YASTN](https://arxiv.org/abs/2405.12196) separates the sparse
structure from dense numerical backends. The
[Symmray layout documentation](https://symmray.readthedocs.io/en/latest/block_layout.html)
identifies its equal-size cyclic flat layout as a GPU vectorization route.
Pepsy's current packed exact implementation uses native sparse blocks
and a fused charge index.

[Bravyi et al.](https://arxiv.org/abs/1701.08213) describe removing qubits
with exact symmetries. The compact prototype uses the simple global
parity case. It stores $2^{L-1}$ amplitudes and reconstructs the omitted
occupation bit from the remaining occupations and the parity.
[CUDA-Q's gate fusion documentation](https://nvidia.github.io/cuda-quantum/latest/using/backends/sims/svsims.html)
ties fusion to fewer state-vector memory passes. The ring prototype
combines consecutive hopping and pairing on one bond and merges each
commuting diagonal layer into one phase update. The fixed parity supplies
the seam's Jordan–Wigner sign. At 20 sites this gives 63 updates for the
original 280 gates.

## Timings

All GPU timings use the RTX A5000 and double precision. Warm measurements
include synchronized execution, with operator construction, compilation,
and host readout outside the timed interval. Pepsy times include the
initial packed-state construction. Values are medians of repeated runs.
At 20 sites the native Torch batch took 561 ms, compared with 817 ms for
`exact-charge`. Across the four tested sizes the batch path was 1.34× to
2.22× faster than `exact-charge`.

| Spinless sites | Native Pepsy batch on Torch | Native Pepsy batch on JAX JIT | Fused compact Torch + CUDA Graph | Fused compact JAX JIT | CUDA-Q with fixed-sector seam and fusion cap 2 | Direct cuStateVec with diagonal fusion |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 149.8 ms | 2.10 ms | 0.116 ms | 0.417 ms | 0.882 ms | 0.147 ms |
| 12 | 186.9 ms | 3.10 ms | 0.164 ms | 0.520 ms | 2.03 ms | 0.188 ms |
| 16 | 311.9 ms | — | 0.382 ms | 0.650 ms | 2.81 ms | 0.364 ms |
| 20 | 560.9 ms | — | 5.52 ms | 5.06 ms | 8.28 ms | 4.89 ms |

At 12 sites, native JAX tracing and compilation took 11.91 s. At 20 sites,
the compiled compact JAX program took 0.284 s to trace and compile. The
20-site compact JAX comparison went from 23.76 ms without fusion to
18.88 ms with consecutive bond fusion and to 5.06 ms after coalescing
diagonals and folding the fixed-parity seam. Torch with CUDA Graph capture
took 30.87 ms before diagonal fusion and 5.52 ms after it. The fused Torch
prototype took 1.84 s for compilation and its first replay at 20 sites,
and 7.1 ms for graph capture. The compact results match the reference to
within $1.6\times10^{-14}$. On the native Z₂ path, Torch full-graph
compilation stopped at Quimb's Cython `valmap` call while copying the
network.

CUDA-Q 0.17.0 validated on its CPU target and segfaulted on the NVIDIA
target, including a two-qubit smoke test. CUDA-Q 0.13.0 succeeded on its
NVIDIA FP64 target. Its full Jordan–Wigner circuit took 28.70 ms at 20
sites and the fixed-sector seam removed the extra controlled-Z gates,
reducing that time to 14.43 ms. Setting the dense fusion cap to two gave
8.10 ms in the 20-site sweep and 8.28 ms in the follow-up size sweep.
Caps of four and six gave 14.54 ms and 26.84 ms on this circuit.
cuStateVec 1.15.1 was also exercised
directly through its Python bindings. Both NVIDIA comparisons allocate a
full state vector. At 20 sites they store 1,048,576 amplitudes while the
compact JAX and Torch probes store 524,288.

The compact path was validated for the spinless gate families in this
workload. The native path covers the spinful Hubbard check above. The
focused Pepsy Z₂ regression selection passed five tests.
