# 2026-12-14 — DMT compression checks and Ising replay

Resumed the compression comparison on Pepsy `develop` at `79ca040` and
Pepsy Examples `main` at `9b8002f`, including their existing working-tree
changes. The example changes and this record are uncommitted.

## Compression on a dense reference

The open 3×2 grid used snake-row-major ordering and $\chi=24$. A NumPy seed
42 complex Gaussian matrix $G$ defined the density $GG^\dagger/\operatorname{Tr}(GG^\dagger)$
and the traceless Hermitian operator obtained from $G+G^\dagger$ with unit
Frobenius norm. Both inputs had maximum MPO bond 64. Independent dense
partial traces measured the four contiguous chain triples and ten connected
lattice triples.

| Density compressor | Largest lattice triple error | Global Frobenius error |
| --- | ---: | ---: |
| Chain protected SVD | 0.02589 | 0.06656 |
| Lattice protected SVD | 1.44e-15 | 0.08835 |
| Lattice optimized split | 1.46e-15 | 0.06709 |
| Lattice variational fit | 3.13e-5 | 0.06430 |

The variational fit started with the optimized split and used a per-region
bound of $10^{-4}$ and a 12-step limit. It took about 52 s on CPU including JAX
startup and compilation. Chain protection kept its own four triples to
roundoff. On the traceless operator, lattice protected SVD and the optimized
split both kept the ten triples to roundoff, with global errors 0.74436 and
0.56261. These are compression checks on fixed inputs. The 2017 density
method protects cut-extended chain marginals and truncates the connected
residual. The 2026 lattice method chooses protected directions from physical
geometry and evolves Heisenberg operators. [White et al.](https://arxiv.org/pdf/1707.01506)
· [Anand et al.](https://arxiv.org/pdf/2610.40776)

## One saved 5×6 gate

The previous $\ell=4$ replay stopped after gate 89 before writing a complete
period. On the saved input to gate 82 at $\chi=128$, interval compression
with 570 connected four-site regions relaxed ten splits. Its maximum
reported protected-region error was $7.04\times10^{-4}$. Strict compression
with connected triples and every pair had zero relaxed splits and a peak
error of $1.20\times10^{-14}$. It matched both exact post-gate collective
second moments to roundoff. Global Frobenius errors were 0.02730 and 0.02879
respectively. The inventories protect different quantities and the
comparison covers a single update.

On the folded periodic layout, the maximum physical string counts per cut
under `min_cover` were 257 for the connected four-site inventory and 77
for the triple-plus-pair inventory. These counts precede projection into
state-dependent virtual spaces.

## Forward sandwich and validation

The [Ising example](../../pepsy_examples/DMT/dmt.py) now passes the forward
ZZ MPO to the current $U\rho U^\dagger$ API. Two existing dense tests caught
the reversed update on adjacent and nonadjacent supports. All seven example
tests now pass, and a 64-gate 4×4 CPU replay ran through one complete period
at $\chi=16$. Ten focused Pepsy CPU tests passed across lattice selection,
sandwich replay, the Torch observable gradient, and variational compression.
The CPU validation used CUDA masking while the existing GPU run was active.

A broader run was stopped after 129 passes and two known failures. The Torch
trace-gradient check returned a NaN in the combined run and passed alone.
CuPy hit the unhashable-device error in Autoray's namespace lookup.
[Trace-gradient history](2026-12-12-variational-dmt.md) ·
[CuPy history](2026-12-10-finite-peps-tdvp.md).
