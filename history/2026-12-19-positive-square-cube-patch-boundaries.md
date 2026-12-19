# 2026-12-19 — Positive scalar square and cube patch boundaries

## Setup

Benchmarked `PatchContract` on an open 6×6 square with 2×2 sliding windows
and an open 3×3×3 cube with 2×2×2 sliding windows. The stride is one on
every axis. Every site has one strictly positive, single-layer tensor
with only virtual indices. The square has 60 shared bonds and the cube
has 54. Virtual bond dimensions are 2 and 3. The output is the scalar

$$
{\color{blue} Z} = \sum_{\{b_e\}} \prod_v
A_v(\{b_e:e\text{ touches }v\}).
$$

The random tensors use independent entries drawn as the exponential of a
normal variate with standard deviation 0.7, normalized to unit mean at
each site. Random medians use seeds 17, 42, 83, 106, and 208. The
ferromagnetic models use the Potts bond weight
$\exp(J\,\mathbf 1[s=t])$ with $J=0.40$ and $0.88$, with a factor
$1/D$ per site. All-ones networks are controls.

BP and fixed $\lvert 0\rangle$ use the same inclusion–exclusion cover,
with 25 windows and 81 region contractions on the square and eight
windows and 27 region contractions on the cube. BP closes each region
with converged D1BP messages. Fixed $\lvert 0\rangle$ closes each cut
virtual leg with the first basis vector. CMI absorbs each site once in
window order and propagates two marginals with shared boundary legs.
CMI uses the default contiguous split with the listed cap on shared legs.

## Absolute relative error in the scalar

Entries are percentages of the exact value. The wide CMI cap is five legs
on the square and eight on the cube.

| Lattice | Bond dim. | Input | BP only | One BP update + windows | BP windows | CMI 2 | CMI 4 | Wide CMI | Fixed **0** |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Square | 2 | Random median | 0.418 | 0.354 | 0.0114 | 0.925 | 0.802 | 0.589 | 208 |
| Square | 2 | Potts 0.40 | 3.96 | 0.253 | 0.253 | 3.17 | 3.07 | 2.66 | 99.7 |
| Square | 2 | Potts 0.88 | 62.5 | 22.9 | 22.9 | 53.9 | 44.7 | 33.5 | 95.1 |
| Square | 3 | Random median | 0.159 | 0.145 | 0.00422 | 0.216 | 0.238 | 0.209 | 71.3 |
| Square | 3 | Potts 0.40 | 2.02 | 0.0730 | 0.0730 | 1.61 | 1.58 | 1.44 | 100 |
| Square | 3 | Potts 0.88 | 47.9 | 12.6 | 12.6 | 40.7 | 37.4 | 30.2 | 99.8 |
| Cube | 2 | Random median | 0.111 | 0.104 | 0.00616 | 0.204 | 0.0421 | 0.0278 | 68.7 |
| Cube | 2 | Potts 0.40 | 6.39 | 0.406 | 0.406 | 2.61 | 1.42 | 0.442 | 96.6 |
| Cube | 2 | Potts 0.88 | 88.5 | 47.4 | 47.4 | 53.8 | 24.1 | 8.31 | 69.2 |
| Cube | 3 | Random median | 0.0713 | 0.0105 | 0.00276 | 0.0897 | 0.0210 | 0.00662 | 62.2 |
| Cube | 3 | Potts 0.40 | 3.10 | 0.0948 | 0.0948 | 1.21 | 0.654 | 0.201 | 99.7 |
| Cube | 3 | Potts 0.88 | 78.7 | 38.1 | 38.1 | 52.8 | 30.0 | 9.98 | 91.9 |

BP windows had the smallest median error for all four random ensembles
and the smallest errors on both coupled square cases at both bond
dimensions. The strongly coupled cube benefited from sharing more
boundary legs. For bond dimension 2, the errors at CMI widths 2, 4, 6, and
8 were 53.8%, 24.1%, 13.6%, and 8.31%. At bond dimension 3 they were
52.8%, 30.0%, 17.3%, and 9.98%. Fixed $\lvert 0\rangle$ could
underestimate or overestimate the scalar. For example, the median
absolute relative error on the bond-dimension-2 random square exceeded
100%.

## Warm CPU time and validation

Times are in milliseconds from the five random inputs, with one BLAS
thread and three warm calls per input. BP time includes the solve.

| Lattice | Bond dim. | Direct exact | Exact window sweep | BP windows | CMI 2 | Wide CMI | Fixed **0** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Square | 2 | 0.67 | 3.48 | 138 | 6.75 | 6.66 | 58.3 |
| Square | 3 | 0.72 | 3.63 | 137 | 7.00 | 7.19 | 58.6 |
| Cube | 2 | 0.58 | 1.55 | 118 | 3.27 | 3.44 | 39.5 |
| Cube | 3 | 63.8 | 15.2 | 118 | 3.54 | 12.8 | 39.5 |

On the bond-dimension-3 cube, the exact window sweep had about 1.07
million peak live entries per dispatch. CMI with eight shared legs used
about 650,000, and CMI with two shared legs used about 11,200. The raw
data include contraction counts, estimated FLOPs, and the BP solve and
patch evaluation times.

Direct and exact-sweep contractions agreed within $2.7\times 10^{-15}$
relative across all 32 cases. The independent spin transfer agreed with
the direct Potts contraction within $6.8\times 10^{-14}$ relative.
Every all-ones result agreed with the analytic value within
$6.7\times 10^{-14}$. All BP solves met tolerance $10^{-12}$ in 17–28
iterations. A separate Cartesian inclusion–exclusion calculation that
projects each cut index directly to zero reproduced all 32 fixed-zero
values to $5.4\times10^{-14}$ relative.

The script and JSON are in `/tmp/pepsy-scalar-square-cube-20261219/`.
Run from the Pepsy root with Quimb 1.16.0, Cotengra 0.8.4 and NumPy 2.5.5.

```bash
source ~/envs/py312-pepsy/bin/activate
export PYTHONPATH="$PWD/src"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python \
  /tmp/pepsy-scalar-square-cube-20261219/benchmark.py --bonds 2 3 \
  --output /tmp/pepsy-scalar-square-cube-20261219/results.json
```

Focused `test_patch_contract.py` selection for scalar, CMI and sliding
cases passed 21 tests with 11 skips. The benchmark script passed Ruff.
Benchmark baseline was `develop` at `6f7ffbc`.
