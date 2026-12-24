# Sparse Frontier on detector error models · 2026-12-24

**A positive suffix guide gave the smallest posterior error among the
practical options tested here.** This probe used Tensy for quantum
error correction. No decoder or Pepsy implementation changed.

## Complete Tensy sweeps

Distance 3, three rounds of rotated Z memory, standard circuit noise at
base rate 0.004, 24 detectors, one logical bit, 219 coalesced faults.
Used the first 256 distinct syndromes in sample order from 4096 shots
with seed 20261224. This weights distinct syndromes equally. It does
not estimate the logical failure probability under the noise model.

| K = 64 detector keys, two weights each | Mean absolute posterior error | Worst | Decisions differing from exact |
| --- | ---: | ---: | ---: |
| No guide | 0.006653 | 0.19654 | 1 |
| Single-detector suffix guide, power 0.8 | 0.0001421 | 0.00508 | 0 |

Both returned two positive weights on all 256 inputs. Compared
`DemTn.to_adaptive_mps(boundary="kstate", k=64, environment=...)` with
`environment="none"` or `"suffix"` against `DemTn.class_probabilities_batch`.
Normalized the two returned joint weights on each shot. Kept the default
fault order. No timing or larger-distance claim.

## One truncation in isolation

Split the same ordered faults after step 95 (counting from one).
Ten detector bits cross this cut. Sum each half exactly by positive
XOR propagation, fixing its private detectors to the shot. Index the
suffix by the residual syndrome on the cut. Each row $x$ of the prefix
$L$ and suffix $R$ carries the two logical weights. For logical bit $b$,

$$
{\color{purple}P(s,b)}=\sum_{x,\ell}
 {\color{blue}L_{x,\ell}} {\color{green}R_{x,\ell\oplus b}}.
$$

Keeping all rows reproduced the exact posterior within $1.2\times10^{-15}$
in the original basis. Retain 64 of 1024 rows once. Rank by the sum of
absolute prefix weights across logical bits, except in the guided case.

| Representation or score | Valid pairs / 256 | Mean absolute posterior error on valid pairs |
| --- | ---: | ---: |
| Detector parity | 256 | 0.001593 |
| Detector parity with single-bit suffix guide | 256 | 0.00001664 |
| Local dual frames from exact half marginals | 256 | 0.0001760 |
| Normalized Hadamard on all ten detector legs | 242 | 0.1201 |

The positive guide multiplies the ranking score by the product of the
remaining single-detector parity probabilities at the residual bits,
raised to power 0.8. It leaves the accumulated masses unchanged.
The [dual frames](../../../src/pepsy/boundary/_frontier_basis.py) used
the opposite half's normalized single-bit marginals, summing over both
logical classes. This is a diagnostic using exact halves. No iterative
BP solve or full rotated sweep was tested. Both rotations reproduced the
unpruned joint weights to within $3.2\times10^{-13}$ of the syndrome mass.
Invalid pairs had a negative sector or nonpositive total. No clipping.

Repeated the isolated test after 75, 120 and 150 faults. The positive
guide also beat magnitude-only dual frames at each cut on valid rows.
One dual-frame pair was invalid at 150. The joint contribution depends on
the suffix, so coordinate concentration alone is an incomplete objective.

## Implications for planning

- A single binary fault proposes at most two XOR updates per key, independent
  of how many detectors it touches. Plan connected groups once and cache the
  distinct changes to detector **and** logical parities. Compare accuracy
  and throughput with the existing paired update at equal resources.
- A reversible relabeling of the same keys preserves their count. Applying
  a detector transformation to the model and the syndrome before planning
  can change which constraints close early. Measure that separately.
- With a fixed BP column on a binary edge the remaining Gram matrix is
  one-dimensional. A nontrivial residual rotation needs a larger leg,
  for example two grouped detector bits. Dense mixing can introduce signs.

Probes used Pepsy `816d9840`, Tensy `c4c539a`, and
`surface_code_d3_z_patch/rotated_memory.py` from tensy_examples `a846aae`.
Used `memory_circuit("z", memory_noise(), rounds=3)`, the default Stim
detector error model and `coalesce_errors=True`. CPU float64, Stim 1.16.0,
NumPy 2.5.2, Quimb 1.16.0 and Cotengra 0.8.5.dev2+g6d7f7578b.
