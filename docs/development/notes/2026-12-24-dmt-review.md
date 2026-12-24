# DMT review of `d361b020`

The [driver](../../api/optimizers/pauli_dmt.md#protect-regions-in-priority-order)
now distinguishes an unaffordable tier from a failed numerical construction.
On the six-site test at χ = 14, triples cost 13 directions with Schur
completion and 20 with protected SVD. Injecting a post-QR defect into the
Schur factors previously dropped triples and reported a cost of 20.
The [regression](../../../tests/test_pauli_dmt_tiers.py) now requires a
precision error before writeback. A valid alternative seed remains eligible.
Explicit relaxed mode keeps its fallback.

## Planning and numerical checks

- Two 21-site windows on sites 0–20 and 19–39 cross the middle cut.
  The two single-site endpoints cost six nonidentity strings in total.
  Both whole sides contain more strings than a signed 32-bit capacity
  can hold. The [cover solver](../../../src/pepsy/operators/pauli_dmt_geometry.py)
  bounds the cut by the sum of the smaller-side costs for individual
  windows. The planner and live cover agree on eight strings including
  both trace directions. Larger bounds can still exceed the flow limit.
- A minimum cover omitting a prefix must include all its neighbors.
  Every extension has a subset of those neighbors, so expansion can
  skip the entire branch. On 120 random nine-site inventories with
  seed 1940, dimensions 2–5 and both tie directions, all 240 ordered
  covers agreed with the original implementation.
- For the analogous pair of 15-site windows on 28 sites, a warmed
  Python `tracemalloc` probe measured 26,425,832 peak bytes before and
  12,550 after. Median time across five untraced cover builds fell from
  74 ms to 0.77 ms. These measurements cover one cut only.
- On the 40-site example a float64 product mixture of rank 12 with
  seed 321 and Bloch length 0.4 was compressed to rank 8 at cut 19.
  The identity gate gave trace 1 and global HS distance 2.53e−6.
  Sampled errors on (0, 19, 20) and (19, 20, 39) were below 1.5e−16.
  Full 21-site panels were omitted.
- A six-site rank-aware split with two rejected levels used one target
  SVD instead of four in both rectangular orientations. The two dense
  results matched the earlier outputs exactly. On a weighted 90-site
  float32 pure product at α = 0.375, summing scale logarithms in double
  precision reduced absolute purity error from 1.55e−4 to 1.49e−6.
  The same identity transfer with Torch and JAX on CPU gave trace and
  purity within 3e−6 of one for both float32 and complex64.

## Compatibility

**Adopt** existing Quimb `array_split`, Autoray dispatch and SciPy
`maximum_flow`. The CPU checks used Quimb 1.15.0 with NumPy 2.5.2,
SciPy 1.17.1, Cotengra 0.8.5.dev2 and Torch 2.14.1, plus an installed
Pepsy environment with Quimb 1.16.0, NumPy 2.5.5 and Cotengra 0.8.4.
Both used Autoray 0.11.0 and Symmray 0.5.0. The Torch environment
originally loaded Autoray 0.8.4, below the project minimum. An isolated
import path to 0.11.0 restored finite overlap gradients without changing
either installation.

Reviewed the [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html),
[Autoray](https://github.com/jcmgray/autoray), [Cotengra guide](https://cotengra.readthedocs.io/en/latest/)
and [changes](https://cotengra.readthedocs.io/en/latest/changelog.html), and
the Symmray [array guide](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
and [source](https://github.com/jcmgray/symmray). Installed SRC signatures
and a seeded CNOT replay showed that the two Quimb releases retain
different interior sketch ranks, 2 and 4. The MPS test checks all bonds
against a separate SRC replay. No change to MPS or PEPS numerical policy.

## Repository-wide comparison

The Quimb 1.16 CPU run split `python -m pytest -q -o addopts=''` across
33 groups by test module. Replacing earlier results for updated modules
with their reruns gave 7,386 passes, 3,190 skips, one expected failure and
130 failures across all 10,707 collected cases. Each failure reproduced
in a clean archive of `d361b020` using the same interpreter. Missing
optional imports accounted for 120 failures (85 JAX, 32 Torch, two Stim
and one Flax).

The first comparison had 33 more failures from importing Torch before
an optional dependency check in the PEPS full-update and ordered cache
tests. With Torch installed, eight cache cases assumed DMRG was the default.
They now request DMRG explicitly and still compare against fresh environments.
The [full-update tests](../../../tests/test_peps_full_update.py) check the
direct default separately. Both modules together passed 82 cases with
Torch. Without it, 81 skipped and the independent option validation passed.

The ten failures unrelated to missing imports also reproduced on the
parent `b64217c6`. They remain open.

| Test module | Cases | Observed failure |
| --- | ---: | --- |
| `test_density_fit.py` | 1 | Default planner mock arguments |
| `test_density_fit_targets.py` | 1 | NumPy scalar tolerance in `pytest.approx` |
| `test_dmt_optimizer.py` | 1 | No strictly cheaper fixed-count plan in the FLOP sweep |
| `test_gibbs_mps.py` | 3 | Intermediate inverse temperatures and log partition function |
| `test_optimize_tree.py` | 1 | Nested data in `pytest.approx` |
| `test_peps_sweep_als_lbfgs.py` | 1 | Float32 dense L-BFGS accuracy |
| `test_sampler.py` | 2 | U1U1 product and fermionic sector probabilities |
