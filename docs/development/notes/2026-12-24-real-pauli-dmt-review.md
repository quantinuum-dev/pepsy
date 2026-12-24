# Real-Pauli DMT on square lattices

24 December 2026 · Code review and numerical checks · Pepsy `develop` at `b64217c6` with existing working-tree changes

**Use the canonical center to measure each split.** The new [`PauliDMT` option](../../api/optimizers/pauli_dmt.md#track-compression-at-the-canonical-center)
computes the squared Hilbert–Schmidt (HS) overlap and Frobenius error without an extra MPO contraction. On square lattices, start with connected triples, check the error on additional regions separately, and budget extra protected strings before adding all four-site shapes.

## What transfers from MpsOptimizer

| Question | [MpsOptimizer](../../../src/pepsy/optimizers/mps/_norm.py) | [PauliDMT](../../../src/pepsy/optimizers/pauli_dmt.py) |
| --- | --- | --- |
| Where can a norm be calculated? | At the canonical center or active span | At the common center before expanding the split factors |
| What is a local fidelity? | For orthogonal SVD projection of a unitary target, retained squared norm divided by target squared norm gives the normalized squared overlap | DMT preserves selected projected entries. The actual inner product is needed |
| What survives a long run? | Norm events, log survival, scale and physical branch records | Two running scalars and the latest gate or timestep of split reports |
| What should stay distinct? | Norm survival, fit overlap and physical normalization | Compression overlap, trace preservation, local error, positivity and error relative to exact evolution |

In [`_pauli_dmt.py`](../../../src/pepsy/operators/_pauli_dmt.py), `split_pair` holds the target matrix $A$ and returned product $B=LR$ in the same isometric frame. The exterior cancels. For raw Pauli coefficients $c_P=2^{-N}\operatorname{Tr}(P\rho)$,

$$
f=\frac{|\operatorname{Tr}({\color{blue}A}^\dagger {\color{purple}B})|^2}
{\|A\|_F^2\|B\|_F^2},
\qquad
e=2^{N/2}\|{\color{blue}A}-{\color{purple}B}\|_F.
$$

`track_overlap=True` adds one local factor product, reductions and one small host read per split. It adds no larger SVD, observer scan or full-state contraction. Existing guards can perform trace contractions independently. `_center_distances` uses the residual perpendicular to the normalized target to resolve small angular losses and accumulates log overlaps. It leaves the factors, truncation and gradients untouched. Zero operator norms make the normalized overlap undefined.

- `apply_gate` produces one split. Read `squared_hs_overlap` and `global_hs_error`.
- `apply_transfer_mpo` compiles no gates itself. It consumes the supplied channel and can make many splits. Read `bond_reports`. Enable `measure_errors=True` for exact interval distance plus peak and RMS protected RDM errors. Reconstructing every region after every cut is relatively expensive.
- `run.report.hs_error_sum` bounds the final HS distance from the same untruncated unitary sequence by the triangle inequality, up to roundoff. It can be loose. This argument requires HS-isometric steps, a common starting input and the same metric.
- `run.report.hs_overlap_product` multiplies squared overlaps of successive compressions. It measures neither the final overlap with exact evolution nor Uhlmann fidelity. For two pure projectors, squared HS overlap is the **square** of the usual pure-state fidelity. A canonical form alone does not ensure orthogonal projection.

**Two-spin counterexample.** Starting from $|00\rangle$, apply $U=\exp(-0.45i X\otimes X)$ then $U^\dagger$ with $\chi=1$. The ideal circuit is identity. Both `svd` and `direct` MPS runs gave 0.810805 at each split. Their final normalized state fidelity was 1. The two-site DMT example requested the entire pair in relaxed mode with weight 0.

| Quantity | MPS | Pauli DMT |
| --- | ---: | ---: |
| First squared norm ratio | 0.810805 | 0.828702 |
| First normalized squared overlap | 0.810805 | 0.650306 |
| Product after two gates | 0.657405 | 0.426350 |
| Final normalized squared overlap with ideal, in the respective representation | 1.000000 | 0.962720 |

**Gate order.** `_gate_transfer` combines both sides of each gate before truncation. `mode="conjugate"` implements $U\rho U^\dagger$. `mode="heisenberg"` implements $U^\dagger O U$. Reverse the gate list for the adjoint of an entire forward circuit. Explicit transfer MPOs already encode their direction. For several gates before one compression, [ordinary MPO replay](../../api/optimizers/mpo.md) offers `apply_mpo_sandwich(U)`, or supply an exact composed transfer to Pauli DMT. Intermediate ranks can grow multiplicatively. Finite-$\chi$ gatewise truncation and a single layer truncation can differ. `PauliDMT.evolve` visits adjacent chain bonds. A physical 2D gate schedule must be supplied separately from the protection regions.

## What the tests establish

**Generic inputs.** On a 2 × 3 square, 12 independent trajectories covered random pure states, mixed states, and traceless Hermitian operators, two seeds and both directions. Each used seven random two-qubit gates with spans 2, 4 and 6, optimized triple protection, $\chi=24$ and zero refinement sweeps. Across 84 updates, the tensors were bitwise identical with tracking off, on and combined with full measurements. Adjacent split metrics matched dense calculations to $2\times10^{-13}$. The largest triple error was $6.24\times10^{-14}$ even though the largest whole-operator error reached 0.569. The largest gap between the running product and actual overlap was 0.0956.

**Full 3 × 3 square.** A direct 512-component state vector verified the first two untruncated Strang steps to $3.0\times10^{-15}$ in worst four-site half trace norm. The following 40-step test used a tilted product state, $J=-1$, $h_x=1$, $\Delta t=0.05$, 36 connected four-site checks and $\chi=32$. All rows used optimized splitting with no alternating sweeps and relaxed fallback weight 100. Define $D_4$ as the final regional mean of $\frac12\|\rho_R-\rho_R^{\rm exact}\|_1$. For indefinite operators this error can exceed one.

| Protected regions | Peak strings | Relaxed splits out of 960 | $D_4$ at $\alpha=1$ | $D_4$ at $\alpha=0.375$ |
| --- | ---: | ---: | ---: | ---: |
| Triples | 20 | 0 | 0.16047 | 0.16851 |
| Triples and plaquettes | 29 | 0 | 0.17364 | 0.19300 |
| All connected four-site regions | 68 | 314 | 0.19045 | 0.20381 |

At $\alpha=1$, eight allowed refinement sweeps changed the triple result to 0.16046. The protected SVD construction gave 0.33048 in a strict comparison. For four-site regions, `rank_aware` used 18.0 s versus 8.54 s for `min_cover` and gave 0.20108. `smallest` relaxed 432 splits and gave 0.17601. Cost, protection count and final accuracy did not rank the methods in the same order. These are small diagnostics, without statistical uncertainties.

A stricter replay enabled full marginal checks on step 40. Optimized splitting raised on one gate with scaled defect $4.75\times10^{-13}$ above $2.56\times10^{-13}$. In a separate warning-mode replay, an independent dense contraction confirmed an absolute triple error of $3.14\times10^{-13}$ and a global error of 0.03839. The strict guard detected a real small deviation. Keep that threshold and enrich the error with the region and actual physical defect before changing tolerances.

## Literature and implementation

| Reference | Relevance to the implementation |
| --- | --- |
| [White et al., original DMT, Sec. III and Appendix B](https://arxiv.org/pdf/1707.01506) | Protect selected rows and columns, then truncate connected correlations. The qubit chain construction preserves contiguous triples at each successful split and spends up to eight extra rank directions. It provides no general positivity guarantee. |
| [Anand et al., lattice DMT, pp. 3 and 9–10](https://arxiv.org/pdf/2610.40776) | The nearest-neighbor three-site paths include bends. The nominal $6L_\perp+2$ budget matches the measured triple counts below. Their high-temperature transport and two-site TDVP tests address a different evolution from the weighted Strang circuit. |
| [Guha Roy and Slagle, reweighted TEBD, Sec. III](https://arxiv.org/pdf/2412.08730) | Scaling each nonidentity by $\alpha$ parallels $\gamma^{-1}$ in the reweighted basis. Scaling changes the norm being minimized. The fallback penalty in Pepsy is a separate parameter. |
| [Werner et al., locally purified tensor networks](https://arxiv.org/pdf/1412.5746) | A factorization $\rho=XX^\dagger$ enforces positivity structurally. Benchmark this separately when valid density matrices are essential. |

[`_split_scaled`](../../../src/pepsy/operators/_pauli_dmt.py) implements the protected SVD construction. [Optimized splitting](../../../src/pepsy/operators/_dmt_refine.py) also tests a Schur completion and can reuse rank left after truncation. Zero refinement sweeps still compares seeds. The resolved fixed-border result at zero cutoff is a one-cut statement. [Relaxed fallback](../../../src/pepsy/operators/_dmt_relax.py) scores trace-corrected candidates after protection fails. Weight zero still tries exact protection and keeps the trace. `check_regions=False` on the persistent driver leaves the construction and configured bond/trace checks in place. `preservation_check="raise"` alone does not turn on all marginal scans.

### Region planning and cache behavior

[The geometry helper](../../../src/pepsy/operators/pauli_dmt_geometry.py) caches immutable inventories with lattice, boundary, mapping and site order in the key. Explicit regions are needed for missing spins. The cut planner discards contained requests and indexes crossing regions. `min_cover` minimizes the number of string endpoints sufficient to fix every requested cross-cut coefficient. The numerical ranks after projection can be smaller. [`rank_aware`](../../../src/pepsy/operators/_dmt_region_selection.py) scores a limited family of covers using the live cores.

Independent enumeration matched the square-lattice helper on all five full squares below. On the 28-site graph, every one of 621,824 four-site string/cut cases had a protected endpoint. Peak counts include both trace directions. They guide capacity planning and do not certify that any particular state requires the full count.

| Snake layout | Triples | Triples + plaquettes | All connected fours | Fours, cuts above 128 |
| --- | ---: | ---: | ---: | ---: |
| 4 × 4 | 26 | 53 | 101 | 0 |
| 5 × 5 | 32 | 68 | 128 | 0 |
| 6 × 6 | 38 | 83 | 155 | 19 |
| 8 × 8 | 50 | 113 | 209 | 47 |
| 10 × 10 | 62 | 143 | 263 | 83 |
| 5 × 6, two corners removed, width 6 | 38 | 80 | 149 | 11 |
| Same graph, width 5 | 32 | 68 | 128 | 0 |

The cached objects should remain structural. Trace prefixes and suffixes are invalidated only where needed. A replay at $\chi=80$ forcing fresh trace environments and projection plans reproduced every core and split report. A normal warm step hit all 310 projection lookups. Inside 10.47 s of gate time, plan lookup took 0.0028 s, numerical region vectors 0.83 s, protected bases 0.51 s and trace-environment access 0.051 s. These timings can overlap. Reusing numerical directions across a changed core or gauge would be incorrect.

**Prototype and proposed changes, in order of use**

1. **Choose layout and protection together.** Have an MPS-style layout search score total interval splits, peak protected strings and the number of cuts over budget. On the 28-spin graph the shorter width reduced splits per step from 155 to 133 at fixed physical order. A two-step four-site pilot at $\chi=128$ reduced relaxed splits from 62 to zero. Its minimum pair eigenvalue at $t=0.1$ was worse, $-1.96\times10^{-6}$ versus $-2.16\times10^{-7}$. Check accuracy before selecting the layout.
2. **Keep a strict core of triples.** If optional plaquettes exceed the cap, first retry the original post-gate target with the strict core alone. Record which requests were removed. A general weighted fallback can perturb all selected directions. Separate the RDM sample list from the protection list so measuring an additional shape never changes the evolution.
3. **Compile by support.** In the bipartite graph all labelings of a fixed nonidentity support have identical neighbors. Use one node per support $S$ with integer capacity $(d-1)^{|S|}$ for a local alphabet of size $d$. A minimum cut selects support groups. Expand just the chosen labels in the original order. The independent prototype matched ordered outputs for 600 randomized comparisons and every cut of seven lattice/size cases. For 10 × 10 fours the busiest graph shrank from 33,057 edges to 793. Two paired builds averaged 3.83 s versus 0.218 s for the cover routine alone. Validate integer capacity limits and memory before integration.
4. **Store the two projection plans per bond with each fixed workspace.** A simulated 10 × 10 step required 198 distinct plans. The global 128-entry LRU missed 198 of 1,980 lookups even after warming. Capacity 256 yielded zero misses and reduced median four-site plan time from 65 to 5.9 ms. At 8 × 8 all 126 plans already fit. Keep a bounded fallback for changing layouts. This is a small saving compared with the matrix decompositions.
5. **Prioritize measured SVD work.** Past matched CPU profiles attributed 41–49% to SVD, 15–18% to expanded-window QR/LQ and 1.1% to center transport. Keep the thin QR/LQ and split-local Schmidt cache. Reusing an already diagonal spectrum on relaxed cuts reduced an independent $\chi=80$, weight-zero final step from 10.31 to 9.47 s. One paper/Schur choice changed and 150 of 155 reports differed despite measured observable differences below $1.3\times10^{-14}$. Keep this prototype experimental. It offers no saving on steps without relaxed splits.

### Measured cost and physical checks

Torch CPU float64, one thread, 28 sites, $\chi=80$, 269 protected regions, three transfer spans of 2, 6 and 10 sites. Mean of four runs per mode for off and tracked, one each for the more expensive controls. Timings exclude setup and readout.

| Mode | Seconds for 15 splits | Interpretation |
| --- | ---: | --- |
| Off | 1.225 | Regular interval update |
| `track_overlap=True` | 1.233 | About 0.7% difference, within observed timing variation |
| Whole-interval checks only | 2.086 | Internal probe disabling bond RDM checks |
| `measure_errors=True` | 4.113 | Per-split and whole-interval RDM and HS checks |

The historical GPU pilot at $\chi=128$ averaged 27.05 s with Pepsy's activated `gesvd` policy versus 26.10 s on two CPU threads over steps 2–4. The native CUDA pilot averaged 381.19 s with device sharing. This cannot separate driver effects from contention. No GPU measurements were repeated here. See [Torch SVD drivers](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.svd.html).

**The domain wall is a stress test.** All nine CPU trajectories finished. Each had at least one negative pair eigenvalue. Independent reconstruction of all 2,421 final four-site matrices agreed with the archived measurements. The smallest imbalance MAE was 0.001428 at $\chi=128$, weight 100. All 269 four-site operators then had eigenvalues below $-10^{-9}$, with a minimum of $-0.03467$. The smallest mean $D_4$ was 0.08710 at $\chi=80$, weight zero, with 259 negative regions. No setting demonstrated a physical final state.

The benchmark scales coefficients by $\alpha^{w(P)}$ with $\alpha=0.375$ and Pauli weight $w$. The stored basis therefore discounts squared errors by $\alpha^{2w}$. A canonical-center measurement in that basis is a **weighted** diagnostic. For physical checks undo the weighting. In the best imbalance run, normalized physical purity rose from 0.912 at $t=3$ to 1.483 at $t=3.5$ and 63.32 at $t=6$, although the last relaxed split occurred at step 8. Weights 15–28 contributed 59.93 of the final 63.32. This identifies where the excess norm resides, without establishing its cause.

Two independent contractions agreed on physical purity across 135 saved snapshots to $1.41\times10^{-14}$ relative. Monitor physical purity and the smallest eigenvalues of a sample of regions, including unprotected ones. A value above one rules out a trace-one positive density matrix. A smaller value cannot establish positivity.

## Validation scope

- Base CPU survey in the benchmark environment collected 1,172 cases. It passed 1,164, skipped four CUDA checks, had one expected unresolved float32 trace failure and failed three tests. Autoray 0.8.4 is below the required 0.9.1. Torch anomaly detection showed native SVD backward running after a change to stabilized dispatch. The Symmray import was an empty namespace.
- Loading locally installed Autoray 0.11.0 and Symmray 0.5.0 in an isolated process resolved the three failures. Quimb 1.15.0 and Torch 2.14.1 stayed fixed. The Pauli subset passed 308 with one expected failure. A post-change selection passed 411 with the same expected failure and one package-layout failure because isolated Python ignored the checkout's `PYTHONPATH`. The installed Pepsy environment passed all 58 public API and package-layout tests.
- Final [overlap regressions](../../../tests/test_pauli_dmt_overlap.py), MPS norm, MPO conjugation, interval and gradient checks passed 38 with one CUDA skip. Ruff and whitespace checks passed. The full project suite was outside this focused audit.
- Upstream compatibility was reviewed against the [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html), [Autoray](https://github.com/jcmgray/autoray), [Cotengra documentation](https://cotengra.readthedocs.io/en/latest/) and [changes](https://cotengra.readthedocs.io/en/latest/changelog.html), [Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html) and [source](https://github.com/jcmgray/symmray). The new measurement uses existing backend operations. No dependency or dispatch changes were made.
