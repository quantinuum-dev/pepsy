# Reusable Ising light-cone contractions

The original evaluator expanded every transfer over all $4^{|A|}$ ordered
ket–bra configurations of a patch $A$. The cached evaluator retains one
four-dimensional label per patch site. An exterior site adjacent to $k$
retained sites depends only on their $k$ labels. Trace out the exterior
physical index locally to get a tensor with $4^k$ physical entries per MPO
bond pair. One tensor per `(site, k)` is sufficient for a given input MPO.

Consecutive inactive sites use cached trace intervals. Products that start at
the same site share partial products. The $4\times4$ benchmark uses 48
boundary tensors and 59 trace intervals for all 1,064 patches. These
numerical intermediates are rebuilt for each input MPO.

Cotengra compiles exact contraction expressions for the reduced networks, with
relative chain labels and a cache key containing the ordered inputs, outputs,
and operand shapes. The expression cache holds up to 4,096 entries. Default
planning uses a reusable hyper-optimizer at nontrivial bond sizes and greedy
search for rank-one product MPOs. Pass a disk-backed reusable optimizer to
share paths across processes. [API example](../../api/fitting/local.md#fit-exact-circuit-rdms-directly)

## Validation

- Path caching survives in-place tensor changes and return to an earlier bond
  layout. The updated RDMs and dense mixed-state references exercised periodic
  seams and reordered patches. A second instance read persistent Cotengra
  paths in cache-only mode and gave matching RDMs.
- The old batched-transfer and cached Cotengra targets differed by at most
  $3.9\times10^{-16}$ in Frobenius norm over all 1,064 four- and five-site
  patches of the same bond-16 mixed MPO.
- On 43 sampled rank-16 cone layouts, the default hyper-optimizer reduced the
  modeled total count from 24.9 million to 15.4 million FLOPs compared with
  Cotengra greedy. Both had a median largest intermediate of 4,096 elements.

In the single-threaded 20-step trajectory, median target time over steps
3–20 fell from 11.50 s to 0.148 s. Median full-step time on those steps fell
from 17.59 s to 6.02 s. Total measured update time was 189 s with caching and
360 s with the earlier transfer evaluator. Target construction took 0.314 s
for the initial product layout and 53.9 s when it searched the first rank-16
layout. All 1,064 expressions were reused on every subsequent step. The
iterative fits produced slightly different trajectories, although the target
comparison on the same input MPO agreed to roundoff.

## Compatibility

Adopted the public array-expression and reusable-optimizer APIs in Cotengra
0.8.4 with Quimb 1.15.0 and Autoray 0.8.4. Cotengrust 0.2.1 remains optional
for search through Pepsy’s existing optimizer factory. The contraction path
works on dense NumPy MPOs and leaves Symmray sectors outside its scope.
[Cotengra API](https://cotengra.readthedocs.io/en/stable/autoapi/cotengra/index.html),
[Cotengra changelog](https://cotengra.readthedocs.io/en/latest/changelog.html),
[Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html),
[Autoray](https://github.com/jcmgray/autoray),
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
