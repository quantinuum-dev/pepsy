# Exact Ising light-cone RDMs

For a symmetric step with onsite $R=e^{-ixX}$ and commuting $ZZ$ angle
$\vartheta$, write $\widetilde\rho=R^{\otimes N}\rho(R^{\dagger})^{\otimes N}$.
For patch basis configurations $a,b$ and exterior trace configuration $z$,
each crossing edge $ij$ with $i\in A$ contributes
$e^{-i\vartheta (a_i-b_i)z_j}$. Edges wholly outside $A$ cancel, and interior
edges contribute a phase depending only on $a,b$. The MPO contraction uses
ordinary trace transfers outside the patch and its physical nearest neighbors.
The final onsite rotations act on the retained patch matrix.

`IsingLightCone` caches patch selectors and boundary phase weights. It contracts
the MPO once per target panel and returns normalized physical matrices in the
declared patch order. `DensityFit.run(..., rdm_targets=...)` uses these matrices as
fixed numerical inputs. On the qubit JAX route it batches the candidate readouts
with cached interval contractions within each objective call. The Torch route
uses the standard network readout. Short-patch constraints and larger-patch
refinement use the existing SciPy solver.

## Compatibility

- Adopted core access and site indexing from installed Quimb 1.15.0 and the
  existing Autoray 0.8.4 backend dispatch. Cotengra 0.8.4 continues to serve
  the general network contractions. The batched candidate readout uses JAX
  0.8.2 linear algebra and the existing SciPy 1.18.0 constrained solver.
  [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html),
  [Autoray](https://github.com/jcmgray/autoray),
  [Cotengra guide](https://cotengra.readthedocs.io/en/latest/),
  [Cotengra changelog](https://cotengra.readthedocs.io/en/latest/changelog.html)
- Deferred block-sparse targets. Installed Symmray 0.5.1.dev5+g2105c828f uses
  charge-aware block indices. The light-cone plan operates on dense NumPy
  qubit MPOs. [Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html),
  [Symmray source](https://github.com/jcmgray/symmray)

## Validation

- A dense mixed-state reference exercises periodic seam edges, reordered
  patches, whole-system patches, and changing data on the same plan.
- The JAX and Torch fits agree with independent dense patch errors and retain
  the short-patch bound while refining a larger-patch objective.
- On the periodic $4\times4$ torus, the 280 four-site and 784 five-site targets
  from a bond-13 mixed MPO agree with exact statevector evolution of its pure
  components. Maximum Frobenius errors are $1.17\times10^{-15}$ and
  $8.43\times10^{-16}$, respectively.

See the [public examples](../../api/fitting/local.md#fit-exact-circuit-rdms-directly)
and the [dense light-cone tests](../../../tests/test_ising_lightcone.py).
