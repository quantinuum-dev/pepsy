# One K-state Frontier update · 2026-12-24

**Keep a shared state index open.** When many states use the same slice,
contract that slice with its neighbor once and gather the smaller result.
The [example](../../../examples/sparse_frontier/hyperindex.py) compares both
orders on a four-tensor patch. No package behavior changed.

## From a sparse cut to a dense block

Let $a$ index $K$ retained assignments on $m$ legs. Store the labels
$s_{\ell a}$ and weights $w_a$ in $O(mK)$ space. The shared index $a$ enforces
the correlations between legs.

$$
{\color{purple}\widetilde T}(\mathbf r)
=\sum_{a=1}^K {\color{green}w_a}
\prod_{\ell=1}^m {\color{blue}\delta_{r_\ell,s_{\ell a}}}.
$$

For a dense tensor $T_{xzy}$ with old indices $x,z$ and one new leg
$y$ of dimension $D$, read `T[x, z, :]` with paired integer arrays of
length $K$. This gives a $K\times D$ block without building the delta
tensors. Other live indices stay in the label table. For $b$ new legs,
the number of branches can reach $K\prod_{j=1}^b D_j$.

For the example patch, the rows of $A,C,H$ share a hyperindex $a$.
The new leg $y$ occurs on both $C$ and $H$ and continues beyond the patch.
Keep **both** open with `output_inds=("a", "y")`.

$$
{\color{blue}P_{ay}}=H_{x_a y}
\sum_{ij} A_{x_a i} B_{ij} C_{z_a j y},
\qquad
{\color{purple}M_{gy}}=\sum_{a:g(a)=g} {\color{green}w_a}\,P_{ay}.
$$

Here $g(a)$ is the complete surviving old assignment, including any
hyperindex with another occurrence later. Merge equal $(g,y)$ before
ranking. The example gives $8\times4=32$ branches, 16 distinct labels
and 8 retained rows. With no pruning the update is exact for the supplied
sparse input.

## Which contraction order saves work?

The [current kernel](../../../src/pepsy/boundary/_frontier_kernels.py)
already groups repeated joint inputs for multi-tensor patches. It gathers
the touched legs before [local path search](../../../src/pepsy/boundary/patches.py).
All $(x_a,z_a)$ pairs here are distinct. Only $U$ values of $z_a$ occur.

- **Gather first.** Quimb sees $A[x],B,C[z],H[x]$ and contracts $A[x]B$ first.
- **Contract first.** Compute $R_{ziy}=\sum_j B_{ij}C_{zjy}$ for the $U$
  requested slices. Gather $R[z]$ using the inverse row map, then contract
  with $A[x]$ and $H[x]$. The large $j$ leg has disappeared before expansion.

For dimensions $I,J$ of $i,j$, Cotengra's operation counts for these paths are

$$
{\color{blue}W_{\rm gather}}=K(IJ+JD+D),\qquad
{\color{purple}W_{\rm contract}}=UIJD+K(ID+D).
$$

Contracting first uses fewer arithmetic operations when

$$
{\color{purple}\frac{U}{K}} < {\color{blue}\frac{1}{D}+\frac{1}{I}-\frac{1}{J}}.
$$

For the dimensions below, the threshold is about $0.371$. This predicts
the cheaper path for these shapes. Runtime also depends on memory traffic
and the cost of finding the unique rows.

For a larger patch, estimate each subtree's distinct assignments on just
the old legs it reads. Reuse its output for those assignments, mapping
back to the parent rows when subtrees meet. This is a proposed ordering
heuristic. Account for the additional indexing and memory before choosing
it. A dense optimizer given arrays already expanded to $K$ cannot see
which rows came from the same slice.

## Measurements

Run the example from the repository root in the project environment.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python examples/sparse_frontier/hyperindex.py
```

| $K$ | $U$ | Gather first, ms | Contract first, ms | Max absolute error vs row reference |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 10 | 0.110 | 0.190 | $1.14\times10^{-13}$ |
| 64 | 26 | 0.156 | 0.247 | $2.27\times10^{-13}$ |
| 1024 | 32 | 1.140 | 0.429 | $2.27\times10^{-13}$ |

Uniform random float64 inputs, seed 42, $|x|=256$, $|z|=32$, $I=8$,
$J=256$, $D=4$. Warm CPU medians of 11 sets of ten calls include gathers,
network construction and local contraction with `optimize="optimal"` on
these small patches. Timings exclude weighting, merging, pruning and global
order search. At $K=1024$ the gathered $C[z]$ has 1,048,576 entries.
The alternative gathers 32,768 entries of $C$ and then 32,768 of $R$.
Peak memory was unmeasured.

## Follow-up probe with Cotengra

**Reuse candidate trees and rescore their nodes.** An in-memory probe
used [HyperOptimizer's callable objective](https://cotengra.readthedocs.io/en/latest/autoapi/cotengra/hyperoptimizers/hyper/index.html#cotengra.hyperoptimizers.hyper.HyperOptimizer)
on `ai,ij,ajy,ay->ay`. Label the leaves with the old legs they read,
respectively $\{x\},\varnothing,\{z\},\{x\}$. At each merge take the
union. For a node $v$ with the shared output $a$, estimate work by

$$
{\color{purple}W_v} = {\color{blue}U_v}\,\frac{F_v}{K}.
$$

Here $F_v$ is the dense cost from `tree.get_flops(v)`.
$U_v$ counts distinct projections of the retained assignments on that
union. Nodes independent of $a$ keep their dense cost. For this patch each
tree's sum is linear in $1,U_x,U_z,U_{xz}$ with $U_{xz}=K$ by construction.
Cache the four coefficients, then refresh the counts as the assignments change.
The execution still needs row grouping and inverse gathers at subtree joins.

With the same seed and shapes, all 15 binary orders could be rescored
including counting $x,z$ in 10, 13 and 60 microseconds for the three
budgets. A fresh 32-trial search took 3.5–3.7 ms (median of 11 searches,
greedy and random methods, no refinement or slicing). It sometimes missed
the best arithmetic score at small $K$. Exhaustive scoring chose $AB$
first at 16 and 64, and $BC$ first at 1024. A separate grouped execution
of these paths agreed with the row reference within $2.3\times10^{-13}$.

At $K=64$ with $x_a=a$ and $z_a=0$ for all rows, grouping $z$ first
minimized the arithmetic score but took about 217 microseconds versus
175 for direct gathering. Include grouping and dispatch costs when
choosing a kernel. These timings are local CPU probes. General sparse
execution and automatic order selection remain proposals.

## Scope and dependencies

- **Adopt** the existing [scalar sweep and Quimb adapter](../../api/boundary/sweeps.md#sparse-frontier-sweeps-experimental)
  for closed nonnegative NumPy networks. Use a dense optimizer for the local
  open output. The adapter searches a singleton sweep for a scalar.
- **Prototype** delayed gathering in the example only. Its tiny scalar check
  uses ordinary weights. Pepsy retains nonnegative weights in log space.
- **Defer** automatic subtree selection and accelerator or graded execution.
  No compatibility shim or dependency change.

Checked Python 3.12.16, NumPy 2.5.5, Quimb 1.16.0, Cotengra 0.8.4,
Autoray 0.11.0 and Symmray 0.5.0. Cotengrust was absent. Inspected
`TensorNetwork.contract`, `contraction_tree`, `ContractionTree.get_contractor`,
tree costs and NumPy dispatch. Reviewed the [Quimb contraction guide](https://quimb.readthedocs.io/en/latest/tensor/tensor-contraction.html),
[changelog](https://quimb.readthedocs.io/en/latest/changelog.html),
[Cotengra guide](https://cotengra.readthedocs.io/en/latest/),
[changelog](https://cotengra.readthedocs.io/en/latest/changelog.html),
[Autoray](https://github.com/jcmgray/autoray),
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html)
and [repository](https://github.com/jcmgray/symmray).
