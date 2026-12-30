# Why the fermionic overlap covariance can be indefinite

Two different effects dominate in the mirrored Hubbard chain. On 16 sites
at width 14 the Bernoulli diagonal causes the negative spectrum. On 60
sites at the worst measured time for each of widths 14, 16 and 18, the
signed regional sum is itself indefinite. Both effects occur in native
precision.

## Two sources

For a raw [overlap readout](../../api/optimizers/fermionic_ccs.md#compare-the-two-expansions),
write $A$ for the signed sum of regional covariances extended by zeros,
$C$ for the reported covariance and $s(i)$ for the spin of mode $i$.
[Eqs. 19–21](https://arxiv.org/pdf/2612.29058#page=5) give

$$
C={\color{blue}A}+{\color{purple}\operatorname{diag}(\delta)},\qquad
\delta_i=\sum_R a_R n_{i,R}^2-n_i^2
        =\sum_{j:s(j)=s(i)} C_{ij}.
$$

Here $n_{i,R}$ and $n_i$ are the regional and reconstructed means.
Each normalized regional covariance annihilates both spin indicators
because both spin populations are fixed. Zero extension preserves this
identity for any shape, disconnected components and any initial Fock
occupations. The last sum therefore recovers the diagonal change
without storing regional results. Opposite-spin row sums should vanish.

For a regional state of squared norm $z$ and **unnormalized** moments,
the spin-$s$ row sum acquires the extra term
$n_{i,R}N_s(R)(1-z)$. This biases the split when signed weights
amplify norm drift. The opposite-spin residual can flag drift but can
miss cancellations. The maximum absolute residual over all reported
chain trajectories was below $6\times10^{-13}$.

For a unit eigenvector $x$ of the smallest eigenvalue, the
[diagnostic](../../../src/pepsy/optimizers/ccs/_fermion_covariance.py)
computes

$$
\lambda_{\min}(C)=
{\color{blue}x^\mathsf{T} A x}+
{\color{purple}\sum_i\delta_i x_i^2}.
$$

The contributions use the same direction. Individual terms may vary
within a degenerate eigenspace. The code also reports $\lambda_{\min}(A)$.
All checks leave the moments unchanged.

### A three-site example

Start with a single up particle in the middle, $U=0$, $Jt=\pi/6$ and
two width-2 cores. Each leaves the center occupied with probability
$3/4$. The singleton intersection has zero covariance. The signed sum
is positive semidefinite, with middle variance $2(3/4)(1/4)=3/8$.
The reconstructed middle mean is $3/4+3/4-1=1/2$, so the required
variance is $1/4$. The diagonal shift of $-1/8$ makes the total up
variance negative. This [test](../../../tests/test_ccs_hubbard_covariance.py)
needs neither interactions nor quantization.

## A lower bound on covariance error

Let $P$ project off the two number directions. Every covariance $T$ of a
state with fixed spin populations satisfies $PTP=T$ and $T\succeq0$.
Writing $m$ for the mode count and $B_-$ for the negative spectral part
of $B$, the nearest matrix satisfying these two constraints is the
positive part of $PCP$. Removing number components and discarding negative
eigenvalues have orthogonal residuals. Thus

$$
{\color{blue}b}=
\frac{\sqrt{\|C-PCP\|_F^2+\|(PCP)_-\|_F^2}}{m}
\le {\color{purple}\frac{\|C-T\|_F}{m}}.
$$

This lower bound includes **every covariance entry**, including the
diagonal. It does not bound the distinct-pair joint occupation error
of Table III. If $b$ exceeds the required RMS tolerance beyond roundoff,
the raw estimate fails that target. A small $b$ can coexist with large
errors. Projection onto the constraints can make the bound vanish.

## A separate lower bound for distinct pairs

For the Table III observable, let $q$ contain the $p=m(m-1)/2$
distinct joint occupations. Assume a target with the same two fixed
spin populations and total particle number $N$. If $N<2$ every
pair is zero. For a completely filled system every pair is one.
Otherwise, form a symmetric matrix $Q$ with upper triangle $q$
and zero diagonal. For any exact target, summing over the other
occupied modes gives the means $u=Q\mathbf 1/(N-1)$.

Choose the raw occupations as a fixed center $a$, removing any
roundoff in the two population sums. For every physical pair vector
$q_*$, the affine matrix

$$
M(q)=Q+\operatorname{diag}(u)-ua^\mathsf{T}-au^\mathsf{T}+aa^\mathsf{T}
$$

evaluated at $q_*$ is the second moment of the occupation vector
about $a$. It is PSD and annihilates both number directions even if
$a$ differs from the true means. Write $R=M(q)-(PM(q)P)_+$ for the
projection residual at the estimate. By orthogonality to the positive
part and nonpositive inner product with any matrix in the cone,

$$
\|R\|_F^2\le\langle R,M(q)-M(q_*)\rangle
=g^\mathsf{T}(q-q_*),\qquad
g_{ij}=2R_{ij}+h_i+h_j,\quad
h_i=\frac{R_{ii}-2(Ra)_i}{N-1}.
$$

The two terms in $h$ account for changing the recovered diagonal
and the two outer products. Applying Cauchy–Schwarz gives

$$
{\color{blue}\frac{\|R\|_F^2}{\sqrt{p}\|g\|_2}}
\le {\color{purple}\frac{\|q-q_*\|_2}{\sqrt p}}.
$$

The implementation returns zero for a negligible residual or zero
normal. Both counts must be within $10^{-8}$ of physical integers.
The [tests](../../../tests/test_ccs_hubbard_covariance.py) include
mixtures of Fock states with biased means and exact pairs, unequal
spin counts, and comparisons against a complete eight-site circuit.

On 16 sites this bound never exceeded the actual pair error in 120
comparisons. At width 14 the pooled bound was 0.000160 and measured
pair RMSE was 0.004697. On 60 sites the maximum bound over 30 times
was 0.002138, 0.001776 and 0.001050 at widths 14, 16 and 18 with
uncompressed storage. The bound alone ruled out $10^{-3}$ accuracy
at **7, 3 and 1** times respectively. These are per-time statements.
They impose no such threshold on the pooled 26-time TDVP comparison.

## Width and time checks

We used the [same mirrored circuit](2026-12-30-fermionic-convergence.md#protocol)
with $U/J=-2$ and 30 nonzero readouts at $Jt=0.2,\ldots,6$. On 16 sites,
new CPU double-precision overlap calculations agree with the earlier
joint moments to $6.3\times10^{-15}$. The reference is the earlier
full 16-site sector in double precision. First steps indicate eigenvalues
below $-10^{-8}$. Both RMS columns pool all times. The final column counts
steps exceeding $10^{-3}$ by the lower bound and by the measured error.

| Width | First step for $C$ | First step for $A$ | RMS of $b$ | Covariance RMSE | Flagged / actual |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 4 | 11 | 0.013749 | 0.031326 | 19 / 23 |
| 10 | 6 | 15 | 0.001298 | 0.015264 | 10 / 20 |
| 12 | 8 | 17 | 0.000410 | 0.008127 | 0 / 17 |
| 14 | 10 | — | 0.000192 | 0.004592 | 0 / 14 |

At width 14, step 27 gave the most negative eigenvalue, $-0.004548$.
The directional contributions were $+0.000475$ and $-0.005023$.

For the [60-site trajectories](2026-12-30-fermionic-convergence.md#width-18-and-the-tdvp-comparison)
we evaluated the most negative eigenvalue at each width. Widths 14 and
16 used double precision. The last two rows use scaled FP16 with blocks
of 256 and the earlier uncompressed complex64 control. The edge column
sums $x_i C_{ij}x_j$ over both orders of all spin pairs at separations
$W-2$ and $W-1$. These terms are already included in the signed column.

| Width | $Jt$ | Signed | Diagonal | Minimum | Edge | $b$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 14 | 4.0 | −0.176819 | −0.000301 | −0.177119 | −0.279851 | 0.002093 |
| 16 | 4.6 | −0.145510 | −0.000110 | −0.145620 | −0.254491 | 0.001742 |
| 18 FP16 | 5.2 | −0.094537 | −0.000175 | −0.094711 | −0.241338 | 0.001029 |
| 18 control | 5.2 | −0.094547 | −0.000177 | −0.094724 | −0.241335 | 0.001030 |

At width 14 and $Jt=4$, the 47 positive intervals contribute $+2.224228$
and the 46 intersections contribute $-2.401046$ along $x$. All four
pair outcomes pass their bounds. Directly summing saved interval
covariances and adding Eq. 21 reproduced $C$ within $2.3\times10^{-15}$
in this case, the 16-site width-14 example and width-18 FP16 at $Jt=5.2$.
For these inputs, a large negative edge term motivates testing wider
intervals. It does not establish that deleting selected entries will
restore positivity.

On the [4×4 vacancy circuit](2026-12-29-hubbard-ccs.md#square-lattice-at-π-flux)
at $Jt=1.2$, all five signed matrices were positive semidefinite within
$3\times10^{-14}$. F0, F1, F2 and F4 acquired negative eigenvalues after
the diagonal correction. F3 had a positive minimum of $5.50\times10^{-6}$
but still violated fixed-number constraints. Its $b$ was
$2.15\times10^{-6}$ and the measured covariance RMSE against the full
circuit was $5.63\times10^{-5}$.

## Reproduce

Use raw [Hubbard archives](../../../examples/ccs_hubbard.py). The full
16-site run requires several GiB of memory. The [offline scorer](../../../examples/ccs_hubbard_covariance.py)
checks matching times and site order when given a reference.

```bash
for w in 8 10 12 14 16; do
    python -m examples.ccs_hubbard --case chain16 --core-size "$w" \
        --max-sector-size 268435456 --output "w$w.npz" > "w$w.csv"
done
python -m examples.ccs_hubbard_covariance w8.npz w10.npz w12.npz w14.npz \
    --reference w16.npz > covariance16.csv
python -m examples.ccs_hubbard --case chain60 --core-size 14 \
    --max-sector-size 16777216 --output chain60.npz > chain60.csv
python -m examples.ccs_hubbard_covariance chain60.npz > covariance60.csv
```
