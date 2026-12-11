# DensityFit with one capped MPS target

On one saved periodic 4×4 Ising Strang step, the bond-64 replay matched
all 96 connected three-site RDMs with squared fidelity above 0.99994.
The input was the bond-16 MPS at $t|J|=1$ from the Pepsy Examples gate
granularity study. The step applies 64 gates at $\Delta t |J|=0.25$.
The exact dense step reproduced the archived dense vector.

| Replay | Lowest compression fidelity | Product of compression fidelities | Exact global fidelity | Lowest exact patch fidelity | Mean squared RDM error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 0.99863548 | 0.99436211 | 0.99464986 | 0.99994261 | $1.24781\times10^{-5}$ |
| DMRG | 0.99861323 | 0.99435998 | 0.99464861 | 0.99994441 | $1.24266\times10^{-5}$ |

Both NumPy replays recorded 32 compression events. The exact patch fidelity
is squared Uhlmann fidelity between the replay RDM and the exact evolved
ket's RDM. The mean squared RDM error averages the squared Frobenius
distance over the same patches. The fit minimizes

$$
\mathcal L(\psi)=
1-F({\color{blue}\widetilde\phi_{64}},\psi)
+ \frac{4}{96}\sum_A
\left\|\rho_A(\psi)-{\color{blue}\rho_A(\widetilde\phi_{64})}\right\|_F^2 .
$$

Three L-BFGS-B iterations on Torch CPU with the direct reference reduced
this loss from $0.07256332$ to $0.07219878$. The output had bond dimension 16
and norm one. Its mean squared patch error was $8.09901\times10^{-4}$
against the capped reference and $9.94748\times10^{-4}$ against exact
evolution. These measurements cover a single step from the saved state.

The implementation adopts the existing MPS replay and norm-event APIs and
the standalone-MPS DensityFit objective. The checks used Quimb 1.15.0,
Autoray 0.8.4, Cotengra 0.8.5.dev2+g6d7f7578b, Symmray 0.5.1.dev5+g2105c828f,
JAX 0.11.2 and Torch 2.14.1+cu126. [Quimb changelog](https://quimb.readthedocs.io/en/latest/changelog.html),
[Autoray](https://github.com/jcmgray/autoray),
[Cotengra documentation](https://cotengra.readthedocs.io/en/latest/),
[Cotengra changelog](https://cotengra.readthedocs.io/en/latest/changelog.html),
[Symmray arrays](https://symmray.readthedocs.io/en/latest/abelian_arrays.html),
[Symmray](https://github.com/jcmgray/symmray).
