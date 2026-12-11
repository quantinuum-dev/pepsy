"""Fit exact 2D circuit RDMs with an independent compressed MPS reference."""

import argparse
from contextlib import nullcontext

import numpy as np
import quimb.tensor as qtn

from pepsy.backends import backend_cupy, backend_jax, backend_numpy, backend_torch
from pepsy.fitting import DensityFit
from pepsy.operators import ClusterLattice
from pepsy.tensors import OneDMap


def run(backend, autodiff_backend=None):
    chi, dt = 2, .15
    lattice = ClusterLattice.square(2, 3)
    mapper = OneDMap(2, 3, mode="snake")
    rx = np.array([[np.cos(dt / 2), -1j * np.sin(dt / 2)],
                   [-1j * np.sin(dt / 2), np.cos(dt / 2)]])
    zz = np.diag(np.exp(-1j * dt * np.array([1., -1., -1., 1.])))
    onsite = [(rx, (site,)) for site in lattice.sites]
    gates = onsite + [(zz, edge) for edge in lattice.edges] + onsite
    if backend == "torch":
        import torch

        to_backend = backend_torch(dtype=torch.complex128)
    elif backend == "jax":
        to_backend = backend_jax(dtype="complex128")
    elif backend == "cupy":
        to_backend = backend_cupy(dtype="complex128")
    else:
        to_backend = backend_numpy(dtype=np.complex128)
    gates = [(to_backend(gate), sites) for gate, sites in gates]
    fit = DensityFit(chi, mapper=mapper, lattice=lattice, patch_size=2, local_slack=0., n_steps=10,
                     refine_steps=6, warmup_sweeps=2, contraction_opt="greedy", autodiff_backend=autodiff_backend)
    psi = qtn.MPS_computational_state("0" * len(lattice.sites), dtype="complex128")
    psi.apply_to_arrays(to_backend)
    for step in range(3):
        psi, info = fit.run(psi, gates=gates, reference_rdms=False, reference_max_bond=2 * chi, return_info=True)
        print(f"backend={backend} step={step + 1} bond={psi.max_bond()} "
              f"RDM_error={info['density_error']:.6g} "
              f"reference_fidelity={info['fidelity']:.6g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("numpy", "torch", "jax", "cupy"), default="numpy")
    parser.add_argument("--autodiff-backend", choices=("torch", "jax"), help="autodiff framework for CuPy input")
    args = parser.parse_args()
    context = nullcontext()
    if args.backend == "jax":
        import jax

        context = jax.enable_x64()
    with context:
        run(args.backend, args.autodiff_backend)


if __name__ == "__main__":
    main()
