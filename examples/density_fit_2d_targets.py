"""Fit exact 2D circuit RDMs with an independent compressed MPS reference."""

import argparse
from contextlib import nullcontext

import numpy as np
import quimb.tensor as qtn

from pepsy.backends import backend_jax, backend_numpy, backend_torch
from pepsy.fitting import DensityFit
from pepsy.operators import CircuitLightCone
from pepsy.optimizers.mps import build_mps_reference


def run(backend):
    length, chi, dt = 6, 2, .15
    edges = ((0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5))
    rx = np.array([[np.cos(dt / 2), -1j * np.sin(dt / 2)],
                   [-1j * np.sin(dt / 2), np.cos(dt / 2)]])
    zz = np.diag(np.exp(-1j * dt * np.array([1., -1., -1., 1.])))
    onsite = [(rx, (site,)) for site in range(length)]
    gates = onsite + [(zz, edge) for edge in edges] + onsite
    if backend == "torch":
        import torch

        to_backend = backend_torch(dtype=torch.complex128)
    elif backend == "jax":
        to_backend = backend_jax(dtype="complex128")
    else:
        to_backend = backend_numpy(dtype=np.complex128)
    gates = [(to_backend(gate), sites) for gate, sites in gates]
    cone = CircuitLightCone(length, gates, edges, contraction_opt="greedy")
    fit = DensityFit(chi, patches=edges, local_slack=0., n_steps=10,
                     refine_steps=6, warmup_sweeps=2, contraction_opt="greedy")
    psi = qtn.MPS_computational_state("0" * length, dtype="complex128")
    psi.apply_to_arrays(to_backend)
    for step in range(3):
        # Both targets use the same unchanged input snapshot. Local targets
        # never come from the compressed global-reference MPS.
        targets = cone(psi)
        reference = build_mps_reference(psi, gates, max_bond=2 * chi, contraction_opt="greedy")
        psi, info = fit.run(psi, rdm_targets=targets, global_target=reference, return_info=True)
        print(f"backend={backend} step={step + 1} bond={psi.max_bond()} "
              f"RDM_error={info['density_error']:.6g} "
              f"reference_fidelity={info['fidelity']:.6g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("numpy", "torch", "jax"), default="numpy")
    args = parser.parse_args()
    context = nullcontext()
    if args.backend == "jax":
        import jax

        context = jax.enable_x64()
    with context:
        run(args.backend)


if __name__ == "__main__":
    main()
