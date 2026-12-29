"""Compare Pepsy's isolated coherent cores, Pauli DMT and MPS on one small circuit."""

import numpy as np

from pepsy.operators import ClusterLattice, PauliMPO, square_lattice_dmt_regions
from pepsy.optimizers import CoherentCoreSimulator, MpsOptimizer, PauliDMT
from pepsy.tensors import OneDMap, ps_to_mps


def compare(steps=3):
    """Return <M_Z²> for each period and check agreement at full capacity."""
    lattice = ClusterLattice.square(2, 3)
    mapper = OneDMap(2, 3)
    regions = square_lattice_dmt_regions(2, 3, mapper=mapper, region_size=3)
    n = len(lattice.sites)
    psi = ps_to_mps(n, theta=np.pi / 4)
    plus = np.array([0.5, 0.5, 0.0, 0.0])[None, None, :]
    rho = PauliMPO.from_pauli_cores([plus] * n)
    observable = PauliMPO.collective_z_squared(n)

    # Prepare one symmetric Ising step. All drivers receive the very same
    # chain positions, gate orientations, rotation signs and order.
    geometry = dict(lattice=lattice, mapper=mapper)
    model = CoherentCoreSimulator(psi, hamiltonian=-1.0, core_size=n, **geometry)
    gates = list(model.ising_gates([(0.0, 1.0, 0.65), (0.05, 1.0, 0.65)], dt=0.05))
    small = CoherentCoreSimulator(
        psi,
        gates,
        core_size=3,
        regions=regions,
        diagnostics=True,
        reconstruction="log",
        **geometry,
    )
    full = CoherentCoreSimulator(psi, gates, core_size=n, **geometry)
    pauli = PauliDMT(rho, gates, max_bond=64, regions=regions, truncation="protected-svd")
    mps = MpsOptimizer(psi, gates, chi=8, mode="svd", contraction_opt="greedy")

    rows = []
    for step in range(1, steps + 1):
        local, info = small.run(return_info=True)
        exact = full.run()
        pauli.run()
        mps.run(cutoff=0.0, progbar=False)
        dmt_value = float(observable.inner(pauli.physical_state).real)
        mps_value = float(observable.expectation(mps.p, contraction_opt="greedy").real)
        np.testing.assert_allclose([dmt_value, mps_value], exact.z_sq, rtol=0, atol=2e-12)
        rows.append(
            (step, local.z_sq, exact.z_sq, dmt_value, mps_value, info["max_overlap_disagreement"])
        )
    return rows


if __name__ == "__main__":
    print("step   log q=3   full q=6   Pauli DMT       MPS   max ZZ disagreement")
    for step, *values in compare():
        print(f"{step:4d}", *(f"{x:10.6f}" for x in values))
