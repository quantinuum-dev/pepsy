"""Compare packed CuPy hopping, phases and normalized readouts to CPU double."""

import numpy as np
import pytest

from pepsy.operators import ClusterLattice
from pepsy.optimizers import FermionicCoreSimulator


@pytest.mark.optional
@pytest.mark.parametrize("storage", ["scaled-fp16", "int12"])
@pytest.mark.parametrize("block_size", [32, 256])
@pytest.mark.parametrize("repack", ["gate", "spin"])
def test_packed_cuda_sector(storage, block_size, repack, monkeypatch):
    cp = pytest.importorskip("cupy")
    try:
        if not cp.cuda.runtime.getDeviceCount() or cp.cuda.runtime.is_hip:
            pytest.skip("Requires a CUDA device")
    except RuntimeError:
        pytest.skip("CUDA runtime unavailable")
    current = cp.cuda.runtime.getDevice()
    if repack == "spin":
        from pepsy.optimizers.ccs import _fermion_packed

        # Force several writes, including a partial block on the final strip.
        monkeypatch.setattr(_fermion_packed, "_SWEEP_LIMIT", 462 * block_size)
    packing = dict(storage=storage, block_size=block_size, repack=repack)
    # Unequal determinant counts, incomplete scale groups, directed edge
    # crossing other modes, and nonuniform phases on the same circuit.
    options = dict(
        initial_state=[(0, 1), (1, 0)] * 4 + [(0, 1), (0, 0), (0, 0)],
        core_size=11,
        lattice=ClusterLattice(11, tuple((i + 1, i) for i in range(10)) + ((0, 10),)),
        t=1.1,
        U=np.linspace(-2, 1.2, 11),
        peierls_angle=np.linspace(-0.3, 0.2, 11),
    )
    reference = FermionicCoreSimulator(**options)
    target = reference.run(0.23, steps=3)
    cpu = FermionicCoreSimulator(**options, **packing)
    rounded = cpu.run(0.23, steps=3)
    cpu_parent = cpu.run_parent(0.23, (1, 2), steps=3, bath_order=1)
    parent = reference.run_parent(0.23, (1, 2), steps=3, bath_order=1)
    with cp.cuda.Stream(non_blocking=True):
        sim = FermionicCoreSimulator(**options, **packing, device="cuda")
        series = sim.run_trajectory(0.23, steps=3, read_steps=[0, 3])
        np.testing.assert_array_equal(series[0].occupations, np.ravel(options["initial_state"]))
        # Separate accumulated quantization error on this ring from the
        # much smaller CPU/CUDA difference due to single precision rounding.
        tol = 2e-3 if storage == "int12" else 5e-4
        actual_joint = series[3].joint_occupations
        np.testing.assert_allclose(actual_joint, target.joint_occupations, atol=tol, rtol=0)
        np.testing.assert_allclose(actual_joint, rounded.joint_occupations, atol=1e-4, rtol=0)
        np.testing.assert_allclose(series[3].diagnostics()["number_variances"], 0, atol=5e-14)
        actual = sim.run_parent(0.23, (1, 2), steps=3, bath_order=1)
        np.testing.assert_allclose(
            actual.joint_occupations, parent.joint_occupations, atol=tol, rtol=0
        )
        np.testing.assert_allclose(
            actual.joint_occupations, cpu_parent.joint_occupations, atol=2e-6, rtol=0
        )
        # Also cover the popcount-based uniform-U path and mirrored order.
        chain = dict(
            initial_state=options["initial_state"], core_size=11, t=1, U=-2, formula="mirrored"
        )
        exact = FermionicCoreSimulator(**chain).run(0.2, steps=3)
        approx = FermionicCoreSimulator(**chain, **packing, device="cuda")
        np.testing.assert_allclose(
            approx.run(0.2, steps=3).joint_occupations, exact.joint_occupations, atol=1e-3, rtol=0
        )
    assert cp.cuda.runtime.getDevice() == current
