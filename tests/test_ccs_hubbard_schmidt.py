"""Check sector rank limits against full Fock matrices and two-site dynamics."""

import numpy as np
import pytest

from examples.ccs_hubbard_schmidt import study, weights
from pepsy.optimizers.ccs._fermion_sector import _Basis


def test_charge_resolved_weights_match_site_major_fock_svd():
    up = _Basis((1, 0, 0, 1, 0))
    down = _Basis((0, 1, 1, 1, 0))
    rng = np.random.default_rng(604)
    ket = rng.normal(size=(10, 10)) + 1j * rng.normal(size=(10, 10))
    ket /= np.linalg.norm(ket)
    # Change all-up then all-down ordering to interleaved site order,
    # including every transposition of two occupied modes.
    dense = np.zeros((2,) * 10, dtype=complex)
    for i, u in enumerate(up.occupations.astype(int)):
        for j, d in enumerate(down.occupations.astype(int)):
            mode = tuple(np.column_stack((u, d)).ravel())
            swaps = sum(d[k] * u[k + 1 :].sum() for k in range(5))
            dense[mode] = (-1) ** swaps * ket[i, j]
    for cut in range(1, 5):
        exact = np.linalg.svd(dense.reshape(4**cut, -1), compute_uv=False) ** 2
        actual = weights(ket, up.occupations, down.occupations, cut)
        np.testing.assert_allclose(actual, exact[:len(actual)], atol=1e-14)
        np.testing.assert_allclose(exact[len(actual):], 0, atol=1e-14)
    with pytest.raises(FloatingPointError, match="spectrum"):
        weights(2 * ket, up.occupations, down.occupations, 3)


def test_two_site_free_fermion_tail_includes_both_spin_channels():
    rows = list(study(2, 0, "cpu", [1], [1, 2, 4], [0, 1]))
    assert all(r["discarded_weight"] == 0 and r["rank_for_99_percent"] == 1 for r in rows[:3])
    p = np.sin(0.2) ** 2
    np.testing.assert_allclose(
        [r["discarded_weight"] for r in rows[3:]], [2 * p - p**2, p, 0], atol=1e-14
    )
    assert rows[-1]["rank_for_99_percent"] == 3
    assert rows[-1]["rank_for_999_percent"] == 4


@pytest.mark.optional
def test_gpu_spectra_match_cpu_on_the_same_interacting_circuit():
    cp = pytest.importorskip("cupy")
    try:
        if not cp.cuda.runtime.getDeviceCount() or cp.cuda.runtime.is_hip:
            pytest.skip("Requires a CUDA device")
    except RuntimeError:
        pytest.skip("CUDA runtime unavailable")
    args = dict(length=8, interaction=-2, cuts=[3, 4], ranks=[8, 32], steps=[5, 8, 15])
    cpu = list(study(device="cpu", **args))
    gpu = list(study(device="cuda", **args))
    for a, b in zip(cpu, gpu, strict=True):
        assert a.pop("discarded_weight") == pytest.approx(b.pop("discarded_weight"), abs=1e-13)
        assert a == b
