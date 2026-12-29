"""Equal-size overlap reductions compared with ordered, single-core updates."""

import autoray as ar
import numpy as np
import pytest

from pepsy.optimizers.ccs._reconstruction import Reconstruction


REGIONS = ((0, 1), (1, 2), (2, 3), (3, 0), (1, 0), (0, 1))
WEIGHTS = (2, -1, 2, -1, -1, 1)


@pytest.fixture(
    params=[
        "numpy",
        pytest.param("cpu", marks=pytest.mark.optional),
        pytest.param("cuda", marks=pytest.mark.optional),
    ]
)
def native(request):
    if request.param == "numpy":
        return np.asarray
    torch = pytest.importorskip("torch")
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    return lambda x: torch.as_tensor(x, device=request.param)


def _inputs(native, dtype, singular=False):
    pairs = [0.13, -0.05, 0.07, -0.08, 0.03, 0.12]
    matrix = np.array([[[1, p], [p, 1]] for p in pairs], dtype=dtype)
    if singular:
        # An exact zero avoids backend-specific rounding around the positivity threshold.
        matrix[1] = np.diag([1, 0])
        matrix[-1, 0, 1] = matrix[-1, 1, 0] = 1.4
    z = np.linspace(-0.4, 0.3, matrix.shape[0] * 2, dtype=dtype).reshape(-1, 2)
    norms = np.array([0, 1, 8, 3, 9, 2], dtype=dtype) * 1e-6
    return tuple(native(x) for x in (matrix, z, norms))


def _reference(matrix, z, norms):
    recon = Reconstruction(4, diagnostics=True, like=matrix)
    for args in zip(REGIONS, WEIGHTS, matrix, z, norms, strict=True):
        recon.add(*args)
    return recon.finish("linear")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("singular", [False, True])
def test_batch_matches_single_regions_across_overlaps(native, dtype, singular):
    matrix, z, norms = _inputs(native, dtype, singular)
    expected = _reference(matrix, z, norms)
    recon = Reconstruction(4, diagnostics=True, like=matrix)
    for chunk in (slice(0, 3), slice(3, None)):
        recon.add_batch(REGIONS[chunk], WEIGHTS[chunk], matrix[chunk], z[chunk], norms[chunk])
    actual = recon.finish("linear")
    atol = 2e-6 if dtype is np.float32 else 2e-13
    assert actual.failures == expected.failures
    if singular:
        assert "Core (1, 2)" in actual.failures["log"]
        assert actual.info["min_local_eigenvalue"] == pytest.approx(-0.4)
    else:
        assert not actual.failures
    for key in (
        "max_norm_error",
        "min_local_eigenvalue",
        "max_overlap_disagreement",
        "inverse_min_eigenvalue",
    ):
        assert actual.info[key] == pytest.approx(expected.info[key], abs=atol)
    assert actual.matrices.keys() == expected.matrices.keys()
    for a, b in [(actual.z, expected.z)] + [
        (m, expected.matrices[k]) for k, m in actual.matrices.items()
    ]:
        assert a.dtype == b.dtype
        if ar.infer_backend(a) == "torch":
            assert a.device == matrix.device
        np.testing.assert_allclose(ar.to_numpy(a), ar.to_numpy(b), atol=atol, rtol=0)


def test_same_batch_preserves_first_local_failure_and_all_linear_contributions(monkeypatch):
    matrix, z, norms = _inputs(np.asarray, np.float64, singular=True)
    expected = _reference(matrix, z, norms)
    original, shapes = ar.do, []

    def record_shape(fn, *args, **kwargs):
        if fn == "linalg.eigh":
            shapes.append(args[0].shape)
        return original(fn, *args, **kwargs)

    monkeypatch.setattr(ar, "do", record_shape)
    recon = Reconstruction(4)
    recon.add_batch(REGIONS, WEIGHTS, matrix, z, norms)
    actual = recon.finish("linear")
    assert shapes == [matrix.shape]
    assert actual.failures == expected.failures
    assert actual.info["min_local_eigenvalue"] == pytest.approx(-0.4)
    np.testing.assert_array_equal(actual.z, expected.z)
    np.testing.assert_array_equal(actual.correlation_matrix, expected.correlation_matrix)


@pytest.mark.optional
def test_batch_preserves_repeated_eigenvalue_gradients():
    torch = pytest.importorskip("torch")
    matrix, z, norms = _inputs(torch.as_tensor, np.float64)
    matrix[0] = torch.eye(2)
    matrix.requires_grad_()
    z.requires_grad_()
    recon = Reconstruction(4, like=matrix)
    recon.add_batch(REGIONS, WEIGHTS, matrix, z, norms)
    result = recon.finish("log")
    loss = result.z_mag + result.z_sq + result.matrices["inverse"].mean()
    grad_matrix, grad_z = torch.autograd.grad(loss, (matrix, z))
    assert torch.isfinite(grad_matrix).all()
    assert grad_z[0, 0].item() == pytest.approx(WEIGHTS[0] / 4)

    def objective(delta):
        perturbed = matrix.detach().clone()
        perturbed[0, 0, 1] += delta
        perturbed[0, 1, 0] += delta
        ref = _reference(perturbed, z.detach(), norms)
        return (ref.z_mag + ref.matrices["log"].mean() + ref.matrices["inverse"].mean()).item()

    fd = (objective(1e-6) - objective(-1e-6)) / 2e-6
    assert (grad_matrix[0, 0, 1] + grad_matrix[0, 1, 0]).item() == pytest.approx(fd, abs=2e-8)
