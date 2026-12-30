"""Check the 20-period OC-CCS quench on the 4x4 torus across dense backends."""

import numpy as np
import pytest

from examples.ccs_mean_field import compare
from pepsy.backends import backend_numpy, build_backend

pytestmark = [pytest.mark.integration, pytest.mark.slow, pytest.mark.backends]

# MpsOptimizer exact-batch reference, torus4x4_dt025_s40/exact-batch.csv,
# column z_sq at steps 1 through 20. No external data are needed at test time.
EXACT = np.array(
    [
        0.5695307041093736,
        0.24803510452505997,
        0.31959821133303556,
        0.4574271359731861,
        0.557859677218557,
        0.5723663124419597,
        0.4856950038851187,
        0.3614950380975347,
        0.382926616382073,
        0.575111640789608,
        0.5345769075298892,
        0.37365493060167865,
        0.36228715861855476,
        0.484336341944767,
        0.6464532949845903,
        0.5674539393754916,
        0.37591618387720205,
        0.34041054533961584,
        0.3864552290714852,
        0.49769593339762774,
    ]
)

# Log reconstruction on two strips with NumPy, including paired and row baths.
STRIP_MAE = {
    "isolated": 0.17646087405415656,
    "mean-field": 0.09964524599950458,
    "self-consistent": 0.11980675084175411,
    "conditional": 0.09525711901553682,
    "pairs": 0.15234035156823142,
    "rows": 0.1690729355854832,
}


@pytest.fixture(scope="module")
def numpy_traces():
    return compare(to_backend=backend_numpy(dtype=np.complex128), include_clusters=True)


def test_torus_quench_against_archived_exact_batch(numpy_traces):
    assert numpy_traces.keys() == {"full", *STRIP_MAE}
    for values in numpy_traces.values():
        assert isinstance(values, np.ndarray)
        assert values.dtype == np.float64 and values.shape == EXACT.shape
    np.testing.assert_allclose(numpy_traces["full"], EXACT, atol=1e-12, rtol=0)
    for bath, expected in STRIP_MAE.items():
        assert abs(numpy_traces[bath] - EXACT).mean() == pytest.approx(expected, abs=1e-12)


@pytest.mark.optional
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_torus_quench_torch_matches_every_numpy_period(device, numpy_traces):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    traces = compare(
        to_backend=build_backend(device, dtype=torch.complex128, set_default=False),
        include_clusters=True,
    )
    assert traces.keys() == numpy_traces.keys()
    for name, values in traces.items():
        assert isinstance(values, torch.Tensor)
        assert values.device.type == device
        assert values.dtype == torch.float64
        reference = torch.as_tensor(numpy_traces[name], device=device)
        torch.testing.assert_close(values, reference, atol=1e-11, rtol=0)
