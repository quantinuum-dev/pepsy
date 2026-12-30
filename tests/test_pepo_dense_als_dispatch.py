"""Large native pair blocks must not dispatch to SciPy LinearOperator."""
import numpy as np
import pytest
import quimb.tensor as qtn

from pepsy.backends import TorchLinalgConfig
from pepsy.optimizers import PepsOptimizer
from test_pepo_full_update import action, dense, fidelity, unitary

pytestmark = [pytest.mark.optional, pytest.mark.peps]


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('dtype', ['complex64', 'complex128'])
def test_chi6_pair_keeps_native_dense_als(device, dtype, monkeypatch):
    import torch
    import quimb.tensor.tensor_core as tensor_core
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    state = qtn.PEPO.rand(2, 3, bond_dim=6, phys_dim=2, dtype=dtype, seed=71)
    state.apply_to_arrays(lambda a: torch.as_tensor(a, device=device))
    state /= float(torch.linalg.norm(state.to_dense(optimize='greedy')))
    gate = torch.as_tensor(unitary(4), dtype=getattr(torch, dtype), device=device)
    where = ((0, 1), (1, 1))
    # A one-sided reduction now leaves the spectator leg on Q and has
    # only 144 entries. A joint update still exercises the 576-entry solve.
    lower = torch.as_tensor(unitary(4, 31), dtype=getattr(torch, dtype), device=device)
    entries = [(gate, where, 'upper'), (lower, where, 'lower')]
    expected = dense(state)
    for op, sites, leg in entries:
        expected = action(state, expected, op.detach().cpu().numpy(), sites, leg)
    def forbidden(*args, **kwargs):
        pytest.fail('Native FU dispatched to SciPy TNLinearOperator')
    monkeypatch.setattr(tensor_core, 'TNLinearOperator', forbidden)
    original = qtn.tensor_network_fit_als
    sizes = []
    def capture(tn, target, **kwargs):
        sizes.append(max(t.size for t in tn))
        assert kwargs['dense_solve'] is True
        return original(tn, target, **kwargs)
    monkeypatch.setattr(qtn, 'tensor_network_fit_als', capture)
    opt = PepsOptimizer(state, entries, chi=6, mode='full-update',
        normalize_initial=False, boundary_chi=64, boundary_convergence=False,
        fit_mode='direct', contraction_opt='greedy',
        boundary_kwargs={'cutoff': 0., 'n_iter': 2},
        full_update_kwargs={'solver': 'auto', 'max_iterations': 2})
    with TorchLinalgConfig(stabilized=False, svd_driver='gesvd').activated():
        result = opt.run(fuse_pepo_legs=True, normalize_final=False, warmstart_method='compress')
    report = opt.get_step_records()[0]['optimizer_result']
    assert sizes and max(sizes) > 512
    assert report['solver'] == 'quimb'
    tol = 8e-5 if dtype == 'complex64' else 2e-8
    assert report['fidelity'] == pytest.approx(fidelity(dense(result), expected), abs=tol)
    assert np.isfinite(dense(result)).all() and result.max_bond() <= 6
