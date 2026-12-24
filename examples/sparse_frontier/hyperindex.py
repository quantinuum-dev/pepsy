"""One sparse Frontier update with a shared state index and one new leg.

Compare two exact local orders on a four-tensor patch. Use ordinary float64
weights here for clarity. PatchContract uses log weights for nonnegative sweeps.
"""

from statistics import median
from timeit import repeat

import numpy as np
import quimb.tensor as qtn

from pepsy.boundary import FrontierOptimizer, PatchContract


def network(**terms):
    return qtn.TensorNetwork([qtn.Tensor(data, inds=tuple(inds)) for inds, data in terms.items()])


def gather_first(x, z, A, B, C, H, *, optimize="optimal"):
    """All three gathers share the same state index 'a' in the output."""
    patch = network(ai=A[x], ij=B, ajy=C[z], ay=H[x])
    return patch.contract(all, output_inds=("a", "y"), optimize=optimize).data


def contract_first(x, z, A, B, C, H, *, optimize="optimal"):
    """Eliminate j once per distinct z before expanding to the joint rows."""
    used, inverse = np.unique(z, return_inverse=True)
    right = network(ij=B, zjy=C[used])
    R = right.contract(all, output_inds=("z", "i", "y"), optimize=optimize).data
    patch = network(ai=A[x], aiy=R[inverse], ay=H[x])
    return patch.contract(all, output_inds=("a", "y"), optimize=optimize).data


def sample(rng, k, nx, nz, ni, nj, d):
    # Make all joint inputs distinct to isolate reuse of z alone.
    pairs = rng.choice(nx * nz, size=k, replace=False)
    x, z = np.unravel_index(pairs, (nx, nz))
    A, B = rng.random((nx, ni)), rng.random((ni, nj))
    C, H = rng.random((nz, nj, d)), rng.random((nx, d))
    return x, z, A, B, C, H


def check_sweep():
    """Only this tiny reference materializes the incoming boundary."""
    rng = np.random.default_rng(7)
    k, d = 8, 4
    x, z, A, B, C, H = sample(rng, k, 4, 3, 2, 5, d)
    w, carry = rng.random(k), np.arange(k) // 2
    prefix = np.zeros((4, 3, k // 2))
    prefix[x, z, carry] = w
    cap = rng.random((k // 2, d))
    tn = network(xzg=prefix, xi=A, ij=B, zjy=C, xy=H, gy=cap)
    exact = tn.contract(all, output_inds=(), optimize="greedy")
    opt = FrontierOptimizer(max_states=prefix.size * B.size * d, optimize="greedy")
    np.testing.assert_allclose(tn.contract(all, output_inds=(), optimize=opt), exact, rtol=1e-12)

    # Sum both rows with the same surviving label before choosing the top K.
    merged = np.zeros_like(cap)
    np.add.at(merged, carry, w[:, None] * contract_first(x, z, A, B, C, H))
    np.testing.assert_allclose(np.sum(merged * cap), exact, rtol=1e-12)
    keep = np.argsort(-merged.ravel())[:k]
    expected = merged.ravel()[keep] @ cap.ravel()[keep]
    runner = PatchContract(
        [(0,), (1, 2, 3, 4), (5,)],
        boundary="frontier",
        frontier_options={"max_states": k},
        optimize="optimal",
    )
    value, report = runner.contract(tn, return_report=True)
    np.testing.assert_allclose(value, expected, rtol=1e-12)
    step = report.frontier_steps[1]
    assert (step.branches, step.candidates, step.retained) == (k * d, merged.size, k)
    print("branches, merged, retained", step.branches, step.candidates, step.retained)


def benchmark():
    print("K  unique_z  gather_ms  contract_ms  max_abs_difference")
    for k in (16, 64, 1024):
        args = sample(np.random.default_rng(42), k, 256, 32, 8, 256, 4)
        x, z, A, B, C, H = args
        # Independent row-wise formula, with no table over all possible (x, z).
        ref = np.stack([H[u] * ((A[u] @ B) @ C[v]) for u, v in zip(x, z, strict=True)])
        times = []
        error = 0.0
        for update in (gather_first, contract_first):
            result = update(*args)
            np.testing.assert_allclose(result, ref, rtol=1e-12)
            error = max(error, np.max(np.abs(result - ref)))
            times.append(1e3 * median(repeat(lambda: update(*args), number=10, repeat=11)) / 10)
        print(k, len(np.unique(z)), *(f"{t:.3f}" for t in times), f"{error:.2e}")


if __name__ == "__main__":
    check_sweep()
    benchmark()
