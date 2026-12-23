"""Wider Ising validation using an independent exact layer transfer."""
import autoray as ar
import numpy as np
import quimb.tensor as qtn
from grid_cases import write
from matched_3d import setup, summarize, timed, trial

from pepsy.bp import LoopSeriesCache


def exact_cube(n, beta):
    """Open n³ nearest-neighbor Ising Z. Store just one spin-flip sector."""
    # Build the in-layer energy by appending a row of n spins. The first
    # spin is +1. A global spin flip complements the remaining n²-1 bits.
    m = 2**n
    spins = 1 - 2 * ((np.arange(m)[:, None] >> np.arange(n)[::-1]) & 1)
    intra = (spins[:, 1:] * spins[:, :-1]).sum(axis=1)
    between = spins @ spins.T
    extra = (intra[None, :] + between).astype(np.int16)
    energy = (intra[:m//2, None] + extra[:m//2]).astype(np.int16)
    for _ in range(2, n):
        energy = energy.reshape(-1, m, 1) + extra
    weight = np.exp(float(beta) * energy.ravel())
    del energy
    v = weight.copy()
    tmp = np.empty(v.size//2)
    a, b = np.exp(beta), np.exp(-beta)

    def transfer(x, y):
        # Apply [[a,b],[b,a]] to each pair using one scratch buffer.
        scratch = tmp.reshape(x.shape)
        np.multiply(y, b, out=scratch)
        x *= a
        x += scratch
        np.multiply(x, b/a, out=scratch)
        y *= a - b*b/a
        y += scratch

    for _ in range(n-1):
        for bit in range(n*n-1):
            pairs = v.reshape(-1, 2, 2**bit)
            transfer(pairs[:, 0], pairs[:, 1])
        # The fixed spin contributes a*v + b*reverse(v).
        transfer(v[:tmp.size], v[::-1][:tmp.size])
        v *= weight
    return 2.*v.sum()


def benchmark():
    _ = ar.get_namespace("autoray.lazy").tensordot
    qtn.Tensor(np.ones((3,)*3), inds=tuple("abc")).vector_reduce("b", np.ones(3))
    n, beta = 5, .22
    t = qtn.TN3D_classical_ising_partition_function(n, n, n, beta=beta)
    for site in t.tensors:
        if not isinstance(site.data, np.ndarray):
            site.modify(data=site.data.compute())
    z, ref_ms = timed(exact_cube, n, beta)
    print("reference", z, ref_ms, flush=True)

    (_, plans), plan_ms = timed(setup, t)
    caches = {d: LoopSeriesCache() for d in (4, 6)}
    rows = []
    for i in range(-1, 3):
        r = trial(t, (z, ref_ms), plans, caches)
        print(i, "loop6", r["loop6_err"], r["loop6_ms"], "sparse",
              r["k256_err"], r["k256_ms"], "MPS8", r["mps8_err"], flush=True)
        if i == -1:
            init = {"case": "ising_5x5x5_b022", "seed": "", "plan_ms": plan_ms,
                    "first_loop4_ms": r["loop4_ms"], "first_loop6_ms": r["loop6_ms"]}
        else:
            rows.append({**init, "repeat": i, **r})
            write("cube_5.csv", rows)
            summarize(rows, "cube_5_summary.csv")


if __name__ == "__main__":
    benchmark()
