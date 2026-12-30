"""Check gauge sweeps with physical amplitudes on the period-five SU state."""

import numpy as np
from su_ref import snapshots


def amplitudes(core, gauges, bits):
    p = core.copy()
    p.gauge_simple_insert(gauges)
    inds = [p.site_ind(*s) for s in p.gen_site_coos()]
    return np.array(
        [p.isel(dict(zip(inds, v, strict=True))).contract(all, optimize="greedy") for v in bits]
    )


if __name__ == "__main__":
    p, w, _ = snapshots([(5, 0)])[5, 0]
    bits = np.vstack(
        (
            np.zeros((1, 16), int),
            np.ones((1, 16), int),
            np.random.default_rng(42).integers(2, size=(32, 16)),
        )
    )
    before = amplitudes(p, w, bits)
    p.gauge_all_simple_(gauges=w, max_iterations=5, tol=0.0, sweep_order="fixed")
    after = amplitudes(p, w, bits)
    error = np.linalg.norm(after - before) / np.linalg.norm(before)
    print(len(bits), error)
    assert error < 1e-10
