"""Independent checks of periodic windows, SU closures, PSD and ALS."""

from collections import Counter
from itertools import product
import numpy as np
import cotengra as ctg
import quimb.tensor as qtn
from su_gate import cover, fit, target_pair
from su_ref import normed, snapshots


def shapes(w, h):
    return [
        frozenset(4 * ((i + x) % 4) + (j + y) % 4 for x, y in product(range(w), range(h)))
        for i, j in product(range(4), repeat=2)
    ]


def signed(windows, pins):
    # Append a window to the inclusion-exclusion sum. Subtract its
    # intersection with every signed region already in the sum.
    counts = Counter()
    for w in windows:
        new = Counter({w | pins: 1})
        for r, c in counts.items():
            new[r & (w | pins)] -= c
        counts.update(new)
        counts = Counter({k: v for k, v in counts.items() if v})
    assert sum(counts.values()) == 1
    return counts


def regional(pair, region, opt):
    # Replace all diagonal caps by multiplying their square roots into
    # the exterior legs of the ket before forming the double layer.
    tn = pair.tn
    ket = []
    bra = []
    labels = (pair.reduced_left_ind, pair.reduced_right_ind)
    qs = {pair.left_tid: pair.q_left, pair.right_tid: pair.q_right}
    for k in sorted(region):
        a = qs.get(k, tn.tensor_map[k]).copy()
        rename = {}
        for ix in a.inds:
            if ix in labels:
                rename[ix] = "conj" + ix
            elif ix in pair.su_gauges:
                if set(tn.ind_map[ix]) <= region:
                    rename[ix] = "conj" + ix
                else:
                    a.multiply_index_diagonal_(ix, np.sqrt(pair.su_gauges[ix].real))
        ket.append(a)
        bra.append(a.conj().reindex(rename))
    graph = qtn.TensorNetwork([*ket, *bra])
    out = labels + tuple("conj" + ix for ix in labels)
    return graph.contract(all, output_inds=out, optimize=opt).data


def check_als(pair, t, seed, e):
    h = e.reshape(64, 64).T
    eig, v = np.linalg.eigh(h)
    w = np.sqrt(eig.clip(0))[:, None] * v.conj().T

    def design(x):
        return (w @ x.transpose(0, 3, 1, 2).reshape(64, -1)).ravel()

    basis = np.eye(64, dtype=complex)

    def linear(a, b):
        return design((a.reshape(16, 4) @ b.reshape(4, 16)).reshape(t.shape))

    left = np.linalg.lstsq(
        np.column_stack([linear(u, seed[1]) for u in basis]), design(t), rcond=1e-12
    )[0]
    right = np.linalg.lstsq(
        np.column_stack([linear(left, u) for u in basis]), design(t), rcond=1e-12
    )[0]
    direct = (left.reshape(16, 4) @ right.reshape(4, 16)).reshape(t.shape)
    sol, _, _ = fit(pair, t, seed, e, 1)
    rel = np.linalg.norm(direct - sol.theta()) / np.linalg.norm(direct)
    assert rel < 1e-8, rel
    return rel


def check(states):
    opt = ctg.ReusableRandomGreedyOptimizer(max_repeats=8, seed=42, parallel=False)
    for ident, (p, gauges, where) in states.items():
        pair, t, seed = target_pair(p, gauges, where)
        pins = frozenset([pair.left_tid, pair.right_tid])
        cache = {}
        for name, windows in (
            ("square", shapes(2, 2)),
            ("mixed", shapes(2, 3) + shapes(3, 2)),
        ):
            plan = cover(p, name)
            assert set(windows) == set(plan.patches)
            counts = signed(windows, pins)
            raw = 0
            for region, c in counts.items():
                if region not in cache:
                    cache[region] = normed(regional(pair, region, opt), t)
                raw += c * cache[region]
            direct = plan.contract_open(pair, psd_project=False).data
            err = np.linalg.norm(raw - direct) / np.linalg.norm(direct)
            assert err < 1e-10, err
            m = raw.reshape(64, 64)
            d, v = np.linalg.eigh((m + m.conj().T) * 0.5)
            e = normed(((v * d.clip(0)) @ v.conj().T).reshape(raw.shape), t)
            clipped = plan.contract_open(pair, psd_project=True).data
            proj_err = np.linalg.norm(e - clipped) / np.linalg.norm(e)
            assert proj_err < 1e-10, proj_err
            als_err = check_als(pair, t, seed, e)
            print(*ident, name, len(counts), err, proj_err, als_err, sep=",", flush=True)


if __name__ == "__main__":
    print("period,gate,method,regions,raw_error,psd_error,als_error", flush=True)
    check(snapshots([(5, 0), (5, 8), (5, 24)]))
