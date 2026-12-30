"""Measure ALS errors with the exact Gram matrix on a shared SU trajectory."""

from pathlib import Path
from time import perf_counter
import numpy as np
import cotengra as ctg
from su_gate import (
    RX,
    ZZ,
    PAIRS,
    lattice,
    cover,
    inner,
    target_pair,
    fit,
    reconstruct,
    evaluate,
    log_row,
)
from pepsy.boundary import PatchContract


def snapshots(wanted):
    sites, _, p, _, _ = lattice(4, True)
    gauges = {}
    out = {}
    for i in range(1, 7):
        for s in sites:
            p.gate_(RX, s, contract=True)
        for j, where in enumerate(PAIRS):
            if (i, j) in wanted:
                out[i, j] = (p.copy(), dict(gauges), where)
            p.gate_simple_(ZZ, where, gauges, max_bond=min(4, 2**i), cutoff=0.0, renorm=False)
        for s in sites:
            p.gate_(RX, s, contract=True)
    return out


def external(pair, where):
    # Keep all 14 spectator spins open, and contract only the ket.
    net = pair.tn.copy()
    for tid, q in [(pair.left_tid, pair.q_left), (pair.right_tid, pair.q_right)]:
        net.tensor_map[tid].modify(data=q.data, inds=q.inds, left_inds=None)
    sites = list(net.gen_site_coos())
    order = [s for s in sites if s not in where]
    inds = tuple(net.site_ind(*s) for s in order) + (
        pair.reduced_left_ind,
        pair.reduced_right_ind,
    )
    opt = ctg.RandomGreedyOptimizer(max_repeats=96, seed=42, parallel=False)
    tree = net.contraction_tree(output_inds=inds, optimize=opt)
    print("exact", where, tree.total_flops(), tree.max_size(), flush=True)
    assert tree.max_size() < 2**27
    x = net.contract(output_inds=inds, optimize=tree).data.reshape(-1, 64)
    raw = (x.T @ x.conj()).reshape((8,) * 4)

    def wave(theta):
        v = x @ theta.transpose(0, 3, 1, 2).reshape(64, 4)
        axes = [(order + list(where)).index(s) for s in sites]
        return v.reshape([2] * 16).transpose(axes).ravel()

    return raw, wave


def normed(e, t):
    return e / inner(e, t, t).real


def fidelity(e, t, u):
    return abs(inner(e, t, u)) ** 2 / (inner(e, t, t).real * inner(e, u, u).real)


def compare(i, j, snapshot, out, checks):
    p, w, where = snapshot
    pair, t, seed = target_pair(p, w, where)
    su = np.einsum("aik,kjb->aijb", *seed)
    raw, wave = external(pair, where)
    exact = normed(raw, t)
    pins = {pair.left_tid, pair.right_tid}
    base = PatchContract([pins], boundary="su")
    if checks:
        # Reconstruct Quimb's standard SU output directly, independently of the QR seed.
        native = p.copy()
        gauges = dict(w)
        native.gate_simple_(ZZ, where, gauges, max_bond=4, cutoff=0.0, renorm=False)
        ref = evaluate(native, gauges)
        err = np.linalg.norm(wave(su) - ref) / np.linalg.norm(ref)
        print("SU reconstruction", err, flush=True)
        assert err < 1e-9
    for name in ("su", "square", "mixed", "exact"):
        if name == "exact":
            e = exact
            unprojected = exact
        else:
            plan = base if name == "su" else cover(p, name)
            unprojected = plan.contract_open(pair, psd_project=False).data
            e = plan.contract_open(pair, psd_project=True).data
        h = unprojected.reshape(64, 64)
        d, v = np.linalg.eigh((h + h.conj().T) * 0.5)
        manual = normed(((v * np.maximum(d, 0)) @ v.conj().T).reshape(e.shape), t)
        np.testing.assert_allclose(e, manual, rtol=1e-9, atol=1e-10)
        sol, before, after = fit(pair, t, seed, e, 5)
        theta = sol.theta() if name != "su" else su
        if name == "su":
            np.testing.assert_allclose(after, before, atol=1e-10)
        if checks and name == "mixed":
            ref = evaluate(*reconstruct(p, pair, sol))
            err = np.linalg.norm(wave(theta) - ref) / np.linalg.norm(ref)
            print("ALS reconstruction", err, flush=True)
            assert err < 1e-10
        true_f = fidelity(exact, t, theta)
        y, z = wave(t), wave(theta)
        np.testing.assert_allclose(
            true_f,
            abs(np.vdot(y, z)) ** 2 / np.vdot(y, y).real / np.vdot(z, z).real,
            atol=1e-11,
            rtol=0.0,
        )
        row = dict(
            period=i,
            gate=j,
            method=name,
            raw_min=d.min(),
            negative=int(np.sum(d < -1e-12 * d.max())),
            raw_relative_error=np.linalg.norm(unprojected - exact) / np.linalg.norm(exact),
            relative_error=np.linalg.norm(e - exact) / np.linalg.norm(exact),
            predicted_su_cost=before,
            predicted_cost=after,
            predicted_F=fidelity(e, t, theta),
            true_cost=inner(exact, theta - t, theta - t).real,
            true_F=true_f,
        )
        print(name, row["relative_error"], true_f, flush=True)
        log_row(out, row)


if __name__ == "__main__":
    wanted = [(5, 0), (5, 8), (4, 0), (3, 0), (6, 0), (5, 31), (5, 16), (5, 24)]
    states = snapshots(wanted)
    with Path("common.csv").open("w") as out:
        for i, j in wanted:
            start = perf_counter()
            compare(i, j, states[i, j], out, checks=i == 5 and j == 0)
            print(i, j, perf_counter() - start, flush=True)
