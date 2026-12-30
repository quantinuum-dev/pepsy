"""Compare all 32 simultaneous maps on the same period-five input."""

import csv
from itertools import product
import sys

import cotengra as ctg
import numpy as np
import quimb.tensor as qtn
from quimb.tensor.belief_propagation import D2BP, L2BP

from audit import (
    RX,
    PepsOptimizer,
    dense,
    groups,
    lattice,
    metrics,
    phase,
    readout,
    rotate,
)
from pure_bp import projectors
from pepsy.boundary import PatchContract
from pepsy.boundary._layered_bonds import LayeredBonds
from pepsy.bp._bond_als import fit_bond_maps


def snapshot():
    _, _, p, u, _ = lattice(4, True)
    fit = PepsOptimizer(p, chi=4, contraction_opt="greedy")
    for _ in range(4):
        p = fit.run_patch(
            u,
            max_region_size=2,
            warm_start=True,
            retry_iterations=200,
            bp_convergence="raise",
            correction=False,
            steps=5,
            bp_options=dict(tol=1e-10, max_iterations=200, diis=True, update="parallel"),
        )
    return p, u


def exact_metric(p, sites, a, b, r, f):
    """Contract the open ket and restore the split ZZ channel on the cut."""
    cut = p.copy()
    ix = p.bond(a, b)
    cut[b].reindex_({ix: "right"})
    order = (*[s for s in sites if s not in (a, b)], a, b)
    outputs = tuple(p.site_ind(*s) for s in order) + (ix, "right")
    d = p.ind_size(ix)
    opt = ctg.RandomGreedyOptimizer(max_repeats=64, seed=42, parallel=False)
    tree = cut.contraction_tree(output_inds=outputs, optimize=opt)
    amp = tree.contract(cut.arrays, backend="numpy").reshape(-1, 2, 2, d * d)
    amp = np.einsum("xi,yj,nijd->nxyd", r, r, amp, optimize=True)
    metric = np.zeros((2 * d,) * 4, dtype=complex)
    for i, j in product(range(2), repeat=2):
        row = np.ascontiguousarray(amp[:, i, j])
        gram = (row.T @ row.conj()).reshape((d,) * 4)
        ff = np.outer(f[i], f[j])
        metric += np.einsum("abAB,ij,IJ->aibjAIBJ", gram, ff, ff.conj()).reshape(metric.shape)
    return qtn.Tensor(metric / np.einsum("aabb->", metric), inds=("l", "r", "L", "R"))


def compute_environments(p):
    sites = tuple(p.gen_site_coos())
    f = np.array([[1, 1], [1, -1]]) * np.sqrt([np.cos(0.25), 1j * np.sin(0.25)])
    envs = {}
    for a, b in sorted(set.union(*groups(True))):
        x, y = divmod(a, 4), divmod(b, 4)
        ix = p.bond(x, y)
        assert [t for t in p.tensor_map if t in p.ind_map[ix]] == [a, b]
        # Each Gram matrix uses the original input with just that edge open.
        # Uncut ZZ phases and final RX gates cancel by unitarity.
        envs[ix] = exact_metric(p, sites, x, y, RX, f)
    return envs


def isolated(maps, envs):
    losses, fs = [], []
    for ix, (left, right) in maps.items():
        m = left @ right
        e = envs[ix].data
        delta = m - np.eye(m.shape[0])
        loss = np.einsum("abAB,ab,AB", e, delta, delta.conj()).real
        overlap = np.einsum("abAA,ab", e, m)
        norm2 = np.einsum("abAB,ab,AB", e, m, m.conj()).real
        losses.append(loss)
        fs.append(abs(overlap) ** 2 / norm2)
    return np.mean(losses), min(fs), np.mean(fs), max(fs)


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def projections(p, u):
    layers = LayeredBonds(p, u.apply(p, contract=False, compress=False))
    bp = L2BP(
        layers.network,
        site_tags=tuple(layers.tags.values()),
        optimize="greedy",
        update="parallel",
        diis=True,
    )
    info = {}
    bp.run(tol=1e-10, tol_rolling_diff=0.0, max_iterations=200, info=info)
    assert info["converged"], info
    msg = layers.matrices(bp.messages)
    seeds = projectors(p, layers, msg)
    print("Frozen BP", info, file=sys.stderr, flush=True)
    plan = PatchContract.from_connected_regions(p, 2, boundary="bp", optimize="greedy")
    patch = plan.contract_bonds(p, layers=layers, messages=msg)
    patch_maps, _, _ = fit_bond_maps(p, patch, msg, 4, 5, 32, site_sizes=layers.site_sizes)
    return layers, bp, msg, seeds, patch_maps


def verify_quimb(p, u, layers, bp, msg, seeds, v):
    # Use exactly the same messages for all three insertions.
    lazy = bp.compress(
        layers.network.copy(),
        max_bond=4,
        cutoff=0.0,
        compress_opts=dict(absorb="both", method="svd"),
    )
    assert lazy.num_tensors == 16
    vl = readout(lazy, "greedy")
    fused = u.apply(p, contract=True, compress=False)
    fused.make_tids_consecutive()
    assert set(fused.inner_inds()) == set(seeds)
    direct = D2BP(fused, messages=dict(msg), optimize="greedy")
    vd = readout(direct.compress(max_bond=4, cutoff=0.0, absorb="both", method="svd"), "greedy")
    print(
        "Quimb L2BP, D2BP relative errors",
        rel(vl, v),
        rel(vd, v),
        file=sys.stderr,
        flush=True,
    )
    assert max(rel(vl, v), rel(vd, v)) < 1.0e-9


def compare(p, u, envs):
    assert set(envs) == set(p.inner_inds()) and len(envs) == 32
    sites, edges, _, _, y = lattice(4, True)
    exact, step, _ = dense(sites, edges, y)
    for _ in range(5):
        exact = step(exact)
    prev = readout(p, "greedy")
    target = rotate(phase(set.union(*groups(True))) * rotate(prev))
    layers, bp, msg, seeds, patch_maps = projections(p, u)
    fields = (
        "method mean_one_cut_loss min_one_cut_F mean_one_cut_F max_one_cut_F "
        "fidelity step_fidelity norm_ratio relative_squared_error translation_fidelity mz2 exact_mz2"
    )
    writer = csv.DictWriter(sys.stdout, fieldnames=fields.split())
    writer.writeheader()
    for name, n in (("BP", 0), ("patch", 0), ("exact5", 5), ("exact25", 25)):
        if n:
            maps, costs, sizes = fit_bond_maps(p, envs, msg, 4, n, 32, site_sizes=layers.site_sizes)
            assert sizes == (32,)
        else:
            maps = seeds if name == "BP" else patch_maps
        assert set(maps) == set(envs)
        loss, lo, mean, hi = isolated(maps, envs)
        if n:
            np.testing.assert_allclose(loss, np.mean([c[1] for c in costs.values()]), atol=1.0e-12)
        out = layers.project(maps, "greedy")
        v = readout(out, "greedy")
        result = metrics(v, exact, prev, target, True)
        writer.writerow(
            dict(
                method=name,
                mean_one_cut_loss=loss,
                min_one_cut_F=lo,
                mean_one_cut_F=mean,
                max_one_cut_F=hi,
                **result,
            )
        )
        sys.stdout.flush()
        if name == "BP":
            verify_quimb(p, u, layers, bp, msg, seeds, v)
        if name == "patch":
            assert abs(result["step_fidelity"] - 0.00578252) < 1.0e-6


if __name__ == "__main__":
    p, u = snapshot()
    compare(p, u, compute_environments(p))
