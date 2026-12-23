"""Deterministic 2D inputs, saved sweep orders and local result files."""
import csv
import json
from pathlib import Path

import numpy as np
import quimb.tensor as qtn


def networks():
    """The first twelve uniform 6×6 grids share their index names."""
    base = qtn.TN2D_from_fill_fn(np.ones, 6, 6, 3)
    for seed in range(12):
        t = base.copy()
        rng = np.random.default_rng(seed)
        for tensor in t.tensors:
            tensor.modify(data=rng.random(tensor.shape))
        yield t


def cases():
    for seed, t in enumerate(networks()):
        yield t, seed, "original", (64, 256, 1024, 2187)
    base = next(networks())
    for j, sigma in enumerate((0., 1., 1.5)):
        family = f"lognormal_{sigma}" if sigma else "uniform"
        for seed in range(1000 + 100*j, 1032 + 100*j):
            rng = np.random.default_rng(seed)
            t = base.copy()
            for site in t.tensors:
                data = rng.lognormal(0., sigma, site.shape) if sigma else rng.random(site.shape)
                site.modify(data=data)
            yield t, seed, family, (64, 256, 1024)


def order_for(side):
    """Replay the actual Cotengra-derived site orders, independent of search RNG."""
    return json.loads(Path(__file__).with_name("orders.json").read_text())[str(side)]


def make(shape, seed):
    # Keep the scalar within floating-point range on the 24×24 grid.
    rng = np.random.default_rng(seed)
    return qtn.TN2D_from_fill_fn(lambda s: 2 * rng.random(s) * 3.**(-len(s)/2), *shape, 3)


def write(name, records):
    directory = Path(__file__).with_name("results")
    directory.mkdir(exist_ok=True)
    with (directory / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
