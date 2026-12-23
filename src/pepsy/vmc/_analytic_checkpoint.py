"""Atomic snapshots at completed analytical midpoint steps."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def _settings(driver):
    model, sampling = driver.setup, driver.sampling
    # Fixed-sample snapshots keep their original metadata. A change in
    # stopping criteria can change which walker endpoints feed the next stage.
    extra = {}
    if driver.regularization is not None:
        extra["regularization"] = vars(driver.regularization)
    if driver.adaptive is not None:
        extra["adaptive"] = vars(driver.adaptive)
        if driver.imbalance_signs is not None:
            extra["imbalance_signs"] = driver.imbalance_signs.tolist()
    operator = getattr(model, "_symbolic_operator", None)
    if operator is None:
        hamiltonian = [model.J, model.h]
    else:
        columns = {site: k for k, site in enumerate(model.sites)}
        hamiltonian = dict(
            constant=complex(operator.constant).real,
            terms=[
                (complex(term.coefficient).real, [(columns[f.site], f.name) for f in term.factors])
                for term in operator
            ],
        )
    return json.dumps(
        dict(
            version=1,
            shape=model.shape,
            tensors=model.shapes,
            hamiltonian=hamiltonian,
            chi=model.chi,
            cutoff=float(model.cutoff),
            t0=float(driver.t0),
            dt=float(driver.dt),
            chains=sampling.n_chains,
            draws=sampling.n_samples_per_chain,
            burn=sampling.burn_in,
            thin=sampling.thin,
            split=driver.split,
            mix=float(driver.mix),
            shifts=driver.shifts,
            prior=float(driver.previous_velocity_weight),
            **extra,
        ),
        allow_nan=False,
    )


def save(driver, path):
    if not driver.steps:
        raise ValueError("A checkpoint requires a completed midpoint step")
    # Keep the previous file intact even if writing the new archive fails.
    path = Path(path)
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with stream:
            np.savez(
                stream,
                settings=_settings(driver),
                seed=str(driver._stream_seed),
                steps=driver.steps,
                time=driver.time,
                parameters=driver.setup.parameters,
                endpoints=driver.initial,
                previous_velocity=driver.previous_velocity,
            )
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(stream.name, path)
    finally:
        Path(stream.name).unlink(missing_ok=True)


def load(driver, path):
    with np.load(path, allow_pickle=False) as data:
        if "settings" not in data or data["settings"].item() != _settings(driver):
            raise ValueError("Missing or incompatible analytical checkpoint settings")
        seed = int(data["seed"].item())
        if seed < 0 or (driver._explicit_seed and seed != driver._stream_seed):
            raise ValueError("Incompatible sampler seed in checkpoint")
        steps, time = data["steps"].item(), data["time"].item()
        if (
            type(steps) is not int
            or steps < 1
            or type(time) is not float
            or not np.isfinite(time)
            or not np.isclose(time, driver.t0 + steps * driver.dt, rtol=1e-12, atol=1e-14)
        ):
            raise ValueError("Invalid checkpoint step or time")
        p, v, x = data["parameters"], data["previous_velocity"], data["endpoints"]
    for vector in (p, v):
        if (
            vector.shape != (driver.setup.n_params,)
            or vector.dtype != np.complex128
            or not np.isfinite(vector).all()
        ):
            raise ValueError("Invalid checkpoint parameters or velocity")
    if x.shape != (driver.sampling.n_chains, driver.setup.n_sites) or not np.all(
        (x == 1) | (x == -1)
    ):
        raise ValueError("Invalid checkpoint endpoints")
    return steps, time, seed, p, v, x.astype(np.int8)
