"""Dispatch independent Ising batches and reduce their moments in plan order."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import copy
from dataclasses import replace

from pepsy.backends import build_backend

from ._arrays import CoreArrays, torch_transform_active, tracks_grad
from ._batch_schedule import evolve_batch
from ._evolution import evolve


def _cpu_inputs(sim, start, fields):
    """Share immutable geometry and copy only the small Torch model inputs."""
    from .simulator import _neighbors

    host = copy(sim)
    converter = build_backend("cpu", sim._arrays.sample.dtype, set_default=False)
    host._arrays = CoreArrays("plus", converter, mixed_min_size=sim._arrays.mixed_min_size)
    host.backend, host.backend_dtype, host.backend_device = host._arrays.signature
    host.cuda_fusion = False
    host._bonds = sim._bonds.cpu()
    host._neighbors = _neighbors(host.lattice, host._bonds)
    if not isinstance(sim._initial, str):
        host._initial = sim._initial.cpu()
    if sim._bath.fixed_z is not None:
        host._bath = replace(sim._bath, fixed_z=sim._bath.fixed_z.cpu())
    return host, start.cpu(), fields.cpu()


def _solve(inputs, regions, ordered, schedule, reads, last, stats):
    sim, start, fields = inputs
    region = regions[0]
    if region in ordered or (
        len(regions) == 1 and not (sim.cuda_fusion and sim.backend_device.startswith("cuda"))
    ):
        return evolve(
            region,
            sim._neighbors,
            sim._bath,
            sim._initial,
            start,
            fields,
            schedule,
            reads,
            sim._arrays,
            last,
            spin_flip=sim.spin_flip_symmetry,
        )
    return evolve_batch(sim, regions, start, fields, schedule, reads, last, stats)


def _prefetch(inputs, regions, ordered, schedule, reads, last):
    """The worker has no CUDA operations, mutable accumulators or autograd tape."""
    import torch

    with torch.inference_mode():
        return tuple(_solve(inputs, regions, ordered, schedule, reads, last, {}))


def _accumulate(sim, accum, regions, samples, offloaded):
    weights = tuple(sim._weights[r] for r in regions)
    for result, sample in zip(accum.values(), samples, strict=True):
        if offloaded:
            # Keep Torch's reverse- and forward-mode edges across both transfers.
            sample = tuple(x.to(sim._arrays.sample.device) for x in sample)
        if sample[0].ndim == 2:
            result.add(regions[0], weights[0], *sample)
        else:
            result.add_batch(regions, weights, *sample)


def run_schedule(sim, plan, start, fields, schedule, accum, last, stats):
    """Stream batches on their assigned devices. At most one CPU batch runs ahead."""
    devices = plan.summary["devices_by_size"]
    inputs = {sim.backend_device: (sim, start, fields)}
    if "cpu" in devices.values() and sim.backend_device != "cpu":
        inputs["cpu"] = _cpu_inputs(sim, start, fields)
    reads = tuple(accum)
    # Torch transforms and autograd context are thread-local. Keep all
    # differentiable solves on the caller thread, including native JVPs.
    concurrent = (
        plan.prefetch
        and not torch_transform_active(fields)
        and not any(
            tracks_grad(x) for x in (sim._bonds, sim._initial, sim._bath.fixed_z, start, fields)
        )
    )
    if len(inputs) > 1:
        stats["concurrent"] = concurrent
    workers = ThreadPoolExecutor(max_workers=1) if concurrent else nullcontext()
    with workers as pool:
        cpu_batches = (b for b in plan.batches if devices[len(b[0])] == "cpu")
        pending = None
        for regions in plan.batches:
            device = devices[len(regions[0])]
            if pool is not None and pending is None:
                batch = next(cpu_batches, None)
                if batch is not None:
                    pending = pool.submit(
                        _prefetch, inputs["cpu"], batch, plan.ordered, schedule, reads, last
                    )
            if device == "cpu" and pending is not None:
                _accumulate(sim, accum, regions, pending.result(), True)
                pending = None
            else:
                samples = _solve(inputs[device], regions, plan.ordered, schedule, reads, last, stats)
                _accumulate(sim, accum, regions, samples, device != sim.backend_device)
