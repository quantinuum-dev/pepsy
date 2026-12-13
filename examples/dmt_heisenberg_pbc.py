"""Audit every DMT bond split for spin transport on a periodic square using CPU Torch."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from threadpoolctl import threadpool_limits

from pepsy.backends import TorchLinalgConfig
from pepsy.operators import square_lattice_dmt_regions
from pepsy.operators._pauli_dmt import _PauliDMTWorkspace, _gate_transfer, _region_trace_data
from pepsy.tensors import OneDMap


class AuditedWorkspace(_PauliDMTWorkspace):
    """Measure pre/post differences in an unchanged canonical outer basis."""

    def pair(self, bond):
        return torch.einsum('abp,bcq->apqc', *self.cores[bond:bond + 2])

    def split_pair(self, bond, *, absorb='right'):
        if not bond <= self.center <= bond + 1:
            self.move_center(bond if self.center < bond else bond + 1)
        target = self.pair(bond)
        before = _region_trace_data(self.cores, self.regions)
        report = super().split_pair(bond, absorb=absorb)
        costs = []
        for (a, la), (b, lb) in zip(before, _region_trace_data(self.cores, self.regions)):
            # The operator perturbation Z(t) / 2**N gives these physical RDMs.
            costs.append(float((a * math.exp(la) - b * math.exp(lb)).square().sum()) / 8)
        global_cost = float((self.pair(bond) - target).square().sum())
        target_cost = float(target.square().sum())
        self.measurements.append(dict(
            step=self.step, gate=self.gate, edge=self.edge, bond=bond, absorb=absorb,
            input_rank=report.input_rank, output_rank=report.final_bond, method=report.truncation_method,
            protected_ranks=[report.protected_left_rank, report.protected_right_rank],
            max_rdm_error=math.sqrt(max(costs)), local_rdm_cost=sum(costs),
            global_cost=global_cost, relative_global_cost=global_cost / target_cost,
            constraint_errors=report.preservation_errors,
        ))
        if max(costs) > 1e-22:
            raise FloatingPointError(f'Connected triple changed at gate {self.gate}, bond {bond}.')
        return report


def torus(length, map_mode):
    if length < 3:
        raise ValueError('The periodic square needs at least three sites per axis.')
    mapper = OneDMap(length, length, mode=map_mode)
    coordinates, positions = mapper.build()
    edges = sorted({tuple(sorted((i, positions[p]))) for i, (x, y) in coordinates.items()
                    for p in (((x + 1) % length, y), (x, (y + 1) % length))})
    regions = square_lattice_dmt_regions(length, length, mapper=mapper, kind='triples', periodic=True)
    return edges, regions, positions


def transfer_parts(dt):
    """Factor the full two-site Heisenberg transfer at its two physical endpoints."""
    x = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128)
    y = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex128)
    z = torch.diag(torch.tensor([1., -1.], dtype=torch.complex128))
    h = (torch.kron(x, x) + torch.kron(y, y) + torch.kron(z, z)) / 4
    gate = torch.linalg.matrix_exp(-1j * dt * h)
    transfer = _gate_transfer(gate, gate.real, 'heisenberg')
    matrix = transfer.reshape(4, 4, 4, 4).permute(0, 2, 1, 3).reshape(16, 16)
    u, s, vh = torch.linalg.svd(matrix)
    return (u * s).T.reshape(1, 16, 4, 4), vh.reshape(16, 1, 4, 4)


def run(length, chi, dt, steps, *, truncation, selection, sweeps, map_mode, checkpoint):
    edges, regions, positions = torus(length, map_mode)
    n = length**2
    identity, z = torch.eye(4, dtype=torch.float64)[[0, 3]]
    origin = positions[0, 0]
    cores = [(z if i == origin else identity).reshape(1, 1, 4) for i in range(n)]
    ws = AuditedWorkspace(_cores=cores, variant='operator', max_bond=chi, cutoff=0., regions=regions,
                          truncation=truncation, max_refinement_sweeps=sweeps, region_selection=selection,
                          trace_guard=False, diagnostics=True, check_regions=False)
    ws.measurements = []
    result = dict(length=length, edge_count=len(edges), regions=regions, chi=chi, dt=dt, steps=steps,
                  selection=selection, sweeps=sweeps, truncation=ws.truncation, map_mode=map_mode,
                  device='cpu', torch_threads=torch.get_num_threads(), status='running',
                  measurements=ws.measurements, samples=[])
    middle = torch.einsum('ab,pq->abpq', torch.eye(16, dtype=torch.float64), torch.eye(4, dtype=torch.float64))
    half, full = transfer_parts(dt / 2), transfer_parts(dt)
    schedule = [(edge, half) for edge in edges[:-1]]
    schedule = [*schedule, (edges[-1], full), *reversed(schedule)]
    started = perf_counter()
    checkpoint(result)
    try:
        for step in range(1, steps + 1):
            for gate, ((a, b), (left, right)) in enumerate(schedule, 1):
                ws.step, ws.gate, ws.edge = step, gate, (a, b)
                absorb = 'right' if abs(a - ws.center) <= abs(b - ws.center) else 'left'
                ws.apply_window(a, [left, *([middle] * (b - a - 1)), right], absorb=absorb)
                if gate % 8 == 0:
                    checkpoint(result)
            profile = [float(panel[3]) * math.exp(log_norm)
                       for panel, log_norm in _region_trace_data(ws.cores, [(i,) for i in range(n)])]
            rotation = [(positions[x, y], positions[-y % length, x]) for x, y in positions]
            result['samples'].append(dict(time=step * dt, profile=profile, spin_drift=abs(sum(profile) - 1),
                                          c4_error=max(abs(profile[i] - profile[j]) for i, j in rotation),
                                          max_bond=max(a.shape[1] for a in ws.cores)))
            result['seconds'] = perf_counter() - started
            checkpoint(result)
            print(f'{ws.truncation}/{selection} chi={chi} t={dt*step:.2f} '
                  f'{len(ws.measurements)} splits in {result["seconds"]:.1f}s', flush=True)
    except (ValueError, RuntimeError, FloatingPointError) as error:
        result.update(status='failed', error=str(error), failed_step=ws.step, failed_gate=ws.gate)
    else:
        result['status'] = 'completed'
    result['seconds'] = perf_counter() - started
    checkpoint(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--length', type=int, default=4)
    parser.add_argument('--chi', type=int, default=48)
    parser.add_argument('--dt', type=float, default=.4)
    parser.add_argument('--steps', type=int, default=1)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--truncation', choices=['paper', 'optimized'])
    parser.add_argument('--selection', choices=['smallest', 'min_cover', 'rank_aware'], default='smallest')
    parser.add_argument('--sweeps', type=int, default=8)
    parser.add_argument('--map-mode', default='folded-snake-row-major')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if min(args.steps, args.threads) < 1 or not math.isfinite(args.dt) or args.dt <= 0:
        parser.error('Steps, threads and timestep must be positive.')

    def checkpoint(result):
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')

    torch.set_num_threads(args.threads)
    with torch.no_grad(), threadpool_limits(args.threads), TorchLinalgConfig(quimb_split_drivers=True).activated():
        result = run(args.length, args.chi, args.dt, args.steps, truncation=args.truncation,
                     selection=args.selection, sweeps=args.sweeps, map_mode=args.map_mode, checkpoint=checkpoint)
    if result['status'] != 'completed':
        parser.exit(1, result['error'] + '\n')


if __name__ == '__main__':
    main()
