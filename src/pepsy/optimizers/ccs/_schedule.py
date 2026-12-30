"""Shared time grids and physical Ising gate export for both annealing solvers."""

from numbers import Real

import autoray as ar
import numpy as np

from pepsy._internal.validation import normalize_integer_tuple

from ._arrays import host_vector, indices


def _schedule_rows(schedule):
    """Validate the supplied rows without expanding the requested time grid."""
    grid = schedule if hasattr(schedule, "shape") else np.asarray(schedule)
    if grid.ndim != 2 or grid.shape[1] != 3 or len(grid) < 2:
        raise ValueError("schedule needs at least two rows of (time, Gamma, B).")
    # Only the time grid controls the Python iteration count. The fields
    # remain on their source device until the requested range is known.
    t = host_vector(grid[:, 0])
    if np.iscomplexobj(t):
        raise ValueError("Schedule times and fields must be real.")
    time_eps = np.finfo(t.dtype).eps if t.dtype.kind == "f" else 0
    t = t.astype(float)
    if not ar.do("all", ar.do("isfinite", grid)) or t[0] != 0 or np.any(np.diff(t) <= 0):
        raise ValueError("Use finite schedule rows with increasing times from zero.")
    return grid, t, max(1e-12, 4 * time_eps)


class Schedule:
    """Keep the interval boundaries on the host and interpolate fields on demand."""

    def __init__(self, schedule, dt, time_grid):
        self.rows, self.times, rtol = _schedule_rows(schedule)
        end = self.times[-1]
        if time_grid is None:
            if isinstance(dt, bool) or not isinstance(dt, Real) or not np.isfinite(dt) or dt <= 0:
                raise ValueError("dt must be finite and positive.")
            self.dt = float(dt)
            self.count = round(end / self.dt)
            if self.count < 1 or not np.isclose(self.count * self.dt, end, atol=0, rtol=rtol):
                raise ValueError("Schedule duration must be an integer multiple of dt.")
            self.boundaries = None
            return

        if dt is not None:
            raise ValueError("Specify only one of dt and time_grid.")
        # Grid positions determine discrete control flow. Only field values
        # participate in differentiation, even when boundaries live on CUDA.
        times = host_vector(time_grid) if hasattr(time_grid, "dtype") else np.asarray(time_grid)
        if times.dtype.kind == "f":
            rtol = max(rtol, 4 * np.finfo(times.dtype).eps)
        if (
            times.ndim != 1
            or len(times) < 2
            or times.dtype.kind not in "iuf"
            or times[0] != 0
            or not np.all(np.isfinite(times))
            or not np.isclose(times[-1], end, rtol=rtol, atol=0)
        ):
            raise ValueError("time_grid must cover the schedule from zero to its end.")
        self.boundaries = times.astype(float)
        if np.any(np.diff(self.boundaries) <= 0):
            raise ValueError("time_grid must be strictly increasing.")
        self.count = len(times) - 1
        self.dt = None

    def time(self, step):
        """Time after step completed intervals, including the initial boundary."""
        if self.boundaries is None:
            return step * self.dt
        return float(self.boundaries[step])

    def width(self, step):
        """Width of the one-based evolution step ending at this boundary."""
        if self.boundaries is None:
            return self.dt
        return float(self.boundaries[step] - self.boundaries[step - 1])


def _midpoint_fields(schedule, arrays, start, stop):
    """Interpolate only the requested half-open range after memory planning."""
    grid, t = schedule.rows, schedule.times
    if schedule.boundaries is None:
        mid = (np.arange(start, stop) + 0.5) * schedule.dt
    else:
        bounds = schedule.boundaries[start : stop + 1]
        mid = bounds[:-1] + np.diff(bounds) / 2
    if not len(mid):
        return ar.do("zeros", (0, 2), like=arrays.sample.real)
    left = np.searchsorted(t, mid, side="right") - 1
    np.minimum(left, len(t) - 2, out=left)
    weight = arrays.real(((mid - t[left]) / (t[left + 1] - t[left]))[:, None], "weights")
    del mid
    pos = indices(grid, left)
    # Gather on the source device before placement to avoid copying
    # unused schedule rows to the state device for a short prefix.
    low = arrays.real(grid[pos, 1:], "Schedule fields")
    high = arrays.real(grid[pos + 1, 1:], "Schedule fields")
    del left, pos
    fields = (1 - weight) * low + weight * high
    if not ar.do("all", ar.do("isfinite", fields)):
        raise ValueError("Schedule fields must be finite in the selected precision.")
    return fields


def _read_steps(read_steps, count):
    if read_steps is None:
        return (count,)
    steps = normalize_integer_tuple(read_steps, name="read_steps", allow_scalar=False)
    if not steps or min(steps) < 0 or max(steps) > count:
        raise ValueError("read_steps must be nonempty and within the run.")
    return tuple(sorted(set(steps)))


def rotations(schedule, arrays, lattice, bonds):
    """Yield RX half steps around full RZZ layers, before any core approximation."""
    index = {site: i for i, site in enumerate(lattice.sites)}
    # A consumer can stop after any gate without expanding a long anneal.
    for first in range(0, schedule.count, 1024):
        fields = _midpoint_fields(schedule, arrays, first, min(first + 1024, schedule.count))
        for step, (gamma, scale) in enumerate(fields, first + 1):
            width = schedule.width(step)
            half = -2 * np.pi * width * gamma
            for i in range(len(index)):
                yield ("rx", half, i)
            for (a, b), coupling in zip(lattice.edges, bonds, strict=True):
                yield ("rzz", 4 * np.pi * width * scale * coupling, index[a], index[b])
            for i in reversed(range(len(index))):
                yield ("rx", half, i)
