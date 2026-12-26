"""Coordinate, frequency and material inputs to the acoustic solvers."""
from __future__ import annotations

import operator

import numpy as np


class TriangleLimitError(ValueError):
    """Meshing would exceed the requested triangle count."""


def coordinates(points, name):
    """Return real coordinates of shape (n, 3)."""
    x = np.asarray(points)
    if (x.ndim != 2 or x.shape[1] != 3 or not len(x) or x.dtype.kind not in "iuf"
            or not np.isfinite(x).all()):
        raise ValueError(f"{name} must have three finite coordinates per row and at least one row")
    return x.astype(np.float64, copy=False)


def directions(doa):
    """Check plane-wave directions, including vectors stored in single precision."""
    grid = coordinates(doa, "directions")
    if not np.allclose(np.linalg.norm(grid, axis=1), 1., rtol=1e-6, atol=0):
        raise ValueError("directions must be unit vectors")
    return grid


def elevation_groups(grid):
    """Group elevations to the angular precision of stored direction cosines."""
    x, y, z = np.asarray(grid, dtype=np.float64).T
    angles = np.degrees(np.arctan2(z, np.hypot(x, y)))
    order = np.argsort(angles)
    # The angular separation within a ring is at most one float32 rounding interval.
    breaks = np.diff(angles[order]) > np.degrees(np.finfo(np.float32).eps)
    groups = np.empty(len(angles), dtype=np.intp)
    groups[order] = np.cumsum(np.r_[0, breaks])
    levels = np.bincount(groups, weights=angles) / np.bincount(groups)
    return levels, groups


def positive_count(value, name):
    """Require a positive integer number of points or columns."""
    try:
        count = operator.index(value)
    except TypeError:
        count = 0
    if count <= 0 or isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer")
    return count


def source_positions(sources):
    """Return point-source positions and unit directions, both of shape (S, 3)."""
    sources = coordinates(np.atleast_2d(sources), "point sources")
    r0 = np.linalg.norm(sources, axis=1)
    if (r0 <= 0).any():
        raise ValueError("a point source at the origin cannot be normalized (move the origin "
                         "or the source)")
    return sources, sources / r0[:, None]


def check_source_distance(sources, positions):
    """Reject singular receiver pressures without forming the full distance matrix."""
    from scipy.spatial import cKDTree

    distances, _ = cKDTree(positions).query(sources)
    if (distances == 0).any():
        raise ValueError("point sources must not coincide with receivers")


def frequencies(freqs, c=343.0):
    """Validate the real frequency grid and wave speed before opening the output."""
    f = np.asarray(freqs)
    if (f.ndim != 1 or not f.size or f.dtype.kind not in "iuf"
            or not np.isfinite(f).all() or (f < 0).any()):
        raise ValueError("frequencies must be a nonempty vector of finite nonnegative values")
    speed = np.asarray(c)
    if speed.ndim or speed.dtype.kind not in "iuf" or not np.isfinite(speed) or speed <= 0:
        raise ValueError("c must be a positive finite scalar")
    return f.astype(np.float64, copy=False)


def material_table(impedance, material_ids, rho, c, freqs, n):
    """Validate Z (M, F) and element IDs (N,), and tabulate jk beta (F, M+1) including rigid."""
    for name, value in (("rho", rho), ("c", c)):
        value = np.asarray(value)
        if (value.ndim or value.dtype.kind not in "iuf" or not np.isfinite(value)
                or value <= 0):
            raise ValueError(f"{name} must be a positive finite scalar")
    if (freqs.ndim != 1 or not freqs.size or not np.all(np.isfinite(freqs))
            or np.any(freqs < 0)):
        raise ValueError("impedance requires finite nonnegative frequencies")
    z = np.asarray(impedance)
    if z.dtype.kind not in "iufc":
        raise ValueError("impedance must contain numeric values in Pa s/m")
    if z.ndim == 0:
        z = np.full((1, len(freqs)), z, np.complex128)
    elif z.ndim == 1:
        z = z[None, :]
    if z.ndim != 2 or not len(z) or z.shape[1] != len(freqs):
        raise ValueError("impedance must be a scalar or have shape (F,) or (M, F)")
    z = np.asarray(z, np.complex128)
    if not np.isfinite(z).all() or (z.real < 0).any() or (z == 0).any():
        raise ValueError("impedance must be finite and nonzero with nonnegative real part")
    ids = np.ones(n, np.int64) if material_ids is None else np.asarray(material_ids)
    if ids.shape != (n,) or ids.dtype.kind not in "iu":
        raise ValueError("material_ids must give one integer per final triangle")
    if (ids < 0).any() or (ids > len(z)).any():
        raise ValueError(f"material_ids must be in [0, {len(z)}] (0 is rigid)")
    ids = np.array(ids, np.int64, copy=True)
    if not np.bincount(ids, minlength=len(z) + 1)[1:].all():
        raise ValueError("material_ids must use every row of impedance")
    coeff = np.zeros((len(freqs), len(z) + 1), np.complex128)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        coeff[:, 1:] = (2j * np.pi * freqs[:, None] * float(rho)) / z.T
    if not np.isfinite(coeff).all():
        raise ValueError("impedance gives a nonfinite boundary coefficient")
    return z, ids, coeff
