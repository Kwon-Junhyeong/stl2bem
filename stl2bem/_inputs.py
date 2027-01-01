"""Coordinate, frequency and material inputs to the acoustic solvers."""
from __future__ import annotations

from collections.abc import Sequence
import operator
from typing import NamedTuple

import numpy as np


class TriangleLimitError(ValueError):
    """Meshing would exceed the requested triangle count."""


class ReceiverError(ValueError):
    """Keep the receiver index when reporting a placement error in the CAD frame."""

    def __init__(self, index, reason, position=None, *, distance_mode=None):
        self.index = int(index)
        self.distance_mode = distance_mode
        self.reason = reason
        where = "" if position is None else f" at {np.round(position, 6)}"
        super().__init__(f"receiver {self.index}{where} {reason}")


def triangle_arrays(verts, tris):
    """Validate coordinates and indices before indexing the vertex array."""
    verts = np.asarray(unmasked(verts, "verts"), np.float64)
    tris = np.asarray(unmasked(tris, "tris"))
    if not tris.size:
        raise ValueError("mesh contains no triangles")
    if not verts.size or not np.isfinite(verts).all():
        raise ValueError("mesh requires finite vertex coordinates")
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError("verts must have shape (V, 3)")
    if tris.ndim != 2 or tris.shape[1] != 3 or tris.dtype.kind not in "iu":
        raise ValueError("tris must be an integer array of shape (N, 3)")
    if tris.min() < 0 or tris.max() >= len(verts):
        raise ValueError("triangle vertex indices must lie in [0, len(verts))")
    return verts, tris


def surface_vertices(verts, tris):
    """Exclude unused vertices when measuring the extent of the surface."""
    used = np.zeros(len(verts), dtype=bool)
    used[tris] = True
    return verts if used.all() else verts[used]


def _affected_shell(tris, affected):
    """At least one percent of the triangles in a shell are affected."""
    count = np.count_nonzero(affected)
    if not count:
        return False
    if count * 100 >= len(tris):
        return True
    # Isolated slivers need not promote a whole model. Count each closed
    # component separately so a small part is not hidden by a larger mesh.
    from .stl_io import _edge_report
    _, _, labels = _edge_report(tris)
    if labels is None or labels.max() == 0:
        return False
    total = np.bincount(labels)
    return bool(np.any(100 * np.bincount(labels[affected], minlength=len(total)) >= total))


def longest_edges(verts, tris):
    """Length of the longest edge of each triangle."""
    return np.maximum.reduce([
        np.linalg.norm(verts[tris[:, i]] - verts[tris[:, i - 1]], axis=1) for i in range(3)])


# Switch to compensated solid angles above this ratio of longest edge to height.
SLENDER_RATIO = 1000.


def _triangle_sizes(verts, tris, areas):
    longest = longest_edges(verts, tris)
    # The centroid rule can supply three copies of the same point.
    heights = np.divide(2 * areas, longest, out=np.full_like(longest, np.inf), where=longest > 0)
    return longest, heights


def bm_lengths(verts, tris, areas, freqs, c):
    """Diameter of the equal-area sphere for each edge-connected shell."""
    from .stl_io import _edge_report

    positive = freqs[freqs > 0]
    if not len(positive):
        return None
    _, _, labels = _edge_report(tris)
    if labels is None:
        # STL arrays may store the same vertex separately for each triangle.
        # Match exact coordinates for connectivity only, preserving all panels.
        _, index = np.unique(verts, axis=0, return_inverse=True)
        _, _, labels = _edge_report(index.ravel()[tris])
    if labels is None:
        raise ValueError("Burton-Miller requires closed surfaces")
    lengths = np.sqrt(np.bincount(labels, weights=areas) / np.pi)
    if (2 * np.pi * positive.min() / c) * lengths.min() >= 1:
        return None
    return lengths[labels]


class _PanelProximity(NamedTuple):
    close: bool = False
    gap: bool = False
    tight: bool = False


def panel_integration(verts, tris, centers, normals, areas, integration, check_matrix,
                      *, normal_derivative=False, check_iterative=False):
    """Check distances across a gap or wall before choosing the integration rule.

    A quadrature point can be close to another panel even if the centroids
    are staggered. For the hypersingular kernel this also affects precision.
    """
    from scipy.spatial import cKDTree
    from .panels import closest_points_on_triangles

    automatic = integration == "auto"
    if not automatic and not check_matrix and not check_iterative:
        return integration, None, False, _PanelProximity()
    limit = np.sqrt(2 * areas) / 16
    panel_radius = np.sqrt(areas / np.pi) if check_iterative else limit
    radius = panel_radius.copy()
    check_faces = automatic or check_iterative or (check_matrix and normal_derivative)
    opposing = gap = False
    if check_faces:
        radius += np.maximum.reduce([
            np.linalg.norm(verts[tris[:, j]] - centers, axis=1) for j in range(3)])
    tree = cKDTree(centers)
    counts = tree.query_ball_point(centers, radius, return_length=True)
    ends = counts.cumsum()
    aligned = np.zeros(len(tris), bool)
    close = np.zeros_like(aligned)
    tight_pair = False
    if normal_derivative:
        _, heights = _triangle_sizes(verts, tris, areas)
    start = 0
    while start < len(tris):
        offset = ends[start - 1] if start else 0
        stop = max(start + 1, int(ends.searchsorted(offset + 32768, side="right")))
        part = slice(start, stop)
        hits = tree.query_ball_point(centers[part], radius[part], return_sorted=False)
        i = np.repeat(np.arange(start, stop), counts[part])
        j = np.concatenate(hits).astype(np.intp, copy=False)
        start = stop
        facing = np.einsum("ij,ij->i", normals[i], normals[j]) < -np.cos(np.pi / 6)
        # A tilted edge can lie close to a centroid without opposing normals.
        use = i != j if normal_derivative else facing
        if not use.any():
            continue
        i, j = i[use], j[use]
        if check_matrix and not normal_derivative:
            aligned[i[np.linalg.norm(centers[j] - centers[i], axis=1) < limit[i]]] = True
        if check_faces:
            nearest = closest_points_on_triangles(centers[j], *verts[tris[i]].transpose(1, 0, 2))
            distance = np.linalg.norm(centers[j] - nearest, axis=1)
            inside = distance < limit[i]
            if check_iterative and not gap:
                # A centroid can approach a large panel far from its center.
                near = distance < panel_radius[i]
                if near.any():
                    opposing = True
                    a, b = i[near], j[near]
                    delta = centers[b] - centers[a]
                    front = np.einsum("ij,ij->i", normals[a], delta) > 0
                    back = np.einsum("ij,ij->i", normals[b], delta) < 0
                    gap = bool(np.any(front & back))
            if normal_derivative:
                # Coplanar neighbours are at least one third of the target
                # altitude away. A single much closer pair can spoil the solve.
                if np.any(inside & (distance < heights[j] / 32)):
                    tight_pair = True
                    break
                aligned[i[inside & facing[use]]] = True
                inside &= facing[use] | (distance < heights[j] / 4)
            close[i[inside]] = True
    nearby = False
    if automatic or check_iterative:
        nearby = (tight_pair or close.any()) if normal_derivative else _affected_shell(tris, close)
    if automatic:
        integration = "near" if nearby else "analytic"
    contact = _PanelProximity(opposing, gap, bool(check_iterative and nearby))
    return integration, aligned if check_matrix else None, tight_pair, contact


def _loses_height(verts, tris, centers, heights, longest):
    """Test coordinate rounding relative to the shortest altitude of each triangle."""
    def error(a):
        return np.linalg.norm(a - a.astype(np.float32), axis=1)

    lost = error(centers) + error(verts)[tris].max(axis=1)
    return _affected_shell(tris, (lost > (256 * np.finfo(np.float32).eps) * heights)
                           | (longest > 32 * heights))


def _close_edge(vertices, centers):
    """Check for a centroid almost on an edge of another panel."""
    from scipy.spatial import cKDTree

    if len(centers) < 2:
        return False
    # A face can be well shaped yet nearly touch another body. The sphere
    # around its centroid covers its three edges and a narrow margin.
    radii = np.linalg.norm(vertices - centers[:, None], axis=2).max(axis=1)
    tree = cKDTree(centers)
    radii *= 1.0001
    counts = tree.query_ball_point(centers, radii, return_length=True)
    rows = np.flatnonzero(counts > 1)
    ends = counts[rows].cumsum()
    start = 0
    while start < len(rows):
        previous = ends[start - 1] if start else 0
        stop = max(start + 1, int(ends.searchsorted(previous + 32768, side="right")))
        source = rows[start:stop]
        start = stop
        hits = tree.query_ball_point(centers[source], radii[source], return_sorted=False)
        i = np.repeat(source, counts[source])
        j = np.concatenate(hits).astype(np.intp, copy=False)
        different = i != j
        source = vertices[i[different]]
        target = centers[j[different]]
        for a in range(3):
            edge = source[:, a - 1] - source[:, a]
            ray = target - source[:, a]
            length2 = np.einsum("ij,ij->i", edge, edge)
            along = np.einsum("ij,ij->i", ray, edge)
            delta = np.clip(along, 0., length2) / np.where(length2 == 0., 1., length2)
            ray -= delta[:, None] * edge
            if np.any(np.einsum("ij,ij->i", ray, ray) < 1.e-10 * length2):
                return True
    return False


def operator_frame(verts, tris, centers, areas, k_max, opposing=None, tight_pair=False):
    """Choose an origin, coordinate precision and matrix precision.

    For rigid direct solves, closely spaced opposite panels can make
    the system sensitive even with accurate coordinates.
    """
    used = surface_vertices(verts, tris)
    lo, hi = used.min(0), used.max(0)
    center = .5 * (lo + hi)
    extent = max(np.max(np.abs(lo)), np.max(np.abs(hi)))
    centered = .5 * np.max(hi - lo)
    # Limit scale separation to eight bits. This is a geometry diagnostic,
    # not a bound on the error in the pressure.
    limit = 256 * np.sqrt(2 * np.median(areas))
    if k_max > 0:
        limit = min(limit, 256 / k_max)
    move = np.max(np.abs(center)) > 2 * centered
    longest, heights = _triangle_sizes(verts, tris, areas)
    if opposing is not None:
        sensitive = (longest > 32 * heights) | opposing
        if tight_pair or _affected_shell(tris, sensitive):
            return (center if move else None), True, True
    if (centered > limit or np.any(longest > SLENDER_RATIO * heights)
            or _close_edge(verts[tris], centers)):
        return (center if move else None), True, False
    if not move and extent <= limit and not _loses_height(verts, tris, centers, heights, longest):
        return None, False, False
    wide = _loses_height(verts - center, tris, centers - center, heights, longest)
    return (center if move or not wide else None), wide, False


def element_arrays(verts, tris, centroids, normals, areas):
    """Require one centroid, normal and positive area per triangle."""
    verts, tris = triangle_arrays(verts, tris)
    n = len(tris)
    centroids = np.asarray(unmasked(centroids, "centroids"))
    normals = np.asarray(unmasked(normals, "normals"))
    areas = np.asarray(unmasked(areas, "areas"))
    for name, arr, shape in (("centroids", centroids, (n, 3)), ("normals", normals, (n, 3)),
                             ("areas", areas, (n,))):
        if arr.shape != shape or arr.dtype.kind not in "iuf" or not np.isfinite(arr).all():
            raise ValueError(f"{name} must be a finite real array of shape {shape}")
    if np.any(areas <= 0):
        raise ValueError("element areas must be positive")
    return verts, tris, centroids, normals, areas


def is_sequence(values):
    return isinstance(values, Sequence) and not isinstance(
        values, (str, bytes, bytearray, memoryview, range))


def unmasked(values, name):
    """Check for missing entries before NumPy discards a mask during conversion."""
    if is_sequence(values):
        for item in values:
            unmasked(item, name)
    elif np.ma.is_masked(values):
        raise ValueError(f"masked values in {name}")
    return values.data if isinstance(values, np.ma.MaskedArray) else values


def coordinates(points, name):
    """Return real coordinates of shape (n, 3)."""
    x = np.asarray(unmasked(points, name))
    if (x.ndim != 2 or x.shape[1] != 3 or not len(x) or x.dtype.kind not in "iuf"
            or not np.isfinite(x).all()):
        raise ValueError(f"{name} must have three finite coordinates per row and at least one row")
    return x.astype(np.float64, copy=False)


def directions(doa, *, stored=False):
    """Check plane-wave directions, including vectors stored in single precision."""
    grid = coordinates(doa, "directions")
    error = abs(np.linalg.norm(grid, axis=1) - 1.)
    outside = error > 1e-6
    if outside.any():
        # Rounding remains after load_table converts float32 axes to float64.
        if (not stored or np.any(error > 1e-6 + np.finfo(np.float32).eps / 2)
                or not np.array_equal(grid[outside], grid[outside].astype(np.float32))):
            raise ValueError("directions must be unit vectors")
    return grid


def distinct_sources(points):
    """Treat roundoff at a pole as one direction, preserving distinct source ranges."""
    from scipy.spatial import cKDTree

    if len(points) < 2:
        return True
    distance, _ = cKDTree(points).query(points, k=2, p=np.inf)
    scale = np.max(np.abs(points), axis=1)
    return np.all(distance[:, 1] > 16 * np.finfo(float).eps * scale)


def unit_directions(grid):
    """Remove length errors in rounded directions before computing the incident phase."""
    norm = np.linalg.norm(grid, axis=1)
    # Changing a double precision grid would invalidate its setup fingerprint.
    rounded = abs(norm - 1.) > 8 * np.finfo(float).eps
    if not rounded.any():
        return grid
    unit = grid.copy()
    unit[rounded] /= norm[rounded, None]
    return unit


def elevation_groups(grid):
    """Group elevations to the angular precision of stored direction cosines."""
    x, y, z = np.asarray(grid, dtype=np.float64).T
    angles = np.degrees(np.arctan2(z, np.hypot(x, y)))
    order = np.argsort(angles)
    tol = np.degrees(np.finfo(np.float32).eps)
    sorted_angles = angles[order]
    breaks = np.diff(sorted_angles) > tol
    # A chain of small gaps can span more than one rounding interval.
    bounds = np.r_[0, np.flatnonzero(breaks) + 1, len(angles)]
    wide = sorted_angles[bounds[1:] - 1] - sorted_angles[bounds[:-1]] > tol
    for i in np.flatnonzero(wide):
        start, end = bounds[i:i + 2]
        while sorted_angles[end - 1] > sorted_angles[start] + tol:
            start = np.searchsorted(sorted_angles, sorted_angles[start] + tol, side="right")
            breaks[start - 1] = True
    groups = np.empty(len(angles), dtype=np.intp)
    groups[order] = np.cumsum(np.r_[0, breaks])
    levels = np.bincount(groups, weights=angles) / np.bincount(groups)
    return levels, groups


def workspace_mb(value):
    """Return a positive workspace size with a finite byte count."""
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        try:
            size = float(value)
        except OverflowError:
            size = 0.
        if size > 0 and np.isfinite(size * 2**20):
            return size
    raise ValueError("budget_mb must be positive and finite")


def positive_count(value, name):
    """Require a positive integer number of points or columns."""
    value = unmasked(value, name)
    try:
        count = 0 if isinstance(value, (bool, np.bool_)) else operator.index(value)
    except TypeError:
        count = 0
    if count <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return count


def source_positions(sources):
    """Return point-source positions and unit directions, both of shape (S, 3)."""
    sources = coordinates(np.atleast_2d(unmasked(sources, "sources")), "point sources")
    r0 = np.linalg.norm(sources, axis=1)
    if (r0 <= 0).any():
        raise ValueError("a point source at the origin cannot be normalized (move the origin "
                         "or the source)")
    return sources, sources / r0[:, None]


_SOURCE_TOL = 4 * np.finfo(np.float64).eps


def check_source_distance(sources, positions, name="receivers", *, within=0., peaks=False):
    """Check separation and optionally return the largest nearby field per source."""
    from scipy.spatial import cKDTree

    radii = np.linalg.norm(sources, axis=1)
    limit = max(within, 2 * _SOURCE_TOL * radii.max())
    distances, _ = cKDTree(positions).query(sources, distance_upper_bound=limit)
    check_separation(distances, radii, name)
    near = distances < within
    if peaks:
        return np.divide(radii, distances, out=np.zeros_like(radii), where=near)
    return np.count_nonzero(near)


def point_solve_precision(precision, krylov, use_chief, peak):
    """Retain the incident field when LSQR can amplify point-source errors."""
    lsqr = krylov == "lsqr" or (krylov == "auto" and use_chief)
    return "double" if precision == "single" and peak and lsqr else precision


def check_separation(distances, radii, name="receivers"):
    """Allow for roundoff when converting a source direction to Cartesian coordinates."""
    if np.any(distances <= _SOURCE_TOL * radii):
        raise ValueError(f"point sources must not coincide with {name}")


def axis_value(value):
    """Format an axis value without rounding it to an adjacent sample."""
    return str(float(value)).removesuffix(".0")


def frequencies(freqs, c=343.0):
    """Validate the real frequency grid and wave speed before opening the output."""
    f = np.asarray(unmasked(freqs, "freqs"))
    if (f.ndim != 1 or not f.size or f.dtype.kind not in "iuf"
            or not np.isfinite(f).all() or (f < 0).any()):
        raise ValueError("frequencies must be a nonempty vector of finite nonnegative values")
    speed = np.asarray(unmasked(c, "c"))
    if speed.ndim or speed.dtype.kind not in "iuf" or not np.isfinite(speed) or speed <= 0:
        raise ValueError("c must be a positive finite scalar")
    return f.astype(np.float64, copy=False)


def material_table(impedance, material_ids, rho, c, freqs, n):
    """Validate Z (M, F) and element IDs (N,), and tabulate jk beta (F, M+1) including rigid."""
    for name, value in (("rho", rho), ("c", c)):
        value = np.asarray(unmasked(value, name))
        if (value.ndim or value.dtype.kind not in "iuf" or not np.isfinite(value)
                or value <= 0):
            raise ValueError(f"{name} must be a positive finite scalar")
    if (freqs.ndim != 1 or not freqs.size or not np.all(np.isfinite(freqs))
            or np.any(freqs < 0)):
        raise ValueError("impedance requires finite nonnegative frequencies")
    z = np.asarray(unmasked(impedance, "impedance"))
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
    ids = (np.ones(n, np.int64) if material_ids is None
           else np.asarray(unmasked(material_ids, "material_ids")))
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
