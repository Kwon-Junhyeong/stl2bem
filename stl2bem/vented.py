"""Microphone transfer functions on rigid housings with one straight port."""
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
import warnings

import h5py
import numpy as np
from scipy import linalg
from scipy.spatial.distance import cdist

from ._duct import _junction, port_modes
from ._inputs import frequencies, positive_count
from ._prism import sections
from ._table_io import CONVENTION, create_table, new_output, table_axes, write_frequency
from .analysis import load_table
from .backend import Backend
from .bem_core import direction_grid
from .chief import _interior_bound
from .kernels import Elements, _near_blocks, add_single_layer, double_layer
from .prep import refine_mesh
from .simulation import mesh_metadata, microphone_errors, microphone_positions
from .stl_io import build_mesh


def _check_rim(points, port, spacing):
    """Compare each microphone's distance to the rim with the nearest segment length."""
    edge = np.roll(port, -1, axis=0) - port
    length = np.linalg.norm(edge, axis=1)
    segment = length / np.ceil(length / spacing)
    for i, point in enumerate(points):
        relative = point[:2] - port
        along = np.sum(relative * edge, axis=1) / length**2
        delta = relative - np.clip(along, 0., 1.)[:, None] * edge
        distance = np.linalg.norm(delta, axis=1)
        j = np.argmin(distance)
        if distance[j] < segment[j]:
            warnings.warn(f"Microphone {i + 1} is {distance[j]:.4g} m from the port rim. "
                          f"The nearest segment is {segment[j]:.4g} m long. "
                          "Check convergence with smaller section_edge and more port_layers.",
                          RuntimeWarning, stacklevel=3)


def _elements(triangles):
    """Flat triangles with outward normals on the exterior or the aperture."""
    v = triangles.reshape(-1, 3)
    t = np.arange(len(v)).reshape(-1, 3)
    a, b, c = triangles.transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    size = np.linalg.norm(n, axis=1)
    return Elements(Backend("numpy"), v, t, triangles.mean(axis=1), n / size[:, None],
                    size / 2, 3, np.float64)


def _single(targets, patch):
    """Keep the static integral, including its singular terms, across frequencies."""
    static = np.zeros((len(targets), patch.n), dtype=np.complex128)
    add_single_layer(static, 0., targets, patch, 1., 32)
    base = static.real.copy()
    area = patch.areas / (4 * np.pi)
    tile = max(1, 2**19 // patch.n)

    def evaluate(k):
        result = base.astype(complex)
        for start in range(0, len(targets), tile):
            rows = slice(start, start + tile)
            for q, weight in zip(patch.qp, patch.qw):
                r = cdist(targets[rows], q)
                zero = r == 0
                r[zero] = 1.
                delta = np.expm1(-1j * k * r) / r
                delta[zero] = -1j * k
                result[rows] += delta * (weight * area)
        return result

    return evaluate


def _double(k, targets, panels, out=None):
    from . import cpu_kernels
    if (out is None and len(targets) > 32 and cpu_kernels.available()
            and cpu_kernels.phase_in_range(k, targets, panels)):
        values = np.empty((len(targets), panels.n), dtype=np.complex128, order="F")
        cpu_kernels.target_columns(k, targets, panels, values)
        for rows, block in _near_blocks(targets, panels):
            block.add(values[rows], k)
        return values
    return double_layer(k, targets, panels, np.complex128, "near", out=out,
                        threads=None if out is not None else 1, budget_mb=64,
                        exclude_self=out is not None)


def _transfer(k, wall, patch, points, grid, trace, single, *, admittance=False):
    """Solve for the adjoint rows of the coupled pressure and aperture flux system."""
    n, m = wall.n, patch.n
    matrix = np.empty((n + m, n + m), dtype=np.complex128, order="F")
    _double(k, wall.centroids, wall, matrix[:n, :n])
    matrix[np.arange(n), np.arange(n)] = .5
    wall_v, opening_v, point_v = single
    pressure = _double(k, wall.centroids, patch)
    matrix[n:, :n] = 0
    matrix[n:, n:] = 0. if admittance else .5 * trace
    top = (wall.v0[:, 2] == points[0, 2]) & (wall.v1[:, 2] == points[0, 2])
    top &= wall.v2[:, 2] == points[0, 2]
    pressure[top] = 0
    matrix[:n, n:] = wall_v(k)
    for q, weight, potential in zip(patch.qp, patch.qw, opening_v):
        matrix[n:, :n] += weight * _double(k, q, wall)
        matrix[n:, n:] += weight * potential(k)
    # The double layer vanishes between coplanar points in the principal value integral.
    matrix[n:, :n][:, top] = 0
    receiver = point_v(k)
    if admittance:
        matrix[:, n:] = matrix[:, n:] @ trace
        matrix[:n, n:] += pressure
        matrix[n + np.arange(m), n + np.arange(m)] += .5
        receiver = receiver @ trace
    else:
        matrix[:n, n:] += pressure @ trace
    rows = np.column_stack([_double(k, points, wall), receiver])
    rows[:, :n][:, top] = 0
    lu, piv = linalg.lu_factor(matrix)
    adj = linalg.lu_solve((lu, piv), rows.T, trans=1).T
    error = np.linalg.norm(adj @ matrix - rows, axis=1)
    if not np.all(error <= 1e-8 * np.linalg.norm(rows, axis=1)):
        raise ArithmeticError("the coupled system failed the receiver row check")

    def wave(x, directions):
        return np.exp(1j * k * (x @ directions.T))

    result = np.empty((len(points), len(grid)), np.complex128)
    for start in range(0, len(grid), 256):
        block = slice(start, start + 256)
        directions = grid[block]
        incident = wave(wall.centroids, directions)
        mean = sum(w * wave(q, directions) for w, q in zip(patch.qw, patch.qp))
        result[:, block] = 2 * (wave(points, directions) - adj[:, :n] @ incident
                                - adj[:, n:] @ mean)
    return result


def simulate_vented(model, mics, *, units, freqs, azimuths, max_edge, section_edge,
                    port_layers, elevations=0, c=343., out=None, max_order=4096):
    """Compute plane-wave responses at flush microphones on a vented housing.

    Parameters
    ----------
    model : path-like
        Closed STL of a rigid vertical prism with a single vertical port above
        one cavity. All three cross sections must be convex and constant in z.
    mics : path-like or array_like, shape (R, 3)
        Microphone positions on the horizontal top face, away from its edges.
    units : {"mm", "cm", "m"}
        Length unit of the STL, microphone coordinates and both edge settings.
    freqs : array_like
        Nonnegative frequencies in Hz.
    azimuths, elevations : float or array_like
        Source angles in degrees. Elevation varies fastest.
    max_edge : float
        Maximum edge length on the exterior surface.
    section_edge : float
        Target spacing on the cavity cross section away from the port.
    port_layers : int
        Number of radial intervals on the port section.
    c : float, optional
        Speed of sound in m/s.
    out : path-like, optional
        New HDF5 file. An existing file is preserved.
    max_order : int, optional
        Maximum matrix dimension for each transverse eigenproblem and the
        coupled exterior solve. The surface refinement stops at eight times
        this many triangles including the internal walls.

    Returns
    -------
    Table
        Total pressure relative to the incident pressure at the bounding box centre.

    Raises
    ------
    ValueError
        The geometry, receiver positions or frequencies are outside the supported range.
    ArithmeticError
        The modal or receiver equations fail their numerical checks.

    Notes
    -----
    This experimental CPU solver couples the exterior field to the modes of the
    two air columns with the exp(+i omega t) convention. Refine both sections
    and the exterior near resonances. See "Vented housings" in docs/method.md.
    """
    hz = frequencies(freqs, c)
    grid = direction_grid(azimuths, elevations)
    limit = positive_count(max_order, "max_order")
    layers = positive_count(port_layers, "port_layers")
    if units not in ("mm", "cm", "m"):
        raise ValueError("units must be mm, cm or m")
    for label, value in (("max_edge", max_edge), ("section_edge", section_edge)):
        a = np.asarray(value)
        if a.ndim or a.dtype.kind not in "fiu" or not np.isfinite(a) or a <= 0:
            raise ValueError(f"{label} must be positive and finite")
    if out is not None and Path(out).exists():
        raise FileExistsError(f"{Path(out).name} already exists")
    mesh = build_mesh(model, units=units, f_max=hz.max(), c=c, verbose=False)
    points, inputs = microphone_positions(mesh, mics, units)
    with microphone_errors(inputs):
        levels, cavity, port, outside = sections(mesh, points)
    _, floor, ceiling, roof = levels
    points = points.copy()
    points[:, 2] = roof
    bound = _interior_bound(mesh.verts, c)
    if bound is None or hz.max() >= bound:
        raise ValueError("frequencies must be below the first interior mode of the bounding box")
    scale = mesh.info["scale_to_m"]
    refined = refine_mesh(mesh, max_edge=float(max_edge) * scale, max_triangles=8 * limit)
    mask = np.isin(refined.source_triangle_indices, mesh.source_triangle_indices[outside])
    cap, room, neck = port_modes(cavity, port, float(section_edge) * scale, layers, limit)
    if mask.sum() + len(cap) > limit:
        raise ValueError("the coupled exterior matrix exceeds max_order")
    _check_rim(points, port, float(section_edge) * scale)
    triangles = np.dstack([cap, np.full(cap.shape[:2], roof)])
    patch = _elements(triangles)
    wall = _elements(refined.verts[refined.tris[mask]])
    metadata = mesh_metadata(mesh, model, Path(model).stem, "bbox", np.size(azimuths),
                             np.size(elevations), None)
    attrs = dict(c_sound=c, use_chief=False, n_full_mesh=len(mesh.tris), receiver_mode="surface",
                 integration="near", dyn_quad=3, precision="double", backend="numpy",
                 convention=CONVENTION, incidence="plane", formulation="vented", adjoint=True,
                 solver="direct",
                 exterior_panels=wall.n, aperture_panels=patch.n, cavity_modes=len(room[0]),
                 port_modes=len(neck[0]), port_layers=layers, section_edge_m=section_edge * scale,
                 exterior_edge_m=max_edge * scale)
    single = (_single(wall.centroids, patch), [_single(q, patch) for q in patch.qp],
              _single(points, patch))
    destination = new_output(out) if out is not None else nullcontext(BytesIO())
    with destination as path:
        with h5py.File(path, "w") as table:
            create_table(table, table_axes(hz, grid, points, None), attrs, metadata)
            for i, f in enumerate(hz):
                if f == 0:
                    write_frequency(table, i, 1. + 0j)
                    continue
                k = 2 * np.pi * (f / float(c))
                depth, length = ceiling - floor, roof - ceiling
                # At coincident axial poles the two uniform modes impose the same
                # flux constraint. Prescribe the aperture pressure instead.
                admittance = (k * max(depth, length) < 1e-3 or
                              max(abs(np.sin(k * depth)), abs(np.sin(k * length))) < 5e-4)
                trace = _junction(k, room, neck, depth, length, admittance=admittance, limit=limit)
                p = _transfer(k, wall, patch, points, grid, trace, single, admittance=admittance)
                write_frequency(table, i, p.astype(np.complex64))
        if out is None:
            return load_table(path)
    return load_table(out)
