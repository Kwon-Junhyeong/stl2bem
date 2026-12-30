"""Microphone transfer functions on rigid housings with one straight port."""
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
import warnings

import h5py
import numpy as np
from scipy.spatial.distance import cdist

from ._duct import _intervals, port_modes
from ._inputs import frequencies, positive_count, surface_vertices, unmasked
from ._port_coupling import _receiver_map, _solve_rows
from ._prism import sections
from ._table_io import CONVENTION, create_table, new_output, table_axes, write_frequency
from .analysis import load_table
from .backend import Backend
from .bem_core import direction_grid
from .chief import _interior_bound
from .kernels import Elements, _near_blocks, add_single_layer, double_layer
from .prep import refine_mesh
from .simulation import mesh_metadata, microphone_errors, microphone_positions
from .stl_io import _load_stl


def _check_rim(points, port, spacing):
    """Compare each microphone's distance to the rim with the nearest segment length."""
    edge = np.roll(port, -1, axis=0) - port
    length = np.linalg.norm(edge, axis=1)
    segment = length / _intervals(length, spacing)
    for i, point in enumerate(points):
        relative = point[:2] - port
        along = np.sum(relative * edge, axis=1) / length**2
        delta = relative - np.clip(along, 0., 1.)[:, None] * edge
        distance = np.linalg.norm(delta, axis=1)
        nearest = distance.min()
        tied = distance <= nearest + 128 * np.finfo(float).eps * length.max()
        size = segment[tied].max()
        if nearest < size:
            warnings.warn(f"Microphone {i + 1} is {nearest:.4g} m from the port rim. "
                          f"The nearest segment is {size:.4g} m long. "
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


def _transfer(k, wall, roof, patch, points, grid, single, room, neck, depth, length, limit):
    """Eliminate the lid pressure, then couple the aperture to the loaded exterior."""
    n, t, m = wall.n, roof.n, patch.n
    targets, wall_v, top_v = single
    x = wall.centroids

    def average(values):
        q = values[t:t + len(patch.qw) * m].reshape(len(patch.qw), m, -1)
        mean = sum(w * a for w, a in zip(patch.qw, q))
        return np.vstack((values[:t], mean, values[-len(points):]))

    matrix = np.empty((n, n), complex, order="F")
    _double(k, x, wall, matrix)
    np.fill_diagonal(matrix, .5)
    # The double layer vanishes within the top plane. Its surface limit gives
    # p_top = 2 (incident - M_wall p_wall - V g) at the roof and the aperture.
    lid = np.column_stack((_double(k, x, roof), _double(k, x, patch)))
    lid *= 2
    top = average(_double(k, targets, wall))
    for i in range(0, n, 256):
        block = slice(i, i + 256)
        matrix[block] -= lid[block] @ top[:t + m]
    rows = 2 * top[t:]
    del top
    adj = _solve_rows(matrix, rows, "exterior")
    del matrix, rows

    v = average(top_v(k))
    load = 2 * v[t:] - adj @ (wall_v(k) - lid @ v[:t + m])
    response = _receiver_map(k, room, neck, depth, length, load[:m], load[m:], limit)
    # Combine the aperture and receiver rows before applying plane waves.
    wall_row = adj[m:] - response @ adj[:m]
    top_row = wall_row @ lid
    top_row[:, t:] -= 2 * response
    result = np.empty((len(points), len(grid)), complex)
    for start in range(0, len(grid), 256):
        block = slice(start, start + 256)
        directions = grid[block].T
        inc = average(np.exp(1j * k * (targets @ directions)))
        result[:, block] = (2 * inc[t + m:] + top_row @ inc[:t + m]
                            - wall_row @ np.exp(1j * k * (x @ directions)))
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
        Maximum matrix dimension for each transverse eigenproblem, the exterior
        solve and the interface between the two sections. Surface refinement
        stops at eight times this many triangles including the internal walls.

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
        a = np.asarray(unmasked(value, label))
        if a.ndim or a.dtype.kind not in "fiu" or not np.isfinite(a) or a <= 0:
            raise ValueError(f"{label} must be positive and finite")
    if out is not None and Path(out).exists():
        raise FileExistsError(f"{Path(out).name} already exists")
    mesh = _load_stl(model, units, local_base=True)
    points, inputs = microphone_positions(mesh, mics, units)
    with microphone_errors(inputs):
        levels, cavity, port, outside = sections(mesh, points)
    _, floor, ceiling, roof = levels
    points = points.copy()
    points[:, 2] = roof
    bound = _interior_bound(surface_vertices(mesh.verts, mesh.tris), c)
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
    exterior = refined.verts[refined.tris[mask]]
    top = np.all(exterior[:, :, 2] == roof, axis=1)
    wall = _elements(exterior[~top])
    lid = _elements(exterior[top])
    metadata = mesh_metadata(mesh, model, Path(model).stem, "bbox", np.size(azimuths),
                             np.size(elevations), None)
    attrs = dict(c_sound=c, use_chief=False, n_full_mesh=len(mesh.tris), receiver_mode="surface",
                 integration="near", dyn_quad=3, precision="double", backend="numpy",
                 convention=CONVENTION, incidence="plane", formulation="vented", adjoint=True,
                 solver="direct",
                 exterior_panels=len(exterior), aperture_panels=patch.n, cavity_modes=len(room[0]),
                 port_modes=len(neck[0]), port_layers=layers, section_edge_m=section_edge * scale,
                 exterior_edge_m=max_edge * scale)
    targets = np.vstack((lid.centroids, patch.qp.reshape(-1, 3), points))
    single = (targets, _single(wall.centroids, patch), _single(targets, patch))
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
                p = _transfer(k, wall, lid, patch, points, grid, single, room, neck,
                              depth, length, limit)
                write_frequency(table, i, p.astype(np.complex64))
        if out is None:
            return load_table(path)
    return load_table(out)
