"""Save adjoint receiver rows and evaluate plane waves from additional directions."""
from __future__ import annotations

from contextlib import closing
import hashlib
import warnings

import h5py
import numpy as np

from ._inputs import axis_value, coordinates, positive_count
from ._plane import plane_height, reflected_wave
from ._table_io import (krylov_failure, pressure_axes, previous_precision_notice,
                        warn_unverified_solve)
from .backend import Backend
from .kernels import _bm_terms, plane_waves


def _chunk_length(count):
    """Balance the final chunk against the rest of a row."""
    chunks = (count + 16383) // 16384
    return (count + chunks - 1) // chunks


def _storage_bytes(n, chief, receivers, frequencies, single, normal_derivative, *, wide=False):
    """Bytes for the allocated chunks, including padding and Fletcher32 checksums."""
    size = 4 if single and not wide else 8

    def allocated(length, width, itemsize=size):
        chunk = _chunk_length(length)
        return ((length + chunk - 1) // chunk) * (chunk * width * itemsize + 4)

    points = n + chief
    geometry = allocated(points, 3) + allocated(receivers, 3) + allocated(receivers, 1)
    if normal_derivative:
        geometry += allocated(n, 3)
    return geometry + receivers * frequencies * allocated(points, 2, 4 if single else 8)


def _length_digest(lengths):
    return hashlib.sha256(np.asarray(lengths, dtype="<f8").tobytes()).hexdigest()


def _saved_lengths(f, g, n):
    """Read the coupling law used when the receiver rows were solved."""
    digest = g.attrs.get("bm_length_sha256")
    rule = f.attrs.get("bm_coupling")
    if rule is None and digest is None and "bm_length_m" not in f:
        return None
    length = f.get("bm_length_m")
    if (rule != "shell" or "normals" not in g or not isinstance(length, h5py.Dataset)
            or length.shape != (n,) or length.dtype != np.float64):
        raise ValueError("invalid Burton-Miller coupling data")
    lengths = length[:]
    if (not np.isfinite(lengths).all() or np.any(lengths <= 0)
            or digest != _length_digest(lengths)):
        raise ValueError("invalid Burton-Miller lengths for the saved adjoint rows")
    return lengths


def _saved_plane(f, g):
    height = f.attrs.get("rigid_plane_z")
    if height != g.attrs.get("rigid_plane_z"):
        raise ValueError("rigid_plane_z differs from the saved adjoint geometry")
    return height


def _prepare_rows(f, new, centers, normals, interior, positions, scale, real, complex_type):
    """Create the adjoint datasets or verify the coordinates on resume."""
    points = centers if interior is None else np.vstack((centers, interior))
    geometry = dict(points=points, receivers=positions, scale=scale)
    if normals is not None:
        geometry["normals"] = normals
    shape = len(f["freqs"]), len(positions), len(points)
    if new:
        g = f.create_group("adjoint")
        if "rigid_plane_z" in f.attrs:
            g.attrs["rigid_plane_z"] = f.attrs["rigid_plane_z"]
        if "bm_length_m" in f:
            g.attrs["bm_length_sha256"] = _length_digest(f["bm_length_m"][:])
        for key, x in geometry.items():
            data = np.asarray(x, dtype=real)
            chunks = (_chunk_length(len(data)), *data.shape[1:])
            g.create_dataset(key, data=data, chunks=chunks, fletcher32=True)
        return g.create_dataset("rows", shape=shape, dtype=complex_type,
                                chunks=(1, 1, _chunk_length(shape[2])),
                                fillvalue=complex(np.nan, np.nan), fletcher32=True)
    g = f.get("adjoint")
    if not isinstance(g, h5py.Group) or set(g) != set(geometry) | {"rows"}:
        raise ValueError("cannot resume: missing or invalid adjoint data")
    _saved_plane(f, g)
    _saved_lengths(f, g, len(centers))
    for key, x in geometry.items():
        if g[key].dtype != real:
            raise ValueError(f"cannot resume: adjoint {key} precision differs "
                             f"(stored {g[key].dtype}, requested {np.dtype(real)})")
        if not np.array_equal(g[key][:], np.asarray(x, dtype=real)):
            raise ValueError(f"cannot resume: adjoint {key} differ from solver inputs")
    if g["rows"].shape != shape:
        raise ValueError("cannot resume: invalid adjoint rows")
    if g["rows"].dtype != complex_type:
        raise ValueError(f"cannot resume: adjoint row precision differs "
                         f"(stored {g['rows'].dtype}, requested {np.dtype(complex_type)})")
    return g["rows"]


def _store_rows(dataset, index, rows, n, weight):
    """Fold the CHIEF right-hand side weights into the saved rows."""
    dataset[index, :, :n] = rows[:, :n]
    if dataset.shape[2] > n:
        dataset[index, :, n:] = rows[:, n:] * weight if rows.shape[1] > n else 0.


def _restore_phase(pressure, k, directions, origin):
    """Restore exp(+jk d.x) after solving with coordinates relative to origin."""
    pressure *= np.exp((1j * k) * (directions @ origin))


def _apply_rows(rows, fields, xp, wide, budget_mb=16.):
    """Accumulate sensitive receiver rows in double precision, keeping their storage type."""
    if not wide or rows.dtype != np.complex64:
        return rows @ fields
    r, n = rows.shape
    d = fields.shape[1]
    step = max(1, int(min(16., budget_mb) * 2**20 // (16 * (r + d))))
    out = xp.zeros((r, d), dtype=xp.complex128)
    for first in range(0, n, step):
        part = slice(first, first + step)
        out += rows[:, part].astype(xp.complex128) @ fields[part].astype(xp.complex128)
    return out


def _read_geometry(f, positions):
    """Read the coordinates in the precision of the original solve."""
    g = f.get("adjoint")
    if (not f.attrs.get("save_adjoint") or not f.attrs.get("adjoint")
            or not isinstance(g, h5py.Group)):
        raise ValueError("no saved adjoint rows. Solve with save_adjoint=True")
    required = {"points", "receivers", "scale", "rows"}
    if (f.attrs.get("formulation") not in ("chief", "burton-miller")
            or f.attrs.get("precision") not in ("single", "double", "mixed")):
        raise ValueError("invalid adjoint formulation or precision")
    bm = f.attrs["formulation"] == "burton-miller"
    if bm:
        required.add("normals")
    if not required.issubset(g) or any(not isinstance(g[k], h5py.Dataset) for k in required):
        raise ValueError("incomplete adjoint data")
    n = int(f.attrs["n_full_mesh"])
    if n <= 0 or bm != ("normals" in g) or bool(f.attrs["use_chief"]) != ("chief_points" in f):
        raise ValueError("adjoint geometry differs from the original solve")
    interior = coordinates(f["chief_points"][:], "CHIEF points") if "chief_points" in f else None
    nc = 0 if interior is None else len(interior)
    r = len(positions)
    single = f.attrs["precision"] == "single"
    wide = f.attrs.get("coordinate_precision") == "double"
    if "coordinate_precision" in f.attrs and not (single and wide):
        raise ValueError("invalid adjoint coordinate precision")
    wide_phase = single and "gmres_correction_tol" in f.attrs
    real = np.float32 if single and not wide else np.float64
    if wide_phase and g["points"].dtype == np.float64:
        real = np.float64
    promoted = f.attrs.get("matrix_precision") == "double"
    if "matrix_precision" in f.attrs and not (promoted and wide and "solver_iterations" not in f):
        raise ValueError("invalid adjoint matrix precision")
    dtype = np.complex64 if single and not promoted else np.complex128
    rows = g["rows"]
    if (rows.shape != (len(f["freqs"]), r, n + nc) or rows.dtype != dtype
            or any(g[key].dtype != real for key in required - {"rows"})):
        raise ValueError("invalid adjoint dimensions or precision")
    pts = coordinates(g["points"][:], "adjoint points")
    rec = coordinates(g["receivers"][:], "adjoint receivers")
    scale = g["scale"][:]
    normals = coordinates(g["normals"][:], "adjoint normals") if bm else None
    origin = None
    if "operator_origin" in f:
        origin = f["operator_origin"][()]
        if (not single or np.shape(origin) != (3,) or origin.dtype != np.float64
                or not np.isfinite(origin).all()):
            raise ValueError("invalid operator origin")
        positions = positions - origin
        if nc:
            interior = (interior - origin).astype(real)
    # Older tables can store the axes at lower precision than the saved rows.
    axis = f["positions"] if "positions" in f else f["centroids"]
    check = np.float64 if real == np.float64 and axis.dtype.itemsize == 8 else np.float32
    point_type = check
    if nc and f["chief_points"].dtype.itemsize == 4:
        point_type = np.float32
    if (len(pts) != n + nc or scale.shape != (r,) or not np.isfinite(scale).all()
            or not np.array_equal(rec.astype(check), positions.astype(check))
            or (nc and not np.array_equal(pts[n:].astype(point_type), interior.astype(point_type)))
            or (bm and (nc or len(normals) != n))):
        raise ValueError("invalid adjoint geometry")
    lengths = _saved_lengths(f, g, n)
    if wide_phase:
        real = np.float64
    return rows, pts, rec, scale, normals, real, dtype, origin, lengths


def evaluate_directions(path, azimuths, elevations=0, *, band=None, backend="numpy",
                        doa_chunk=128, precision="stored"):
    """Compute plane-wave pressures from saved adjoint rows without another solve.

    Parameters
    ----------
    path : str or Path
        HDF5 table written with ``save_adjoint=True``.
    azimuths : float or array_like
        Angles in degrees from +x towards +y.
    elevations : float or array_like
        Angles in degrees above the xy plane. With a rigid reflecting plane,
        elevations must be nonnegative.
    band : tuple of float, optional
        Inclusive frequency limits [Hz]. By default use the full table.
    backend : {"numpy", "cupy", "auto"}
        Array backend for the incident fields and matrix products.
    doa_chunk : int, optional
        Number of directions to evaluate at once.
    precision : {"stored", "double"}
        With "stored", use the precision of the saved rows and return complex64
        pressures. With "double", evaluate the incident field and matrix products
        in double precision and return complex128 pressures.

    Returns
    -------
    Table
        Pressure at the original receivers for all requested angle combinations,
        with elevation varying fastest. The attributes `solver_precision` and
        `evaluation_precision` give the original solver setting and the arithmetic
        used to evaluate the pressures.

    Raises
    ------
    ValueError
        If the file lacks adjoint data, the band is empty or any selected
        frequency is incomplete or the requested precision is invalid.

    Notes
    -----
    Changing the evaluation precision leaves the stored coordinates and
    receiver rows unchanged. It cannot recover accuracy lost in the solve.
    """
    from .analysis import Table

    columns = _direction_tables(path, azimuths, elevations, band=band, backend=backend,
                                doa_chunk=doa_chunk, ordered=False, precision=precision)
    with closing(columns):
        freqs, first = next(columns)
        if len(freqs) == 1:
            return first
        p = np.empty((*first.p.shape[:2], len(freqs)), first.p.dtype)
        p[:, :, :1] = first.p
        for j, (_, table) in enumerate(columns, 1):
            p[:, :, j] = table.p[:, :, 0]
    return Table(p, first.doa, freqs, first.positions, first.attrs,
                 requested_positions=first.requested_positions)


def _direction_tables(path, azimuths, elevations, *, band, backend, doa_chunk, ordered,
                      precision):
    """Yield the selected frequency axis and one pressure table per frequency."""
    from .analysis import Table, _band_mask, _requested_positions
    from .bem_core import direction_grid

    if not isinstance(precision, str) or precision not in ("stored", "double"):
        raise ValueError("evaluation precision must be 'stored' or 'double'")
    grid = direction_grid(azimuths, elevations)
    step = positive_count(doa_chunk, "doa_chunk")
    with h5py.File(path, "r") as f:
        try:
            hz, _, positions, src, done = pressure_axes(f)
        except KeyError:
            raise ValueError("missing pressure table data") from None
        if src is not None:
            raise ValueError("saved adjoint rows require plane waves")
        targets = None
        if "requested_positions" in f:
            targets = _requested_positions(f["requested_positions"][:], positions)
        ids = np.flatnonzero(_band_mask(hz, band))
        if not ids.size:
            raise ValueError("no frequencies in the requested band")
        if ordered:
            ids = ids[np.argsort(hz[ids])]
        if not done[ids].all():
            index = ids[~done[ids]][0]
            detail = krylov_failure(f, index)
            message = "the selected band contains incomplete frequencies"
            if detail:
                message += f" at {axis_value(hz[index])} Hz. {detail}"
            raise ValueError(message)
        warn_unverified_solve(f, ids)
        try:
            geometry = _read_geometry(f, positions)
            rows, pts, rec, scale, normals, real, dtype, origin, lengths = geometry
            c = float(f.attrs["c_sound"])
        except KeyError:
            raise ValueError("missing adjoint metadata") from None
        height = _saved_plane(f, f["adjoint"])
        if height is not None:
            height = plane_height(height, pts, grid, rec)
        if not np.isfinite(c) or c <= 0:
            raise ValueError("invalid speed of sound")
        if notice := previous_precision_notice(f, hz[ids], positions, points=pts):
            warnings.warn(notice, RuntimeWarning, stacklevel=3)
        if precision == "double":
            real, dtype = np.float64, np.complex128
        output = np.complex128 if precision == "double" else np.complex64
        bk = Backend(backend)
        xp = bk.xp
        points = bk.asarray(pts, dtype=real)
        receivers = bk.asarray(rec, dtype=real)
        direct = bk.asarray(scale[:, None], dtype=real)
        directions = bk.asarray(grid, dtype=real)
        receiver_directions = directions
        if f.attrs.get("receiver_mode") == "representation":
            world = positions if origin is None else positions - origin
            receivers = bk.asarray(world, dtype=np.float64)
            receiver_directions = bk.asarray(grid, dtype=np.float64)
        if normals is not None:
            normals = bk.asarray(normals, dtype=real)
        if lengths is not None:
            lengths = bk.asarray(lengths, dtype=np.float64)
        keys = ("c_sound", "origin_shift", "convention", "incidence", "receiver_mode",
                "rigid_plane_z")
        attrs = {k: f.attrs[k] for k in keys if k in f.attrs}
        attrs["solver_precision"] = f.attrs["precision"]
        attrs["evaluation_precision"] = "single" if dtype == np.complex64 else "double"
        for key in ("coordinate_precision", "matrix_precision"):
            if key in f.attrs:
                attrs[key] = f.attrs[key]
        selected = hz[ids]
        for index in ids:
            p = np.empty((len(rec), len(grid), 1), output)
            table = Table(p, grid, hz[index:index + 1], positions, attrs,
                          requested_positions=targets)
            if hz[index] == 0:
                p.fill(1. if height is None else 2.)
                yield selected, table
                continue
            a = rows[index]
            if not np.isfinite(a).all():
                raise ValueError(f"invalid adjoint rows at {axis_value(hz[index])} Hz")
            w = bk.asarray(a, dtype=dtype)
            k = 2 * np.pi * hz[index] / c
            _, bm_normals = _bm_terms(k, lengths, normals, xp)
            wide_sum = ("coordinate_precision" in f.attrs
                        or ("solver_refined_columns" in f and f["solver_refined_columns"][index]))
            for i in range(0, len(grid), step):
                d = directions[i:i + step]
                rhs = plane_waves(k, d, points, dtype, xp, bm_normals=bm_normals)
                if height is not None:
                    rhs += reflected_wave(k, d, points, height, dtype, xp)
                out = _apply_rows(w, rhs, xp, wide_sum)
                directions_i = receiver_directions[i:i + step]
                incoming = plane_waves(k, directions_i, receivers, dtype, xp)
                if height is not None:
                    incoming += reflected_wave(k, directions_i, receivers, height, dtype, xp)
                out += direct * incoming
                p[:, i:i + step, 0] = bk.asnumpy(out)
                del rhs, out
            del w
            if origin is not None:
                _restore_phase(p[:, :, 0], k, grid, origin)
            if not np.isfinite(p).all():
                raise ValueError("non-finite pressure from saved adjoint rows at "
                                 f"{axis_value(hz[index])} Hz")
            yield selected, table
