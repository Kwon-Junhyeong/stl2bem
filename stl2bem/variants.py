"""Reuse the unchanged part of a rigid body across several designs."""
from __future__ import annotations

from contextlib import ExitStack
import os
from pathlib import Path
import warnings

import h5py
import numpy as np
from scipy import linalg

from ._field import check_field_points, warn_resolution
from ._inputs import (coordinates, directions, distinct_sources, frequencies, surface_vertices,
                      unit_directions, workspace_mb)
from ._table_io import (CONVENTION, create_table, mesh_fingerprint, new_output,
                        setup_fingerprint, table_axes, write_frequency)
from .backend import Backend
from .bem_core import _assemble_direct
from .chief import _interior_bound, _interior_notice, chief_points
from .kernels import Elements, double_layer, plane_waves
from .stl_io import Mesh, mesh_from_arrays
from ._interactions import CrossBlocks, _sources
from ._reuse import SharedLU, UnsafeUpdate


def _prepare(mesh, receivers):
    if not isinstance(mesh, Mesh):
        raise TypeError("each design must be a Mesh with coordinates in metres")
    if np.any(mesh.info.get("origin_shift", 0)):
        raise ValueError("use recenter='none' and a common origin for all designs")
    body = mesh_from_arrays(mesh.verts, mesh.tris, exterior_only=True)
    if len(body.tris) != len(mesh.tris):
        raise ValueError("remove enclosed shells and degenerate triangles before comparing designs")
    check_field_points(receivers, body.verts, body.tris, use_gpu=False)
    warn_resolution(receivers, body.verts, body.tris, receiver=True)
    return body


def _orders(bodies):
    # Only an exact match may share an operator. Keep the first body's order.
    indices = []
    for body in bodies:
        triangles = body.verts[body.tris].copy()
        triangles[triangles == 0] = 0.
        mapping = {triangle.tobytes(): i for i, triangle in enumerate(triangles)}
        if len(mapping) != len(triangles):
            raise ValueError("duplicate triangle in a design")
        indices.append(mapping)
    fixed = set(indices[0]).intersection(*indices[1:])
    n = len(fixed)
    if n == 0:
        raise ValueError("no identical panels across designs, use solve_table separately")
    keys = [key for key in indices[0] if key in fixed]
    orders = []
    for mapping in indices:
        order = [mapping[key] for key in keys]
        order.extend(i for key, i in mapping.items() if key not in fixed)
        orders.append(np.asarray(order))
    return n, orders


class _Design:
    def __init__(self, body, order, fixed, positions, k_max, budget):
        self.positions = positions
        self.budget = budget
        self.interior = chief_points(body, n=20, seed=0, use_gpu=False, verbose=False,
                                     k_max=k_max, rule="depth")
        if not len(self.interior):
            self.interior = None
        self.el = Elements(Backend("numpy"), body.verts, body.tris[order],
                           body.centroids[order], body.normals[order], body.areas[order],
                           dyn_quad=1, real_dtype=np.float64)
        self.blocks = (CrossBlocks(self.el, self.interior, fixed, budget)
                       if fixed < self.el.n else None)
        self.full = False

    def _independent(self, k, t):
        n = self.el.n
        extra = 0 if self.interior is None else len(self.interior)
        a = np.empty((n + extra, n), dtype=complex, order="F")
        _assemble_direct(k, self.el, self.interior, 1., None, None, "near",
                         self.budget, a[:n], a[n:])
        w, _, rank, _ = linalg.lstsq(a.T, t.T, lapack_driver="gelsy")
        if rank < n:
            raise np.linalg.LinAlgError("rank deficient system in independent solve")
        return w.T

    def pressure(self, k, shared, grid):
        t = -double_layer(k, self.positions, self.el, np.complex128,
                          "near", budget_mb=self.budget)
        self.full = shared is None
        if shared is not None:
            try:
                if self.blocks is None:
                    # The baseline can be the common body without any attachment.
                    c = (t[:0] if self.interior is None else
                         double_layer(k, self.interior, self.el, np.complex128,
                                      "near", budget_mb=self.budget))
                    w = shared.adjoint(np.empty((self.el.n, 0)), c, c[:, :0], t)
                else:
                    w = shared.adjoint(*self.blocks.matrix(k), t)
            except UnsafeUpdate:
                self.full = True
        if self.full:
            w = self._independent(k, t)

        n = self.el.n
        out = np.empty((len(t), len(grid)), dtype=np.complex64)
        width = max(1, int(self.budget * 2**20 / (64 * w.shape[1])))
        for i in range(0, len(grid), width):
            part = grid[i:i+width]
            incident = plane_waves(k, part, self.el.centroids, np.complex128, np, parallel=False)
            result = w[:, :n] @ incident
            if self.interior is not None:
                rhs = plane_waves(k, part, self.interior, np.complex128, np, parallel=False)
                result += w[:, n:] @ rhs
            result += plane_waves(k, part, self.positions, np.complex128, np, parallel=False)
            out[:, i:i+width] = result
        return out


def _common_factor(k, fixed, budget):
    a = np.empty((fixed.n, fixed.n), dtype=np.complex128, order="F")
    double_layer(k, fixed.centroids, fixed, np.complex128, "near",
                 exclude_self=True, budget_mb=budget, out=a)
    a.flat[::fixed.n+1] += .5
    try:
        return SharedLU(a)
    except UnsafeUpdate:
        return None


def solve_variants(meshes, freqs, doa_grid, outputs, *, receivers, c=343., budget_mb=128.):
    """Write one pressure table per rigid design, sharing a factorization at each frequency.

    Parameters
    ----------
    meshes : sequence of Mesh
        Two or more closed meshes in a common frame. Preserve unchanged triangles
        with the same vertex order. Supply exterior surfaces only.
    freqs : array_like
        Distinct positive frequencies in Hz.
    doa_grid : array_like
        Distinct unit vectors towards the plane-wave sources, shape (D, 3).
    outputs : sequence of paths
        A new HDF5 path per design. Existing files are never overwritten.
    receivers : array_like
        Fixed points in the exterior air in metres, shape (R, 3).
    c : float, optional
        Speed of sound in metres per second.
    budget_mb : float, optional
        Workspace for assembly in MiB. Excludes factors, mesh arrays and outputs.

    Notes
    -----
    Uses the direct CPU formulation with automatic CHIEF points, near integration,
    one quadrature point and double precision. If no points fit inside a body,
    its system uses only boundary equations. Check the use_chief attribute.
    Each file records independent QR fallbacks in the boolean dataset
    independent_solve. Pressures are stored as complex64. Each file is closed
    before moving to its destination. A filesystem error can leave a subset of
    the completed files in place.
    """
    meshes = tuple(meshes)
    if isinstance(outputs, (str, bytes, os.PathLike)):
        raise TypeError("outputs must be a sequence of paths")
    paths = tuple(Path(p) for p in outputs)
    if len(meshes) < 2 or len(meshes) != len(paths):
        raise ValueError("provide at least two meshes and one output path for each")
    if len(set(p.resolve() for p in paths)) != len(paths):
        raise ValueError("use distinct output paths")
    if os.name == "nt":
        for path in paths:
            if (path.name.endswith((" ", ".")) or
                    any(ch in '<>:"|?*' or ord(ch) < 32 for ch in path.name)):
                raise ValueError("invalid Windows output filename")
    hz = frequencies(freqs, c)
    if np.any(hz == 0) or len(np.unique(hz)) != len(hz):
        raise ValueError("solve_variants requires distinct positive frequencies")
    positions = coordinates(receivers, "receivers")
    grid = directions(doa_grid)
    wave = unit_directions(grid)
    if not distinct_sources(wave):
        raise ValueError("solve_variants requires distinct directions")
    budget = workspace_mb(budget_mb)
    with ExitStack() as stack:
        targets = [stack.enter_context(new_output(path)) for path in paths]
        bodies = [_prepare(mesh, positions) for mesh in meshes]
        count, orders = _orders(bodies)
        # Match solve_table's operation order at CHIEF count transitions.
        k_max = 2 * np.pi * float(np.max(hz)) / c
        designs = [_Design(body, order, count, positions, k_max, budget / len(meshes))
                   for body, order in zip(bodies, orders)]
        fixed = _sources(designs[0].el, slice(count))
        tables = []
        for design, path, body in zip(designs, targets, bodies):
            f = stack.enter_context(h5py.File(path, "x"))
            data = table_axes(hz, grid, positions, None)
            if design.interior is not None:
                data["chief_points"] = design.interior
            attrs = dict(c_sound=c, use_chief=design.interior is not None, n_full_mesh=design.el.n,
                         receiver_mode="representation", integration="near", dyn_quad=1,
                         precision="double", backend="numpy", convention=CONVENTION,
                         incidence="plane", formulation="chief", adjoint=True, shared_panels=count)
            if wave is not grid:
                attrs["normalized_directions"] = True
            # Include the original geometry even when only a subset of panels is shared.
            # Variant tables have different solve records and cannot resume a single solve.
            arrays = [("variant_vertices", body.verts, np.float64), ("tris", body.tris, np.int64),
                      ("freqs", hz, np.float64), ("positions", positions, np.float64),
                      ("doa_grid", wave, np.float64)]
            if design.interior is not None:
                arrays.append(("chief_points", design.interior, np.float64))
            attrs["setup_sha256"] = setup_fingerprint(arrays, attrs)(None)
            attrs["mesh_sha256"] = mesh_fingerprint(body.verts, body.tris)
            if design.interior is None:
                bound = _interior_bound(surface_vertices(body.verts, body.tris), c)
                if bound is not None:
                    attrs["interior_bound_hz"] = bound
                    notice = _interior_notice(bound, hz)
                    if notice:
                        warnings.warn(notice, RuntimeWarning, stacklevel=2)
            create_table(f, data, attrs)
            f.create_dataset("independent_solve", shape=(len(hz),), dtype=bool)
            tables.append(f)
        for i, freq in enumerate(hz):
            k = 2 * np.pi * freq / c
            shared = _common_factor(k, fixed, budget)
            for design, table in zip(designs, tables):
                p = design.pressure(k, shared, wave)
                table["independent_solve"][i] = design.full
                write_frequency(table, i, p)
            del shared
