"""Pressure on points around the body (field maps) and on its elements.

    from stl2bem.viz import plane_grid, field_on_points
    pts, shape = plane_grid(center=(0, 0, 0), u=(1, 0, 0), v=(0, 0, 1), half=(0.3, 0.3),
                            n=(181, 181))
    p = field_on_points(mesh, 2000.0, [1, 0, 0], pts).reshape(shape)
"""
from __future__ import annotations

import os
import tempfile

import numpy as np

from .analysis import load_table
from .bem_core import solve_table
from .chief import chief_points, points_inside


def plane_grid(center, u, v, half, n):
    """Points of a rectangular grid on the plane ``center + a u + b v``.

    Parameters
    ----------
    center : array_like, shape (3,)
        Centre of the grid [m].
    u, v : array_like, shape (3,)
        Directions that span the plane.
    half : tuple of float
        Half extents: ``a`` runs over ``[-half[0], half[0]]`` and ``b`` over
        ``[-half[1], half[1]]``.
    n : tuple of int
        Number of points along `u` and along `v`.

    Returns
    -------
    points : ndarray, shape (n[1] * n[0], 3)
        Grid points, row by row.
    shape : tuple of int
        ``(n[1], n[0])``: the row index runs along `v` and the column index along `u`.
    """
    center, u, v = (np.asarray(x, np.float64) for x in (center, u, v))
    a = np.linspace(-half[0], half[0], n[0])
    b = np.linspace(-half[1], half[1], n[1])
    A, B = np.meshgrid(a, b)
    pts = center + A[..., None] * u + B[..., None] * v
    return pts.reshape(-1, 3), A.shape


def field_on_points(mesh, freq, doa, points, chief=None, backend="auto", precision="single",
                    min_clearance: float = 0.0, budget_mb: float = 512.0, verbose: bool = False):
    """Total pressure at field points for one frequency and one direction.

    Parameters
    ----------
    mesh : Mesh
        Surface of the body.
    freq : float
        Frequency [Hz].
    doa : array_like, shape (3,)
        Unit vector towards the source.
    points : array_like, shape (P, 3)
        Field points [m].
    chief : ndarray, shape (m, 3), optional
        CHIEF points. Default: 20 points from `chief_points`.
    backend : {"auto", "cupy", "numpy"}
        Array library of the solve.
    precision : {"single", "double"}
        Floating-point precision of the solve.
    min_clearance : float
        Points closer than this to an element centroid are not evaluated [m].
    budget_mb : float
        Memory for the temporaries of the solve [MB].
    verbose : bool
        Print the progress of the solve.

    Returns
    -------
    p : ndarray of complex, shape (P,)
        Total pressure relative to the free-field pressure at the origin. NaN inside the body and
        within `min_clearance` of the surface.
    """
    pts = np.asarray(points, np.float64)
    inside = points_inside(pts, mesh.verts, mesh.tris, use_gpu=(backend != "numpy"))
    if min_clearance > 0:
        from scipy.spatial import cKDTree
        inside |= cKDTree(mesh.centroids).query(pts)[0] < min_clearance
    out = np.full(len(pts), np.nan + 1j * np.nan, np.complex64)
    sel = np.nonzero(~inside)[0]
    if chief is None:
        chief = chief_points(mesh, n=20, seed=0, use_gpu=(backend != "numpy"), verbose=False)
    with tempfile.TemporaryDirectory() as tmp:
        fn = os.path.join(tmp, "field.h5")
        solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas, [float(freq)],
                    np.atleast_2d(np.asarray(doa, np.float64)), fn, receivers=pts[sel],
                    chief_points=chief, backend=backend, precision=precision, budget_mb=budget_mb,
                    verbose=verbose)
        out[sel] = load_table(fn).p[:, 0, 0]
    return out


def surface_on_elements(mesh, freqs, doa, chief=None, backend="auto", verbose: bool = False):
    """Total pressure at the centroid of every element, for colouring the surface.

    Parameters
    ----------
    mesh : Mesh
        Surface of the body.
    freqs : float or array_like, shape (F,)
        Frequencies [Hz].
    doa : array_like, shape (3,) or (D, 3)
        Unit vectors towards the sources.
    chief : ndarray, shape (m, 3), optional
        CHIEF points. Default: 20 points from `chief_points`.
    backend : {"auto", "cupy", "numpy"}
        Array library of the solve.
    verbose : bool
        Print the progress of the solve.

    Returns
    -------
    p : ndarray of complex, shape (N, D, F)
    """
    if chief is None:
        chief = chief_points(mesh, n=20, seed=0, use_gpu=(backend != "numpy"), verbose=False)
    with tempfile.TemporaryDirectory() as tmp:
        fn = os.path.join(tmp, "surf.h5")
        solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                    np.atleast_1d(freqs), np.atleast_2d(np.asarray(doa, np.float64)), fn,
                    panel_indices=np.arange(len(mesh.tris)), chief_points=chief, backend=backend,
                    verbose=verbose)
        return load_table(fn).p

