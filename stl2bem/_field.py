"""Exterior field points on a closed triangle mesh."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .chief import points_inside
from .panels import closest_points_on_triangles
from .stl_io import _edge_report


_PAIR_LIMIT = 65536  # maximum number of point-triangle pairs per distance calculation


def _near_surface(points, triangles, tol, clearance):
    """Find boundary points and points within the clearance of any triangle."""
    lo, hi = triangles.min(axis=1), triangles.max(axis=1)
    center = (lo + hi) / 2
    radius = np.max(hi - lo, axis=1) / 2 + clearance + 2 * tol
    near = np.zeros(len(points), bool)
    for start in range(0, len(points), _PAIR_LIMIT):
        block = points[start:start + _PAIR_LIMIT]
        tree = cKDTree(block)
        counts = tree.query_ball_point(center, radius, p=np.inf, return_length=True)
        faces = np.flatnonzero(counts)
        ends = np.cumsum(counts[faces])
        first = 0
        while first < len(faces):
            limit = _PAIR_LIMIT + (ends[first - 1] if first else 0)
            last = np.searchsorted(ends, limit, side="right")
            ids = faces[first:last]
            hits = tree.query_ball_point(center[ids], radius[ids], p=np.inf, return_sorted=False)
            rows = np.concatenate(hits)
            cols = np.repeat(ids, counts[ids])
            p = block[rows]
            closest = closest_points_on_triangles(p, *triangles[cols].transpose(1, 0, 2))
            distance = np.linalg.norm(p - closest, axis=1)
            near[start + rows[(distance <= tol) | (distance < clearance)]] = True
            first = last
    return near


def _enclosed(points, verts, tris, use_gpu):
    """A point enclosed by any closed shell is inaccessible from the exterior."""
    labels = _edge_report(tris)[2]
    if labels is None or labels.max() == 0:
        return points_inside(points, verts, tris, use_gpu=use_gpu)
    inside = np.zeros(len(points), bool)
    groups = np.split(np.argsort(labels), np.cumsum(np.bincount(labels))[:-1])
    for group in groups:
        faces = tris[group]
        v = verts[faces.ravel()]
        test = ~inside & np.all((points >= v.min(0)) & (points <= v.max(0)), axis=1)
        if test.any():
            inside[test] = points_inside(points[test], verts, faces, use_gpu=use_gpu)
    return inside


def field_masks(points, verts, tris, *, use_gpu=True, min_clearance=0.0):
    """Return disjoint masks for the surface (including clearance) and the interior."""
    clearance = np.asarray(min_clearance)
    if (clearance.ndim or clearance.dtype.kind not in "iuf" or not np.isfinite(clearance)
            or clearance < 0):
        raise ValueError("min_clearance must be a finite nonnegative distance")
    clearance = float(clearance)
    points = np.asarray(points, np.float64)
    verts = np.asarray(verts, np.float64)
    tris = np.asarray(tris)
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    spacing = np.spacing(np.maximum(np.abs(lo), np.abs(hi))).max()
    tol = max(64 * np.finfo(float).eps * np.max(hi - lo), 2 * spacing)
    near = np.zeros(len(points), bool)
    inside = np.zeros(len(points), bool)
    margin = max(clearance, tol)
    indices = np.flatnonzero(np.all((points >= lo - margin) & (points <= hi + margin), axis=1))
    if indices.size:
        near[indices] = _near_surface(points[indices], verts[tris], tol, clearance)
        candidates = indices[~near[indices]]
        if candidates.size:
            inside[candidates] = _enclosed(points[candidates], verts, tris, use_gpu)
    return near, inside


def check_field_points(points, verts, tris, *, use_gpu=True, name="receiver"):
    """Require exterior points for the integral representation."""
    boundary, inside = field_masks(points, verts, tris, use_gpu=use_gpu)
    if boundary.any():
        raise ValueError(f"{name} {boundary.argmax()} lies on the mesh")
    if inside.any():
        raise ValueError(f"{name} {inside.argmax()} is inside the body")
