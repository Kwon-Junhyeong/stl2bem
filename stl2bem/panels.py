"""Map microphone positions to surface elements or exterior field points.

Surface receivers use the solid-angle correction at the projected position.
Field receivers retain their coordinates. Snapped receivers use the pressure
of the nearest element centroid.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ._inputs import coordinates
from ._metadata import file_label


def load_mic_positions(path: str | Path, scale: float = 1.0,
                       shift: np.ndarray | None = None) -> np.ndarray:
    """Read microphone positions from a text or JSON file.

    Text files contain one row per microphone. Separate coordinates with commas or whitespace.
    Blank lines, comments starting with ``#`` and an initial ``x,y,z`` header are optional.
    A JSON file holds ``[[x, y, z], ...]`` or
    ``{"mics": [[x, y, z], ...]}``.

    Parameters
    ----------
    path : str or Path
        File of the positions.
    scale : float
        Factor that converts the coordinates of the file to metres.
    shift : ndarray, shape (3,), optional
        Shift of the origin applied to the mesh (``mesh.info["origin_shift"]``), subtracted after
        scaling.

    Returns
    -------
    positions : ndarray, shape (N, 3)
        Positions in the frame of the mesh [m].

    Raises
    ------
    ValueError
        If a microphone row does not contain three finite coordinates.
    """
    path = Path(path)
    if path.suffix.lower() == ".json":
        obj = json.loads(path.read_text())
        pts = np.asarray(obj["mics"] if isinstance(obj, dict) else obj, dtype=np.float64)
    else:
        rows = []
        header = True
        for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split(",") if "," in line else line.split()
            if header and [v.strip().lower() for v in fields] == ["x", "y", "z"]:
                header = False
                continue
            header = False
            try:
                x, y, z = map(float, fields)
            except ValueError:
                raise ValueError(f"{file_label(path)} line {number}: expected x, y, z") from None
            if not np.isfinite([x, y, z]).all():
                raise ValueError(f"{file_label(path)} line {number}: coordinates must be finite")
            rows.append((x, y, z))
        pts = np.asarray(rows, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise ValueError(f"could not read microphone positions from {file_label(path)}")
    pts = pts * scale
    if shift is not None:
        pts = pts - shift
    if not np.isfinite(pts).all():
        raise ValueError(f"{file_label(path)}: microphone coordinates must be finite")
    return pts


def auto_panel_targets(mesh, n: int = 24) -> np.ndarray:
    """Spread receiver positions over the surface.

    The positions are element centroids chosen by farthest-point sampling, which is deterministic.

    Parameters
    ----------
    mesh : Mesh
        Surface of the body.
    n : int
        Number of positions.

    Returns
    -------
    positions : ndarray, shape (n, 3)
    """
    c = mesh.centroids
    if not 1 <= n <= len(c):
        raise ValueError(f"choose between 1 and {len(c)} automatic receivers for this mesh")
    start = int(np.argmax(np.linalg.norm(c - c.mean(0), axis=1)))
    idx = [start]
    d = np.linalg.norm(c - c[start], axis=1)
    for _ in range(n - 1):
        i = int(np.argmax(d))
        idx.append(i)
        d = np.minimum(d, np.linalg.norm(c - c[i], axis=1))
    return c[idx]


def map_to_elements(targets: np.ndarray, mesh, max_dist: float = 0.05,
                    verbose: bool = True) -> np.ndarray:
    """Element whose centroid is closest to each position, for the receiver mode "snap".

    Parameters
    ----------
    targets : ndarray, shape (R, 3)
        Receiver positions [m].
    mesh : Mesh
        Surface of the body.
    max_dist : float
        Largest accepted distance to the centroid [m].
    verbose : bool
        Print the distances.

    Returns
    -------
    elements : ndarray of int, shape (R,)
        Element indices. No element is used twice.

    Raises
    ------
    ValueError
        If a position is farther than `max_dist` from the closest free centroid.
    """
    targets = np.atleast_2d(targets)
    if len(targets) > len(mesh.centroids):
        raise ValueError("snap needs a distinct element for each receiver")
    d = np.linalg.norm(targets[:, None, :] - mesh.centroids[None, :, :], axis=2)
    used, out = set(), np.zeros(len(targets), dtype=np.int64)
    for t in range(len(targets)):
        for idx in np.argsort(d[t]):
            if int(idx) in used:
                continue
            if d[t, idx] > max_dist:
                raise ValueError(
                    f"receiver[{t}] {np.round(targets[t], 4)}: closest element centroid is "
                    f"{d[t, idx] * 1000:.1f} mm away (limit {max_dist * 1000:.0f} mm). "
                    f"Check the coordinates and units, or --max_receiver_dist")
            out[t] = idx
            used.add(int(idx))
            break
    if verbose:
        snap = np.linalg.norm(targets - mesh.centroids[out], axis=1)
        print(f"  receivers: {len(out)} snapped to element centroids, "
              f"mean distance {snap.mean() * 1000:.2f} mm, maximum {snap.max() * 1000:.2f} mm")
    return out


def closest_points_on_triangles(p: np.ndarray, a: np.ndarray, b: np.ndarray,
                                c: np.ndarray) -> np.ndarray:
    """Closest point to p on each of T triangles.

    `p` is a single point (3,) or one point per triangle (T, 3). The vertices `a`, `b` and `c` and
    the result have shape (T, 3). See Ericson, Real-Time Collision Detection, section 5.1.5.
    """
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp_ = p - c
    d5, d6 = (ab * cp_).sum(1), (ac * cp_).sum(1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    out = np.empty_like(a)
    done = np.zeros(len(a), bool)

    def put(mask, val):
        m = mask & ~done
        out[m] = val[m] if val.ndim == 2 else val
        done[m] = True

    with np.errstate(divide="ignore", invalid="ignore"):
        put((d1 <= 0) & (d2 <= 0), a)  # vertex a
        put((d3 >= 0) & (d4 <= d3), b)  # vertex b
        v = d1 / (d1 - d3)
        put((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + v[:, None] * ab)  # edge ab
        put((d6 >= 0) & (d5 <= d6), c)  # vertex c
        w = d2 / (d2 - d6)
        put((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + w[:, None] * ac)  # edge ac
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), b + w[:, None] * (c - b))  # edge bc
        # Direct normal projection avoids cancellation on narrow faces.
        n = np.cross(ab, ac)
        height = (ap * n).sum(1) / (n * n).sum(1)
        put(~done, p - height[:, None] * n)
    return out


class ReceiverProjection(NamedTuple):
    """Nearest surface point and displacement from the requested position [m]."""

    point: np.ndarray
    delta: np.ndarray
    distance: float
    element: int
    location: str
    ambiguous: bool


def receiver_projections(points, mesh) -> list[ReceiverProjection]:
    """Return one surface projection per input microphone, in input order.

    Parameters
    ----------
    points : array_like, shape (3,) or (R, 3)
        Microphone coordinates in metres in the mesh frame.
    mesh : Mesh
        Surface of the body.

    Returns
    -------
    list of ReceiverProjection
        Each row gives the nearest surface `point`, the displacement `delta`
        from the input, the `distance` in metres and the zero-based `element`
        index. These values exclude the evaluation offset.

        `location` describes the input as `surface`, `outside` or `inside`.
        Sealed cavities count as inside. Off-surface points on open or inconsistently
        oriented meshes have location `unknown`. The `ambiguous` flag indicates a
        tie between distinct surface positions. A shared edge alone is unambiguous.
    """
    from scipy.spatial import cKDTree

    from ._field import _enclosed
    from .chief import points_inside

    points = coordinates(np.atleast_2d(points), "points")
    lo, hi = mesh.verts.min(0), mesh.verts.max(0)
    spacing = np.spacing(np.maximum(np.abs(lo), np.abs(hi))).max()
    tol = max(64 * np.finfo(float).eps * np.max(hi - lo), 2 * spacing)
    closed = not mesh.info["open_edges"] and mesh.info["winding_consistent"]
    tree = cKDTree(mesh.centroids)
    rows = []
    for p, upper in zip(points, tree.query(points)[0]):
        # Any closer triangle has its centroid within one edge length of the search ball.
        radius = upper + mesh.info["edge_max_m"] + 2 * tol
        ids = tree.query_ball_point(p, radius, return_sorted=True)
        triangles = mesh.verts[mesh.tris[ids]]
        q = closest_points_on_triangles(p, *triangles.transpose(1, 0, 2))
        d = np.linalg.norm(q - p, axis=1)
        j = int(np.argmin(d))
        point = q[j].copy()
        delta = point - p
        location = "outside" if closed else "unknown"
        ambiguous = False
        if d[j] <= tol:
            location = "surface"
        else:
            # Test the bisector of distinct projections, including near a shared edge.
            diff = q[d <= d[j] + tol] - point
            gap = np.linalg.norm(diff, axis=1)
            squared = np.abs((diff * (diff + 2 * delta)).sum(1))
            ambiguous = bool(np.any((gap > tol) & (squared <= 2 * tol * gap)))
        rows.append(ReceiverProjection(point, delta, float(d[j]), ids[j], location, ambiguous))

    if closed:
        candidates = [i for i, row in enumerate(rows) if row.location != "surface"
                      and np.all((lo <= points[i]) & (points[i] <= hi))]
        if candidates:
            test = _enclosed if mesh.info["nested_shells"] else points_inside
            inside = test(points[candidates], mesh.verts, mesh.tris, use_gpu=False)
            for i in np.asarray(candidates)[inside]:
                rows[i] = rows[i]._replace(location="inside")
    return rows


def solid_angle(x: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Signed solid angle of T triangles seen from x (Van Oosterom & Strackee 1983).

    The vertices `a`, `b` and `c` have the shape (T, 3). The angle is negative when x is on the
    side to which the right-hand normal points. Returns an array of shape (T,).
    """
    ra, rb, rc = a - x, b - x, c - x
    la, lb, lc = (np.linalg.norm(r, axis=1) for r in (ra, rb, rc))
    trip = (ra * np.cross(b - a, c - a)).sum(1)
    den = la * lb * lc + (ra * rb).sum(1) * lc + (ra * rc).sum(1) * lb + (rb * rc).sum(1) * la
    return 2 * np.arctan2(trip, den)


def _point_on_segment_distance(q, p0, p1):
    """Distance from q to the segment p0 p1."""
    e = p1 - p0
    t = min(1.0, max(0.0, float(np.dot(q - p0, e) / np.dot(e, e))))
    return float(np.linalg.norm(q - (p0 + t * e)))


def tangent_solid_angle_fraction(q, u, tri, normal, tol):
    """Solid-angle fraction of a triangle seen from just above a surface point that it contains.

    The fraction is s = -Omega / (4 pi) of the full solid angle that the triangle subtends from
    ``q + eps u`` in the limit eps -> 0. In that limit the triangle looks like its tangent cone at
    q: the whole plane (q inside, s = 1/2), a half-plane (q on an edge, s = phi / (2 pi), phi being
    the angle between q - x and the half-plane in the cross-section) or a sector (q at a vertex,
    from the formula of Van Oosterom & Strackee for the spherical triangle (-u, r1, r2) of the
    unit rays r1 and r2 along its sides).

    Parameters
    ----------
    q : ndarray, shape (3,)
        Surface point in the closure of the triangle.
    u : ndarray, shape (3,)
        Unit vector from q towards the evaluation point.
    tri : array_like, shape (3, 3)
        Vertices of the triangle.
    normal : ndarray, shape (3,)
        Normal of the triangle.
    tol : float
        Distance below which q counts as lying on a vertex or an edge.

    Returns
    -------
    s : float
        Positive when u points to the side of the normal, 0 when u lies in the plane of the
        triangle.
    """
    un = float(np.dot(u, normal))
    if abs(un) < 1e-9:
        return 0.0
    side = 1.0 if un > 0 else -1.0
    d = -np.asarray(u, np.float64)
    tri = np.asarray(tri, np.float64)
    dv = np.linalg.norm(tri - q, axis=1)
    if dv.min() <= tol:  # vertex: a sector
        i = int(np.argmin(dv))
        r1, r2 = tri[(i + 1) % 3] - tri[i], tri[(i + 2) % 3] - tri[i]
        r1, r2 = r1 / np.linalg.norm(r1), r2 / np.linalg.norm(r2)
        det = abs(float(np.dot(d, np.cross(r1, r2))))
        den = 1.0 + float(np.dot(d, r1) + np.dot(r1, r2) + np.dot(r2, d))
        return side * 2.0 * math.atan2(det, den) / (4 * math.pi)
    for i in range(3):  # edge: a half-plane
        p0, p1, p2 = tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]
        if _point_on_segment_distance(q, p0, p1) <= tol:
            e = (p1 - p0) / np.linalg.norm(p1 - p0)
            m = (p2 - p0) - np.dot(p2 - p0, e) * e
            m /= np.linalg.norm(m)
            phi = math.atan2(abs(float(np.dot(d, normal))), float(np.dot(d, m)))
            return side * phi / (2 * math.pi)
    return side * 0.5  # inside: the whole plane


def _points_into_triangle(q, u, tri, tol):
    """Whether the evaluation point ``q + eps u`` lies on a triangle that contains q.

    `u` is a unit vector in the plane of the triangle. The result is true when u points from q
    into the triangle or along its boundary, that is into its tangent cone at q (the whole plane, a
    half-plane or a sector, boundary included).
    """
    tri = np.asarray(tri, np.float64)
    dv = np.linalg.norm(tri - q, axis=1)
    if dv.min() <= tol:  # vertex: the sector between r1 and r2
        i = int(np.argmin(dv))
        r1, r2 = tri[(i + 1) % 3] - tri[i], tri[(i + 2) % 3] - tri[i]
        r1, r2 = r1 / np.linalg.norm(r1), r2 / np.linalg.norm(r2)
        g = np.array([[1.0, np.dot(r1, r2)], [np.dot(r1, r2), 1.0]])
        a, b = np.linalg.solve(g, [np.dot(u, r1), np.dot(u, r2)])  # u = a r1 + b r2
        return bool(a >= -1e-9 and b >= -1e-9)
    for i in range(3):  # edge: the half-plane
        p0, p1, p2 = tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]
        if _point_on_segment_distance(q, p0, p1) <= tol:
            e = (p1 - p0) / np.linalg.norm(p1 - p0)
            m = (p2 - p0) - np.dot(p2 - p0, e) * e
            return bool(np.dot(u, m) >= -1e-9 * np.linalg.norm(m))
    return True  # inside: the whole plane


def surface_receivers(points: np.ndarray, mesh, max_dist: float = 0.05, offset: float = 1e-9,
                      verbose: bool = True, *, resolve_seams: bool = False):
    """Evaluation points and correction weights of microphones on the surface.

    Parameters
    ----------
    points : ndarray, shape (R, 3)
        Microphone positions [m]. Each is projected onto the closest point of the surface.
    mesh : Mesh
        Surface of the body.
    max_dist : float
        Largest accepted distance of a microphone from the surface [m].
    offset : float
        Height of the evaluation point above the surface [m].
    verbose : bool
        Print the distances and the number of microphones on edges and vertices.
    resolve_seams : bool
        Split the jump on a flat face using the solid angles at the actual evaluation
        height. Useful near the interface between two materials. Keep this setting the
        same when comparing coated and rigid surfaces.

    Returns
    -------
    points : ndarray, shape (R, 3)
        Evaluation points, `offset` outside the surface [m].
    weights : tuple of ndarray
        ``(index, weight)``, both of shape (R, K): touching elements and their weights w_j,
        including nearby coplanar elements with `resolve_seams`. Short rows have zero padding.
    distance : ndarray, shape (R,)
        Distance of each given position from the surface [m].

    Raises
    ------
    ValueError
        If the offset is invalid, a microphone is farther than `max_dist` from the surface,
        or no exterior evaluation direction is found.

    Notes
    -----
    Just outside a surface point q the plain representation rep = (p_inc - M p)(x) differs from
    the true pressure by sum_j s_j (p_j - p(q)) over the elements j that touch q, s_j being the
    fraction of the full solid angle that each subtends from x. Solving for the pressure,

        p(q) = (rep - sum_j s_j p_j) / (1 - S),   S = sum_j s_j,

    which the weights w_j = s_j / (1 - S) express as p = (1 + sum_j w_j) rep - sum_j w_j p_j.
    Inside an element, and on an edge or a vertex between elements of one flat face, S = 1/2. On
    an edge or a vertex of the body S differs: 1/4 on a convex edge of 90 degrees, 3/4 on a concave
    one.

    The evaluation point lies `offset` along the normal of the closest element. Where that point
    would lie on one of the touching elements, as on a concave edge or vertex, it lies along the
    normalized sum of the distinct normals of the touching elements. The sum S does not depend on
    that direction; only its split into the s_j does. See docs/method.md, "Discretization".
    """
    pts, elem, dist = project_to_surface(points, mesh, max_dist=max_dist, offset=offset,
                                         verbose=verbose)
    v = mesh.verts[mesh.tris]
    a, b, c = v[:, 0], v[:, 1], v[:, 2]
    tol = 1e-7 * float(np.linalg.norm(mesh.verts.max(0) - mesh.verts.min(0)))
    rows = []
    n_moved = 0
    for r, (x, j) in enumerate(zip(pts, elem)):
        u0 = mesh.normals[j] / np.linalg.norm(mesh.normals[j])
        q = x - offset * mesh.normals[j]  # the point on the surface
        d = np.linalg.norm(closest_points_on_triangles(q, a, b, c) - q, axis=1)
        touch = np.nonzero(d <= tol)[0]
        if j not in touch:
            touch = np.append(touch, j)
        if resolve_seams:
            # Between the evaluation height and the local element size, the jump is
            # shared by neighbours even when the projection lies on one triangle.
            size = np.sqrt(2 * mesh.areas[j])
            near = np.flatnonzero(d <= max(tol, np.sqrt(offset * size)))
            if len(near) > 1 and np.all(np.abs(mesh.normals[near] - u0) < 1e-10):
                separation = (a[near] - a[j]) @ u0
                rounding = 64 * np.finfo(float).eps * max(size, np.abs(a[near]).max())
                if np.all(np.abs(separation) <= rounding):
                    angles = -solid_angle(x, a[near], b[near], c[near])
                    if np.all(angles > 0):
                        # S = 1/2 on a plane, so the weights must sum to one.
                        rows.append((near, angles / angles.sum()))
                        continue
        nt = mesh.normals[touch] / np.linalg.norm(mesh.normals[touch], axis=1, keepdims=True)
        bis = np.unique(np.round(nt, 9), axis=0).sum(axis=0)
        cands = [u0] + ([bis / np.linalg.norm(bis)] if np.linalg.norm(bis) > 1e-9 else [])
        for k, u in enumerate(cands):
            on_face = any(abs(float(np.dot(u, nt[i]))) < 1e-9
                          and _points_into_triangle(q, u, v[t], tol)
                          for i, t in enumerate(touch))
            sj = np.array([tangent_solid_angle_fraction(q, u, v[t], mesh.normals[t], tol)
                           for t in touch])
            S = float(sj.sum())
            if not on_face and 0.0 < S < 1.0:
                break
        else:
            raise ValueError(f"receiver at {np.round(q, 6)}: no evaluation direction outside the "
                             f"body was found (solid-angle fraction {S:.3f}, expected between 0 "
                             f"and 1); move it off the edge")
        if k:
            pts[r] = q + offset * u
            n_moved += 1
        rows.append((touch, sj / (1.0 - S)))
    K = max(len(t) for t, _ in rows)
    idx = np.zeros((len(rows), K), np.int64)
    wt = np.zeros((len(rows), K))
    for r, (t, w) in enumerate(rows):
        idx[r, :len(t)], wt[r, :len(t)] = t, w
        idx[r, len(t):] = t[0]
    if verbose and K > 1:
        n_shared = sum(len(t) > 1 for t, _ in rows)
        n_body = sum(abs(w.sum() - 1.0) > 1e-9 for _, w in rows)
        print(f"  receivers: {n_shared} of {len(rows)} use several elements "
              f"(up to {K} elements shared), {n_body} on an edge or vertex of the body"
              + (f", {n_moved} evaluated along the bisector of a concave edge or vertex"
                 if n_moved else ""))
    return pts, (idx, wt), dist


def project_to_surface(points: np.ndarray, mesh, max_dist: float = 0.05, offset: float = 1e-9,
                       verbose: bool = True):
    """Project microphones onto the surface.

    Each evaluation point is the closest surface point, moved `offset` outwards along the normal
    of its element. The corrected surface value holds in the limit of zero height and its error
    grows linearly with the offset, which is why the default is 1 nm and why `solve_table`
    evaluates the receiver rows from double-precision coordinates.

    Parameters
    ----------
    points : ndarray, shape (R, 3)
        Microphone positions [m].
    mesh : Mesh
        Surface of the body.
    max_dist : float
        Largest accepted distance of a microphone from the surface [m].
    offset : float
        Height of the evaluation point above the surface [m].
    verbose : bool
        Print the distances.

    Returns
    -------
    points : ndarray, shape (R, 3)
        Evaluation points [m].
    elements : ndarray of int, shape (R,)
        Index of the closest element.
    distance : ndarray, shape (R,)
        Distance of each given position from the surface [m].

    Raises
    ------
    ValueError
        If the offset is invalid or a microphone is farther than `max_dist` from the surface.
    """
    if not np.isfinite(offset) or offset <= 0:
        raise ValueError("surface receivers require a positive finite offset")
    v = mesh.verts[mesh.tris]
    a, b, c = v[:, 0], v[:, 1], v[:, 2]
    pts, elem, dist = [], [], []
    for p in np.atleast_2d(points):
        q = closest_points_on_triangles(p, a, b, c)
        d = np.linalg.norm(q - p, axis=1)
        j = int(np.argmin(d))
        if d[j] > max_dist:
            raise ValueError(f"receiver {np.round(p, 4)} is {d[j] * 1000:.1f} mm from the surface "
                             f"(limit {max_dist * 1000:.0f} mm). Check the coordinates and units, "
                             f"or use --receivers field")
        x = q[j] + offset * mesh.normals[j]
        if np.array_equal(x, q[j]):
            raise ValueError("surface offset is too small to resolve at this position")
        pts.append(x)
        elem.append(j)
        dist.append(d[j])
    pts, elem, dist = np.asarray(pts), np.asarray(elem, np.int64), np.asarray(dist)
    if verbose:
        print(f"  receivers: {len(pts)} projected onto the surface, "
              f"mean distance {dist.mean() * 1000:.2f} mm, maximum {dist.max() * 1000:.2f} mm "
              f"(evaluated {offset * 1e9:g} nm outside)")
    return pts, elem, dist
