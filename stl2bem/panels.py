"""Map microphone positions to surface elements or exterior field points.

Surface receivers use the solid-angle correction at the projected position.
Field receivers retain their coordinates. Snapped receivers use the pressure
of the nearest unused element centroid, in microphone order.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import NamedTuple
import warnings

import numpy as np

from ._inputs import ReceiverError, coordinates, surface_vertices
from ._metadata import file_label


def _mic_row(fields, label):
    """Read three coordinates from a text line or a JSON array."""
    try:
        if (not isinstance(fields, list) or len(fields) != 3
                or any(isinstance(v, bool) for v in fields)):
            raise ValueError
        xyz = tuple(map(float, fields))
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{label}: expected x, y, z") from None
    if not np.isfinite(xyz).all():
        raise ValueError(f"{label}: coordinates must be finite")
    return xyz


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
    label = file_label(path)
    rows = []
    if path.suffix.lower() == ".json":
        try:
            obj = json.loads(path.read_text(encoding="utf-8-sig"))
        except ValueError as exc:
            raise ValueError(f"{label}: invalid JSON ({exc})") from None
        data = obj.get("mics") if isinstance(obj, dict) else obj
        if not isinstance(data, list):
            raise ValueError(f'{label}: expected a JSON array or an object with a "mics" array')
        for number, fields in enumerate(data, 1):
            rows.append(_mic_row(fields, f"{label} microphone {number}"))
    else:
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
            rows.append(_mic_row(fields, f"{label} line {number}"))
    if not rows:
        raise ValueError(f"could not read microphone positions from {label}")
    pts = np.asarray(rows, dtype=np.float64) * scale
    if shift is not None:
        pts = pts - shift
    if not np.isfinite(pts).all():
        raise ValueError(f"{label}: microphone coordinates must be finite")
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


def _distance_error(distance, limit, target):
    """Keep an exceeded limit distinguishable from the measured distance."""
    for digits in (6, 12, 17):
        measured = f"{distance * 1000:.{digits}g}"
        maximum = f"{limit * 1000:.{digits}g}"
        if float(measured) > float(maximum):
            return f"is {measured} mm from the {target} (limit {maximum} mm)."
    return f"is {distance} m from the {target} (limit {limit} m)."


def _check_exterior(mesh, points, indices, distances):
    enclosed = getattr(mesh, "_enclosed_faces", None)
    if enclosed is not None:
        invalid = np.flatnonzero(enclosed[indices])
        if len(invalid):
            i = invalid[0]
            raise ReceiverError(i, "maps to a surface inside a sealed cavity. "
                                "Place the microphone on a surface exposed to the exterior.",
                                points[i])
    if mesh.info.get("removed_shells") and len(indices):
        i = int(np.argmax(distances))
        if distances[i] > _projection_tolerance(mesh):
            warnings.warn(f"After removal of enclosed surfaces, microphone {i + 1} moves "
                          f"{distances[i] * 1000:.6g} mm to the exterior mesh. "
                          "Check the microphone coordinates.", UserWarning, stacklevel=3)


def map_to_elements(targets: np.ndarray, mesh, max_dist: float = 0.05,
                    verbose: bool = True) -> np.ndarray:
    """Assign each microphone to the nearest unused centroid in input order.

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
    targets = coordinates(np.atleast_2d(targets), "targets")
    if len(targets) > len(mesh.centroids):
        raise ValueError("snap needs a distinct element for each receiver")
    d = np.linalg.norm(targets[:, None, :] - mesh.centroids[None, :, :], axis=2)
    used, out = set(), np.zeros(len(targets), dtype=np.int64)
    for t in range(len(targets)):
        for idx in np.argsort(d[t]):
            if int(idx) in used:
                continue
            if d[t, idx] > max_dist:
                reason = _distance_error(d[t, idx], max_dist, "closest free element centroid")
                raise ReceiverError(t, f"{reason} Check the coordinates and units.",
                                    targets[t], distance_mode="snap")
            out[t] = idx
            used.add(int(idx))
            break
    snap = d[np.arange(len(out)), out]
    _check_exterior(mesh, targets, out, snap)
    if verbose:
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


def _projection_tolerance(mesh):
    """Surface contact tolerance in metres, including roundoff far from the origin."""
    used = surface_vertices(mesh.verts, mesh.tris)
    lo, hi = used.min(0), used.max(0)
    spacing = np.spacing(np.maximum(np.abs(lo), np.abs(hi))).max()
    return max(64 * np.finfo(float).eps * np.max(hi - lo), 2 * spacing)


def _warn_shared_projection(points, surface, evaluated, mesh):
    """Report one pair of distinct input positions with a common surface point."""
    from scipy.spatial import cKDTree

    if len(surface) < 2:
        return
    points = np.atleast_2d(np.asarray(points, dtype=float))
    tol = _projection_tolerance(mesh)
    inputs = cKDTree(points)
    seen = np.zeros(len(points), bool)
    rows = []
    for i, point in enumerate(points):
        if not seen[i]:
            rows.append(i)
            seen[inputs.query_ball_point(point, tol)] = True
    if len(rows) < 2:
        return
    for positions, action in ((surface, "project to the same surface point"),
                              (evaluated, "have the same evaluation point")):
        sites = positions[rows]
        distances, pairs = cKDTree(sites).query(sites, k=2)
        nearest = distances[:, 1].argmin()
        if distances[nearest, 1] <= tol:
            i, j = sorted(rows[k] for k in pairs[nearest])
            gap = np.linalg.norm(points[i] - points[j])
            warnings.warn(f"Microphones {i + 1} and {j + 1} {action} "
                          f"(input separation {1000 * gap:.6g} mm, final separation "
                          f"{1000 * distances[nearest, 1]:.6g} mm). Check their coordinates "
                          "and units.", stacklevel=3)
            return


def _projection(p, q, d, j, element, tol):
    """Describe the nearest point before testing which side contains the input."""
    point = q[j].copy()
    delta = point - p
    location = "surface" if d[j] <= tol else "unknown"
    ambiguous = False
    if location != "surface":
        # Test the bisector of distinct projections, including near a shared edge.
        diff = q[d <= d[j] + tol] - point
        gap = np.linalg.norm(diff, axis=1)
        squared = np.abs((diff * (diff + 2 * delta)).sum(1))
        ambiguous = bool(np.any((gap > tol) & (squared <= 2 * tol * gap)))
    return ReceiverProjection(point, delta, float(d[j]), element, location, ambiguous)


def _locate_inputs(points, mesh, rows):
    """Classify off-surface inputs only when the mesh encloses a volume."""
    from ._field import _enclosed
    from .chief import points_inside

    if mesh.info["open_edges"] or not mesh.info["winding_consistent"]:
        return rows
    lo, hi = mesh.info["bbox_min"], mesh.info["bbox_max"]
    candidates = [i for i, row in enumerate(rows) if row.location != "surface"
                  and np.all((lo <= points[i]) & (points[i] <= hi))]
    inside = np.zeros(len(rows), bool)
    if candidates:
        test = _enclosed if mesh.info["nested_shells"] else points_inside
        inside[candidates] = test(points[candidates], mesh.verts, mesh.tris, use_gpu=False)
    return [row if row.location == "surface" else
            row._replace(location="inside" if enclosed else "outside")
            for row, enclosed in zip(rows, inside)]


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

    points = coordinates(np.atleast_2d(points), "points")
    tol = _projection_tolerance(mesh)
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
        rows.append(_projection(p, q, d, j, ids[j], tol))
    return _locate_inputs(points, mesh, rows)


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


def _contact_angle(point, a, b, c):
    """Solid angle for one receiver just off a face, edge or vertex."""
    # The dot products in the denominator cancel near an edge. All binary
    # coordinates share a power-of-two denominator, which drops out of atan2.
    ratios = [float(x).as_integer_ratio() for p in (point, a, b, c) for x in p]
    scale = max(d for _, d in ratios)
    coords = [n * (scale // d) for n, d in ratios]

    def ray(i):
        return tuple(coords[i + j] - coords[j] for j in range(3))

    def dot(u, v):
        return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]

    def cross(u, v):
        return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0])

    u, v, w = ray(3), ray(6), ray(9)
    det = dot(u, cross(v, w))
    if not det:
        normal = cross([x - y for x, y in zip(v, u)], [x - y for x, y in zip(w, u)])
        if all(dot(cross(x, y), normal) >= 0 for x, y in ((u, v), (v, w), (w, u))):
            raise ValueError("move the surface evaluation point off the triangle")
        return 0.
    uu, vv, ww = dot(u, u), dot(v, v), dot(w, w)
    uv, vw, wu = dot(u, v), dot(v, w), dot(w, u)
    # Each integer square root loses less than one unit. Scale the four
    # terms so their combined error is below 2**-63 times the determinant.
    bound = 1 + abs(uv) + abs(vw) + abs(wu)
    shift = max(0, 64 + bound.bit_length() - abs(det).bit_length())
    det <<= shift

    def length(q):
        return math.isqrt(q << (2 * shift))

    den = length(uu * vv * ww) + uv * length(ww) + vw * length(uu) + wu * length(vv)
    scale = max(abs(det), abs(den))
    return 2 * math.atan2(det / scale, den / scale)


def _contact_angles(x, a, b, c):
    if x.ndim == 1:
        x = np.broadcast_to(x, a.shape)
    return np.fromiter(map(_contact_angle, x, a, b, c), dtype=float, count=len(a))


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
    if abs(un) <= 32 * np.finfo(float).eps:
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


def _face_patch(mesh, near, j, radius, height):
    """Follow shared edges on the face containing j, allowing for STL rounding."""
    # A tilt within the evaluation height over the patch is unresolved.
    tilt = min(height / radius, np.sqrt(np.finfo(np.float32).eps))
    delta = np.linalg.norm(mesh.normals[near] - mesh.normals[j], axis=1)
    flat = near[delta <= tilt]
    if len(flat) < 2:
        return flat
    edges = {}
    for t in flat:
        i, k, l = mesh.tris[t]
        for a, b in ((i, k), (k, l), (l, i)):
            edges[a, b] = t
    seen = {j}
    todo = [j]
    while todo:
        i, k, l = mesh.tris[todo.pop()]
        for edge in ((k, i), (l, k), (i, l)):
            t = edges.get(edge)
            if t is not None and t not in seen:
                seen.add(t)
                todo.append(t)
    return np.array(sorted(seen))


def _stl_edges(point, corners):
    """Test whether a CAD point could lie on each edge before binary STL rounding."""
    stored = corners.astype(np.float32)
    values = stored.astype(np.float64)
    lo = (values + np.nextafter(stored, np.float32(-np.inf))) / 2
    hi = (values + np.nextafter(stored, np.float32(np.inf))) / 2
    # All six bounds must hold at the same fraction along the edge.
    rounding = 8 * np.finfo(float).eps * np.maximum(1., np.abs(point))
    bounds = np.hstack((lo - point - rounding, point - hi - rounding))
    slope = np.roll(bounds, -1, axis=0) - bounds
    cut = np.divide(-bounds, slope, out=np.zeros_like(bounds), where=slope != 0)
    start = np.where(slope < 0, cut, 0).max(axis=1, initial=0)
    stop = np.where(slope > 0, cut, 1).min(axis=1, initial=1)
    return (start <= stop) & ~np.any((slope == 0) & (bounds > 0), axis=1)


def _refined_stl_contact(mesh, j, q, point, rounded):
    """Match only the original STL face of the nearest child triangle."""
    numbers, faces = mesh._stl_faces
    source = mesh.source_triangle_indices[j]
    corners = mesh.verts[faces[np.searchsorted(numbers, source)]]
    if np.any(np.all(corners == rounded, axis=1)):
        anchor = q = rounded
    else:
        native = (corners + mesh.info["origin_shift"]) / mesh.info["scale_to_m"]
        edges = _stl_edges(point, native)
        if np.count_nonzero(edges) != 1:
            return q, q, j
        i = int(np.argmax(edges))
        edge = corners[(i + 1) % 3] - corners[i]
        t = np.dot(q - corners[i], edge) / np.dot(edge, edge)
        anchor = corners[i] + np.clip(t, 0, 1) * edge
    # The matched point can lie across a subdivision line.
    children = np.flatnonzero(mesh.source_triangle_indices == source)
    triangles = mesh.verts[mesh.tris[children]].transpose(1, 0, 2)
    gap = closest_points_on_triangles(anchor, *triangles) - anchor
    return q, anchor, children[np.argmin(np.linalg.norm(gap, axis=1))]


def _surface_contact(q, corners, tris, j, tol, edges):
    """Identify a single vertex, edge or face and all its incident triangles."""
    tri = tris[j]
    distance = np.linalg.norm(corners - q, axis=1)
    nearest = np.argmin(distance)
    if distance[nearest] <= 2 * tol:
        return corners[nearest], np.flatnonzero((tris == tri[nearest]).any(axis=1))
    ends = np.roll(corners, -1, axis=0)
    e = ends - corners
    t = np.sum((q - corners) * e, axis=1) / np.sum(e * e, axis=1)
    projections = corners + np.clip(t, 0, 1)[:, None] * e
    gap = np.linalg.norm(projections - q, axis=1)
    if edges is not None and np.count_nonzero(edges) == 1:
        i = int(np.argmax(edges))
    else:
        i = int(np.argmin(gap))
        if gap[i] > tol:
            return q, np.array([j])
    shared = (tris == tri[i]).any(axis=1) & (tris == tri[(i + 1) % 3]).any(axis=1)
    return projections[i], np.flatnonzero(shared)


def _check_offset(q, x, touch, distances, triangles, tol, row):
    """Reject a ray that reaches another wall, even if it exits the wall again."""
    nearby = np.flatnonzero(distances <= np.linalg.norm(x - q) + tol)
    others = np.setdiff1d(nearby, touch, assume_unique=True)
    if len(others):
        from .stl_io import _edge_hits_face
        rays = np.broadcast_to([q, x], (len(others), 2, 3))
        if _edge_hits_face(rays, triangles[others], tol):
            raise ReceiverError(row, "cannot be placed because the surface offset reaches "
                                "another triangle. Reduce the offset or move the receiver.", q)


def surface_receivers(points: np.ndarray, mesh, max_dist: float = 0.05, offset: float = 1e-9,
                      verbose: bool = True, *, resolve_seams: bool = True):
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
        Share the jump with nearby coplanar triangles using the solid angles at
        the evaluation height. Set to False to use only touching triangles.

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

    Warns
    -----
    UserWarning
        If distinct microphone positions project to the same surface point.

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
    return _surface_receivers(points, mesh, max_dist, offset, verbose, resolve_seams)


def _surface_receivers(points, mesh, max_dist, offset, verbose, resolve_seams, projections=None):
    """Keep the nearest surface points on request, before correcting edge contacts."""
    pts, elem, dist, surface = _project_to_surface(points, mesh, max_dist, offset, verbose,
                                                   projections)
    v = mesh.verts[mesh.tris]
    a, b, c = v[:, 0], v[:, 1], v[:, 2]
    rows = []
    n_moved = 0
    rounded = None
    if mesh.info.get("binary_stl"):
        shift, scale = mesh.info["origin_shift"], mesh.info["scale_to_m"]
        native = (np.atleast_2d(points) + shift) / scale
        rounded = native.astype(np.float32).astype(np.float64) * scale - shift
    for r, (x, j) in enumerate(zip(pts, elem)):
        q = contact = x - offset * mesh.normals[j]  # the point on the surface
        edges = None
        if rounded is not None:
            if mesh._stl_faces is not None:
                q, contact, j = _refined_stl_contact(mesh, j, q, native[r], rounded[r])
                x = q + offset * mesh.normals[j]
            elif np.any(np.all(v[j] == rounded[r], axis=1)):
                q = contact = rounded[r]
                x = q + offset * mesh.normals[j]
            else:
                edges = _stl_edges(native[r], (v[j] + shift) / scale)
        u0 = mesh.normals[j] / np.linalg.norm(mesh.normals[j])
        # A distant component must not change which edges touch this microphone.
        size = np.sqrt(2 * mesh.areas[j])
        tol = max(1e-7 * size, 4 * np.spacing(np.abs(v[j]).max()))
        anchor, touch = _surface_contact(contact, v[j], mesh.tris, j, tol, edges)
        d = np.linalg.norm(closest_points_on_triangles(q, a, b, c) - q, axis=1)
        rounding = max(64 * np.finfo(float).eps * size, 4 * np.spacing(np.abs(v[j]).max()))
        if resolve_seams:
            radius = max(tol, np.sqrt(offset * size))
            near = np.flatnonzero(d <= radius)
            if len(near) > 1:
                patch = _face_patch(mesh, near, j, radius, offset)
                if len(patch) > 1 and np.isin(touch, patch).all():
                    angles = -_contact_angles(x, a[patch], b[patch], c[patch])
                    if np.all(angles > 0):
                        _check_offset(q, x, patch, d, v, rounding, r)
                        rows.append((patch, angles / angles.sum()))
                        pts[r] = x
                        continue
        if not np.array_equal(q, anchor):
            d = d - np.linalg.norm(q - anchor)
        q = anchor
        x = q + offset * mesh.normals[j]
        tol = rounding
        nt = mesh.normals[touch] / np.linalg.norm(mesh.normals[touch], axis=1, keepdims=True)
        bis = np.unique(np.round(nt, 9), axis=0).sum(axis=0)
        cands = [u0] + ([bis / np.linalg.norm(bis)] if np.linalg.norm(bis) > 1e-9 else [])
        for k, u in enumerate(cands):
            candidate = x if k == 0 else q + offset * u
            if np.array_equal(candidate, q):
                continue
            if len(touch) > 1:
                # A ray nearly tangent to a concave wall can round onto that wall.
                triangles = (v[touch] - q).transpose(1, 0, 2)
                ray = offset * u
                gap = closest_points_on_triangles(ray, *triangles) - ray
                clearance = np.min(np.linalg.norm(gap, axis=1))
                if clearance <= offset * np.sqrt(np.finfo(np.float32).eps):
                    continue
            sj = np.array([tangent_solid_angle_fraction(q, u, v[t], mesh.normals[t], tol)
                           for t in touch])
            S = float(sj.sum())
            if not 0.0 < S < 1.0:
                continue
            if len(touch) > 1:
                # Rounding the evaluation point changes the split at an edge.
                # Preserve the limiting sum and use the actual ray for the split.
                angles = -_contact_angles(candidate, a[touch], b[touch], c[touch])
                angles /= 4 * np.pi
                total = angles.sum()
                if not 0.0 < total < 1.0:
                    continue
                sj = angles * (S / total)
            break
        else:
            raise ReceiverError(r, "has no evaluation direction outside the body. "
                                "Move the receiver off the edge.", q)
        _check_offset(q, candidate, touch, d, v, rounding, r)
        pts[r] = candidate
        if k:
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
    _warn_shared_projection(points, surface, pts, mesh)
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

    Warns
    -----
    UserWarning
        If distinct microphone positions project to the same surface point.
    """
    pts, elem, dist, surface = _project_to_surface(points, mesh, max_dist, offset, verbose, None)
    _warn_shared_projection(points, surface, pts, mesh)
    return pts, elem, dist


def _project_to_surface(points, mesh, max_dist, offset, verbose, projections):
    """Collect ties from the same triangle distances used for the evaluation points."""
    points = coordinates(np.atleast_2d(points), "points")
    if not np.isfinite(offset) or offset <= 0:
        raise ValueError("surface receivers require a positive finite offset")
    if projections is not None:
        tol = _projection_tolerance(mesh)
    v = mesh.verts[mesh.tris]
    a, b, c = v[:, 0], v[:, 1], v[:, 2]
    surface = np.empty_like(points)
    pts, elem, dist = [], [], []
    for r, p in enumerate(points):
        q = closest_points_on_triangles(p, a, b, c)
        d = np.linalg.norm(q - p, axis=1)
        j = int(np.argmin(d))
        if d[j] > max_dist:
            reason = _distance_error(d[j], max_dist, "surface")
            raise ReceiverError(r, f"{reason} Check the coordinates and units.",
                                p, distance_mode="surface")
        if projections is not None:
            projections.append(_projection(p, q, d, j, j, tol))
        surface[r] = q[j]
        x = q[j] + offset * mesh.normals[j]
        if np.array_equal(x, q[j]):
            raise ReceiverError(r, "cannot be placed because the surface offset is too small "
                                "to resolve at this position", p)
        pts.append(x)
        elem.append(j)
        dist.append(d[j])
    pts, elem, dist = np.asarray(pts), np.asarray(elem, np.int64), np.asarray(dist)
    _check_exterior(mesh, points, elem, dist)
    if verbose:
        print(f"  receivers: {len(pts)} projected onto the surface, "
              f"mean distance {dist.mean() * 1000:.2f} mm, maximum {dist.max() * 1000:.2f} mm "
              f"(evaluated {offset * 1e9:g} nm outside)")
    return pts, elem, dist, surface
