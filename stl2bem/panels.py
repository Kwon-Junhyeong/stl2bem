"""Receivers (microphones): reading positions, placing them on the surface, legacy snapping to elements.

Receiver modes used by the solver
  surface : each microphone is projected onto the closest point of the surface; the pressure there is the corrected
            boundary-integral representation (p_inc - M p)(x) / (1 - S) - sum_j s_j p_j / (1 - S) (j: the elements
            under the point, s_j their solid-angle fractions, S their sum; 2 (p_inc - M p)(x) - p_j inside an
            element), second-order accurate on smooth surfaces (bem_core.solve_table, surface_receivers). Default.
  field   : the pressure is evaluated exactly at the given points, which must lie outside the body
            (microphones held away from the surface, or any field point).
  snap    : the original behavior: the pressure of the element whose centroid is closest (constant element value).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def load_mic_positions(path: str | Path, scale: float = 1.0,
                       shift: np.ndarray | None = None) -> np.ndarray:
    """(N, 3) microphone positions. csv/txt: one 'x, y, z' row per microphone ('#' comments and a header row are
    skipped); json: [[x, y, z], ...] or {"mics": [[x, y, z], ...]}. Scaled to meters by `scale`, then `shift` is
    subtracted (the origin shift applied to the mesh)."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        obj = json.loads(path.read_text())
        pts = np.asarray(obj["mics"] if isinstance(obj, dict) else obj, dtype=np.float64)
    else:
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip().replace(",", " ")
            if not line or line.startswith("#"):
                continue
            try:
                vals = [float(x) for x in line.split()]
            except ValueError:                       # header row
                continue
            if len(vals) >= 3:
                rows.append(vals[:3])
        pts = np.asarray(rows, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise ValueError(f"could not read microphone positions from {path}")
    pts = pts * scale
    return pts - shift if shift is not None else pts


def auto_panel_targets(mesh, n: int = 24) -> np.ndarray:
    """n points spread over the surface: farthest-point sampling of the element centroids (deterministic)."""
    c = mesh.centroids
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
    """Legacy 'snap' mode: index of the element whose centroid is closest to each target (no element twice)."""
    targets = np.atleast_2d(targets)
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
        print(f"  receivers: {len(out)} snapped to element centroids, mean distance {snap.mean() * 1000:.2f} mm, "
              f"maximum {snap.max() * 1000:.2f} mm")
    return out


def closest_points_on_triangles(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Closest point to p (3,) on each triangle (a, b, c each (T, 3)); Ericson, Real-Time Collision Detection 5.1.5."""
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
        put((d1 <= 0) & (d2 <= 0), a)                                                      # vertex a
        put((d3 >= 0) & (d4 <= d3), b)                                                     # vertex b
        v = d1 / (d1 - d3)
        put((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + v[:, None] * ab)                       # edge ab
        put((d6 >= 0) & (d5 <= d6), c)                                                     # vertex c
        w = d2 / (d2 - d6)
        put((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + w[:, None] * ac)                       # edge ac
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), b + w[:, None] * (c - b))    # edge bc
        den = 1.0 / (va + vb + vc)
        v, w = vb * den, vc * den
        put(np.ones(len(a), bool), a + v[:, None] * ab + w[:, None] * ac)                  # face interior
    return out


def solid_angle(x: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Signed solid angle of triangles (a, b, c each (T, 3)) seen from x (Van Oosterom & Strackee 1983);
    negative when x is on the side the right-hand normal points to."""
    ra, rb, rc = a - x, b - x, c - x
    la, lb, lc = (np.linalg.norm(r, axis=1) for r in (ra, rb, rc))
    trip = (ra * np.cross(b - a, c - a)).sum(1)
    den = la * lb * lc + (ra * rb).sum(1) * lc + (ra * rc).sum(1) * lb + (rb * rc).sum(1) * la
    return 2 * np.arctan2(trip, den)


def _point_on_segment_distance(q, p0, p1):
    e = p1 - p0
    t = min(1.0, max(0.0, float(np.dot(q - p0, e) / np.dot(e, e))))
    return float(np.linalg.norm(q - (p0 + t * e)))


def tangent_solid_angle_fraction(q, u, tri, normal, tol):
    """Fraction s = -Omega / (4 pi) of the full solid angle that a flat triangle whose closure contains the surface
    point q subtends from q + eps u in the limit eps -> 0 (u: unit vector, the direction of the evaluation point).

    In that limit the triangle looks like its tangent cone at q: the whole plane (q inside), a half-plane (q on an
    edge) or a sector (q at a vertex), seen from the direction u. Positive when u points to the side the normal points
    to; 0 when u lies in the plane of the triangle (seen edge-on). Whole plane: 1/2; half-plane: phi / (2 pi), phi the
    angle between q - x and the half-plane in the cross-section; sector between unit rays r1, r2: Van Oosterom &
    Strackee for the spherical triangle (-u, r1, r2)."""
    un = float(np.dot(u, normal))
    if abs(un) < 1e-9:
        return 0.0
    side = 1.0 if un > 0 else -1.0
    d = -np.asarray(u, np.float64)
    tri = np.asarray(tri, np.float64)
    dv = np.linalg.norm(tri - q, axis=1)
    if dv.min() <= tol:                                                     # vertex: a sector
        i = int(np.argmin(dv))
        r1, r2 = tri[(i + 1) % 3] - tri[i], tri[(i + 2) % 3] - tri[i]
        r1, r2 = r1 / np.linalg.norm(r1), r2 / np.linalg.norm(r2)
        det = abs(float(np.dot(d, np.cross(r1, r2))))
        den = 1.0 + float(np.dot(d, r1) + np.dot(r1, r2) + np.dot(r2, d))
        return side * 2.0 * math.atan2(det, den) / (4 * math.pi)
    for i in range(3):                                                      # edge: a half-plane
        p0, p1, p2 = tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]
        if _point_on_segment_distance(q, p0, p1) <= tol:
            e = (p1 - p0) / np.linalg.norm(p1 - p0)
            m = (p2 - p0) - np.dot(p2 - p0, e) * e
            m /= np.linalg.norm(m)
            phi = math.atan2(abs(float(np.dot(d, normal))), float(np.dot(d, m)))
            return side * phi / (2 * math.pi)
    return side * 0.5                                                       # inside: the whole plane


def _points_into_triangle(q, u, tri, tol):
    """True when the unit vector u, lying in the plane of a triangle whose closure contains q, points from q into the
    triangle or along its boundary (into its tangent cone at q: the whole plane, a half-plane or a sector, boundary
    included): an evaluation point q + eps u then lies on the triangle."""
    tri = np.asarray(tri, np.float64)
    dv = np.linalg.norm(tri - q, axis=1)
    if dv.min() <= tol:                                                     # vertex: the sector between r1 and r2
        i = int(np.argmin(dv))
        r1, r2 = tri[(i + 1) % 3] - tri[i], tri[(i + 2) % 3] - tri[i]
        r1, r2 = r1 / np.linalg.norm(r1), r2 / np.linalg.norm(r2)
        g = np.array([[1.0, np.dot(r1, r2)], [np.dot(r1, r2), 1.0]])
        a, b = np.linalg.solve(g, [np.dot(u, r1), np.dot(u, r2)])             # u = a r1 + b r2
        return bool(a >= -1e-9 and b >= -1e-9)
    for i in range(3):                                                      # edge: the half-plane
        p0, p1, p2 = tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]
        if _point_on_segment_distance(q, p0, p1) <= tol:
            e = (p1 - p0) / np.linalg.norm(p1 - p0)
            m = (p2 - p0) - np.dot(p2 - p0, e) * e
            return bool(np.dot(u, m) >= -1e-9 * np.linalg.norm(m))
    return True                                                             # inside: the whole plane


def surface_receivers(points: np.ndarray, mesh, max_dist: float = 0.05, offset: float = 1e-9,
                      verbose: bool = True):
    """Microphones on the surface: evaluation points and the elements they touch, for the corrected surface value.

    Returns (evaluation points (R, 3), (index (R, K), weight (R, K)), distance to the surface (R,)).
    Just outside the surface point q the plain representation rep = (p_inc - M p)(x) differs from the true pressure
    by sum_j s_j (p_j - p(q)) over the elements j touching q, s_j = the fraction of the full solid angle each subtends
    from x (to first order in the element size; the other elements subtend vanishing solid angles). Solving for p:

        p(q) = (rep - sum_j s_j p_j) / (1 - S),   S = sum_j s_j,

    returned as weights w_j = s_j / (1 - S), so that p = (1 + sum_j w_j) rep - sum_j w_j p_j (bem_core.solve_table).
    Inside an element S = 1/2: weight 1, p = 2 rep - p_j. On an edge or a vertex between elements of one flat face
    S = 1/2 as well (weights in proportion to the angles at q). On an edge or a vertex of the body S differs: 1/4 on
    a 90-degree convex edge, 1/8 at the vertex of a box (seen from 1 nm above one face, where the other faces are seen
    edge-on). s_j are the limits for a vanishing height (tangent_solid_angle_fraction), so smooth points get exactly
    the weights 1 and 1/2. The evaluation point lies `offset` along the normal of the closest element; where that
    point would lie on one of the touching elements (a concave edge or vertex: along the normal of one face, the
    other face extends that way), it moves along the normalized sum of the distinct normals of the touching elements
    instead (the bisector of the open side), and S is the fraction seen from there: 3/4 on a 90-degree concave edge.
    The sum S does not depend on that direction, only the split into s_j does."""
    pts, elem, dist = project_to_surface(points, mesh, max_dist=max_dist, offset=offset, verbose=verbose)
    v = mesh.verts[mesh.tris]
    a, b, c = v[:, 0], v[:, 1], v[:, 2]
    tol = 1e-7 * float(np.linalg.norm(mesh.verts.max(0) - mesh.verts.min(0)))
    rows = []
    n_moved = 0
    for r, (x, j) in enumerate(zip(pts, elem)):
        u0 = mesh.normals[j] / np.linalg.norm(mesh.normals[j])
        q = x - offset * mesh.normals[j]                                            # the point on the surface
        d = np.linalg.norm(closest_points_on_triangles(q, a, b, c) - q, axis=1)
        touch = np.nonzero(d <= tol)[0]
        if j not in touch:
            touch = np.append(touch, j)
        nt = mesh.normals[touch] / np.linalg.norm(mesh.normals[touch], axis=1, keepdims=True)
        bis = np.unique(np.round(nt, 9), axis=0).sum(axis=0)
        cands = [u0] + ([bis / np.linalg.norm(bis)] if np.linalg.norm(bis) > 1e-9 else [])
        for k, u in enumerate(cands):
            on_face = any(abs(float(np.dot(u, nt[i]))) < 1e-9 and _points_into_triangle(q, u, v[t], tol)
                          for i, t in enumerate(touch))
            sj = np.array([tangent_solid_angle_fraction(q, u, v[t], mesh.normals[t], tol) for t in touch])
            S = float(sj.sum())
            if not on_face and 0.0 < S < 1.0:
                break
        else:
            raise ValueError(f"receiver at {np.round(q, 6)}: no evaluation direction outside the body was found "
                             f"(solid-angle fraction {S:.3f}, expected between 0 and 1); move it off the edge")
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
        print(f"  receivers: {n_shared} of {len(rows)} lie on an element edge or vertex (up to {K} elements shared), "
              f"{n_body} on an edge or vertex of the body"
              + (f", {n_moved} evaluated along the bisector of a concave edge or vertex" if n_moved else ""))
    return pts, (idx, wt), dist


def project_to_surface(points: np.ndarray, mesh, max_dist: float = 0.05, offset: float = 1e-9,
                       verbose: bool = True):
    """Closest surface point of each microphone, moved `offset` meters outwards along that element's normal.
    The corrected surface value holds in the limit of zero height and its error grows linearly with the offset
    (1 um moved single microphones of a 1,280-element sphere by up to 3e-3 at ka = 3.7), so the default is 1 nm;
    solve_table evaluates the receiver rows from double-precision coordinates for that reason.

    Returns (evaluation points (R, 3), element index (R,), distance of the given point to the surface (R,)).
    Raises if a point is farther than max_dist from the surface (wrong units or coordinates)."""
    v = mesh.verts[mesh.tris]
    a, b, c = v[:, 0], v[:, 1], v[:, 2]
    pts, elem, dist = [], [], []
    for p in np.atleast_2d(points):
        q = closest_points_on_triangles(p, a, b, c)
        d = np.linalg.norm(q - p, axis=1)
        j = int(np.argmin(d))
        if d[j] > max_dist:
            raise ValueError(f"receiver {np.round(p, 4)} is {d[j] * 1000:.1f} mm from the surface "
                             f"(limit {max_dist * 1000:.0f} mm). Check the coordinates and units, or use --receivers field")
        pts.append(q[j] + offset * mesh.normals[j])
        elem.append(j)
        dist.append(d[j])
    pts, elem, dist = np.asarray(pts), np.asarray(elem, np.int64), np.asarray(dist)
    if verbose:
        print(f"  receivers: {len(pts)} projected onto the surface, mean distance {dist.mean() * 1000:.2f} mm, "
              f"maximum {dist.max() * 1000:.2f} mm (evaluated {offset * 1e9:g} nm outside)")
    return pts, elem, dist
