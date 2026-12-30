"""Mesh STEP solids, refine a closed STL surface or merge STL parts on a voxel grid."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage

from ._inputs import TriangleLimitError, coordinates, unmasked
from ._metadata import file_error, file_label
from .panels import closest_points_on_triangles, solid_angle
from .stl_io import (_edge_hits_face, _edge_report, _weld, build_mesh, mesh_from_arrays,
                     read_stl, resolve_scale, write_stl)


def _normal_hits(mesh, triangles, i, j, reach, tol):
    """Intersect centroid normals of faces i with candidate triangles j."""
    n = mesh.normals
    cosine = np.einsum("ij,ij->i", n[i], n[j])
    use = np.abs(cosine) > 1e-12
    i, j, cosine = i[use], j[use], cosine[use]
    offset = triangles[j, 0] - mesh.centroids[i]
    d = np.einsum("ij,ij->i", offset, n[j]) / cosine
    use = (np.abs(d) > tol) & (np.abs(d) <= reach + tol)
    i, j, d, cosine = i[use], j[use], d[use], cosine[use]
    p = mesh.centroids[i] + d[:, None] * n[i]
    inside = np.ones(len(i), dtype=bool)
    for k in range(3):
        edge = triangles[j, k] - triangles[j, k - 1]
        side = np.cross(n[j], edge)
        s = np.einsum("ij,ij->i", p - triangles[j, k - 1], side)
        inside &= s >= -tol * np.linalg.norm(edge, axis=1)
    return i[inside], d[inside], cosine[inside]


def find_close_surfaces(mesh, *, max_gap=None, max_wall=None):
    """Sample narrow air gaps and thin walls along triangle normals.

    Parameters
    ----------
    mesh : Mesh
        Disjoint, closed surfaces with outward normals, in metres.
    max_gap, max_wall : float, optional
        Upper limits [m] for air gaps and wall thicknesses. Supply at least one.

    Returns
    -------
    gaps, walls : ndarray, shape (N, 2, 3) each
        Segment endpoints [m] in the mesh frame, starting at triangle centroids.
        N counts samples, including possible reverse pairs. An omitted search
        returns an empty array.
    """
    from scipy.spatial import cKDTree

    limits = [x for x in (max_gap, max_wall) if x is not None]
    if not limits or any(not np.isfinite(x) or x <= 0 for x in limits):
        raise ValueError("supply a positive finite max_gap or max_wall")
    if (mesh.info["open_edges"] or not mesh.info["winding_consistent"]
            or mesh.info["nested_shells"]):
        raise ValueError("gap and wall searches require closed, consistently wound outer shells")
    _, _, labels = _edge_report(mesh.tris)
    c, n = mesh.centroids, mesh.normals
    flux = mesh.areas * np.einsum("ij,ij->i", c - c[0], n)
    if np.any(np.bincount(labels, weights=flux) <= 0):
        raise ValueError("each shell must have outward normals")

    reach = max(limits)
    triangles = mesh.verts[mesh.tris]
    tol = 128 * np.finfo(float).eps * np.abs(mesh.verts).max()
    low, high = triangles.min(1) - tol, triangles.max(1) + tol
    a = c - (max_wall or 0.) * n
    b = c + (max_gap or 0.) * n
    start_xyz, stop_xyz = np.minimum(a, b), np.maximum(a, b)
    radii = np.linalg.norm(triangles - c[:, None], axis=2).max(1)
    # Group by bounding radius so one large facet cannot widen every query.
    bins = np.frexp(np.maximum(radii, reach))[1]
    first = np.full((2, len(c)), np.inf)
    facing = np.full_like(first, np.inf)
    for group in np.unique(bins):
        ids = np.flatnonzero(bins == group)
        tree = cKDTree(c[ids])
        r = reach + radii[ids].max() + tol
        # Limit the number of candidate pairs per batch on dense surfaces.
        counts = tree.query_ball_point(c, r, return_length=True)
        batches = np.cumsum(counts + 1, dtype=np.int64) // 32768
        bounds = np.r_[0, np.flatnonzero(np.diff(batches)) + 1, len(c)]
        for start, stop in zip(bounds[:-1], bounds[1:]):
            hits = tree.query_ball_point(c[start:stop], r, return_sorted=False)
            i = np.repeat(np.arange(start, start + len(hits)), list(map(len, hits)))
            if not len(i):
                continue
            j = ids[np.concatenate(hits).astype(np.intp)]
            keep = (i != j) & (high[j] >= start_xyz[i]).all(1) & (low[j] <= stop_xyz[i]).all(1)
            i, d, cosine = _normal_hits(mesh, triangles, i[keep], j[keep], reach, tol)
            side = (d < 0).astype(np.intp)
            # A slanted first hit blocks more distant, nearly parallel surfaces.
            np.minimum.at(first, (side, i), np.abs(d))
            facing_hit = cosine <= -np.cos(np.pi / 6)
            np.minimum.at(facing, (side[facing_hit], i[facing_hit]), np.abs(d[facing_hit]))

    def segments(side, limit):
        if limit is None:
            return np.empty((0, 2, 3))
        ok = (facing[side] <= limit + tol) & (facing[side] <= first[side] + tol)
        delta = (1 - 2 * side) * facing[side, ok, None] * n[ok]
        return np.stack((c[ok], c[ok] + delta), axis=1)

    return segments(0, max_gap), segments(1, max_wall)


def _split_faces(verts, faces, cuts, parents):
    """Split along marked edges. cuts[i] holds midpoint indices for AB, BC and CA, or -1."""
    count = (cuts >= 0).sum(1)
    children, sources = [], []
    for n in range(4):
        sel = np.flatnonzero(count == n)
        if not len(sel):
            continue
        t, mid = faces[sel], cuts[sel]
        if n == 0:
            children.append(t)
            sources.append(parents[sel])
            continue
        if n in (1, 2):
            # Rotate the triangle so the split edges are AB, then BC.
            start = np.argmax(mid >= 0, axis=1) if n == 1 else np.argmin(mid, axis=1) + 1
            order = (start[:, None] + np.arange(3)) % 3
            t = np.take_along_axis(t, order, axis=1)
            mid = np.take_along_axis(mid, order, axis=1)
        a, b, c = t.T
        x, y, z = mid.T
        if n == 1:
            parts = [(a, x, c), (x, b, c)]
        elif n == 2:
            # Use the shorter diagonal of the remaining quadrilateral.
            ay = np.linalg.norm(verts[a] - verts[y], axis=1)
            xc = np.linalg.norm(verts[x] - verts[c], axis=1)
            parts = [(x, b, y), (a, x, np.where(ay < xc, y, c)), (np.where(ay < xc, a, x), y, c)]
        else:
            parts = [(a, x, z), (b, y, x), (c, z, y), (x, y, z)]
        for part in parts:
            children.append(np.column_stack(part))
            sources.append(parents[sel])
    return np.vstack(children), np.concatenate(sources)


def _global_edge(max_edge, f_max, c):
    """Combine the requested edge limit and the wavelength limit in metres."""
    if max_edge is not None and (not np.isfinite(max_edge) or max_edge <= 0):
        raise ValueError("max_edge must be positive and finite")
    if f_max is None:
        if max_edge is None:
            raise ValueError("supply max_edge or f_max")
        return max_edge
    if not np.isfinite(f_max) or f_max <= 0 or not np.isfinite(c) or c <= 0:
        raise ValueError("f_max and sound speed must be positive and finite")
    wave = c / 6 / f_max
    if not np.isfinite(wave) or wave <= 0:
        raise ValueError("wavelength is outside the supported range")
    return wave if max_edge is None else min(max_edge, wave)


def _mark_spans(marked, mid, length, tree, sizes, radii):
    """Mark edges exceeding any local limit, including overlapping regions."""
    # A farther centre can impose a smaller limit. At distance d or beyond,
    # every limit is at least min(sizes - 0.7 * radii) + 0.7 * d.
    offset = np.min(sizes - .7 * radii)
    pending = np.flatnonzero(~marked & (length > sizes.min() * (1 + 1e-12)))
    k = 1
    while len(pending):
        block = max(1, 65536 // k)
        again = []
        for start in range(0, len(pending), block):
            ids = pending[start:start + block]
            dist, idx = tree.query(mid[ids], k=k)
            dist, idx = dist.reshape(-1, k), idx.reshape(-1, k)
            limit = sizes[idx] + .7 * np.maximum(dist - radii[idx], 0.)
            marked[ids] = length[ids] > limit.min(1) * (1 + 1e-12)
            if k < tree.n:
                possible = length[ids] > offset + .7 * dist[:, -1]
                again.append(ids[possible & ~marked[ids]])
        if k == tree.n:
            break
        pending = np.concatenate(again)
        k = min(4 * k, tree.n)


def refine_mesh(mesh, max_edge=None, *, centers=None, local_edge=None, radius=None,
                max_triangles=None, f_max=None, c=343., spans=None, edges_per_span=None,
                sources=None, source_edge_ratio=None):
    """Subdivide a closed triangle mesh with optional local edge limits.

    Parameters
    ----------
    mesh : Mesh
        Closed, consistently wound mesh in metres.
    max_edge : float, optional
        Maximum edge length [m] over the whole mesh.
    f_max : float, optional
        Highest frequency [Hz]. Limits all edges to at most c / (6 f_max).
    c : float
        Speed of sound [m/s].
    sources : array_like, shape (D, 3), optional
        Exterior point sources in metres in the frame of the mesh.
    source_edge_ratio : float, optional
        Limit each edge to this multiple of the shortest distance from its
        triangle to any source. Requires sources. A smaller ratio gives finer
        local resolution. The global wavelength limit still applies if given.
    centers : array_like, shape (P, 3), optional
        Centres of the refinement regions [m], in the frame of the mesh.
    local_edge : float, optional
        Maximum length [m] of edges whose midpoints lie within `radius` of a centre.
        Outside the regions the limit grows by 0.7 m per metre up to `max_edge`.
    spans : array_like, shape (N, 2, 3), optional
        Endpoint pairs [m] from `find_close_surfaces`. Use with `edges_per_span`
        in place of `centers` and `local_edge`.
    edges_per_span : float, optional
        Divide each span length by this number to set its local edge limit.
    radius : float, optional
        Radius [m] around each centre or endpoint. Defaults to zero for explicit
        centres and a quarter of each span length for endpoint pairs.
    max_triangles : int, optional
        Stop before a subdivision would exceed this number of triangles.

    Returns
    -------
    Mesh
        Refined surface in the same frame. Each child inherits its parent's
        ``source_triangle_indices`` entry.
    """
    from scipy.spatial import cKDTree

    if mesh.info.get("open_edges") or not mesh.info.get("winding_consistent"):
        raise ValueError("refinement requires a closed mesh with consistent winding")
    unmasked((max_edge, f_max, c, centers, local_edge, radius, spans, edges_per_span),
             "refinement settings")
    if sources is not None or source_edge_ratio is not None:
        from ._field import _triangle_distances, check_field_points
        sources = coordinates(sources, "sources")
        ratio = np.asarray(unmasked(source_edge_ratio, "source_edge_ratio"))
        if (ratio.ndim or ratio.dtype.kind not in "iuf" or not np.isfinite(ratio)
                or ratio <= 0):
            raise ValueError("source_edge_ratio must be positive and finite")
        ratio = float(ratio)
        if ratio < np.finfo(float).eps:
            raise ValueError("source_edge_ratio is below coordinate precision")
        check_field_points(sources, mesh.verts, mesh.tris, use_gpu=False, name="source")
        if max_edge is None and f_max is None:
            max_edge = mesh.info["edge_max_m"]
    max_edge = _global_edge(max_edge, f_max, c)
    if radius is not None and (not np.isfinite(radius) or radius < 0):
        raise ValueError("radius must be nonnegative and finite")
    if max_triangles is not None and (not isinstance(max_triangles, (int, np.integer))
                                      or isinstance(max_triangles, bool) or max_triangles < 1):
        raise ValueError("max_triangles must be a positive integer")
    tree = None
    if spans is not None or edges_per_span is not None:
        if centers is not None or local_edge is not None:
            raise ValueError("use spans separately from centers and local_edge")
        samples = np.asarray(spans, dtype=float)
        if samples.ndim != 3 or samples.shape[1:] != (2, 3) or not len(samples):
            raise ValueError("spans must contain endpoint pairs")
        if edges_per_span is None or not np.isfinite(edges_per_span) or edges_per_span <= 0:
            raise ValueError("edges_per_span must be positive and finite")
        widths = np.repeat(np.linalg.norm(samples[:, 1] - samples[:, 0], axis=1), 2)
        sizes = widths / edges_per_span
        if not np.isfinite(sizes).all() or sizes.min() <= 0:
            raise ValueError("span lengths and local limits must be positive and finite")
        radii = widths / 4 if radius is None else np.full_like(widths, radius)
        tree = cKDTree(samples.reshape(-1, 3))
    elif centers is not None:
        radius = radius or 0.
        points = np.asarray(centers, np.float64)
        if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
                or not np.isfinite(points).all()):
            raise ValueError("centers must contain finite (x, y, z) coordinates")
        if local_edge is None or not 0 < local_edge <= max_edge:
            raise ValueError("local_edge must be positive and at most max_edge")
        tree = cKDTree(points)
    elif local_edge is not None or radius:
        raise ValueError("local_edge and radius require refinement centers")
    verts, faces = mesh.verts, mesh.tris
    parents = mesh.source_triangle_indices
    if parents is None:
        parents = np.arange(len(faces))
    if max_triangles is not None and len(faces) > max_triangles:
        raise TriangleLimitError("input exceeds max_triangles")

    while True:
        pairs = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
        edges, index = np.unique(np.sort(pairs, axis=1), axis=0, return_inverse=True)
        index = index.reshape(-1, 3)
        a, b = verts[edges[:, 0]], verts[edges[:, 1]]
        length = np.linalg.norm(a - b, axis=1)
        mid = (a + b) / 2
        marked = length > max_edge * (1 + 1e-12)
        if spans is not None:
            _mark_spans(marked, mid, length, tree, sizes, radii)
        elif tree is not None:
            distance = tree.query(mid)[0]
            limit = local_edge + .7 * np.maximum(distance - radius, 0.)
            marked |= length > limit * (1 + 1e-12)
        longest = index[np.arange(len(faces)), np.argmax(length[index], axis=1)]
        if sources is not None:
            # Bound the variation of 1/r over the entire face, including its corners.
            reach = length[longest] / ratio
            for _, ids, dist in _triangle_distances(sources, verts[faces], 0., reach):
                marked[longest[ids[dist < reach[ids]]]] = True
        if not marked.any():
            break
        # Split the longest edge of each affected triangle, including its other incident face.
        while True:
            need = marked[index].any(axis=1) & ~marked[longest]
            if not need.any():
                break
            marked[longest[need]] = True
        if max_triangles is not None and len(faces) + 2 * marked.sum() > max_triangles:
            raise TriangleLimitError("refinement would exceed max_triangles")
        if np.any(marked & ((mid == a).all(1) | (mid == b).all(1))):
            raise ValueError("requested edge length is below coordinate precision")
        nodes = np.full(len(edges), -1, dtype=np.intp)
        nodes[marked] = np.arange(marked.sum()) + len(verts)
        verts = np.vstack((verts, mid[marked]))
        faces, parents = _split_faces(verts, faces, nodes[index], parents)

    result = mesh_from_arrays(verts, faces, source=mesh.info["stl_path"])
    if (len(result.tris) != len(faces) or result.info["open_edges"]
            or not result.info["winding_consistent"]):
        raise ValueError("degenerate triangles after refinement")
    result.source_triangle_indices = parents.copy()
    result.info["origin_shift"] = mesh.info["origin_shift"].copy()
    for key in ("units", "scale_to_m", "n_degenerate_removed", "removed_shells",
                "removed_triangles"):
        result.info[key] = mesh.info[key]
    for key in ("binary_stl", "target_edge_m", "n_solids", "n_circles", "min_circle_segments",
                "n_solids_after_fusion", "edge_limit_m", "n_input_triangles"):
        if key in mesh.info:
            result.info[key] = mesh.info[key]
    if sources is not None:
        result.info["source_edge_ratio"] = ratio
    if mesh.info.get("binary_stl"):
        result._stl_faces = mesh._stl_faces
        if result._stl_faces is None and len(faces) > len(mesh.tris):
            result._stl_faces = mesh.source_triangle_indices.copy(), mesh.tris.copy()
    return result


def sample_triangles(tris: np.ndarray, step: float) -> np.ndarray:
    """Points on a barycentric grid of every triangle, at most `step` apart.

    Parameters
    ----------
    tris : ndarray, shape (T, 3, 3)
        Vertices of the triangles.
    step : float
        Largest spacing of the points, in the units of `tris`.

    Returns
    -------
    points : ndarray, shape (P, 3)
    """
    out = [tris.reshape(-1, 3)]
    e = np.stack([np.linalg.norm(tris[:, 1] - tris[:, 0], axis=1),
                  np.linalg.norm(tris[:, 2] - tris[:, 0], axis=1),
                  np.linalg.norm(tris[:, 2] - tris[:, 1], axis=1)], 1).max(1)
    k = np.maximum(1, np.ceil(e / step)).astype(int)
    for kk in np.unique(k):
        sel = tris[k == kk]
        u, v = np.meshgrid(np.arange(kk + 1), np.arange(kk + 1), indexing="ij")
        m = (u + v) <= kk
        u, v = u[m] / kk, v[m] / kk
        p = (sel[:, None, 0] + u[None, :, None] * (sel[:, None, 1] - sel[:, None, 0])
             + v[None, :, None] * (sel[:, None, 2] - sel[:, None, 0]))
        out.append(p.reshape(-1, 3))
    return np.concatenate(out)


def _handles(verts, faces):
    """Genus from V - E + F for a single closed, consistently wound shell."""
    _, consistent, labels = _edge_report(faces)
    if labels is None or not consistent or labels.max() != 0:
        return None
    # Each edge belongs to two faces, so 2E = 3F.
    twice_genus = 2 - len(verts) + len(faces) // 2
    return twice_genus // 2 if twice_genus >= 0 and twice_genus % 2 == 0 else None


def _filled_air(triangles, filled, lo, pitch):
    """Sample the eight largest filled regions for points outside the original shell."""
    labels, count = ndimage.label(filled)
    if not count:
        return []
    sizes = np.bincount(labels.ravel())
    boxes = ndimage.find_objects(labels)
    samples = []
    for label in 1 + np.argsort(sizes[1:])[-8:]:
        box = boxes[label - 1]
        region = labels[box] == label
        # A centroid may fall outside a curved region. Use a voxel of the region.
        ijk = np.unravel_index(region.argmax(), region.shape)
        index = np.array([s.start for s in box]) + ijk
        point = lo + (index + .5) * pitch
        if abs(solid_angle(point, *triangles.transpose(1, 0, 2)).sum()) < 2 * np.pi:
            samples.append(point)
    return samples


def _air_clearance(triangles, points, pitch=None, *, shells=None):
    """Minimum distance to the output surface for each required air point."""
    a, b, c = triangles.transpose(1, 0, 2)
    tol = 1e-7 * pitch if pitch is not None else 64 * np.finfo(float).eps * np.abs(triangles).max()
    distances = []
    for i, point in enumerate(points, 1):
        nearest = closest_points_on_triangles(point, a, b, c)
        distance = np.linalg.norm(nearest - point, axis=1).min()
        inside = False
        if distance > tol:
            angles = solid_angle(point, a, b, c)
            if shells is not None:
                # A sealed inner wall can cancel the outer wall's solid angle.
                winding = np.bincount(shells, weights=angles)
                if np.count_nonzero(np.abs(winding) > 2 * np.pi) > 1:
                    raise ValueError(f"air point {i} is enclosed by a sealed shell")
            inside = abs(angles.sum()) > 2 * np.pi
        if distance <= tol or inside:
            reason = f"air point {i} is on or inside the prepared body"
            if pitch is not None:
                reason += f" at pitch {pitch:g}. Check its coordinates and try a finer pitch."
            raise ValueError(reason)
        distances.append(float(distance))
    return distances


def _check_air_paths(triangles, paths, pitch=None, *, shells=None):
    """Require each segment (P, 2, 3) to lie entirely in exterior air."""
    paths = np.asarray(paths, np.float64)
    if (paths.ndim != 3 or paths.shape[1:] != (2, 3) or not len(paths)
            or not np.isfinite(paths).all()):
        raise ValueError("air_paths must contain pairs of finite (x, y, z) coordinates")
    tol = 1e-7 * pitch if pitch is not None else 64 * np.finfo(float).eps * np.abs(triangles).max()
    low, high = triangles.min(1), triangles.max(1)
    for i, path in enumerate(paths, 1):
        if np.array_equal(path[0], path[1]):
            raise ValueError(f"air path {i} needs two distinct endpoints")
        near = ((low <= path.max(0) + tol) & (high >= path.min(0) - tol)).all(1)
        candidates = np.flatnonzero(near)
        for j in range(0, len(candidates), 4096):
            faces = triangles[candidates[j:j + 4096]]
            if _edge_hits_face(np.broadcast_to(path, (len(faces), 2, 3)), faces, tol):
                raise ValueError(f"air path {i} touches or crosses the prepared surface")
        # With no crossing, one endpoint determines which side contains the whole path.
        try:
            _air_clearance(triangles, path[:1], pitch, shells=shells)
        except ValueError as exc:
            raise ValueError(f"air path {i} is not in exterior air") from exc
    return len(paths)


def _scan_lines(start, stop):
    """Indices and integer coordinates in each half-open interval [start, stop)."""
    first = np.ceil(start).astype(np.intp)
    count = np.ceil(stop).astype(np.intp) - first
    row = np.repeat(np.arange(len(first)), count)
    offset = first + count - np.cumsum(count)
    return row, np.arange(len(row)) + offset[row]


def _solid_cells(part, origin, pitch, shape, number):
    """Intersect each vertical grid line with one closed triangle surface."""
    vertices, faces = np.unique(part.reshape(-1, 3), axis=0, return_inverse=True)
    faces = faces.reshape(-1, 3)
    if _handles(vertices, faces) is None:
        raise ValueError(f"part {number} must be one closed, consistently wound shell")
    try:
        mesh = mesh_from_arrays(vertices, faces, exterior_only=True)
    except ValueError as exc:
        raise ValueError(f"part {number}: {exc}") from exc
    if mesh.info["n_degenerate_removed"]:
        raise ValueError(f"part {number} contains degenerate triangles")
    points = (vertices - origin) / pitch
    order = np.argsort(points[faces, 1], axis=1)
    a, b, c = points[np.take_along_axis(faces, order, axis=1)].transpose(1, 0, 2)

    # A shared edge has the same interpolation direction in both triangles.
    i, y = _scan_lines(a[:, 1], c[:, 1])
    lower = y < b[i, 1]
    p = np.where(lower[:, None], a[i], b[i])
    q = np.where(lower[:, None], b[i], c[i])
    left = a[i] + (c[i] - a[i]) * ((y - a[i, 1]) / (c[i, 1] - a[i, 1]))[:, None]
    right = p + (q - p) * ((y - p[:, 1]) / (q[:, 1] - p[:, 1]))[:, None]
    swap = left[:, 0] > right[:, 0]
    left[swap], right[swap] = right[swap], left[swap]
    j, x = _scan_lines(left[:, 0], right[:, 0])
    u = (x - left[j, 0]) / (right[j, 0] - left[j, 0])
    z = left[j, 2] + u * (right[j, 2] - left[j, 2])

    # Each crossing toggles the interior state starting at the next cell centre.
    cells = np.zeros(shape, np.uint8)
    np.bitwise_xor.at(cells, (x, y[j], np.ceil(z).astype(np.intp)), 1)
    np.bitwise_xor.accumulate(cells, axis=2, out=cells)
    if cells[:, :, -1].any():
        raise ValueError(f"unpaired surface crossings in part {number}")
    if not cells.any():
        raise ValueError(f"no voxel centres inside part {number}. Try a finer pitch.")
    return cells.view(bool)


def _solid_grid(parts, tris, pitch, align_z, extra_points):
    """Centre the grid on the bounding box and merge parts by their interiors."""
    points = tris.reshape(-1, 3)
    if extra_points is not None:
        points = np.concatenate([points, extra_points])
    low, high = points.min(0), points.max(0)
    size = np.maximum(1, np.floor((high - low) / pitch + .5).astype(np.intp))
    # Two empty cells on each side leave room to align a horizontal face.
    shape = size + 4
    origin = low + ((high - low) - (shape - 1) * pitch) / 2
    if align_z is not None:
        offset = np.floor((align_z - origin[2]) / pitch) + .5
        origin[2] = align_z - offset * pitch
    cells = np.zeros(shape, bool)
    for i, part in enumerate(parts, 1):
        cells |= _solid_cells(part, origin, pitch, shape, i)
    if extra_points is not None:
        index = np.floor((extra_points - origin) / pitch + .5).astype(np.intp)
        cells[tuple(index.T)] = True
    return cells, origin


def _signed_volume(triangles):
    """Signed volume of a closed surface in the cube of the input unit."""
    a, b, c = (triangles - triangles[0, 0]).transpose(1, 0, 2)
    return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6)


def _voxel_surface(occ, origin, pitch):
    """Extract the interface halfway between occupied and empty cell centres."""
    from skimage.measure import marching_cubes

    verts, faces, _, _ = marching_cubes(np.pad(occ, 1).astype(np.float32), level=0.5,
                                        spacing=(pitch, pitch, pitch))
    verts = verts - pitch + origin
    volume = _signed_volume(verts[faces])
    if volume < 0:
        faces = faces[:, ::-1]
    return verts, faces.astype(np.int64), float(abs(volume))


def voxel_union(parts: list[np.ndarray], pitch: float, extra_points: np.ndarray | None = None,
                align_z: float | None = None, keep_largest: bool = True, *, air_points=None,
                solid: bool = False, air_paths=None):
    """Approximate the outer surface of the merged parts on a voxel grid.

    Parameters
    ----------
    parts : list of ndarray, each of shape (T_i, 3, 3)
        Triangle vertices of every part, in one coordinate frame.
    pitch : float
        Voxel size, in the units of the parts.
    extra_points : ndarray, shape (P, 3), optional
        Further solid points, for example a slab that replaces a detailed part.
    align_z : float, optional
        Height of a horizontal voxel boundary, in the units of the parts.
    keep_largest : bool
        Keep only the largest connected body.
    air_points : array_like, shape (P, 3), optional
        Points that must remain in the air, in the frame and units of the input.
        A point on or inside the output surface raises ValueError.
    solid : bool
        Fill cells whose centres lie inside any part. Each part must be one closed,
        consistently wound shell. For a single part without extra points, reject splits,
        changes in the through-hole count and sampled losses of air space.
        By default, sample the surfaces and fill enclosed cells.
    air_paths : array_like, shape (P, 2, 3), optional
        Pairs of endpoints in input coordinates. Each straight segment must stay in
        exterior air. Contact with the output surface raises ValueError.

    Returns
    -------
    verts : ndarray, shape (V, 3)
        Vertices, in the units of the parts.
    tris : ndarray of int, shape (T, 3)
        Vertex indices of the triangles, wound outward.
    info : dict
        Pitch, number of input triangles, of connected bodies and of output triangles, share of
        the largest body, volume, air point clearances and number of clear paths. For a single
        closed shell, also the input volume, change in handle count and sampled losses of
        air space. Volumes use the cube of the input length unit.
    """
    h = float(pitch)
    if not np.isfinite(h) or h <= 0:
        raise ValueError("pitch must be positive and finite")
    if air_points is not None:
        air_points = np.asarray(air_points, np.float64)
        if (air_points.ndim != 2 or air_points.shape[1] != 3 or not len(air_points)
                or not np.isfinite(air_points).all()):
            raise ValueError("air_points must contain finite (x, y, z) coordinates")
    if align_z is not None and not np.isfinite(align_z):
        raise ValueError("align_z must be finite")
    parts = [np.asarray(p, np.float64) for p in parts]
    if not parts or any(p.ndim != 3 or p.shape[1:] != (3, 3) or not len(p)
                        or not np.isfinite(p).all() for p in parts):
        raise ValueError("provide finite triangles for every part")
    if extra_points is not None:
        extra_points = np.asarray(extra_points, np.float64)
        if (extra_points.ndim != 2 or extra_points.shape[1] != 3
                or not np.isfinite(extra_points).all()):
            raise ValueError("extra_points must contain finite (x, y, z) coordinates")
    tris = np.concatenate(parts)
    handles = None
    if len(parts) == 1 and extra_points is None:
        extent = np.ptp(tris.reshape(-1, 3), axis=0)
        tol = 1e-7 * np.linalg.norm(extent)
        if solid:
            v, f = np.unique(tris.reshape(-1, 3), axis=0, return_inverse=True)
            handles = _handles(v, f.reshape(-1, 3))
        elif tol > 0:
            handles = _handles(*_weld(tris, tol))
    if solid:
        occ, lo = _solid_grid(parts, tris, h, align_z, extra_points)
    else:
        pts = sample_triangles(tris, h / 3)
        if extra_points is not None:
            pts = np.concatenate([pts, np.asarray(extra_points, np.float64)])
        lo = pts.min(0) - 2 * h
        if align_z is not None:
            # marching cubes puts the surface at lo + (i + 1/2) h between voxels i and i + 1
            lo[2] = align_z - 0.5 * h - np.ceil((align_z - 0.5 * h - lo[2]) / h) * h
        idx = np.floor((pts - lo) / h).astype(int)
        occ = np.zeros(idx.max(0) + 3, bool)
        occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
        del idx, pts
    filled = ndimage.binary_fill_holes(occ)
    samples = []
    if handles is not None:
        samples = _filled_air(tris, filled & ~occ, lo - h / 2 if solid else lo, h)
    occ = filled
    lab, n = ndimage.label(occ)
    sizes = ndimage.sum(occ, lab, range(1, n + 1)) if n else np.array([0.0])
    if keep_largest and n > 1:
        occ = lab == (1 + int(np.argmax(sizes)))
    verts, faces, vol = _voxel_surface(occ, lo, h)
    v = verts[faces]
    clearance = _air_clearance(v, air_points, h) if air_points is not None else []
    path_count = _check_air_paths(v, air_paths, h) if air_paths is not None else 0
    lost = sum(abs(solid_angle(p, *v.transpose(1, 0, 2)).sum()) > 2 * np.pi for p in samples)
    output_handles = _handles(verts, faces) if handles is not None or solid else None
    if solid and handles is not None:
        if n != 1 or output_handles is None:
            raise ValueError("solid split into separate surfaces. Try a finer pitch.")
        if output_handles != handles:
            raise ValueError(f"through holes changed from {handles} to {output_handles} "
                             f"at pitch {h:g}. Try a finer pitch.")
        if lost:
            raise ValueError(f"lost air space at pitch {h:g}. Try a finer pitch.")
    info = {"pitch": h, "solid": bool(solid), "n_input_triangles": int(len(tris)),
            "n_bodies": int(n), "n_air_paths": path_count,
            "input_volume": abs(_signed_volume(tris)) if handles is not None else None,
            "largest_fraction": float(sizes.max() / max(sizes.sum(), 1)),
            "kept_largest_only": bool(keep_largest and n > 1),
            "input_handles": handles, "output_handles": output_handles,
            "filled_air_samples": int(lost), "air_clearance": clearance,
            "n_triangles": int(len(faces)), "volume": vol}
    return verts, faces, info


def prep_report(verts, tris, info, c=343.0, unit_to_m=1.0):
    """Print the size of the output of `voxel_union` and what the grid removed."""
    v = verts[tris]
    e = np.linalg.norm(v[:, [1, 2, 0]] - v, axis=2)
    h = info["pitch"] * unit_to_m
    bodies = info["n_bodies"]
    count = "1 connected body" if bodies == 1 else f"{bodies} connected bodies"
    print(f"  input    : {info['n_input_triangles']} triangles -> voxel pitch {info['pitch']:g} "
          f"({count}, largest {100 * info['largest_fraction']:.1f}% of the voxels)")
    print(f"  output   : {len(tris)} triangles, mean edge {e.mean():.3g}, max {e.max():.3g} "
          f"(input units)")
    print(f"  lambda/6 : ~{c / (6 * e.max() * unit_to_m):.0f} Hz "
          f"(guideline based on the longest edge)")
    if info.get("input_volume"):
        change = 100 * (info["volume"] / info["input_volume"] - 1)
        print(f"  volume   : {info['input_volume']:.6g} -> {info['volume']:.6g} "
              f"({change:+.2f}%, input units cubed)")
    if info.get("solid"):
        print("  Thin walls and gaps can disappear between voxel centres.")
        if info["input_handles"] is None and info["output_handles"] is not None:
            print(f"  Through holes in the merged surface: {info['output_handles']}")
    else:
        print(f"  Details and gaps smaller than {info['pitch']:g} may be lost. "
              f"Thin plates become >= {info['pitch']:g} thick.")
    if info.get("kept_largest_only"):
        print(f"  [WARN] {info['n_bodies']} separate bodies: only the largest was kept "
              f"(use --keep_all to keep all)")
    before, after = info.get("input_handles"), info.get("output_handles")
    if before is not None and after is not None and before != after:
        print(f"  [WARN] Through holes changed from {before} to {after}. "
              "Check openings at a finer pitch.")
    if info.get("filled_air_samples"):
        print("  [WARN] Voxelization filled air inside a recess or passage. "
              "Check openings at a finer pitch.")
    if info.get("n_air_paths"):
        print(f"  clear air paths: {info['n_air_paths']}")
    if info.get("air_clearance"):
        print(f"  air      : {len(info['air_clearance'])} points outside the body, "
              f"minimum clearance {min(info['air_clearance']):.4g} (input units)")


def main(argv=None):
    """Mesh a STEP model or inspect, refine and merge STL meshes.

    Parameters
    ----------
    argv : list of str, optional
        Arguments excluding the program name. Defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        Zero on success.
    """
    ap = argparse.ArgumentParser(
        "stl2bem-prep",
        description="Mesh a STEP model, refine an STL mesh or merge overlapping STL parts.")
    ap.add_argument("parts", nargs="+", help="one STEP model or STL files in a common frame")
    ap.add_argument("--fuse_touching", action="store_true",
                    help="join STEP solids that share a face before meshing")
    ap.add_argument("--min_circle_segments", type=int,
                    help="minimum segments per full circular edge in a STEP file")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--target_edge", type=float,
                      help="target edge length for one STEP model, in --units")
    mode.add_argument("--pitch", type=float, help="voxel size for merging parts (STL units)")
    mode.add_argument("--max_edge", type=float,
                      help="subdivide a single closed STL to this maximum edge length (STL units)")
    local = ap.add_argument_group("subdivision with --max_edge or --f_max")
    local.add_argument("--f_max", type=float,
                       help="limit edges to one sixth of the wavelength at this frequency (Hz)")
    local.add_argument("--c_sound", type=float, help="sound speed for --f_max (m/s, default 343)")
    local.add_argument("--refine_at", type=float, nargs=3, action="append", metavar=("X", "Y", "Z"),
                       help="centre of a refinement region (STL units, repeatable)")
    local.add_argument("--max_gap", type=float,
                       help="refine opposite faces across air gaps up to this width (STL units)")
    local.add_argument("--max_wall", type=float,
                       help="refine opposite faces across walls up to this thickness (STL units)")
    sizing = local.add_mutually_exclusive_group()
    sizing.add_argument("--local_edge", type=float, help="local maximum edge length (STL units)")
    sizing.add_argument("--edges_per_span", type=float,
                        help="divide each measured gap or wall width by this number")
    local.add_argument("--radius", type=float,
                       help="region radius in STL units (quarter width with --edges_per_span, "
                            "otherwise zero)")
    local.add_argument("--max_triangles", type=int,
                       help="stop if subdivision would exceed this many triangles")
    ap.add_argument("--units", default="auto", choices=["auto", "m", "cm", "mm"],
                    help="length unit of input and output coordinates")
    ap.add_argument("--solid", action="store_true",
                    help="with --pitch, fill voxels whose centres lie inside a closed part")
    ap.add_argument("--align_z", type=float, default=None,
                    help="align a horizontal voxel boundary with this height")
    ap.add_argument("--keep_all", action="store_true",
                    help="keep every connected body, not only the largest")
    ap.add_argument("--air_point", type=float, nargs=3, action="append", metavar=("X", "Y", "Z"),
                    help="require this point to stay in exterior air (STL units, repeatable)")
    ap.add_argument("--air_path", type=float, nargs=6, action="append",
                    metavar=("X1", "Y1", "Z1", "X2", "Y2", "Z2"),
                    help="require a clear line between two points in air (STL units, repeatable)")
    ap.add_argument("--report_passages", action="store_true",
                    help="report straight passage candidates in one closed STL")
    ap.add_argument("--out", help="output STL, required for merging or refinement")
    args = ap.parse_args(argv)
    if args.target_edge is not None:
        allowed = {"parts", "target_edge", "units", "out", "max_triangles", "min_circle_segments",
                   "fuse_touching"}
        if args.out is None or args.units == "auto":
            ap.error("STEP meshing requires --units and --out")
        for key, value in vars(args).items():
            if key not in allowed and value != ap.get_default(key):
                ap.error(f"--{key} cannot be combined with --target_edge")
    elif args.fuse_touching:
        ap.error("--fuse_touching requires --target_edge and a STEP file")
    elif args.min_circle_segments is not None:
        ap.error("--min_circle_segments requires --target_edge and a STEP file")
    elif any(Path(p).suffix.lower() in (".step", ".stp") for p in args.parts):
        ap.error("STEP meshing requires --target_edge")
    if args.solid and args.pitch is None:
        ap.error("--solid requires --pitch")
    if args.report_passages and len(args.parts) != 1:
        ap.error("--report_passages requires a single closed STL")
    if args.out is None:
        inspection = {"parts", "units", "report_passages"}
        if not args.report_passages or any(value != ap.get_default(key)
                                           for key, value in vars(args).items()
                                           if key not in inspection):
            ap.error("--out is required for merging or refinement")
    try:
        return _run(args)
    except OSError as exc:
        raise SystemExit(file_error(exc)) from None
    except ValueError as exc:
        raise SystemExit(str(exc)) from None


def _report_passages(args, output=None):
    from ._passages import report

    mesh = build_mesh(args.parts[0], units=args.units, recenter="none",
                      exterior_only=True, verbose=False)
    if output is None:
        report(mesh)
    else:
        scale = mesh.info["scale_to_m"]
        report(mesh, output * scale, args.pitch * scale)


def _write_step_mesh(args):
    from .step import mesh_from_step

    if len(args.parts) != 1 or Path(args.parts[0]).suffix.lower() not in (".step", ".stp"):
        raise ValueError("--target_edge requires one STEP file")
    path = Path(args.out)
    if path.suffix.lower() != ".stl":
        raise ValueError("--out must be an STL file")
    if path.exists():
        raise ValueError(f"{file_label(path)} already exists")
    try:
        mesh = mesh_from_step(args.parts[0], target_edge=args.target_edge, units=args.units,
                              min_circle_segments=args.min_circle_segments,
                              fuse_touching=args.fuse_touching,
                              max_triangles=args.max_triangles, verbose=True)
    except (ImportError, RuntimeError) as exc:
        raise ValueError(str(exc)) from exc
    coordinates = mesh.verts / mesh.info["scale_to_m"]
    write_stl(path, coordinates[mesh.tris])
    print(f"  written  : {file_label(path)} ({args.units})")
    return 0


def _run(args):
    if args.target_edge is not None:
        return _write_step_mesh(args)
    if args.out is None:
        _report_passages(args)
        return 0
    output = Path(args.out)
    if output.exists() and any(output.samefile(part) for part in args.parts):
        raise ValueError("--out must differ from every input STL file")
    if args.c_sound is not None and args.f_max is None:
        raise ValueError("--c_sound requires --f_max")
    if args.pitch is None:
        if args.max_edge is None and args.f_max is None:
            raise ValueError("supply --pitch, --max_edge or --f_max")
        if args.report_passages:
            _report_passages(args)
        return _refine_stl(args)
    if (args.refine_at or args.max_gap is not None or args.max_wall is not None
            or args.local_edge is not None or args.radius is not None
            or args.f_max is not None or args.edges_per_span is not None
            or args.max_triangles is not None):
        raise ValueError("subdivision options cannot be used with --pitch")
    parts = [read_stl(p)[0] for p in args.parts]
    scale, _ = resolve_scale(np.concatenate(parts), args.units)
    # Report changes to the passages even if a required air point was lost.
    points = None if args.air_point is None else np.asarray(args.air_point)
    if points is not None and not np.isfinite(points).all():
        raise ValueError("air points must be finite")
    verts, tris, info = voxel_union(parts, args.pitch, align_z=args.align_z,
                                    keep_largest=not args.keep_all, solid=args.solid)
    if args.air_point or args.air_path or args.report_passages:
        # Check the coordinates as stored in binary STL before opening the output file.
        rounded = verts.astype(np.float32).astype(np.float64)
    if args.report_passages:
        _report_passages(args, rounded[tris])
    if points is not None:
        _air_clearance(verts[tris], points, args.pitch)
        info["air_clearance"] = _air_clearance(rounded[tris], points, args.pitch)
    if args.air_path:
        paths = np.asarray(args.air_path).reshape(-1, 2, 3)
        _check_air_paths(verts[tris], paths, args.pitch)
        info["n_air_paths"] = _check_air_paths(rounded[tris], paths, args.pitch)
    write_stl(args.out, verts[tris], header="stl2bem.prep voxel union")
    prep_report(verts, tris, info, unit_to_m=scale)
    print(f"  written  : {file_label(args.out)}")
    return 0


def _refine_stl(args):
    if len(args.parts) != 1 or args.align_z is not None or args.keep_all:
        raise ValueError("subdivision takes one closed STL without --align_z or --keep_all")
    mesh = build_mesh(args.parts[0], units=args.units, recenter="none", verbose=False)
    scale = mesh.info["scale_to_m"]
    c = args.c_sound if args.c_sound is not None else 343.
    edge = args.max_edge * scale if args.max_edge is not None else None
    edge = _global_edge(edge, args.f_max, c)
    if args.f_max is not None:
        print(f"  limit    : {edge / scale:.6g} (input units) at {args.f_max:g} Hz")
    centers = np.asarray(args.refine_at) * scale if args.refine_at else None
    small = args.local_edge * scale if args.local_edge is not None else None
    radius = args.radius * scale if args.radius is not None else None
    spans = None
    search = args.max_gap is not None or args.max_wall is not None
    if args.edges_per_span is not None and (args.refine_at or not search):
        raise ValueError("--edges_per_span requires --max_gap or --max_wall without --refine_at")
    if search:
        if small is None and args.edges_per_span is None:
            raise ValueError("supply --local_edge or --edges_per_span")
        gap = args.max_gap * scale if args.max_gap is not None else None
        wall = args.max_wall * scale if args.max_wall is not None else None
        gaps, walls = find_close_surfaces(mesh, max_gap=gap, max_wall=wall)
        for name, samples, limit in (("gap", gaps, gap), ("wall", walls, wall)):
            if limit is None:
                continue
            if not len(samples):
                print(f"  [WARN] No {name} samples within the requested limit.")
                continue
            widths = np.linalg.norm(samples[:, 1] - samples[:, 0], axis=1) / scale
            print(f"  {name:<9}: {len(samples)} samples, minimum {widths.min():.6g} (input units)")
        samples = np.concatenate((gaps, walls))
        if not len(samples) and centers is None:
            raise ValueError("no refinement regions found, check the limits or use --refine_at")
        if args.edges_per_span is not None:
            spans = samples
        else:
            points = samples.reshape(-1, 3)
            centers = points if centers is None else np.vstack((centers, points))
    result = refine_mesh(mesh, edge, centers=centers, local_edge=small, radius=radius,
                         spans=spans, edges_per_span=args.edges_per_span,
                         max_triangles=args.max_triangles)
    coords = (result.verts / scale).astype(np.float32).astype(np.float64)
    triangles = coords[result.tris]
    # Check that the STL loader can distinguish all new vertices after rounding.
    extent = np.linalg.norm(np.ptp(coords, axis=0))
    tol = max(1e-9 / scale, 1e-7 * extent)
    if len(np.unique(np.round(coords / tol), axis=0)) != len(coords):
        raise ValueError("refined vertices coincide at STL precision or welding tolerance")
    a, b, c = triangles.transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    if (np.einsum("ij,ij->i", cross, result.normals) <= 1e-14 * extent**2).any():
        raise ValueError("refined triangle collapses or changes orientation at STL precision")
    if args.refine_at and args.radius:
        from scipy.spatial import cKDTree
        midpoints = ((triangles + np.roll(triangles, 1, axis=1)) / 2).reshape(-1, 3)
        distances = cKDTree(midpoints).query(args.refine_at)[0]
        for i in np.flatnonzero(distances > args.radius):
            print(f"  [WARN] Region {i + 1} contains no edge midpoint. "
                  f"The closest midpoint is {distances[i]:.6g} units from the centre.")
    if mesh.info["nested_shells"]:
        print("  [WARN] Enclosed shells retained. Check the exterior boundary before solving.")
    shells = None
    if (args.air_point or args.air_path) and result.info["nested_shells"]:
        shells = _edge_report(result.tris)[2]
    if args.air_point:
        points = np.asarray(args.air_point)
        if not np.isfinite(points).all():
            raise ValueError("air points must be finite")
        distances = _air_clearance(triangles, points, shells=shells)
        print(f"  air      : minimum clearance {min(distances):.4g} (input units)")
    if args.air_path:
        paths = np.asarray(args.air_path).reshape(-1, 2, 3)
        count = _check_air_paths(triangles, paths, shells=shells)
        print(f"  clear air paths: {count}")
    write_stl(args.out, triangles, header="stl2bem.prep refinement")
    print(f"  elements : {len(mesh.tris)} -> {len(result.tris)} triangles")
    print(f"  max edge : {result.info['edge_max_m'] / scale:.6g} (input units)")
    print(f"  written  : {file_label(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
