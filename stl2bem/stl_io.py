"""Boundary elements from an STL file.

A binary or ASCII STL is read, scaled to metres, welded at coincident vertices and oriented with
outward normals, and its quality is reported.
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ._inputs import surface_vertices, triangle_arrays, unmasked
from ._metadata import file_label


@dataclass
class Mesh:
    """Triangle surface of a body, with one boundary element per triangle.

    Attributes
    ----------
    centroids : ndarray, shape (N, 3)
        Element centroids [m].
    normals : ndarray, shape (N, 3)
        Outward unit normals.
    areas : ndarray, shape (N,)
        Element areas [m^2].
    verts : ndarray, shape (V, 3)
        Vertices [m].
    tris : ndarray of int, shape (N, 3)
        Vertex indices of the triangles.
    info : dict
        Counts, edge lengths, volume, bounding box and open edges. For consistently
        wound closed surfaces, ``nested_shells`` counts suspected enclosed shells still
        present. ``removed_shells`` and ``removed_triangles`` count those omitted.
    source_triangle_indices : ndarray of int, shape (N,), optional
        Zero-based index of each retained triangle in the input to `build_mesh` or
        `mesh_from_arrays`, before removing degenerate triangles or enclosed shells.
    """

    centroids: np.ndarray
    normals: np.ndarray
    areas: np.ndarray
    verts: np.ndarray
    tris: np.ndarray
    info: dict = field(default_factory=dict)
    source_triangle_indices: np.ndarray | None = None
    _enclosed_faces: np.ndarray | None = field(default=None, init=False, repr=False)
    # Retained STL face numbers and their vertex indices before subdivision.
    _stl_faces: tuple[np.ndarray, np.ndarray] | None = field(default=None, init=False, repr=False)


def _parse_binary(raw: bytes, n_tri: int):
    dt = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    rec = np.frombuffer(raw, dtype=dt, count=n_tri, offset=84)
    return rec["v"].astype(np.float64), rec["n"].astype(np.float64)


def _parse_ascii(raw: bytes):
    txt = raw.decode("utf-8", errors="ignore")
    num = r"([-+0-9.eEdD]+)"
    v = np.array(re.findall(rf"vertex\s+{num}\s+{num}\s+{num}", txt), dtype=np.float64)
    fn = np.array(re.findall(rf"facet\s+normal\s+{num}\s+{num}\s+{num}", txt), dtype=np.float64)
    if len(v) == 0 or len(v) % 3 != 0:
        raise ValueError("could not parse the ASCII STL (vertex count is not a multiple of 3)")
    v = v.reshape(-1, 3, 3)
    if len(fn) != len(v):
        fn = np.zeros((len(v), 3))
    return v, fn


def read_stl(path: str | Path):
    """Read a binary or ASCII STL file.

    Parameters
    ----------
    path : str or Path
        STL file.

    Returns
    -------
    tri_verts : ndarray, shape (T, 3, 3)
        Vertices of the triangles, in the units of the file.
    normals : ndarray, shape (T, 3)
        Facet normals stored in the file (zeros when an ASCII file has none).
    """
    return _stl_data(path)[0]


def _stl_data(path):
    """Return the geometry and whether the file stores coordinates in binary32."""
    raw = Path(path).read_bytes()
    if len(raw) >= 84:
        n = int(np.frombuffer(raw[80:84], dtype="<u4")[0])
        if n > 0 and len(raw) == 84 + 50 * n:  # exact size of a binary file
            return _parse_binary(raw, n), True
    return _parse_ascii(raw), False


def write_stl(path: str | Path, tri_verts: np.ndarray, header: str = "stl2bem"):
    """Write a binary STL file.

    Parameters
    ----------
    path : str or Path
        File to write.
    tri_verts : array_like, shape (T, 3, 3)
        Vertices of the triangles. The facet normals follow from the vertex order (right-hand
        rule).
    header : str
        Text of the 80-byte header.

    Returns
    -------
    path : Path
    """
    tri = np.asarray(unmasked(tri_verts, "tri_verts"), dtype=np.float64)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-30
    rec = np.zeros(len(tri), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["n"], rec["v"] = n, tri
    with open(path, "wb") as f:
        f.write(header.encode("ascii", "replace")[:80].ljust(80, b" "))
        f.write(struct.pack("<I", len(tri)))
        f.write(rec.tobytes())
    return Path(path)


def resolve_scale(tri_verts: np.ndarray, units: str = "auto") -> tuple[float, str]:
    """Factor that converts the coordinates of an STL file to metres.

    Parameters
    ----------
    tri_verts : ndarray, shape (T, 3, 3)
        Vertices of the triangles, in the units of the file.
    units : {"auto", "m", "cm", "mm"}
        Units of the file. ``"auto"`` guesses from the longest side of the bounding box: mm from
        100, cm from 5, m below.

    Returns
    -------
    scale : float
        Factor to metres.
    name : str
        The units, with ``"(auto)"`` appended when they were guessed.
    """
    table = {"m": 1.0, "cm": 0.01, "mm": 0.001}
    if units != "auto":
        return table[units], units
    L = float((tri_verts.reshape(-1, 3).max(0) - tri_verts.reshape(-1, 3).min(0)).max())
    u = "m" if L < 5.0 else ("cm" if L < 100.0 else "mm")
    return table[u], u + "(auto)"


def _weld(tri_verts: np.ndarray, tol: float):
    flat = tri_verts.reshape(-1, 3)
    key = np.round(flat / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return flat[first], inv.reshape(-1, 3).astype(np.int64)


def _geom(verts, tris):
    v = verts[tris]
    cen = v.mean(axis=1)
    cr = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    nrm = np.linalg.norm(cr, axis=1)
    return cen, cr, nrm


def _directed_edges(tris):
    return np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])


def _edge_report(tris, *, vertices=None):
    """Count defective edges, check winding and label edge-connected closed shells."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    de = _directed_edges(tris)
    _, inv, cnt = np.unique(np.sort(de, axis=1), axis=0, return_inverse=True, return_counts=True)
    _, dcnt = np.unique(de, axis=0, return_counts=True)
    defects = int((cnt != 2).sum())
    labels = None
    if not defects and len(tris):
        pairs = np.argsort(inv.ravel()).reshape(-1, 2)
        i, j = (pairs % len(tris)).T
        graph = csr_matrix((np.ones(len(i), bool), (i, j)), shape=(len(tris), len(tris)))
        _, labels = connected_components(graph, directed=False)
        if vertices is not None and (dcnt == 1).all():
            # Turn across each edge to the next triangle at the same vertex.
            # A point contact has two or more rings even if every edge is paired.
            rows = pairs.ravel()
            cols = (pairs[:, ::-1].ravel() + len(tris)) % len(de)
            links = csr_matrix((np.ones(len(de), bool), (rows, cols)), shape=(len(de), len(de)))
            count, rings = connected_components(links, directed=False)
            first = de[:, 0]
            if count > len(np.unique(first)):
                ids = np.empty(len(vertices), dtype=np.intp)
                ids[first] = rings
                point = first[(ids[first] != rings).argmax()]
                raise ValueError(f"Non-manifold vertex at {_xyz(vertices[point])} m. "
                                 "Separate surfaces that touch at a point.")
    return defects, bool((dcnt == 1).all()), labels


def _edge_example(verts, tris, source_indices, defects):
    """Locate one boundary, non-manifold or inconsistently oriented edge."""
    edges = _directed_edges(tris)
    if defects:
        edges.sort(axis=1)
    pairs, inverse, count = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    invalid = count != (2 if defects else 1)
    k = invalid.argmax()
    rows = np.flatnonzero(inverse.ravel() == k) % len(tris)
    ids = np.sort(source_indices[rows])
    a, b = verts[pairs[k]]
    if len(ids) == 1:
        reason = f"Open edge on input triangle {ids[0]}"
    elif len(ids) == 2:
        reason = f"Input triangles {ids[0]} and {ids[1]} traverse the same edge in one direction"
    else:
        numbers = ", ".join(str(i) for i in ids[:6])
        prefix = "including " if len(ids) > 6 else ""
        reason = f"An edge belongs to {len(ids)} input triangles ({prefix}{numbers})"
    return (f"{reason}. Triangle indices start at zero. The edge endpoints in metres "
            f"before recentering are {_xyz(a)} and {_xyz(b)}.")


def _xyz(point):
    return "(" + ", ".join(f"{x:.9g}" for x in point) + ")"


def _separated(a, b, tol):
    """Separating axes of paired triangles, including in-plane axes for coplanar pairs."""
    e = np.roll(a, -1, axis=1) - a
    f = np.roll(b, -1, axis=1) - b
    n = np.cross(e[:, :1], e[:, 1:2])
    m = np.cross(f[:, :1], f[:, 1:2])
    axes = np.concatenate((n, m, np.cross(n, e), np.cross(m, f),
                           np.cross(e[:, :, None], f[:, None]).reshape(len(a), 9, 3)), axis=1)
    origin = a[:, :1]
    x = (a - origin) @ axes.transpose(0, 2, 1)
    y = (b - origin) @ axes.transpose(0, 2, 1)
    gap = np.maximum(x.min(1) - y.max(1), y.min(1) - x.max(1))
    return (gap > tol * np.linalg.norm(axes, axis=2)).any(axis=1)


def _edge_hits_face(edge, face, tol):
    """Return whether any segment meets its paired triangle, including coplanar contact."""
    return _first_edge_hit(edge, face, tol) is not None


def _first_edge_hit(edge, face, tol):
    """Index of the first intersecting edge and triangle pair."""
    sides = np.roll(face, -1, axis=1) - face
    normal = np.cross(sides[:, :1], sides[:, 1:2])
    d = ((edge - face[:, :1]) * normal).sum(2)
    margin = tol * np.linalg.norm(normal[:, 0], axis=1)
    test = (d.min(1) <= margin) & (d.max(1) >= -margin)
    if not test.any():
        return None
    # Include in-plane axes for an edge in the plane of the triangle.
    edge, face = edge[test], face[test]
    sides, normal = sides[test], normal[test]
    line = edge[:, 1:] - edge[:, :1]
    axes = np.concatenate((normal, np.cross(line, sides), np.cross(normal, sides),
                           np.cross(normal, line)), axis=1)
    axes_t = axes.transpose(0, 2, 1)
    x = (edge - face[:, :1]) @ axes_t
    y = (face - face[:, :1]) @ axes_t
    gap = np.maximum(x.min(1) - y.max(1), y.min(1) - x.max(1))
    hit = ~(gap > tol * np.linalg.norm(axes, axis=2)).any(1)
    return np.flatnonzero(test)[hit.argmax()] if hit.any() else None


def _contact(message, a, b, i, j, indices):
    """Locate an offending pair before filtering or recentering the mesh."""
    if indices is None:
        return ValueError(message)

    first, second = indices[0][i], indices[1][j]
    return ValueError(f"{message}. Input triangles {first} and {second} (zero-based) "
                      f"have centroids {_xyz(a[i].mean(0))} and {_xyz(b[j].mean(0))} m "
                      "before recentering.")


def _check_neighbors(triangles, i, j, matches, tol, indices):
    """Exclude only contact along the common edge or at the common vertex."""
    count = matches.sum(axis=(1, 2))
    if (count == 3).any():
        k = (count == 3).argmax()
        raise _contact("each closed shell must enclose a nonzero volume",
                       triangles, triangles, i[k], j[k], indices)
    paired = count == 2
    if paired.any():
        # With consistent winding, overlapping coplanar neighbours have opposite normals.
        a, b = triangles[i[paired]], triangles[j[paired]]
        u, v = a[:, 1:] - a[:, :1], b[:, 1:] - b[:, :1]
        n = np.cross(u[:, 0], u[:, 1])
        m = np.cross(v[:, 0], v[:, 1])
        opposite = (n * m).sum(1) < 0
        if opposite.any():
            n, m = n[opposite], m[opposite]
            a, b = a[opposite], b[opposite]
            da = abs(((a - b[:, :1]) * m[:, None]).sum(2)).max(1)
            db = abs(((b - a[:, :1]) * n[:, None]).sum(2)).max(1)
            overlap = ((da <= tol * np.linalg.norm(m, axis=1))
                       | (db <= tol * np.linalg.norm(n, axis=1)))
            if overlap.any():
                k = np.flatnonzero(paired)[opposite][overlap.argmax()]
                raise _contact("exterior_only: triangles overlap along a shared edge",
                               triangles, triangles, i[k], j[k], indices)
    single = count == 1
    if single.any():
        # A second intersection reaches at least one of the two opposite edges.
        a, b = triangles[i[single]], triangles[j[single]]
        common = matches[single]
        ea = a[~common.any(2)].reshape(-1, 2, 3)
        eb = b[~common.any(1)].reshape(-1, 2, 3)
        hit = _first_edge_hit(ea, b, tol)
        if hit is None:
            hit = _first_edge_hit(eb, a, tol)
        if hit is not None:
            k = np.flatnonzero(single)[hit]
            raise _contact("exterior_only: triangles touch or cross beyond a shared vertex",
                           triangles, triangles, i[k], j[k], indices)


def _check_disjoint(a, b, tol, *, tris=None, indices=None):
    """Reject contact between shells or, with vertex indices, within one shell."""
    from scipy.spatial import cKDTree

    lo, hi = b.min(1), b.max(1)
    tree = cKDTree((lo + hi) / 2)
    if tris is None:
        low, high = a.min(1), a.max(1)
        centers = (low + high) / 2
        radius = (high - low).max(1) / 2 + (hi - lo).max() / 2 + tol
    else:
        # For overlapping boxes the larger box spans at least the distance
        # between their centres in the infinity norm.
        low, high, centers = lo, hi, tree.data
        radius = (hi - lo).max(1) + tol
    counts = tree.query_ball_point(centers, radius, p=np.inf, return_length=True)
    offsets = np.r_[0, np.cumsum(counts)]
    start = 0
    while start < len(a):
        # Limit candidate lists to 65536 entries or a single large neighbourhood.
        stop = max(start + 1, np.searchsorted(offsets, offsets[start] + 65536, side="right") - 1)
        hits = tree.query_ball_point(centers[start:stop], radius[start:stop], p=np.inf,
                                     return_sorted=True)
        i = np.repeat(np.arange(start, stop), counts[start:stop])
        start = stop
        if not len(i):
            continue
        j = np.concatenate(hits).astype(np.intp)
        overlap = ((low[i] <= hi[j] + tol) & (lo[j] <= high[i] + tol)).all(1)
        if tris is not None:
            overlap &= (radius[i] > radius[j]) | ((radius[i] == radius[j]) & (i < j))
        i, j = i[overlap], j[overlap]
        if tris is not None:
            matches = tris[i, :, None] == tris[j, None, :]
            _check_neighbors(a, i, j, matches, tol, indices)
            shared = matches.any(axis=(1, 2))
            i, j = i[~shared], j[~shared]
        for k in range(0, len(i), 4096):
            s = slice(k, k + 4096)
            hit = ~_separated(a[i[s]], b[j[s]], tol)
            if hit.any():
                pos = k + hit.argmax()
                if tris is not None:
                    reason = ("exterior_only: triangles in one shell touch or cross "
                              "without sharing a vertex")
                else:
                    reason = "exterior_only requires disjoint shells. Surfaces touch or cross"
                raise _contact(reason, a, b, i[pos], j[pos], indices)


def _shell_geometry(v, cr, labels, tris=None, source_indices=None):
    """Return nesting depth and signed volume for each closed shell."""
    from .panels import solid_angle

    count = int(labels.max()) + 1
    depth = np.zeros(count, dtype=np.intp)
    volumes = np.empty(count)
    if tris is not None:
        if source_indices is None:
            source_indices = np.arange(len(v))
        tol = 64 * np.finfo(float).eps * np.abs(v).max()
    if count == 1:
        if tris is not None:
            _check_disjoint(v, v, tol, tris=tris, indices=(source_indices, source_indices))
        volumes[0] = np.einsum("ij,ij->", v[:, 0] - v[0, 0], cr) / 6
        return depth, volumes
    order = np.argsort(labels, kind="stable")
    starts = np.r_[0, np.bincount(labels).cumsum()[:-1]]
    shells = np.split(order, starts[1:])
    lo = np.minimum.reduceat(v.min(1)[order], starts, axis=0)
    hi = np.maximum.reduceat(v.max(1)[order], starts, axis=0)
    for i, indices in enumerate(shells):
        origin = v[indices[0], 0]
        volumes[i] = np.einsum("ij,ij->", v[indices, 0] - origin, cr[indices]) / 6
        if tris is not None:
            shell = v[indices]
            ids = source_indices[indices]
            _check_disjoint(shell, shell, tol, tris=tris[indices], indices=(ids, ids))
            overlap = ((lo <= hi[i] + tol) & (hi >= lo[i] - tol)).all(1)
            for j in np.flatnonzero(overlap[:i]):
                _check_disjoint(shell, v[shells[j]], tol, indices=(ids, source_indices[shells[j]]))
        possible = ((lo < lo[i]) & (hi > hi[i])).all(1)
        for j in np.flatnonzero(possible):
            a, b, c = v[shells[j]].transpose(1, 0, 2)
            angle = solid_angle(origin, a, b, c).sum()
            if abs(angle) > 2 * np.pi:
                depth[i] += 1
    return depth, volumes


def mesh_from_arrays(verts, tris, file_normals=None, recenter: str = "none",
                     source: str = "arrays", *, exterior_only: bool = False) -> Mesh:
    """Build a mesh from vertex and triangle arrays.

    Degenerate triangles are removed. On closed, consistently wound shells, normals point
    out of the solid, into the air on either side of a wall. Vertices must already be welded.

    Parameters
    ----------
    verts : array_like, shape (V, 3)
        Vertices [m].
    tris : array_like of int, shape (N, 3)
        Zero-based vertex indices of the triangles.
    file_normals : array_like, shape (N, 3), optional
        Facet normals, used to fix triangles whose winding disagrees with their neighbours.
    recenter : {"none", "bbox", "centroid"}
        Move the origin to the centre of the bounding box or to the centroid of the surface.
    source : str
        Source label recorded in ``info["stl_path"]`` without the directory.
    exterior_only : bool
        Remove closed shells enclosed by another shell. Requires consistently wound,
        non-intersecting closed surfaces. Retained triangles stay in input order.

    Returns
    -------
    mesh : Mesh
    """
    verts, tris = triangle_arrays(verts, tris)
    tris = tris.astype(np.int64, copy=False)
    _, _, nrm = _geom(verts, tris)
    nonzero = nrm > 0
    if not nonzero.any():
        raise ValueError("mesh contains no nondegenerate triangles after filtering")
    used = surface_vertices(verts, tris if nonzero.all() else tris[nonzero])
    diag = float(np.linalg.norm(np.ptp(used, axis=0)))
    keep = nrm > 1e-14 * diag ** 2
    n_degen = int((~keep).sum())
    source_indices = np.flatnonzero(keep)
    if not source_indices.size:
        raise ValueError("mesh contains no nondegenerate triangles after filtering")
    tris = tris[keep]
    if n_degen:
        used = surface_vertices(verts, tris)
    fn = None if file_normals is None else np.asarray(file_normals)[keep]
    open_edges, consistent, labels = _edge_report(tris, vertices=verts)

    cen, cr, nrm = _geom(verts, tris)
    if not consistent and fn is not None and np.linalg.norm(fn, axis=1).max() > 0:
        flip = np.einsum("ij,ij->i", cr, fn) < 0  # per-facet fix from the stored normals
        tris[flip] = tris[flip][:, ::-1]
        cen, cr, nrm = _geom(verts, tris)
        open_edges, consistent, labels = _edge_report(tris, vertices=verts)
    if exterior_only and (labels is None or not consistent):
        detail = _edge_example(verts, tris, source_indices, open_edges)
        raise ValueError(f"exterior_only requires closed shells with consistent winding. {detail}")
    v = verts[tris]
    n_nested = 0
    if labels is not None and consistent:
        depth, volumes = _shell_geometry(v, cr, labels, tris if exterior_only else None,
                                         source_indices)
        if (volumes == 0).any() or (np.bincount(labels) < 4).any():
            raise ValueError("each closed shell must enclose a nonzero volume")
        n_nested = int(np.count_nonzero(depth))
        if exterior_only and len(depth) > 1:
            keep = depth[labels] == 0
            used, remap = np.unique(tris[keep], return_inverse=True)
            mesh = mesh_from_arrays(verts[used], remap.reshape(-1, 3), recenter=recenter,
                                    source=source)
            mesh.source_triangle_indices = source_indices[keep][mesh.source_triangle_indices]
            mesh.info.update(n_degenerate_removed=n_degen, removed_shells=n_nested,
                             removed_triangles=int((~keep).sum()))
            return mesh
        # A boundary at odd depth encloses air, so its signed volume is negative.
        sign = np.where(depth % 2, -1, 1)
        flip = (sign * volumes < 0)[labels]
        vol = float(sign @ np.abs(volumes))
    else:
        signed = float(np.einsum("ij,ij->", v[:, 0], cr) / 6)
        flip = np.full(len(tris), signed < 0)
        vol = abs(signed)
    if flip.any():
        tris[flip] = tris[flip][:, ::-1]
        cen, cr, nrm = _geom(verts, tris)
        v = verts[tris]

    normals = cr / nrm[:, None]
    areas = 0.5 * nrm
    edge = np.linalg.norm(v[:, [1, 2, 0]] - v[:, [0, 1, 2]], axis=2)
    size = edge.max(axis=1)  # element size: its longest edge
    info = {
        "stl_path": file_label(source), "units": "m", "scale_to_m": 1.0,
        "n_elements": len(tris), "n_verts": len(verts),
        "open_edges": open_edges, "winding_consistent": consistent,
        "shell_count": int(labels.max()) + 1 if labels is not None else 0,
        "nested_shells": n_nested, "removed_shells": 0, "removed_triangles": 0,
        "n_degenerate_removed": n_degen,
        "volume_m3": vol, "area_m2": float(areas.sum()),
        "edge_mean_m": float(edge.mean()), "edge_max_m": float(edge.max()),
        "edge_p95_m": float(np.percentile(size, 95)),  # 95 % of the elements have no longer edge
        "bbox_min": used.min(0), "bbox_max": used.max(0),
        "origin_shift": np.zeros(3),
    }
    if recenter != "none":
        shift = (0.5 * (info["bbox_min"] + info["bbox_max"]) if recenter == "bbox"
                 else (cen * areas[:, None]).sum(0) / areas.sum())
        verts, cen = verts - shift, cen - shift
        info["origin_shift"] = shift
        info["bbox_min"] -= shift
        info["bbox_max"] -= shift
    mesh = Mesh(cen, normals, areas, verts, tris, info, source_indices)
    if n_nested:
        mesh._enclosed_faces = depth[labels] > 0
    return mesh


def build_mesh(path: str | Path, units: str, scale: float | None = None,
               recenter: str = "bbox", c: float = 343.0, f_max: float = 8000.0,
               verbose: bool = True, allow_open: bool = False, *,
               exterior_only: bool = False) -> Mesh:
    """Build a mesh from an STL file.

    The coordinates are scaled to metres, coincident vertices are welded, the triangles are
    oriented with outward normals, and a quality report is printed.

    Parameters
    ----------
    path : str or Path
        STL file.
    units : {"m", "cm", "mm", "auto"}
        Units of the file; STL files do not store them. ``"auto"`` guesses from the size and
        warns.
    scale : float, optional
        Factor to metres, used in place of `units`.
    recenter : {"bbox", "centroid", "none"}
        Move the origin to the centre of the bounding box or to the centroid of the surface.
    c : float
        Speed of sound [m/s], for the report.
    f_max : float
        Highest frequency of interest [Hz], for the report.
    verbose : bool
        Print the report.
    allow_open : bool
        Accept a surface with open or non-manifold edges.
    exterior_only : bool
        Remove enclosed shells before recentering. Keep surfaces connected to the
        exterior through openings. Requires closed shells that do not touch or intersect.

    Returns
    -------
    mesh : Mesh

    Raises
    ------
    ValueError
        If a closed surface has inconsistent winding after normal repair, if the
        surface has open or non-manifold edges and `allow_open` is false, or
        `exterior_only` is requested with an open surface, inconsistent winding or
        contact between shells or between triangles with no common vertex.
    """
    return _load_stl(path, units, scale, recenter, c, f_max, verbose, allow_open, exterior_only)


def _load_stl(path, units, scale=None, recenter="bbox", c=343., f_max=8000.,
              verbose=False, allow_open=False, exterior_only=False, *, local_base=False):
    """Load a mesh, optionally subtracting a housing base in the input units."""
    (tv, fn), binary = _stl_data(path)
    if not np.isfinite(tv).all():
        raise ValueError(f"{file_label(path)}: STL vertex coordinates must be finite")
    s, uname = resolve_scale(tv, units)
    if units == "auto" and scale is None:
        print(f"  [WARN] units guessed from the size: {uname}. Pass units= explicitly; a small "
              f"part in mm can be taken for cm.")
    if scale is not None:
        s, uname = scale, f"custom({scale})"
    if local_base:
        # Subtract the housing base in file units. Rounding translated vertices
        # in metres first can change the diagonals of a regular section mesh.
        normal = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
        points = tv[np.any(normal != 0., axis=1)].reshape(-1, 3)
        if not len(points):
            raise ValueError("mesh contains no nondegenerate triangles after filtering")
        low, high = points.min(0), points.max(0)
        base = (low + high) * .5
        base[2] = low[2]
        tv = tv - base
    tv = tv * s
    diag = float(np.linalg.norm(tv.reshape(-1, 3).max(0) - tv.reshape(-1, 3).min(0)))
    verts, tris = _weld(tv, tol=max(1e-9, 1e-7 * diag))
    m = mesh_from_arrays(verts, tris, file_normals=fn, recenter=recenter, source=str(path),
                         exterior_only=exterior_only)
    m.info["units"], m.info["scale_to_m"] = uname, s
    m.info["binary_stl"] = binary
    if local_base:
        m.info["origin_shift"] += base * s
    if verbose:
        print_report(m, c=c, f_max=f_max)
    if m.info["open_edges"] and not allow_open:
        detail = _edge_example(verts, m.tris, m.source_triangle_indices, True)
        raise ValueError(f"{file_label(path)}: {m.info['open_edges']} open or non-manifold edges, "
                         f"the surface is not closed. {detail} Repair the mesh or use "
                         "--allow_open_mesh to allow an open surface.")
    if not m.info["open_edges"] and not m.info["winding_consistent"]:
        detail = _edge_example(verts, m.tris, m.source_triangle_indices, False)
        raise ValueError(f"{file_label(path)}: inconsistent winding. {detail} "
                         "Orient the triangles consistently and export the STL again.")
    return m


def element_sizes(mesh: Mesh) -> np.ndarray:
    """Longest edge of every element [m]."""
    v = mesh.verts[mesh.tris]
    return np.linalg.norm(v[:, [1, 2, 0]] - v[:, [0, 1, 2]], axis=2).max(axis=1)


def valid_up_to_hz(mesh: Mesh, c: float = 343.0, per_wavelength: float = 6.0,
                   stat: str = "max") -> float:
    """Highest frequency at which the elements are no larger than a fraction of the wavelength.

    Parameters
    ----------
    mesh : Mesh
        Surface mesh.
    c : float
        Speed of sound [m/s].
    per_wavelength : float
        Elements per wavelength.
    stat : {"max", "p95", "mean"}
        Element size compared with the wavelength: the longest edge of the mesh, the longest edge
        of 95 % of the elements, or the mean edge length.

    Returns
    -------
    f : float
        Frequency [Hz].
    """
    key = {"max": "edge_max_m", "p95": "edge_p95_m", "mean": "edge_mean_m"}[stat]
    return c / (per_wavelength * mesh.info[key])


def print_report(m: Mesh, c: float = 343.0, f_max: float = 8000.0):
    """Print the size, quality and valid frequency range of a mesh."""
    i = m.info
    print(f"  model    : {file_label(i['stl_path'])}")
    print(f"  units    : {i['units']} (x{i['scale_to_m']:g} -> m)")
    degen = (f"  ({i['n_degenerate_removed']} degenerate removed)" if i["n_degenerate_removed"]
             else "")
    print(f"  elements : {i['n_elements']} triangles / {i['n_verts']} vertices{degen}")
    if i.get("nested_shells"):
        print(f"  [WARN] Possible enclosed shells retained: {i['nested_shells']}. "
              "For exterior scattering, check the geometry or use --exterior_only.")
    if i.get("removed_shells"):
        print(f"  exterior : enclosed shells removed: {i['removed_shells']} "
              f"({i['removed_triangles']} triangles)")
    print(f"  bbox     : {np.round(i['bbox_min'], 4)} ~ {np.round(i['bbox_max'], 4)} m")
    if np.any(i["origin_shift"]):
        print(f"  recenter : shifted by {np.round(i['origin_shift'], 4)} m "
              f"(phase reference = new origin)")
    print(f"  volume   : {i['volume_m3'] * 1e3:.3f} L, surface {i['area_m2'] * 1e4:.1f} cm^2")
    print(f"  edge     : mean {i['edge_mean_m'] * 1000:.2f} mm, "
          f"max {i['edge_max_m'] * 1000:.2f} mm; "
          f"95 % of the elements <= {i['edge_p95_m'] * 1000:.2f} mm (longest edge)")
    lam = c / f_max if f_max else np.inf
    n_over = int((element_sizes(m) > lam / 6).sum())
    if f_max == 0:
        print("  [OK] No wavelength limit on element size at 0 Hz")
    elif n_over == 0:
        print(f"  [OK] lambda/6 at {f_max / 1000:.1f} kHz = {lam / 6 * 1000:.2f} mm "
              f"-> every element meets the lambda/6 guideline up to "
              f"~{valid_up_to_hz(m, c) / 1000:.1f} kHz")
    else:
        print(f"  [WARN] lambda/6 at {f_max / 1000:.1f} kHz = {lam / 6 * 1000:.2f} mm: {n_over} of "
              f"{i['n_elements']} elements ({100 * n_over / i['n_elements']:.1f} %) are larger")
        print(f"         -> lambda/6 guideline: ~{valid_up_to_hz(m, c) / 1000:.1f} kHz for every "
              f"element, ~{valid_up_to_hz(m, c, stat='p95') / 1000:.1f} kHz for 95 % of them")
        print("         Reduce the maximum edge length or lower the upper frequency.")
    if i["open_edges"]:
        print(f"  [WARN] {i['open_edges']} open or non-manifold edges: the surface is not closed "
              f"(the BEM and the CHIEF points assume a closed surface; see stl2bem-prep)")
    if not i["winding_consistent"]:
        print("  [WARN] inconsistent winding. Check the orientation of adjacent triangles.")
