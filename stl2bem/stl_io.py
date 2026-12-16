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


# Files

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
    raw = Path(path).read_bytes()
    if len(raw) >= 84:
        n = int(np.frombuffer(raw[80:84], dtype="<u4")[0])
        if n > 0 and len(raw) == 84 + 50 * n:  # exact size of a binary file
            return _parse_binary(raw, n)
    return _parse_ascii(raw)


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
    tri = np.asarray(tri_verts, dtype=np.float64)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-30
    rec = np.zeros(len(tri), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["n"], rec["v"] = n, tri
    with open(path, "wb") as f:
        f.write(header.encode("ascii", "replace")[:80].ljust(80, b" "))
        f.write(struct.pack("<I", len(tri)))
        f.write(rec.tobytes())
    return Path(path)


# Units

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


# Welding, orientation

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


def _edge_report(tris):
    """Count defective edges, check winding and label edge-connected closed shells."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    de = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    _, inv, cnt = np.unique(np.sort(de, axis=1), axis=0, return_inverse=True, return_counts=True)
    _, dcnt = np.unique(de, axis=0, return_counts=True)
    defects = int((cnt != 2).sum())
    labels = None
    if not defects and len(tris):
        i, j = (np.argsort(inv.ravel()) % len(tris)).reshape(-1, 2).T
        graph = csr_matrix((np.ones(len(i), bool), (i, j)), shape=(len(tris), len(tris)))
        _, labels = connected_components(graph, directed=False)
    return defects, bool((dcnt == 1).all()), labels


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


def _check_disjoint(a, b, tol):
    """Reject contact between shells before using one point to classify a whole shell."""
    from scipy.spatial import cKDTree

    lo, hi = b.min(1), b.max(1)
    tree = cKDTree((lo + hi) / 2)
    radius = (hi - lo).max() / 2 + tol
    block = max(1, min(128, 262144 // len(b)))
    for start in range(0, len(a), block):
        part = a[start:start + block]
        low, high = part.min(1), part.max(1)
        r = (high - low).max(1) / 2 + radius
        hits = tree.query_ball_point((low + high) / 2, r, p=np.inf, return_sorted=False)
        i = np.repeat(np.arange(len(part)), list(map(len, hits)))
        if not len(i):
            continue
        j = np.concatenate(hits).astype(np.intp)
        overlap = ((low[i] <= hi[j] + tol) & (lo[j] <= high[i] + tol)).all(1)
        i, j = i[overlap], j[overlap]
        for k in range(0, len(i), 4096):
            s = slice(k, k + 4096)
            if not _separated(part[i[s]], b[j[s]], tol).all():
                raise ValueError("exterior_only requires disjoint shells; surfaces touch or cross")


def _nested_shells(v, labels, check):
    """Identify closed shells inside another shell by its signed solid angle."""
    from .panels import solid_angle

    count = int(labels.max()) + 1
    nested = np.zeros(count, bool)
    if count == 1:
        return nested
    order = np.argsort(labels)
    starts = np.r_[0, np.bincount(labels).cumsum()[:-1]]
    shells = np.split(order, starts[1:])
    lo = np.minimum.reduceat(v.min(1)[order], starts, axis=0)
    hi = np.maximum.reduceat(v.max(1)[order], starts, axis=0)
    tol = 64 * np.finfo(float).eps * max(np.abs(lo).max(), np.abs(hi).max())
    for i, indices in enumerate(shells):
        if check:
            overlap = ((lo <= hi[i] + tol) & (hi >= lo[i] - tol)).all(1)
            for j in np.flatnonzero(overlap[:i]):
                _check_disjoint(v[indices], v[shells[j]], tol)
        possible = ((lo < lo[i]) & (hi > hi[i])).all(1)
        for j in np.flatnonzero(possible):
            a, b, c = v[shells[j]].transpose(1, 0, 2)
            angle = solid_angle(v[indices[0], 0], a, b, c).sum()
            if abs(angle) > 2 * np.pi:
                nested[i] = True
                break
    return nested


def mesh_from_arrays(verts, tris, file_normals=None, recenter: str = "none",
                     source: str = "arrays", *, exterior_only: bool = False) -> Mesh:
    """Build a mesh from vertex and triangle arrays.

    Degenerate triangles are removed and the triangles are oriented with outward normals. The
    vertices are taken as already welded.

    Parameters
    ----------
    verts : array_like, shape (V, 3)
        Vertices [m].
    tris : array_like of int, shape (N, 3)
        Vertex indices of the triangles.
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
    verts = np.asarray(verts, np.float64)
    tris = np.asarray(tris, np.int64).copy()
    if not tris.size:
        raise ValueError("mesh contains no triangles")
    if not verts.size or not np.isfinite(verts).all():
        raise ValueError("mesh requires finite vertex coordinates")
    diag = float(np.linalg.norm(verts.max(0) - verts.min(0)))
    _, _, nrm = _geom(verts, tris)
    keep = nrm > 1e-14 * diag ** 2
    n_degen = int((~keep).sum())
    source_indices = np.flatnonzero(keep)
    if not source_indices.size:
        raise ValueError("mesh contains no nondegenerate triangles after filtering")
    tris = tris[keep]
    fn = None if file_normals is None else np.asarray(file_normals)[keep]
    open_edges, consistent, labels = _edge_report(tris)

    cen, cr, nrm = _geom(verts, tris)
    if not consistent and fn is not None and np.linalg.norm(fn, axis=1).max() > 0:
        flip = np.einsum("ij,ij->i", cr, fn) < 0  # per-facet fix from the stored normals
        tris[flip] = tris[flip][:, ::-1]
        cen, cr, nrm = _geom(verts, tris)
        open_edges, consistent, labels = _edge_report(tris)
    if exterior_only and (labels is None or not consistent):
        raise ValueError("exterior_only requires closed shells with consistent winding")
    v = verts[tris]
    n_nested = 0
    if labels is not None and consistent:
        nested = _nested_shells(v, labels, exterior_only)
        n_nested = int(nested.sum())
        if exterior_only and len(nested) > 1:
            keep = ~nested[labels]
            volumes = np.bincount(labels, np.einsum("ij,ij->i", v[:, 0] - v[0, 0], cr))
            flip = volumes[labels] < 0
            tris[flip] = tris[flip][:, ::-1]
            used, remap = np.unique(tris[keep], return_inverse=True)
            mesh = mesh_from_arrays(verts[used], remap.reshape(-1, 3), recenter=recenter,
                                    source=source)
            mesh.source_triangle_indices = source_indices[keep][mesh.source_triangle_indices]
            mesh.info.update(n_degenerate_removed=n_degen, removed_shells=n_nested,
                             removed_triangles=int((~keep).sum()))
            return mesh
    vol = float(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6.0)
    if vol < 0:  # whole surface inside out
        tris = tris[:, ::-1]
        cen, cr, nrm = _geom(verts, tris)
        vol = -vol
        v = verts[tris]

    normals = cr / nrm[:, None]
    areas = 0.5 * nrm
    edge = np.linalg.norm(v[:, [1, 2, 0]] - v[:, [0, 1, 2]], axis=2)
    size = edge.max(axis=1)  # element size: its longest edge
    info = {
        "stl_path": file_label(source), "units": "m", "scale_to_m": 1.0,
        "n_elements": len(tris), "n_verts": len(verts),
        "open_edges": open_edges, "winding_consistent": consistent,
        "nested_shells": n_nested, "removed_shells": 0, "removed_triangles": 0,
        "n_degenerate_removed": n_degen,
        "volume_m3": vol, "area_m2": float(areas.sum()),
        "edge_mean_m": float(edge.mean()), "edge_max_m": float(edge.max()),
        "edge_p95_m": float(np.percentile(size, 95)),  # 95 % of the elements have no longer edge
        "bbox_min": verts.min(0), "bbox_max": verts.max(0),
        "origin_shift": np.zeros(3),
    }
    if recenter != "none":
        shift = (0.5 * (verts.min(0) + verts.max(0)) if recenter == "bbox"
                 else (cen * areas[:, None]).sum(0) / areas.sum())
        verts, cen = verts - shift, cen - shift
        info["origin_shift"] = shift
        info["bbox_min"], info["bbox_max"] = verts.min(0), verts.max(0)
    return Mesh(cen, normals, areas, verts, tris, info, source_indices)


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
        contact between shells.
    """
    tv, fn = read_stl(path)
    if not np.isfinite(tv).all():
        raise ValueError(f"{file_label(path)}: STL vertex coordinates must be finite")
    s, uname = resolve_scale(tv, units)
    if units == "auto" and scale is None:
        print(f"  [WARN] units guessed from the size: {uname}. Pass units= explicitly; a small "
              f"part in mm can be taken for cm.")
    if scale is not None:
        s, uname = scale, f"custom({scale})"
    tv = tv * s
    diag = float(np.linalg.norm(tv.reshape(-1, 3).max(0) - tv.reshape(-1, 3).min(0)))
    verts, tris = _weld(tv, tol=max(1e-9, 1e-7 * diag))
    m = mesh_from_arrays(verts, tris, file_normals=fn, recenter=recenter, source=str(path),
                         exterior_only=exterior_only)
    m.info["units"], m.info["scale_to_m"] = uname, s
    if verbose:
        print_report(m, c=c, f_max=f_max)
    if m.info["open_edges"] and not allow_open:
        raise ValueError(f"{file_label(path)}: {m.info['open_edges']} open or non-manifold edges, "
                         "the surface is not closed. Repair it (e.g. stl2bem-prep) or allow it "
                         "explicitly (--allow_open_mesh).")
    if not m.info["open_edges"] and not m.info["winding_consistent"]:
        raise ValueError(f"{file_label(path)}: inconsistent winding. Orient the triangles "
                         "consistently and export the STL again.")
    return m


# Report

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
    print(f"  STL      : {file_label(i['stl_path'])}")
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
    lam = c / f_max
    n_over = int((element_sizes(m) > lam / 6).sum())
    if n_over == 0:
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
