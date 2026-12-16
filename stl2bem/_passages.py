"""Straight passage candidates in closed triangle meshes."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError

_PARALLEL = np.cos(np.deg2rad(0.1))


@dataclass
class Rim:
    center: np.ndarray
    normal: np.ndarray
    width: float
    area: float
    vertices: np.ndarray
    side: np.ndarray
    planes: np.ndarray


@dataclass
class Passage:
    a: Rim
    b: Rim
    faces: np.ndarray

    @property
    def width(self):
        return min(self.a.width, self.b.width)

    @property
    def depth(self):
        return abs((self.b.center - self.a.center) @ self.a.normal)


def components(n, pairs):
    graph = csr_matrix((np.ones(len(pairs), bool), pairs.T), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def edge_pairs(mesh):
    if mesh.info["open_edges"] or not mesh.info["winding_consistent"]:
        raise ValueError("Expected a consistently wound closed surface")
    edges = mesh.tris[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    keys = np.sort(edges, axis=1)
    order = np.lexsort((keys[:, 1], keys[:, 0])).reshape(-1, 2)
    return edges[order[:, 0]], order // 3


def inner_ring(mesh, vertices, sides, normal):
    p = mesh.verts[vertices]
    origin = p.mean(axis=0)
    q = p - origin
    cross = np.cross(q, np.roll(q, -1, axis=0)) @ normal
    # Inner boundaries wind opposite to the oriented planar patch.
    if cross.sum() >= 0:
        return None
    center = origin + cross @ (q + np.roll(q, -1, axis=0)) / (3 * cross.sum())
    u = np.cross(normal, np.eye(3)[np.argmin(np.abs(normal))])
    u /= np.linalg.norm(u)
    basis = np.column_stack((u, np.cross(normal, u)))
    xy = q @ basis
    try:
        hull = ConvexHull(xy)
    except QhullError:
        return None
    if -cross.sum() / 2 < 0.98 * hull.volume:
        return None
    xy = xy[hull.vertices]
    # Evaluate the supporting lines in blocks for densely sampled circular rims.
    width = min(np.ptp(xy @ block[:, :2].T, axis=0).min()
                for block in np.array_split(hull.equations, 1 + len(xy) // 128))
    # Extrude the convex hull half-planes along the rim normal.
    axes = hull.equations[:, :2] @ basis.T
    offsets = hull.equations[:, 2] + axes @ (center - origin)
    return Rim(center, normal, width, -cross.sum() / 2, vertices, sides,
               np.column_stack((axes, offsets)))


def find_rims(mesh, edges, pairs):
    n = mesh.normals
    flat = np.sum(n[pairs[:, 0]] * n[pairs[:, 1]], axis=1) > _PARALLEL
    patch = components(len(n), pairs[flat])
    counts = np.bincount(patch)
    cut = patch[pairs[:, 0]] != patch[pairs[:, 1]]
    by_patch = {}
    for edge, (i, j) in zip(edges[cut], pairs[cut]):
        for face, near, segment in ((i, j, edge), (j, i, edge[::-1])):
            label = patch[face]
            if counts[label] >= 6:
                by_patch.setdefault(label, []).append((*segment, face, near))
    rims = []
    for boundary in by_patch.values():
        links = {u: (v, near) for u, v, _, near in boundary}
        if len(links) != len(boundary) or set(links) != {v for _, v, _, _ in boundary}:
            continue
        normal = n[boundary[0][2]]
        if any(n[face] @ normal < _PARALLEL for _, _, face, _ in boundary):
            continue
        while links:
            vertices, sides = [], []
            start = u = next(iter(links))
            while True:
                vertices.append(u)
                u, near = links.pop(u)
                sides.append(near)
                if u == start:
                    break
            ring = inner_ring(mesh, np.array(vertices), np.array(sides), normal)
            if ring is not None:
                rims.append(ring)
    return rims


def _follows_rim(points, rim):
    """Reject a neck or bend between otherwise matching rims."""
    relative = points - rim.center
    distance = np.full(len(points), -np.inf)
    for nx, ny, nz, offset in rim.planes:
        np.maximum(distance, relative @ [nx, ny, nz] + offset, out=distance)
    # Allow for chord error when the two rims sample a cylinder at different angles.
    return np.max(np.abs(distance)) <= 0.06 * rim.width


def locate(mesh):
    """Pair inner rims of facing planar patches joined by a single wall."""
    edges, pairs = edge_pairs(mesh)
    rims = find_rims(mesh, edges, pairs)
    passages = []
    for i, a in enumerate(rims):
        for b in rims[i + 1:]:
            if a.normal @ b.normal > -_PARALLEL:
                continue
            if min(a.area, b.area) < 0.99 * max(a.area, b.area):
                continue
            delta = a.center - b.center
            depth = delta @ a.normal
            if (depth <= 0
                    or np.linalg.norm(delta - depth * a.normal) > 0.01 * min(a.width, b.width)):
                continue
            # Only wall triangles inside the slab between the two planes can connect the rims.
            height = (mesh.verts - b.center) @ a.normal
            tol = 1e-5 * max(depth, a.width, b.width)
            if (np.max(np.abs(height[b.vertices])) > tol
                    or np.max(np.abs(height[a.vertices] - depth)) > tol):
                continue
            within = ((height >= -tol) & (height <= depth + tol))[mesh.tris].all(axis=1)
            wall = within & (np.abs(mesh.normals @ a.normal) < 0.6)
            sides = np.r_[a.side, b.side]
            if not wall[sides].all():
                continue
            labels = components(len(wall), pairs[wall[pairs].all(axis=1)])
            if np.ptp(labels[sides]) != 0:
                continue
            region = labels == labels[sides[0]]
            if np.count_nonzero(region[pairs[:, 0]] != region[pairs[:, 1]]) != len(sides):
                continue
            points = mesh.verts[np.unique(mesh.tris[region])]
            if _follows_rim(points, a) and _follows_rim(points, b):
                passages.append(Passage(a, b, np.flatnonzero(region)))
    return rims, passages


def _probe_frame(mesh, passage):
    """Sample points in the projected hulls of both rims in a local frame."""
    a, b = passage.a, passage.b
    edges = np.diff(mesh.verts[np.r_[a.vertices, a.vertices[0]]], axis=0)
    longest = edges[np.linalg.norm(edges, axis=1).argmax()]
    v = np.cross(a.normal, longest)
    v /= np.linalg.norm(v)
    frame = np.column_stack((np.cross(v, a.normal), v, a.normal))
    ring = (mesh.verts[b.vertices] - b.center) @ frame[:, :2]
    # A Fibonacci lattice avoids sampling entire grid lines along a voxel boundary.
    i = np.arange(1597)
    uv = np.column_stack((i + 0.5, (987 * i) % 1597 + 0.5)) / 1597
    xy = ring.min(axis=0) + uv * np.ptp(ring, axis=0)
    for rim in (a, b):
        for plane in rim.planes:
            nx, ny = plane[:3] @ frame[:, :2]
            offset = plane[3] + plane[:3] @ (b.center - rim.center)
            xy = xy[nx * xy[:, 0] + ny * xy[:, 1] + offset < 0]
    return frame, xy


def _clear_paths(triangles, xy, low, high):
    """Check axial segments using the first oriented surface hit above low."""
    x, y = xy.T
    lo, hi = triangles.min(axis=1), triangles.max(axis=1)
    use = ((hi[:, 2] >= low) & (lo[:, 0] <= x.max()) & (hi[:, 0] >= x.min())
           & (lo[:, 1] <= y.max()) & (hi[:, 1] >= y.min()))
    nearest = np.full(len(x), np.inf)
    exiting = np.zeros(len(x), bool)
    for tri in triangles[use]:
        a = tri[0]
        u, v = tri[1:] - a
        det = u[0] * v[1] - u[1] * v[0]
        if abs(det) <= 1e-12 * np.linalg.norm(u) * np.linalg.norm(v):
            continue
        dx, dy = x - a[0], y - a[1]
        s = (dx * v[1] - dy * v[0]) / det
        t = (dy * u[0] - dx * u[1]) / det
        z = a[2] + s * u[2] + t * v[2]
        hit = (s >= 0) & (t >= 0) & (s + t <= 1) & (z >= low) & (z < nearest)
        nearest[hit] = z[hit]
        exiting[hit] = det > 0
    # An outward-facing first hit means that the segment starts in solid material.
    return (nearest > high) & ~exiting


def compare_paths(mesh, passage, output, pitch):
    """Count clear axial segments before and after voxelization, in metres."""
    frame, xy = _probe_frame(mesh, passage)
    if not len(xy):
        return 0, 0
    low, high = -pitch, passage.depth + pitch
    before = (mesh.verts - passage.b.center) @ frame
    clear = _clear_paths(before[mesh.tris], xy, low, high)
    if not clear.any():
        return 0, 0
    after = (output - passage.b.center) @ frame
    kept = _clear_paths(after, xy[clear], low, high)
    return int(kept.sum()), int(clear.sum())


def report(mesh, output=None, pitch=None):
    """Print candidate dimensions in input units without modifying the mesh."""
    rims, passages = locate(mesh)
    scale = mesh.info["scale_to_m"]
    print(f"  openings : inner rims {len(rims)}, straight passage candidates {len(passages)}")
    if not passages:
        print("  No straight passage detected. A cavity may still be open.")
        return
    for i, p in enumerate(passages, 1):
        center = (p.a.center + p.b.center) / (2 * scale)
        center[np.abs(center) < 1e-10 * p.width / scale] = 0
        xyz = ", ".join(f"{x:.6g}" for x in center)
        print(f"  passage {i}: centre ({xyz}), minimum rim width {p.width / scale:.6g}, "
              f"depth {p.depth / scale:.6g} (input units)")
        if output is None:
            continue
        kept, total = compare_paths(mesh, p, output, pitch)
        if not total:
            print("  [WARN] No clear axial samples in the input. Check the section manually.")
        else:
            print(f"  axial paths retained after voxelization: {kept}/{total} "
                  f"({100 * kept / total:.1f}%)")
            if not kept:
                print("  [WARN] No sampled axial path remains. Check the opening at a finer pitch.")
            elif kept < total:
                print("  [WARN] Some axial paths are blocked. Check the section at a finer pitch.")
