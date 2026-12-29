"""Extract the cavity and port sections and the exterior faces of a prismatic housing."""

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree

from ._inputs import ReceiverError, coordinates
from ._passages import components, edge_pairs


def _wall(mesh, faces, low, high, sign, tol):
    """Return the convex xy section of a vertical wall between two z levels [m]."""
    xyz = mesh.verts[mesh.tris[faces]]
    if xyz[:, :, 2].min() != low or xyz[:, :, 2].max() != high:
        raise ValueError("the outer wall, cavity and port must span their full heights")
    xy = xyz[:, :, :2]
    try:
        hull = ConvexHull(np.unique(xy.reshape(-1, 2), axis=0))
    except QhullError as exc:
        raise ValueError("each wall must enclose a polygon of positive area") from exc

    # Solid normals point into the cavity and port. Hull normals point out of each polygon.
    normals = sign * mesh.normals[faces, :2]
    _, side = cKDTree(hull.equations[:, :2]).query(normals)
    lines = hull.equations[side]
    distance = np.einsum("ijk,ik->ij", xy, lines[:, :2]) + lines[:, 2, None]
    if np.any(abs(distance) > tol) or np.any(abs(mesh.normals[faces, 2]) > 1e-8):
        raise ValueError("each wall must be vertical with a constant convex section")
    if not np.isclose(mesh.areas[faces].sum(), hull.area * (high - low), rtol=1e-12, atol=0):
        raise ValueError("each wall must cover its full perimeter exactly once")
    return hull


def _offset(xy, hull):
    """Return the largest signed distance to a polygon's supporting lines, positive outside."""
    distance = np.full(len(xy), -np.inf)
    for a, b, c in hull.equations:
        np.maximum(distance, a * xy[:, 0] + b * xy[:, 1] + c, out=distance)
    return distance


def _microphones(mesh, points, top, outer, port, tol):
    """Check top face membership in mesh coordinates and at binary STL precision."""
    def on_face(xy):
        return (_offset(xy, outer) < -tol) & (_offset(xy, port) > tol)

    valid = on_face(points[:, :2])
    if mesh.info.get("binary_stl"):
        scale, shift = mesh.info["scale_to_m"], mesh.info["origin_shift"]
        from .panels import _stl_edges
        native = (points + shift) / scale
        with np.errstate(over="ignore"):
            stl = native.astype(np.float32)
            rounded = stl.astype(float) * scale - shift
        valid &= np.isfinite(rounded).all(axis=1)
        valid[valid] &= on_face(rounded[valid, :2])
        top_stl = np.float32((top + shift[2]) / scale)
        valid &= stl[:, 2] == top_stl
        # Rounding the two ends of an oblique edge can move it past the microphone.
        for hull in (outer, port):
            corners = (hull.points[hull.vertices] + shift[:2]) / scale
            for i in np.flatnonzero(valid):
                if _stl_edges(native[i, :2], corners).any():
                    valid[i] = False
    else:
        height = abs(mesh.info["origin_shift"][2])
        valid &= abs(points[:, 2] - top) <= max(tol, 2 * np.spacing(height))
    if not valid.all():
        raise ReceiverError(np.flatnonzero(~valid)[0],
                            "must lie on the top face away from the port and outer rim")


def sections(mesh, points):
    """Find two prismatic air regions and check the microphone positions.

    Parameters
    ----------
    mesh : Mesh
        Closed housing with a single port parallel to the z axis.
    points : array_like, shape (P, 3)
        Microphone coordinates in the mesh frame [m].

    Returns
    -------
    levels : ndarray, shape (4,)
        Heights of the base, cavity floor, cavity ceiling and top face [m].
    cavity, port : ndarray
        Counterclockwise xy vertices [m] of each convex section, one row per corner.
    exterior : ndarray of bool, shape (N,)
        Mask of the base, outer wall and top face in mesh triangle order.
    """
    points = coordinates(points, "microphones")
    if mesh.info["shell_count"] != 1 or mesh.info["removed_shells"]:
        raise ValueError("expected one closed housing without separate parts or sealed cavities")
    _, pairs = edge_pairs(mesh)
    z = mesh.verts[mesh.tris, 2]
    flat = np.ptp(z, axis=1) == 0
    levels = np.unique(z[flat, 0])
    if len(levels) != 4:
        raise ValueError("expected four horizontal faces at distinct heights")
    base, floor, ceiling, top = levels
    caps = [flat & (z[:, 0] == h) for h in levels]
    for mask, direction in zip(caps, (-1, 1, -1, 1)):
        if np.any(direction * mesh.normals[mask, 2] <= 0):
            raise ValueError("horizontal faces must bound one cavity with a port on top")

    labels = components(len(z), pairs[~flat[pairs].any(axis=1)])
    sides = np.unique(labels[~flat])
    if len(sides) != 3:
        raise ValueError("expected one outer wall, one cavity and one port")
    walls = sorted((labels == i for i in sides), key=lambda mask: z[mask].min())
    tol = 128 * np.finfo(float).eps * (mesh.info["bbox_max"] - mesh.info["bbox_min"]).max()
    outer = _wall(mesh, walls[0], base, top, 1, tol)
    cavity = _wall(mesh, walls[1], floor, ceiling, -1, tol)
    port = _wall(mesh, walls[2], ceiling, top, -1, tol)
    body = cavity.points[cavity.vertices]
    opening = port.points[port.vertices]
    if np.any(_offset(body, outer) >= -tol):
        raise ValueError("the cavity must lie strictly inside the outer wall")
    if np.any(_offset(opening, cavity) >= -tol):
        raise ValueError("the port must lie strictly inside the cavity section")

    areas = [mesh.areas[mask].sum() for mask in caps]
    expected = [outer.volume, cavity.volume, cavity.volume - port.volume,
                outer.volume - port.volume]
    if not np.allclose(areas, expected, rtol=1e-12, atol=0):
        raise ValueError("horizontal faces must cover each section except for the port")

    _microphones(mesh, points, top, outer, port, tol)
    return levels, body, opening, walls[0] | caps[0] | caps[3]
