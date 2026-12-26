"""Triangular boundary elements from closed STEP solids."""
from __future__ import annotations

from pathlib import Path
from threading import Lock

import numpy as np

from ._inputs import TriangleLimitError, positive_count
from .stl_io import Mesh, _check_disjoint, mesh_from_arrays


_session = Lock()


def _near_pairs(bounds, tol):
    """Yield solid pairs whose bounding boxes overlap within the CAD tolerance."""
    lo, hi = bounds[:, :3], bounds[:, 3:]
    for i in range(1, len(lo)):
        near = (lo[:i] <= hi[i] + tol) & (hi[:i] >= lo[i] - tol)
        for j in np.flatnonzero(near.all(axis=1)):
            yield j, i


def _check_solids(model, solids, bounds, tol):
    """Check distances between solid volumes, including complete containment."""
    for i, j in _near_pairs(bounds, tol):
        label = f"STEP solids {solids[i][1]} and {solids[j][1]}"
        try:
            gap = model.occ.getDistance(*solids[i], *solids[j])[0]
        except Exception:
            raise ValueError(f"could not measure the gap between {label}") from None
        if not np.isfinite(gap) or gap < 0:
            raise ValueError(f"could not measure the gap between {label}")
        if gap <= tol:
            raise ValueError(f"{label} touch or overlap. Fuse the parts in CAD or leave "
                             "a gap between them.")


def _check_gaps(model, solids, bounds, tol, vertices, used):
    """Check that triangles approximating curved faces still leave the CAD gaps open."""
    indices = {}

    def surface(i):
        if i not in indices:
            faces = model.getBoundary([solids[i]], oriented=False)
            tags = [model.mesh.getElementsByType(2, face)[1] for _, face in faces]
            indices[i] = np.searchsorted(used, np.concatenate(tags)).reshape(-1, 3)
        return vertices[indices[i]]

    for i, j in _near_pairs(bounds, tol):
        a, b = surface(i), surface(j)
        try:
            _check_disjoint(a, b, tol)
        except ValueError as exc:
            raise ValueError(f"triangles of STEP solids {solids[i][1]} and {solids[j][1]} "
                             "touch or cross. Reduce target_edge to resolve the gap.") from exc


def _circles(model):
    """Return tags of single closed circles, excluding partial arcs."""
    return [tag for dim, tag in model.getEntities(1)
            if model.getType(dim, tag) == "Circle"
            and not model.getBoundary([(dim, tag)], oriented=False)]


def _refine_circles(mesh, circles, segments):
    """Preserve any denser edge discretization requested by the global mesh settings."""
    mesh.generate(1)
    coarse = [tag for tag in circles if len(mesh.getElementsByType(1, tag)[0]) < segments]
    if coarse:
        mesh.clear()
        for tag in coarse:
            # Gmsh counts both ends, including the repeated vertex of a closed edge.
            mesh.setTransfiniteCurve(tag, segments + 1)


def _surface(gmsh, path, size, limit, segments):
    """Generate first-order triangles in millimetres and map node tags to vertex indices."""
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
    model = gmsh.model
    try:
        model.occ.importShapes(str(path.resolve()), format="step")
        model.occ.synchronize()
    except Exception:
        raise ValueError("Gmsh could not read the STEP geometry") from None

    solids = model.getEntities(3)
    if not solids:
        raise ValueError("expected at least one closed STEP solid")
    if len(solids) > 1:
        bounds = np.asarray([model.occ.getBoundingBox(*solid) for solid in solids])
        if not np.isfinite(bounds).all() or (bounds[:, :3] > bounds[:, 3:]).any():
            raise ValueError("invalid STEP solid bounds")
        tol = max(gmsh.option.getNumber("Geometry.Tolerance"),
                  64 * np.finfo(float).eps * np.abs(bounds).max())
        _check_solids(model, solids, bounds, tol)
    faces = model.getBoundary(solids, oriented=False)
    if not faces or set(faces) != set(model.getEntities(2)):
        raise ValueError("all STEP surfaces must belong to closed solids")
    circles = _circles(model) if segments is not None else []
    if limit is not None:
        if circles and 2 * len(circles) * segments > 3 * limit:
            raise TriangleLimitError(f"circle segments alone exceed max_triangles={limit}")
        area = sum(model.occ.getMass(dim, tag) for dim, tag in faces)
        estimate = 4 * area / np.sqrt(3) / size / size
        if estimate > limit:
            raise TriangleLimitError(
                f"estimated {estimate:.0f} triangles exceed max_triangles={limit}. "
                "Increase target_edge or max_triangles.")

    for key, value in (("MeshSizeMax", size), ("MeshSizeMin", 0.4 * size),
                       ("MeshSizeFromCurvature", 18), ("MeshSizeExtendFromBoundary", 0),
                       ("Algorithm", 6), ("MaxNumThreads2D", 1)):
        gmsh.option.setNumber("Mesh." + key, value)
    try:
        if circles:
            _refine_circles(model.mesh, circles, segments)
        model.mesh.generate(2)
    except Exception:
        raise ValueError("Gmsh could not triangulate the STEP surface") from None
    if any(len(model.mesh.getElementsByType(1, tag)[0]) < segments for tag in circles):
        raise ValueError("the STEP mesh does not meet min_circle_segments")
    types, elements, nodes = model.mesh.getElements(2)
    if list(types) != [2]:  # Gmsh element type 2 is a three-node triangle.
        raise ValueError("the STEP surface must consist of linear triangles")
    count = len(elements[0])
    if limit is not None and count > limit:
        raise TriangleLimitError(
            f"generated {count} triangles exceed max_triangles={limit}. "
            "Increase target_edge or max_triangles.")

    tags, xyz, _ = model.mesh.getNodes(returnParametricCoord=False)
    used, indices = np.unique(nodes[0], return_inverse=True)
    order = np.argsort(tags)
    rows = order[np.searchsorted(tags[order], used)]
    vertices = xyz.reshape(-1, 3)[rows]
    if len(solids) > 1:
        _check_gaps(model, solids, bounds, tol, vertices, used)
    return vertices, indices.reshape(-1, 3), len(solids), len(circles)


def mesh_from_step(path, *, target_edge, units="mm", max_triangles=None, verbose=False,
                   recenter="none", exterior_only=False, min_circle_segments=None) -> Mesh:
    """Triangulate one or more closed STEP solids with Gmsh.

    Parameters
    ----------
    path : str or Path
        STEP file containing mutually disjoint solids. The file gives the geometry unit.
    target_edge : float
        Target edge length in `units`. Individual edges can be longer.
    units : {"mm", "cm", "m"}
        Length unit of `target_edge` and of microphone coordinates supplied in the same units.
    max_triangles : int, optional
        Reject both an initial estimate above this limit and a final mesh above it.
        The estimate assumes equilateral triangles of side `target_edge`.
    verbose : bool
        Print the triangle count and edge lengths.
    recenter : {"none", "bbox", "centroid"}
        Keep the CAD origin or move it to the bounding box centre or the surface centroid.
    exterior_only : bool
        Remove enclosed shells before recentering.
    min_circle_segments : int, optional
        Minimum number of segments around each complete circle represented by one CAD
        edge. The minimum is three. Partial arcs keep their original sizing.

    Returns
    -------
    Mesh
        Surface in metres. The number of input solids is in `mesh.info["n_solids"]`.
        The maximum edge length and origin shift in metres
        are stored in `mesh.info["edge_max_m"]` and `mesh.info["origin_shift"]`.
    """
    if recenter not in ("none", "bbox", "centroid"):
        raise ValueError("recenter must be 'none', 'bbox' or 'centroid'")
    if units not in ("mm", "cm", "m"):
        raise ValueError("units must be 'mm', 'cm' or 'm'")
    scale = {"mm": 0.001, "cm": 0.01, "m": 1.0}[units]
    edge = np.asarray(target_edge)
    if edge.ndim or edge.dtype.kind not in "iuf" or not np.isfinite(edge) or edge <= 0:
        raise ValueError("target_edge must be positive and finite")
    if max_triangles is not None:
        max_triangles = positive_count(max_triangles, "max_triangles")
    if min_circle_segments is not None:
        min_circle_segments = positive_count(min_circle_segments, "min_circle_segments")
        if not 3 <= min_circle_segments < np.iinfo(np.int32).max:
            raise ValueError("min_circle_segments must be at least 3 and fit the Gmsh node count")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("STEP file not found")
    try:
        import gmsh
    except (ImportError, OSError):
        raise ImportError("STEP meshing requires Gmsh. Install stl2bem[step].") from None

    with _session:
        if gmsh.isInitialized():
            raise RuntimeError("Finish the active Gmsh session before calling mesh_from_step.")
        gmsh.initialize([], readConfigFiles=False, interruptible=False)
        try:
            vertices, triangles, n_solids, n_circles = _surface(
                gmsh, path, float(edge) * scale * 1000, max_triangles, min_circle_segments)
        finally:
            gmsh.finalize()

    mesh = mesh_from_arrays(vertices * 0.001, triangles, source=path.name,
                            recenter=recenter, exterior_only=exterior_only)
    info = mesh.info
    if info["open_edges"] or not info["winding_consistent"]:
        raise ValueError("the STEP mesh must be closed with consistent triangle orientations")
    info.update(units=units, scale_to_m=scale, target_edge_m=float(edge) * scale, n_solids=n_solids)
    if min_circle_segments is not None:
        info.update(min_circle_segments=min_circle_segments, n_circles=n_circles)
    if verbose:
        print(f"{len(mesh.tris)} triangles, target edge {edge:g} {units}, "
              f"longest edge {info['edge_max_m'] / scale:.4g} {units}")
        if min_circle_segments is not None:
            print(f"Closed CAD circles: {n_circles}, at least {min_circle_segments} segments each")
    return mesh
