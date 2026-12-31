"""Refine a rigid surface until microphone pressures agree across successive meshes."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._inputs import TriangleLimitError, coordinates, frequencies, positive_count, surface_vertices
from .analysis import Table
from .bem_core import direction_grid
from .comparison import compare_tables
from .simulation import _solve_mesh, model_mesh


@dataclass(frozen=True)
class RefinementResult:
    """Mesh checks and the last stable pressure table for one frequency.

    Attributes
    ----------
    frequency_hz : float
        Frequency under test.
    status : str
        ``stable``, ``needs_refinement``, ``too_few_meshes``, ``reference_mismatch``
        or ``triangle_limit``.
    edges : tuple of float
        Edge lengths solved, in the specified units.
    triangles : tuple of int
        Number of triangles at each solved edge length.
    checks : tuple of dict
        Differences on the last three meshes for each microphone and elevation.
        Empty if fewer than three distinct mesh sizes were solved.
    table : Table or None
        Response on the finest tested mesh if stable, otherwise None.
    """

    frequency_hz: float
    status: str
    edges: tuple
    triangles: tuple
    checks: tuple
    table: Table | None


def _checks(tables, limits, shift, reference):
    """Compare the last three levels and allow for another change of the last size."""
    coarse, middle, fine = tables
    rows = compare_tables(coarse, middle, second_reference=fine, max_shift=shift)
    keys = ("relative_pct", "level_db_max", "phase_deg_max")
    if reference is not None:
        others = compare_tables(fine, reference, frequency=fine.freqs[0], max_shift=shift)
    for first in rows:
        second, last = next(rows), next(rows)
        pairs = ["coarse_middle", "coarse_fine", "middle_fine"]
        group = [first, second, last]
        if reference is not None:
            group.append(next(others))
            pairs.append("reference")
        values = np.array([[row[key] for key in keys] for row in group])
        margin = values[1] + values[2]
        drift = values[2, 0] / 100
        margin[0] = margin[0] / (1 - drift) if drift < 1 else np.inf
        margin[2] = min(margin[2], 180.)
        result = dict(microphone=first["microphone"], elevation_deg=first["elevation_deg"])
        if any(r["nulls"] for r in group) or not np.isfinite(values).all():
            yield dict(**result, status="undefined")
            continue
        pairs.append("margin")
        for pair, diff in zip(pairs, (*values, margin)):
            result[pair] = dict(zip(keys, diff))
        failures = [pair + "." + key for pair in pairs
                    for key, limit in zip(keys, limits) if result[pair][key] > limit]
        yield dict(**result, status=" ".join(failures) or "within")


def _settings(edge_lengths, limits, max_shift, radius, refine_at, step):
    edges = np.asarray(edge_lengths)
    if (edges.ndim != 1 or len(edges) < 3 or edges.dtype.kind not in "iuf"
            or not np.isfinite(edges).all() or (edges <= 0).any()
            or (edges[1:] >= edges[:-1]).any()):
        raise ValueError("supply at least three decreasing positive edge lengths")
    limits = np.asarray(limits)
    if (limits.shape != (3,) or limits.dtype.kind not in "iuf"
            or not np.isfinite(limits).all() or (limits < 0).any()):
        raise ValueError("limits must contain three finite nonnegative values")
    for value, name in ((max_shift, "max_shift"), (radius, "radius")):
        a = np.asarray(value)
        if a.ndim or a.dtype.kind not in "iuf" or not np.isfinite(a) or a < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if refine_at is None and radius:
        raise ValueError("radius requires refine_at")
    if refine_at is not None and step:
        raise ValueError("refine_at requires an STL file")
    return edges.astype(float), limits


def _meshes(model, edges, step, refine_at, radius, options):
    if step:
        origin = None
        for edge in edges:
            mesh = model_mesh(model, target_edge=edge, **options)
            if origin is None:
                origin = mesh.info["origin_shift"].copy()
            else:
                delta = mesh.info["origin_shift"] - origin
                mesh.verts += delta
                mesh.centroids += delta
                used = surface_vertices(mesh.verts, mesh.tris)
                mesh.info.update(origin_shift=origin.copy(), bbox_min=used.min(0),
                                 bbox_max=used.max(0))
            yield edge, mesh
        return
    from .prep import refine_mesh

    base = model_mesh(model, target_edge=None, **options)
    scale = base.info["scale_to_m"]
    local = {}
    if refine_at is not None:
        points = coordinates(np.atleast_2d(refine_at), "refine_at")
        local = dict(centers=points * scale - base.info["origin_shift"], radius=radius * scale)
    for edge in edges:
        bound = edges[0] if local else edge
        if local:
            local["local_edge"] = edge * scale
        mesh = refine_mesh(base, max_edge=bound * scale, max_triangles=options["max_triangles"],
                           **local)
        mesh.info.update(n_input_triangles=len(base.tris), edge_limit_m=bound * scale)
        yield edge, mesh


def refine_frequencies(model, mics, *, units, freqs, azimuths, edge_lengths, limits,
                       elevations=0, max_triangles=None, refine_at=None, radius=0.,
                       reference=None,
                       receivers="surface", max_receiver_dist=0.05, max_shift=1e-6,
                       recenter="bbox", exterior_only=False, fuse_touching=False,
                       c=343., backend="auto",
                       precision="double", solver="direct", tol=1e-5, maxiter=None,
                       chief_band=False, integration="auto", dyn_quad=1, reuse_adjoint=False):
    """Refine a rigid STL or STEP model separately for each plane-wave frequency.

    Parameters
    ----------
    model : str or Path
        Closed STL surface or STEP file.
    mics : str, Path or array_like of shape (R, 3)
        Microphone file or coordinates in the CAD frame.
    units : {"mm", "cm", "m"}
        Units of STL vertices, microphone coordinates, edge lengths, centres and radius.
    freqs : float or array_like
        Frequencies in Hz, in increasing order.
    azimuths, elevations : float or array_like
        Source angles in degrees, as in `simulate`.
    edge_lengths : array_like
        At least three decreasing STL edge limits or STEP target lengths.
    limits : tuple of three floats
        Relative complex pressure difference (%) and maximum absolute level (dB)
        and phase (degrees) differences at every microphone and elevation.
    max_triangles : int, optional
        Stop before a mesh exceeds this limit. STEP also checks an area estimate.
    refine_at : array_like of shape (P, 3), optional
        Local STL refinement centres in CAD coordinates. The first edge limit
        applies away from these regions.
    radius : float
        Radius around each local centre.
    reference : Table, optional
        Independent responses at the requested frequencies and directions. The finest
        mesh must also agree with this table. Use the same pressure convention.
    receivers : {"surface", "field"}
        Project onto the surface or evaluate in air.
    max_receiver_dist, max_shift : float
        Maximum projection distance and permitted shift between meshes, in metres.
    recenter : {"bbox", "none"}
        Phase origin at the first bounding box centre or the CAD origin.
    exterior_only : bool
        Remove enclosed shells.
    fuse_touching : bool
        Join STEP solids that share a face at each mesh resolution.
    c : float
        Sound speed in metres per second.
    backend, precision, solver, tol, maxiter, chief_band, integration, dyn_quad
        Solver settings as in `simulate`.
    reuse_adjoint : bool, optional
        Reuse receiver solutions within each mesh. Each refinement starts
        with an independent solve.

    Returns
    -------
    list of RefinementResult
        One decision per frequency in input order. All three pairwise comparisons
        and the margin test in `docs/method.md` must pass. Mesh agreement alone
        does not bound the error against an exact solution.
    """
    step = Path(model).suffix.lower() in (".step", ".stp")
    edges, limits = _settings(edge_lengths, limits, max_shift, radius, refine_at, step)
    hz = frequencies(np.atleast_1d(freqs), c)
    if np.any(np.diff(hz) <= 0):
        raise ValueError("freqs must be in increasing order without duplicates")
    if recenter not in ("none", "bbox") or receivers not in ("surface", "field"):
        raise ValueError("use a fixed origin (bbox or none) and surface or field receivers")
    if max_triangles is not None:
        max_triangles = positive_count(max_triangles, "max_triangles")
    options = dict(units=units, recenter=recenter, exterior_only=exterior_only, c=c,
                   f_max=hz.max(), min_circle_segments=None, max_triangles=max_triangles,
                   fuse_touching=fuse_touching)
    grid = direction_grid(azimuths, elevations)
    if reference is not None:
        if not isinstance(reference, Table) or reference._frequency_interpolated:
            raise ValueError("reference must be a Table with directly sampled frequencies")
        if (len(np.unique(reference.freqs)) != len(reference.freqs)
                or not np.isin(hz, reference.freqs).all()):
            raise ValueError("reference must cover each requested frequency exactly once")
    pending = {f: [] for f in hz}
    results = {}
    sizes, counts = [], []
    levels = _meshes(model, edges, step, refine_at, radius, options)
    while pending:
        try:
            edge, mesh = next(levels)
        except StopIteration:
            status = "needs_refinement" if len(counts) >= 3 else "too_few_meshes"
            break
        except TriangleLimitError:
            status = "triangle_limit"
            break
        if counts and len(mesh.tris) <= counts[-1]:
            continue
        sizes.append(float(edge))
        counts.append(len(mesh.tris))
        table = _solve_mesh(mesh, model, mics, None, receivers, max_receiver_dist,
                            np.array(list(pending)), grid, np.size(azimuths), np.size(elevations),
                            recenter, None, c=c, backend=backend, precision=precision,
                            solver=solver, tol=tol, maxiter=maxiter, chief_band=chief_band,
                            integration=integration, dyn_quad=dyn_quad, reuse_adjoint=reuse_adjoint)
        for i, f in enumerate(table.freqs):
            history = pending[f]
            history.append(table.select(freqs=i))
            if len(history) < 3:
                continue
            checks = tuple(_checks(history, limits, max_shift, reference))
            passed = bool(checks) and all(row["status"] == "within" for row in checks)
            results[f] = RefinementResult(f, "stable" if passed else "needs_refinement",
                                          tuple(sizes), tuple(counts), checks,
                                          history[-1] if passed else None)
            if passed:
                del pending[f]
            else:
                history.pop(0)
    for f in pending:
        checks = results[f].checks if f in results else ()
        reason = status
        if status == "needs_refinement" and checks:
            failures = {key for row in checks for key in row["status"].split() if key != "within"}
            if failures and all(key.startswith("reference.") for key in failures):
                reason = "reference_mismatch"
        results[f] = RefinementResult(f, reason, tuple(sizes), tuple(counts), checks, None)
    return [results[f] for f in hz]
