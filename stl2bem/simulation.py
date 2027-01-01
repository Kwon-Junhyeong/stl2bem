"""Microphone transfer functions from an STL or STEP model and CAD coordinates."""
from __future__ import annotations

from contextlib import contextmanager
from io import BytesIO
import os
from pathlib import Path
from typing import NamedTuple
import warnings

import numpy as np

from ._field import check_field_points, warn_resolution
from ._inputs import (ReceiverError, TriangleLimitError, check_source_distance, coordinates,
                      frequencies, positive_count, unmasked)
from ._metadata import file_label
from ._table_io import new_output
from .analysis import Table, load_table
from .bem_core import _SolveBudget, direction_grid, solve_table
from .panels import (_locate_inputs, _surface_receivers, load_mic_positions, map_to_elements,
                     receiver_projections)
from .step import mesh_from_step
from .stl_io import build_mesh, print_report


_UNIT_SCALE = {"m": 1.0, "cm": 0.01, "mm": 0.001}


def microphone_positions(mesh, mics, units):
    """Return positions in metres and retain the input rows and units for diagnostics."""
    scale = mesh.info["scale_to_m"]
    if units is None:
        units = mesh.info["units"]
        if units not in ("mm", "cm", "m"):
            units = f"(1 unit = {scale} m)"
    else:
        if units not in ("mm", "cm", "m"):
            raise ValueError("mic_units must be 'mm', 'cm' or 'm'")
        scale = _UNIT_SCALE[units]
    from_file = isinstance(mics, (str, os.PathLike))
    if from_file:
        rows = load_mic_positions(mics)
    else:
        rows = np.atleast_2d(unmasked(mics, "mics"))
    points = coordinates(rows, "mics") * scale - mesh.info["origin_shift"]
    if not np.isfinite(points).all():
        prefix = f"{file_label(mics)}: " if from_file else ""
        raise ValueError(f"{prefix}microphone coordinates must be finite")
    return points, (rows, units)


def _microphone_label(inputs, index):
    rows, units = inputs
    xyz = ", ".join(str(x).removesuffix(".0") for x in rows[index])
    return f"microphone {index + 1} at CAD coordinates ({xyz}) {units}"


@contextmanager
def microphone_errors(inputs, *, cli=False):
    """Identify the original microphone row when input coordinates are available."""
    try:
        yield
    except ReceiverError as exc:
        if inputs is None:
            raise
        reason = exc.reason
        if exc.distance_mode == "snap":
            option = "--max_receiver_dist" if cli else "max_receiver_dist"
            reason += f" Set {option} in metres to change the limit."
        elif exc.distance_mode == "surface":
            option = "--receivers field" if cli else 'receivers="field"'
            reason += f" For microphones in air, use {option}."
        raise ValueError(f"{_microphone_label(inputs, exc.index)} {reason}") from None


def receiver_setup(mesh, points, mode, max_dist, *, offset=1e-9, resolve_seams=True,
                   verbose=False, projections=None):
    """Return evaluation points, solver inputs and placement distances in metres."""
    limit = np.asarray(unmasked(max_dist, "max_receiver_dist"))
    if limit.ndim or limit.dtype.kind not in "iuf" or not np.isfinite(limit) or limit < 0:
        raise ValueError("max_receiver_dist must be finite and nonnegative")
    if mode == "surface":
        positions, weights, distance = _surface_receivers(
            points, mesh, max_dist, offset, verbose, resolve_seams, projections)
        return positions, dict(receivers=positions, receiver_elements=weights), distance
    if mode == "snap":
        indices = map_to_elements(points, mesh, max_dist=max_dist, verbose=verbose)
        positions = mesh.centroids[indices]
        return positions, dict(panel_indices=indices), np.linalg.norm(positions - points, axis=1)
    if mode == "field":
        return points, dict(receivers=points), np.zeros(len(points))
    raise ValueError("receivers must be 'surface', 'field' or 'snap'")


def _point_grid(distance, grid):
    if distance is None:
        return None
    d = np.asarray(unmasked(distance, "source_distance"))
    if d.ndim or d.dtype.kind not in "iuf" or not np.isfinite(d) or d <= 0:
        raise ValueError("source_distance must be positive and finite")
    return float(d) * grid


def _source_mesh(mesh, sources, ratio, max_triangles, verbose, field_mics):
    if ratio is None:
        return mesh
    if sources is None:
        raise ValueError("source_edge_ratio requires source_distance")
    from .prep import refine_mesh

    if field_mics is not None:
        points, inputs = microphone_positions(mesh, *field_mics)
        with microphone_errors(inputs):
            check_field_points(points, mesh.verts, mesh.tris, use_gpu=False)
        check_source_distance(sources, points)
        sources = np.vstack((sources, points))
    result = refine_mesh(mesh, sources=sources, source_edge_ratio=ratio,
                         max_triangles=max_triangles)
    if verbose:
        print(f"  point sources: {len(mesh.tris)} to {len(result.tris)} triangles, "
              f"edge to distance ratio at most {ratio:g}")
    return result


def model_mesh(path, *, units, recenter, exterior_only, target_edge, c, f_max,
               scale=None, allow_open=False, min_circle_segments=None, max_edge=None,
               max_triangles=None, verbose=False, sources=None, source_edge_ratio=None,
               field_mics=None, fuse_touching=False):
    """Apply the same unit and origin settings to STL and STEP input."""
    if units not in ("mm", "cm", "m", "auto"):
        raise ValueError("units must be 'mm', 'cm' or 'm'")
    if recenter not in ("none", "bbox", "centroid"):
        raise ValueError("recenter must be 'none', 'bbox' or 'centroid'")
    if max_triangles is not None:
        max_triangles = positive_count(max_triangles, "max_triangles")
    if Path(path).suffix.lower() in (".stp", ".step"):
        if max_edge is not None:
            raise ValueError("max_edge applies only to STL files. Use target_edge for STEP.")
        if target_edge is None:
            raise ValueError("STEP input requires target_edge in the selected length unit")
        if scale is not None or allow_open:
            raise ValueError("--scale and --allow_open_mesh apply only to STL input")
        mesh = mesh_from_step(path, units=units, target_edge=target_edge,
                              recenter=recenter, exterior_only=exterior_only,
                              min_circle_segments=min_circle_segments, max_triangles=max_triangles,
                              fuse_touching=fuse_touching)
        mesh = _source_mesh(mesh, sources, source_edge_ratio, max_triangles, verbose, field_mics)
        if verbose:
            print_report(mesh, c=c, f_max=f_max)
            if fuse_touching:
                print(f"  STEP solids: {mesh.info['n_solids']} before fusion, "
                      f"{mesh.info['n_solids_after_fusion']} after")
            if min_circle_segments is not None:
                print(f"  Closed circular edges: {mesh.info['n_circles']} "
                      f"(minimum {min_circle_segments} segments per circle)")
        return mesh
    if not isinstance(fuse_touching, (bool, np.bool_)) or fuse_touching:
        raise ValueError("fuse_touching applies only to STEP files")
    if min_circle_segments is not None:
        raise ValueError("min_circle_segments applies only to STEP files")
    if target_edge is not None:
        raise ValueError("target_edge applies only to STEP files")
    mesh = build_mesh(path, units=units, recenter=recenter, exterior_only=exterior_only,
                      c=c, f_max=f_max, scale=scale, allow_open=allow_open, verbose=False)
    count = len(mesh.tris)
    if max_triangles is not None and count > max_triangles:
        raise TriangleLimitError(f"{count} STL triangles exceed max_triangles={max_triangles}")
    if max_edge is not None:
        from .prep import refine_mesh

        edge = np.asarray(unmasked(max_edge, "max_edge"))
        if edge.ndim or edge.dtype.kind not in "iuf" or not np.isfinite(edge) or edge <= 0:
            raise ValueError("max_edge must be positive and finite")
        limit = float(edge) * mesh.info["scale_to_m"]
        mesh = refine_mesh(mesh, max_edge=limit, max_triangles=max_triangles)
        mesh.info.update(n_input_triangles=count, edge_limit_m=limit)
        if verbose:
            print(f"  STL      : {count} triangles before subdivision")
    mesh = _source_mesh(mesh, sources, source_edge_ratio, max_triangles, verbose, field_mics)
    if verbose:
        print_report(mesh, c=c, f_max=f_max)
    return mesh


def mesh_metadata(mesh, path, name, recenter, n_az, n_el, source_distance):
    """Record the coordinate frame and source grid without the input directory."""
    label = file_label(path)
    kind = "step" if "target_edge_m" in mesh.info else "stl"
    return dict(body_id=name, mesh_type=kind, description=f"{kind.upper()}: {label}",
                **{kind + "_file": label},
                n_az=n_az, n_el=n_el, recenter=recenter,
                source_distance_m=-1.0 if source_distance is None else source_distance,
                **{k: v.tolist() if isinstance(v, np.ndarray) else v
                   for k, v in mesh.info.items() if k not in ("stl_path", "recenter")})


class MicrophonePlacement(NamedTuple):
    """Input, nearest surface point and evaluation position of one microphone.

    Attributes
    ----------
    requested, projected, evaluated : ndarray, shape (3,)
        Original input, nearest surface point and evaluation point in the CAD
        frame, all in ``units``. The projection is geometric in every mode.
        For surface receivers the evaluation point includes the exterior offset
        and any correction for contact with an edge or vertex.
    units : str
        Microphone coordinate unit.
    position_m : ndarray, shape (3,)
        Evaluation point in metres relative to the phase reference, as in
        ``Table.positions``.
    location : {"inside", "surface", "outside"}
        Location of the input. Sealed cavities count as inside.
    ambiguous : bool
        Distinct surface points are equally close to the input. Triangles
        sharing the same nearest point do not count as a tie.
    distance_m : float
        Distance in metres to the nearest surface point for ``surface``, to the
        assigned centroid for ``snap``, or zero for ``field``.
    """

    requested: np.ndarray
    projected: np.ndarray
    evaluated: np.ndarray
    units: str
    position_m: np.ndarray
    location: str
    ambiguous: bool
    distance_m: float


def inspect_microphones(model, mics, *, units, target_edge=None, min_circle_segments=None,
                        max_edge=None, max_triangles=None, receivers="surface", mic_units=None,
                        max_receiver_dist=0.05, recenter="bbox", exterior_only=False,
                        source_edge_ratio=None, source_distance=None, azimuths=None,
                        elevations=0, rigid_plane_z=None,
                        fuse_touching=False) -> list[MicrophonePlacement]:
    """Check microphone placement for `simulate` without solving for pressure.

    Parameters
    ----------
    model : str or Path
        Closed STL mesh or STEP model of solid parts.
    mics : str, Path or array_like of shape (3,) or (R, 3)
        Microphone file or coordinates in the CAD frame, in channel order.
    units : {"mm", "cm", "m"}
        STL coordinate unit or STEP target edge unit. Also the default for `mics`.
    target_edge : float, optional
        Target edge length in `units`, required for STEP files.
    min_circle_segments : int, optional
        Minimum number of segments on each closed circular STEP edge.
    fuse_touching : bool
        Join STEP solids that share a face before placing the microphones.
    max_edge : float, optional
        Subdivide STL triangles to this edge length limit in `units`.
    max_triangles : int, optional
        Maximum triangle count for the mesh.
    source_edge_ratio, source_distance : float, optional
        Apply the same local subdivision as in `simulate`. Give the distance
        from the origin in metres and the same source directions.
    azimuths, elevations : float or array_like, optional
        Source angles in degrees. Specify azimuths when setting `source_distance`
        or `source_edge_ratio`.
    rigid_plane_z : float, optional
        Verify the clearance above a rigid plane in metres after recentering.
    receivers : {"surface", "field", "snap"}
        Project to the surface, retain a point in exterior air, or use the
        nearest unused triangle centroid in channel order. Surface placement
        warns if distinct inputs project to the same point.
    mic_units : {"mm", "cm", "m"}, optional
        Override the microphone coordinate unit.
    max_receiver_dist : float
        Maximum surface or centroid distance in metres.
    recenter : {"bbox", "centroid", "none"}
        Phase reference at the bounding box centre, surface centroid or CAD origin.
    exterior_only : bool
        Remove enclosed shells before placing microphones.

    Returns
    -------
    list of MicrophonePlacement
        One row per microphone in input order. The CAD coordinates use the
        microphone units. The solver coordinates and distances use metres.

    Raises
    ------
    ValueError
        If a microphone cannot be placed in the requested mode.
    """
    if (source_distance is not None or source_edge_ratio is not None) and azimuths is None:
        raise ValueError("provide azimuths when checking point sources")
    if rigid_plane_z is not None and source_distance is not None:
        raise ValueError("rigid_plane_z requires plane waves")
    grid = direction_grid(0 if azimuths is None else azimuths, elevations)
    sources = _point_grid(source_distance, grid)
    mesh = model_mesh(model, units=units, recenter=recenter, exterior_only=exterior_only,
                      c=343., f_max=0., target_edge=target_edge, fuse_touching=fuse_touching,
                      min_circle_segments=min_circle_segments, max_edge=max_edge,
                      max_triangles=max_triangles, source_edge_ratio=source_edge_ratio,
                      sources=sources,
                      field_mics=(mics, mic_units) if receivers == "field" else None)
    points, inputs = microphone_positions(mesh, mics, mic_units)
    projections = []
    with microphone_errors(inputs):
        positions, _, distances = receiver_setup(mesh, points, receivers, max_receiver_dist,
                                                 projections=projections)
        if receivers == "field":
            check_field_points(points, mesh.verts, mesh.tris, use_gpu=False)
    if rigid_plane_z is not None:
        from ._inputs import surface_vertices
        from ._plane import plane_gap, plane_height

        height = plane_height(rigid_plane_z, surface_vertices(mesh.verts, mesh.tris),
                              grid, positions)
        plane_gap(mesh.verts, mesh.tris, height)
    if sources is not None:
        check_field_points(sources, mesh.verts, mesh.tris, use_gpu=False, name="point source")
        check_source_distance(sources, positions)
        if receivers == "field":
            warn_resolution(positions, mesh.verts, mesh.tris, receiver=True)
    if receivers == "surface":
        projections = _locate_inputs(points, mesh, projections)
    else:
        projections = receiver_projections(points, mesh)
    rows, unit = inputs
    scale = mesh.info["scale_to_m"] if mic_units is None else _UNIT_SCALE[mic_units]
    shift = mesh.info["origin_shift"]
    return [MicrophonePlacement(row.copy(), (q.point + shift) / scale, (x + shift) / scale,
                                unit, x, q.location, q.ambiguous, float(d))
            for row, q, x, d in zip(rows, projections, positions, distances)]


def simulate(model, mics, *, units, freqs, azimuths, elevations=0, out=None, target_edge=None,
             min_circle_segments=None, max_edge=None, max_triangles=None, receivers="surface",
             mic_units=None, max_receiver_dist=0.05,
             recenter="bbox", exterior_only=False, source_distance=None, c=343.,
             impedance=None, rho=None, backend="auto", precision="double",
             solver="direct", tol=1e-5, maxiter=None, time_limit=None, resume=False,
             chief_band=False, integration="auto", dyn_quad=1, max_frequencies=None,
             save_adjoint=False, check_pressure=False,
             reuse_adjoint=False, frequency_workers=1, rigid_plane_z=None,
             source_edge_ratio=None, fuse_touching=False, cpu_band_threads=None,
             budget_mb=256.) -> Table | np.ndarray:
    """Compute microphone transfer functions for selected frequencies and angles.

    Parameters
    ----------
    model : str or Path
        Closed STL mesh or a STEP file containing one or more solids.
    target_edge : float, optional
        Target triangle edge length in the selected units. Required for STEP files.
        The CAD file supplies its own geometry unit.
    min_circle_segments : int, optional
        Minimum number of segments on each closed circular STEP edge. Does not affect
        circles made of separate arcs.
    fuse_touching : bool
        Join STEP solids that share a face. Use only for sealed joints.
        Overlaps and contacts limited to a point or an edge are rejected.
    max_edge : float, optional
        Subdivide a closed STL until all edges meet this length limit in STL units.
    max_triangles : int, optional
        Maximum number of triangles for the STL or STEP mesh.
    mics : str, Path or array_like of shape (R, 3)
        Microphone file or coordinates in the CAD frame, in channel order.
    units : {"mm", "cm", "m"}
        Length unit of STL coordinates or the STEP target edge and, by default, of the microphones.
    freqs : float or array_like
        Frequencies in Hz. Only the requested frequencies are solved.
    azimuths, elevations : float or array_like
        Angles in degrees. Azimuth starts at +x and increases towards +y.
        Elevation is measured from the xy plane, positive towards +z.
        All pairs are evaluated with elevation varying fastest.
    out : str or Path, optional
        Save a new HDF5 file. If an iterative solve fails to converge, the file
        retains completed frequencies for ``resume=True``. By default the table
        stays in memory.
    receivers : {"surface", "field", "snap"}
        Project to the surface, evaluate in air, or use the nearest unused centroid.
        Surface placement warns if distinct inputs project to the same point.
        Moves of at least 0.001 mm trigger a warning for the largest shift.
        Compare table.requested_positions with table.positions in metres,
        or use `inspect_microphones` to check placement in the CAD frame.
    mic_units : {"mm", "cm", "m"}, optional
        Override the length unit of the microphone coordinates.
    max_receiver_dist : float
        Maximum surface or centroid distance in metres.
    recenter : {"bbox", "centroid", "none"}
        Phase reference at the bounding box centre, surface centroid or CAD origin.
    exterior_only : bool
        Omit closed shells inside the body.
    source_distance : float, optional
        Point source distance from the phase reference in metres. The default is a plane wave.
    source_edge_ratio : float, optional
        Subdivide triangles until the longest edge is at most this multiple of
        the distance to the nearest point source or field microphone. Requires
        source_distance. Smaller ratios give finer meshes. Use max_triangles
        to limit the mesh size.
    rigid_plane_z : float, optional
        Height of a rigid reflecting plane in metres after recentering. Leave an
        air gap below the body and all microphones. Requires nonnegative elevations,
        plane waves, a rigid body and the direct solver in double precision.
    c : float
        Speed of sound in m/s.
    impedance : complex or array_like, optional
        Uniform surface impedance in Pa s/m, constant or one value per frequency.
        The default boundary is rigid.
    rho : float, optional
        Air density in kg/m³. Required with impedance.
    backend : {"auto", "numpy", "cupy"}
        Execution backend.
    precision : {"single", "double", "mixed"}
        Mixed precision uses single precision factors for direct refinement or
        single precision GMRES products with double precision residuals. See `solve_table`.
    integration : {"auto", "analytic", "near", "centroid"}
        By default, close opposing panels or a narrow gap above a rigid plane
        trigger near integration.
        Surface receivers cannot use ``"centroid"``.
    dyn_quad : {1, 3, 7}
        Number of quadrature points per triangle for the dynamic term.
    solver : {"direct", "iterative"}
        Linear solver.
    tol : float
        Iterative solver tolerance.
    maxiter : int, optional
        Maximum number of iterations.
    check_pressure : bool
        Compare the forward and adjoint pressures at every microphone. Requires
        ``solver="iterative"`` and ``precision="double"``. A disagreement leaves
        the frequency unfinished in the output file.
    chief_band : bool
        For a closed rigid mesh, raise the CHIEF weight from zero to one between
        half and three quarters of the first bounding box Dirichlet frequency.
    time_limit : float, optional
        Time in seconds including geometry preparation. Requires out. If time
        runs out, the solver finishes the current frequency and raises TimeLimitReached.
    max_frequencies : int, optional
        Limit new frequency solves in this run. Requires out. A plane wave at 0 Hz
        is free. If work remains, the solver raises FrequencyLimitReached.
    save_adjoint : bool, optional
        Store receiver rows in ``out`` for evaluating additional plane waves
        with ``evaluate_directions``.
    reuse_adjoint : bool, optional
        Use earlier receiver solutions to start GMRES or LSQR in an iterative
        sweep with double or mixed precision.
    frequency_workers : int, optional
        Factor up to this many frequencies concurrently on the CPU. Values
        above one require plane waves on a rigid body and a direct
        solver in double precision. Each worker needs a separate matrix.
        Use single-threaded BLAS and omit `time_limit`. Default is one.
    cpu_band_threads : int or None, optional
        Use 1 to 64 threads in the optional C++ extension to assemble boundary
        matrices. Requires a direct CPU solve in double precision, a rigid body
        in free space, plane waves, one frequency worker, analytic or near
        integration with one or three quadrature points and no time limit.
        The default leaves the extension disabled.
    budget_mb : float
        Workspace budget in MiB, as in `solve_table`. With `cpu_band_threads`,
        the cached geometry and matrices use up to this much additional memory.
    resume : bool or "check"
        True continues a sweep saved in out. "check" compares the settings
        with the existing file without solving or changing the file.

    Returns
    -------
    Table
        Complex pressures in p[microphone, direction, frequency], relative to
        the incident pressure at the phase reference. For tables larger than
        available memory, use solve_table and read selected rows with load_table.
    ndarray of str
        With resume="check", one status per frequency, in input order.
        The check uses the saved records. The solver verifies the pressure
        values and any saved receiver rows when you resume.
    """
    budget = _SolveBudget.begin(time_limit)
    if max_frequencies is not None:
        max_frequencies = positive_count(max_frequencies, "max_frequencies")
    if save_adjoint and (out is None or source_distance is not None):
        raise ValueError("save_adjoint requires plane waves and an output path (out)")
    if (resume or budget or max_frequencies is not None) and out is None:
        raise ValueError("time_limit, max_frequencies and resume require an output path (out)")
    freqs = frequencies(np.atleast_1d(unmasked(freqs, "freqs")), c)
    if np.any(np.diff(freqs) <= 0):
        raise ValueError("freqs must be in increasing order without duplicates")
    grid = direction_grid(azimuths, elevations)
    sources = _point_grid(source_distance, grid)
    if not resume and out is not None and Path(out).exists():
        raise FileExistsError(f"{file_label(out)} already exists")
    mesh = model_mesh(model, units=units, recenter=recenter, exterior_only=exterior_only,
                      c=c, f_max=freqs.max(), target_edge=target_edge, fuse_touching=fuse_touching,
                      min_circle_segments=min_circle_segments, max_edge=max_edge,
                      max_triangles=max_triangles, source_edge_ratio=source_edge_ratio,
                      sources=sources,
                      field_mics=(mics, mic_units) if receivers == "field" else None)
    return _solve_mesh(mesh, model, mics, mic_units, receivers, max_receiver_dist,
                       freqs, grid, np.size(azimuths), np.size(elevations), recenter,
                       source_distance, out=out, budget=budget, resume=resume,
                       max_frequencies=max_frequencies, save_adjoint=save_adjoint,
                       check_pressure=check_pressure, reuse_adjoint=reuse_adjoint, c=c,
                       frequency_workers=frequency_workers, rigid_plane_z=rigid_plane_z,
                       cpu_band_threads=cpu_band_threads, budget_mb=budget_mb,
                       backend=backend, precision=precision, solver=solver, tol=tol,
                       maxiter=maxiter, impedance=impedance, rho=rho, chief_band=chief_band,
                       integration=integration, dyn_quad=dyn_quad)


def _solve_mesh(mesh, model, mics, mic_units, receivers, max_receiver_dist, freqs, grid,
                n_az, n_el, recenter, source_distance, *, out=None, budget=None, resume=False,
                max_frequencies=None, save_adjoint=False, **settings):
    """Project the microphones and solve on a prepared mesh."""
    points, inputs = microphone_positions(mesh, mics, mic_units)
    projections = []
    with microphone_errors(inputs):
        _, options, distance = receiver_setup(
            mesh, points, receivers, max_receiver_dist, projections=projections)
    if np.max(distance) >= 1e-6:
        i = int(np.argmax(distance))
        warnings.warn(f'{receivers} placement moved {_microphone_label(inputs, i)} by '
                      f'{distance[i]*1000:.6g} mm. Use receivers="field" for points in air '
                      'or inspect_microphones to review the placement.', stacklevel=3)
    for i, row in enumerate(projections):
        if row.ambiguous:
            warnings.warn(f"Several surface positions are equally close to "
                          f"{_microphone_label(inputs, i)}. Specify the intended surface point "
                          'or use receivers="field" for a point in air.', stacklevel=3)
    meta = mesh_metadata(mesh, model, Path(model).stem, recenter, n_az, n_el, source_distance)
    sources = None if source_distance is None else source_distance * grid

    @microphone_errors(inputs)
    def solve(dest):
        return solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                           freqs, grid if sources is None else None, dest, sources=sources,
                           verbose=False, extra_metadata=meta, time_limit=budget,
                           max_frequencies=max_frequencies, resume=resume,
                           save_adjoint=save_adjoint, overwrite=False, requested_positions=points,
                           **settings, **options)

    if out is not None:
        if resume == "check":
            return solve(out)
        if budget or resume or max_frequencies is not None:
            solve(out)
        else:
            with new_output(out) as path:
                solve(path)
        return load_table(out)
    with BytesIO() as stream:
        solve(stream)
        stream.seek(0)
        return load_table(stream)
