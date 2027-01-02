"""Check the effect of a shape change at fixed points in exterior air."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ._field import warn_resolution
from ._inputs import (ReceiverError, coordinates, directions, distinct_sources, frequencies,
                      unit_directions, workspace_mb)
from ._table_io import mesh_fingerprint
from .analysis import load_table
from .bem_core import solve_table
from .changes import _number, design_changes
from .chief import chief_points
from .variants import _prepare, solve_variants


@dataclass(frozen=True)
class DesignStudy:
    """Files and sampled decisions from a three-level design check.

    Attributes
    ----------
    tables : tuple of pairs of Path
        Before and after at each computed level. The third pair can span
        fewer frequencies and is absent when the budget is zero.
    checked_hz : tuple of float
        Frequencies solved at all three levels.
    counts : dict
        Sample counts per status, including samples with only two levels.
    csv : Path
        One row per receiver, incident direction and frequency.
    report : Path or None
        Self-contained HTML report if requested.
    """

    tables: tuple
    checked_hz: tuple
    counts: dict
    csv: Path
    report: Path | None


def _selection(hz, limit, chosen):
    if chosen is not None:
        if limit is not None:
            raise ValueError("choose either max_checks or check_frequencies")
        selected = frequencies(chosen)
        match = np.isin(hz, selected)
        if np.count_nonzero(match) != len(selected):
            raise ValueError("check_frequencies must be distinct members of freqs")
        return np.flatnonzero(match)
    if limit is None:
        return np.arange(len(hz))
    if (isinstance(limit, (bool, np.bool_)) or not isinstance(limit, (int, np.integer))
            or limit < 0):
        raise ValueError("max_checks must be a nonnegative integer")
    if limit == 1:
        return np.array([len(hz) // 2])
    return np.rint(np.linspace(0, len(hz) - 1, min(int(limit), len(hz)))).astype(int)


def _body(mesh, receivers, pair, side):
    try:
        return _prepare(mesh, receivers, warn=False)
    except ReceiverError as exc:
        design = ("before", "after")[side]
        point = receivers[exc.index]
        raise ValueError(f"Pair {pair} ({design}), microphone {exc.index+1} "
                         f"at {point} m {exc.reason}. Choose a point in air "
                         "outside both designs.") from None


def _models(levels, receivers):
    levels = tuple(tuple(pair) for pair in levels)
    if len(levels) != 3 or any(len(pair) != 2 for pair in levels):
        raise ValueError("supply three pairs of meshes, each in before, after order")
    models = []
    seen = set()
    for pair in levels:
        bodies = []
        for i, mesh in enumerate(pair):
            body = _body(mesh, receivers, len(models) + 1, i)
            bodies.append(body)
            if models and len(body.tris) <= len(models[-1][i].tris):
                raise ValueError("increase the panel count for each design at every level")
            key = mesh_fingerprint(body.verts, body.tris)
            if key in seen:
                raise ValueError("each shape in a design study needs a distinct mesh")
            seen.add(key)
        models.append(tuple(bodies))
    return models


def _overlap(pair):
    def triangles(m):
        xyz = m.verts[m.tris]
        xyz[xyz == 0] = 0.
        return (t.tobytes() for t in xyz)

    first = set(triangles(pair[0]))
    return any(t in first for t in triangles(pair[1]))


def _interior_points(pair, receivers, c, highest):
    # Keep the interior-point rule tied to the full band even for a single check.
    interior = []
    for mesh in pair:
        warn_resolution(receivers, mesh.verts, mesh.tris, receiver=True)
        interior.append(chief_points(mesh, n=20, seed=0, rule="depth", use_gpu=False,
                                     verbose=False, k_max=2 * np.pi * float(highest) / c))
    return interior


def _separate(pair, hz, grid, paths, receivers, c, budget, highest, *, interior=None):
    if interior is None:
        interior = _interior_points(pair, receivers, c, highest)
    for mesh, path, points in zip(pair, paths, interior, strict=True):
        solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                    hz, grid, path, receivers=receivers, c=c,
                    chief_points=points if len(points) else None,
                    use_chief=bool(len(points)), backend="numpy", precision="double",
                    adjoint=True, integration="near", budget_mb=budget, overwrite=False,
                    verbose=False)


def _samples(tables, selected, threshold, floor):
    # Use the same decision and all cross-pair extrema as design_changes.
    base = tables[0]
    for k, freq in enumerate(base[0].freqs):
        options = dict(frequency=freq, threshold_db=threshold, floor=floor)
        two = design_changes(*base, checks=tables[1:2], **options)
        if k in selected:
            all_rows = design_changes(*base, checks=tables[1:], **options)
            for row, initial in zip(all_rows, two, strict=True):
                yield dict(row, checked=True, initial_status=initial["status"])
        else:
            for row in two:
                yield dict(row, checked=False, initial_status=row["status"])


def check_design(levels, freqs, doa_grid, directory, *, receivers, threshold_db,
                 floor=0., max_checks=None, check_frequencies=None, c=343.,
                 budget_mb=128., report=True, cache_dir=None, cache_mb=1024.):
    """Compare a rigid shape change on three pairs of meshes.

    Parameters
    ----------
    levels : sequence of three pairs of Mesh
        Each pair contains the original and the changed body, in that order.
        Use a common frame in metres. Increase panel counts from pair to pair.
        Keep the same physical designs across levels. Panel counts alone
        cannot establish that the meshes approximate the intended shapes.
    freqs : array_like
        Positive frequencies [Hz] in increasing order.
    doa_grid : array_like
        Unit vectors pointing towards plane-wave sources.
    directory : path-like
        New output directory. Read the result only after this call returns.
    receivers : array_like
        Fixed points in air, in metres.
    threshold_db, floor : float
        Level change threshold [dB] and minimum usable magnitude relative
        to incident pressure at the origin, as in design_changes.
    max_checks : int, optional
        Number of frequencies to solve on the third pair. Default all.
        Select evenly spaced indices including both ends, the middle index
        for one, or none for zero. Both earlier pairs always cover the band.
    check_frequencies : array_like, optional
        Explicit subset of freqs for the third level instead of max_checks.
    c : float, optional
        Speed of sound [m/s].
    budget_mb : float, optional
        Assembly workspace [MiB]. Excludes matrices and report data.
    report : bool, optional
        Write an interactive offline report in addition to HDF5 and CSV.
    cache_dir : path-like, optional
        Trusted local directory for common factors from the first two pairs.
        Only pairs with matching panels can use this cache.
    cache_mb : float, optional
        Disk budget for new and existing factors in MiB. See solve_variants.

    Returns
    -------
    DesignStudy
        Files and counts. The checked flag means a third pair was solved.
        Neither a status nor a third solve guarantees convergence.

    Notes
    -----
    Uses the CPU direct solver with near integration, one quadrature point,
    double precision and automatic CHIEF points. The first two levels share
    a factorization where triangles match. The last uses independent solves.
    """
    threshold = _number(threshold_db, "threshold_db")
    floor = _number(floor, "floor")
    hz = frequencies(freqs, c)
    if hz[0] <= 0 or not np.all(np.diff(hz) > 0):
        raise ValueError("provide increasing positive frequencies")
    selection = _selection(hz, max_checks, check_frequencies)
    budget = workspace_mb(budget_mb)
    grid = directions(doa_grid)
    if not distinct_sources(unit_directions(grid)):
        raise ValueError("use distinct incident directions")
    receivers = coordinates(receivers, "receivers")
    dest = Path(directory)
    if dest.exists():
        raise FileExistsError("choose a new directory for this study")
    if cache_dir is not None:
        if _number(cache_mb, "cache_mb") == 0:
            raise ValueError("cache_mb must be positive")
        cache = (Path(cache_dir) / "stl2bem-lu").resolve()
        if dest.resolve().is_relative_to(cache) or cache.is_relative_to(dest.resolve()):
            raise ValueError("keep the study directory separate from the LU cache")
    models = _models(levels, receivers)
    if report:
        from ._study_report import check_size, write_report
        check_size(models, len(receivers) * len(hz) * len(grid))
    names = []
    counts = {}
    with TemporaryDirectory(dir=dest.parent) as folder:
        root = Path(folder) / 'result'
        root.mkdir()
        for i, pair in enumerate(models):
            if i == 2 and not selection.size:
                break
            paths = tuple(root / f"{name}-{i + 1}.h5" for name in ("before", "after"))
            if i < 2 and _overlap(pair):
                solve_variants(pair, hz, grid, paths, receivers=receivers, c=c,
                               budget_mb=budget, cache_dir=cache_dir, cache_mb=cache_mb)
            else:
                _separate(pair, hz[selection] if i == 2 else hz, grid, paths,
                          receivers, c, budget, hz[-1])
            names.append(tuple(p.name for p in paths))
        tables = [tuple(load_table(root / name) for name in pair) for pair in names]
        selected = set(selection)
        with (root / "changes.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            for i, row in enumerate(_samples(tables, selected, threshold, floor)):
                if not i:
                    writer.writerow(row.keys())
                writer.writerow(row.values())
                status = row["status"]
                counts[status] = counts.get(status, 0) + 1
        if report:
            write_report(root, models, tables, selection, threshold, floor)
        if dest.exists():
            raise FileExistsError("study directory appeared during the calculation")
        root.rename(dest)
    return DesignStudy(tuple(tuple(dest / name for name in pair) for pair in names),
                       tuple(hz[selection].tolist()), counts, dest / "changes.csv",
                       dest / "index.html" if report else None)


def main(argv=None):
    """Solve three pairs of STL or STEP meshes and report signed changes."""
    import argparse

    from .bem_core import direction_grid
    from .simulation import microphone_positions, model_mesh

    parser = argparse.ArgumentParser(
        prog="stl2bem study",
        description="Compare two rigid designs at fixed microphones in exterior air. "
                    "Use the same origin and units for both models and the microphones.")
    parser.add_argument("before", type=Path, help="original STL or STEP model")
    parser.add_argument("after", type=Path, help="changed STL or STEP model")
    parser.add_argument("--units", required=True, choices=("mm", "cm", "m"))
    parser.add_argument("--mics", required=True, type=Path, help="fixed x y z positions")
    parser.add_argument("--edges", type=float, nargs=3, required=True,
                        metavar=("FIRST", "SECOND", "THIRD"),
                        help="decreasing edge lengths in model units. STL uses upper limits, "
                             "STEP uses meshing targets. Each level needs more triangles.")
    parser.add_argument("--max-triangles", type=int, help="panel limit per mesh")
    parser.add_argument("--frequencies", type=float, nargs="+", required=True,
                        help="increasing positive frequencies in Hz")
    parser.add_argument("--azimuths", type=float, nargs="+", required=True,
                        help="source azimuths in degrees from +x towards +y")
    parser.add_argument("--elevations", type=float, nargs="+", default=[0.],
                        help="source elevations in degrees above the xy plane")
    parser.add_argument("--threshold-db", type=float, required=True,
                        help="level change threshold for either sign")
    parser.add_argument("--floor", type=float, default=0., help="minimum usable magnitude")
    parser.add_argument("--c", type=float, default=343., help="speed of sound in m/s")
    parser.add_argument("--budget-mb", type=float, default=128.,
                        help="assembly workspace in MiB, excluding dense matrices")
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--max-checks", type=int,
                        help="third-pair frequency count at evenly spaced indices (default all)")
    checks.add_argument("--check-frequencies", type=float, nargs="+",
                        help="frequencies to solve on the third pair in Hz")
    parser.add_argument("--cache-dir", type=Path, help="trusted folder for common LU factors")
    parser.add_argument("--cache-mb", type=float, default=1024., help="cache limit in MiB")
    parser.add_argument("--no-report", action="store_true", help="write only HDF5 and CSV")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError("choose a new directory for this study")
    if not (np.isfinite(args.edges).all() and args.edges[0] > args.edges[1] > args.edges[2] > 0):
        parser.error("--edges requires three decreasing positive lengths")
    hz = frequencies(args.frequencies, args.c)
    grid = direction_grid(args.azimuths, args.elevations)

    def body(path, edge):
        suffix = path.suffix.lower()
        if suffix not in (".stl", ".step", ".stp"):
            parser.error("use STL or STEP models")
        return model_mesh(path, units=args.units, recenter="none", exterior_only=True,
                          target_edge=None if suffix == ".stl" else edge,
                          max_edge=edge if suffix == ".stl" else None,
                          c=args.c, f_max=max(hz), max_triangles=args.max_triangles)

    pairs = []
    for i, edge in enumerate(args.edges):
        a, b = body(args.before, edge), body(args.after, edge)
        pairs.append((a, b))
        print(f"Pair {i+1} has {len(a.tris)} and {len(b.tris)} panels.", flush=True)
    points, _ = microphone_positions(pairs[0][0], args.mics, args.units)
    study = check_design(pairs, hz, grid, args.out, receivers=points,
                         threshold_db=args.threshold_db, floor=args.floor, c=args.c,
                         max_checks=args.max_checks, check_frequencies=args.check_frequencies,
                         budget_mb=args.budget_mb, report=not args.no_report,
                         cache_dir=args.cache_dir, cache_mb=args.cache_mb)
    print(f"Solved the third pair at {len(study.checked_hz)} of {len(hz)} frequencies.")
    for status, count in sorted(study.counts.items()):
        print(f"{status}  {count}")
    print(study.csv)
    if study.report is not None:
        print(study.report)
