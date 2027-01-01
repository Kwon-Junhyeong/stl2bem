"""Summarize a pressure table and export microphone responses to CSV."""
from __future__ import annotations

import argparse
import csv
import warnings
from contextlib import closing, contextmanager, nullcontext
from itertools import chain, islice
from pathlib import Path
from typing import NamedTuple

import h5py
import numpy as np

from ._inputs import axis_value, coordinates, directions, frequencies, unmasked
from ._metadata import file_error, file_label
from ._table_io import (frequency_labels, frequency_status, new_output, plane_wave_dc,
                        pressure_axes, previous_precision_notice, previous_solves, read_pressure,
                        warn_unverified_solve)
from .chief import _interior_notice
from .analysis import Table, _load_table, _ring_indices, _rms_magnitude, free_field
from .bem_core import _format_size, _frequency_times, direction_grid

_PREVIEW = 12


def _span(values, *, exact=False):
    """Format a single coordinate or an axis range."""
    lo, hi = values.min(), values.max()
    if exact:
        return axis_value(lo) if lo == hi else f"{axis_value(lo)} to {axis_value(hi)}"
    return f"{lo:g}" if lo == hi else f"{lo:g} to {hi:g}"


def _azimuths(values):
    """Map roundoff at the positive x axis to zero degrees."""
    return np.where(360 - values <= np.degrees(16 * np.finfo(float).eps), 0., values)


def _remaining_seconds(f, hz, done, seconds):
    """Estimate pending direct solves from separate medians with and without CHIEF."""
    if ("setup_sha256" not in f.attrs or "solver_iterations" in f
            or f.attrs.get("solver", "direct") not in ("direct", b"direct")
            or "+" in str(f.attrs.get("backend", ""))):
        return None
    solve = (hz != 0) | ("source_positions" in f)
    pending = solve & ~done
    if not pending.any():
        return None
    if "chief_weight" in f:
        weights = f["chief_weight"][:]
        if weights.shape != hz.shape or not np.all(np.isfinite(weights) & (weights >= 0)):
            return None
        active = weights > 0
    elif "chief_cutoff_hz" in f.attrs:
        return None
    else:
        active = np.full(hz.shape, bool(f.attrs.get("use_chief", False)))
    methods = f["direct_method"][:] if "direct_method" in f else None
    total = 0.
    if f.attrs.get("integration") in ("near", b"near"):
        setup = f.get("near_setup_seconds")
        if setup is None or setup.shape != hz.shape or setup.dtype.kind != "f":
            return None
        values = setup[:]
        used = values[solve & done]
        if not np.isfinite(used).all() or np.any(used < 0) or not np.any(used > 0):
            return None
        seconds = seconds - values
        if np.any(seconds[solve & done] <= 0):
            return None
        # One centroid correction per run, shared by both CHIEF bands.
        total = float(np.median(used[used > 0]))
    for group in (active, ~active):
        count = np.count_nonzero(group & pending)
        if not count:
            continue
        observed = group & solve & done
        samples = seconds[observed & np.isfinite(seconds) & (seconds > 0)]
        if samples.size < 5:
            return None
        low, median, high = np.percentile(samples, [10, 50, 90])
        if high > 1.5 * low:
            return None
        if methods is not None:
            modes = methods[observed]
            retries = np.isin(modes, (b"fallback", b"qr_retry"))
            modes[modes == b"fallback"] = b"refined"
            modes[modes == b"qr_retry"] = b"qr"
            if retries.mean() > .1 or np.any(modes != modes[0]):
                return None
        total += count * median
    return total


def _solve_time(f, hz, selected, *, estimate=False):
    """Summarize measured solves for a selection of completed frequencies."""
    times = _frequency_times(f, len(hz))
    if times is None:
        return
    seconds = times[:]
    measured = selected & np.isfinite(seconds) & (seconds >= 0)
    if "source_positions" not in f:
        measured &= hz != 0
    if not measured.any():
        return
    values = seconds[measured]
    slowest = hz[measured][values.argmax()]
    if values.size == 1:
        print(f"Solve time: {values[0]:.3g} s at {axis_value(slowest)} Hz")
    else:
        print(f"Solve times ({values.size} frequencies): median {np.median(values):.3g} s, "
              f"slowest {axis_value(slowest)} Hz ({values.max():.3g} s)")
    if estimate and (remaining := _remaining_seconds(f, hz, selected, seconds)) is not None:
        note = ". Retries can add time" if "direct_method" in f else ""
        scope = "excluding setup and file writes"
        if f.attrs.get("integration") in ("near", b"near"):
            scope = "including near corrections, excluding other setup and file writes"
        print(f"Estimated remaining solve time: {remaining:.3g} s {scope}{note}")


def _mesh_summary(f):
    """Show the mesh size and the interior constraints actually used."""
    if "n_full_mesh" not in f.attrs:
        return ""
    fields = [f"{int(f.attrs['n_full_mesh'])} triangles"]
    if "rigid_plane_z" in f.attrs:
        fields.append(f"rigid plane at z = {f.attrs['rigid_plane_z']:g} m")
    if "source_edge_ratio" in f.attrs:
        fields.append(f"source edge ratio {f.attrs['source_edge_ratio']:g}")
    if "target_edge_m" in f.attrs:
        fields.append(f"target edge {1000 * f.attrs['target_edge_m']:.5g} mm")
    if "n_solids_after_fusion" in f.attrs and "n_solids" in f.attrs:
        fields.append(f"STEP solids before and after fusion: {int(f.attrs['n_solids'])} and "
                      f"{int(f.attrs['n_solids_after_fusion'])}")
    if "min_circle_segments" in f.attrs:
        count = int(f.attrs.get("n_circles", 0))
        fields.append(f"{count} circular edges" + (
            f" with at least {int(f.attrs['min_circle_segments'])} segments each" if count else ""))
    if f.attrs.get("formulation") in ("burton-miller", b"burton-miller"):
        fields.append("Burton-Miller")
        if f.attrs.get("bm_coupling") == "shell":
            fields.append("low-frequency coupling per closed surface")
    elif "chief_points" in f:
        fields.append(f"{len(f['chief_points'])} CHIEF points")
        if "chief_weight" in f:
            weights = f["chief_weight"][:]
            fields.append(f"{(weights == 0).sum()} frequencies without CHIEF, "
                          f"{((weights > 0) & (weights < 1)).sum()} with reduced weight")
    elif "use_chief" in f.attrs and not f.attrs["use_chief"]:
        fields.append("CBIE without CHIEF")
    if "direct_method" in f:
        complete, _, _ = frequency_status(f, f["freqs"][:])
        modes = f["direct_method"][:][complete]
        for code, factor in ((b"refined", "LU"), (b"qr", "QR")):
            count = int((modes == code).sum())
            if count:
                fields.append(f"{count} refined {factor} solve{'s' if count != 1 else ''}")
        retries = int(np.isin(modes, (b"fallback", b"qr_retry")).sum())
        if retries:
            fields.append(f"{retries} double precision {'retry' if retries == 1 else 'retries'}")
    return ", ".join(fields)


def _summary(path):
    with h5py.File(path, "r") as f:
        hz, grid, pos, sources, done = pressure_axes(f)
        _, failed, mismatch = frequency_status(f, hz)
        attempts = ~done & (failed | mismatch)
        remaining = np.flatnonzero(~done)
        n = len(pos)
        kind = "point source" if sources is not None else "source direction"
        print(f"{file_label(path)}: {n} microphone{'s' if n != 1 else ''}, "
              f"{len(grid)} {kind}{'s' if len(grid) != 1 else ''}")
        if mesh := _mesh_summary(f):
            print(f"Mesh: {mesh}")
        for previous, notice in previous_solves(f):
            if previous[done].any():
                print(f"Warning: {notice}")
        if notice := previous_precision_notice(f, hz[done], pos, sources):
            print(f"Warning: {notice}")
        if "integration" in f.attrs:
            rule = f.attrs["integration"]
            if isinstance(rule, bytes):
                rule = rule.decode()
            points = f.attrs.get("dyn_quad") if rule != "centroid" else None
            suffix = f", {points}-point dynamic rule" if points else ""
            print(f"Integration: {rule}{suffix}")
        if f.attrs.get("solver_precision") in ("double", b"double"):
            print("Double precision iterative solve for nearby point sources")
        elif f.attrs.get("matrix_precision") in ("double", b"double"):
            print("Double precision matrix and receiver rows for thin walls or gaps")
        elif f.attrs.get("coordinate_precision") in ("double", b"double"):
            print("Double precision coordinates with single precision products")
        if "matrix_rebuilt" in f:
            count = np.count_nonzero(f["matrix_rebuilt"][:][done])
            print(f"CHIEF matrices rebuilt in double precision for QR: {count}")
        print(f"File size: {_format_size(path.stat().st_size)}")
        if f.attrs.get("save_adjoint") and "adjoint/rows" in f:
            print("Adjoint rows saved for additional plane-wave directions")
        print(f"Frequencies: {_span(hz, exact=True)} Hz, {done.sum()}/{len(hz)} complete")
        notice = _interior_notice(f.attrs.get("interior_bound_hz"), hz,
                                  rigid_plane="rigid_plane_z" in f.attrs)
        if notice:
            print(notice)
        if attempts.any():
            print(f"Failed solves or pressure checks: {attempts.sum()}")
        if remaining.size:
            first = remaining[0]
            label = "First on resume" if "setup_sha256" in f.attrs else "First incomplete"
            retry = " (retry)" if attempts[first] else ""
            print(f"Pending: {remaining.size - attempts.sum()}. "
                  f"{label}: {axis_value(hz[first])} Hz{retry}")
        _solve_time(f, hz, done, estimate=remaining.size and not attempts.any())
    x, y, z = grid.T
    az = _azimuths(np.degrees(np.arctan2(y, x)) % 360)
    el = np.degrees(np.arctan2(z, np.hypot(x, y)))
    print(f"Azimuth: {_span(az)} deg")
    print(f"Elevation: {_span(el)} deg")
    if sources is not None:
        distance = np.linalg.norm(sources, axis=1)
        print(f"Distance from origin: {_span(distance)} m")
    else:
        print("Plane waves")


def _progress_rows(f):
    """Read frequency status and recorded solve diagnostics without reading pressures."""
    hz, _, _, sources, done = pressure_axes(f)
    _, failed, mismatch = frequency_status(f, hz)
    labels = frequency_labels(f, done, failed, mismatch)
    for previous, _ in previous_solves(f):
        labels[done & previous] = "unverified"
    fields = {}
    names = ("krylov", "iterations", "residual")
    if "solver_single_products" in f:
        names += ("products", "single_products")
    elif "solver_initial_pressure_ratio" in f:
        names += ("initial_pressure_ratio", "pressure_ratio")
    elif "solver_effective_tol" not in f:
        names += ("pressure_ratio",)
    if "solver_effective_tol" in f:
        names += ("effective_tol", "ilu_gain", "ilu_shifted", "equation_residual")
    elif "gmres_tol" in f.attrs or "lsqr_tol" in f.attrs:
        names += ("effective_tol",)
    if "solver_row_residual" in f:
        names += ("row_residual",)
    if "solver_ilu_cutoff" in f:
        names += ("ilu_cutoff",)
    if "solver_refined_columns" in f:
        names += ("refined_columns", "correction_residual")
    if f.attrs.get("reuse_adjoint"):
        if "products" not in names:
            names += ("products",)
        names += ("history_size", "reused_receivers")
    for name in names:
        key = "solver_" + name
        if key in f:
            if f[key].shape != hz.shape:
                raise ValueError(f"invalid {key} in pressure table")
            fields[name] = f[key][:]
    methods = f["direct_method"][:] if "direct_method" in f else None
    rebuilt = f["matrix_rebuilt"][:] if "matrix_rebuilt" in f else None
    if methods is not None:
        steps = f["refinement_steps"][:]
        residuals = f["refinement_residual"][:]
    times = _frequency_times(f, len(hz))
    seconds = times[:] if times is not None else np.full(len(hz), np.nan)
    for i, freq in enumerate(hz):
        status = str(labels[i])
        measured = status != "pending" and (freq != 0 or sources is not None)
        elapsed = seconds[i] if measured and seconds[i] >= 0 and np.isfinite(seconds[i]) else None
        row = dict(frequency_hz=freq, status=status, seconds=elapsed)
        if rebuilt is not None:
            row["matrix_rebuilt"] = int(rebuilt[i]) if measured else None
            yield row
            continue
        if methods is not None:
            tried = status != "pending" and methods[i] in (
                b"refined", b"fallback", b"qr", b"qr_retry")
            row.update(direct_method=methods[i].decode("ascii") if status != "pending" else None,
                       refinement_steps=steps[i] if tried else None,
                       refinement_residual=residuals[i] if tried else None)
            yield row
            continue
        for name in names:
            value = fields[name][i] if measured and name in fields else None
            if name == "krylov" and isinstance(value, bytes):
                value = value.decode("ascii")
            if name == "iterations" and value == -1:
                value = None
            if isinstance(value, (float, np.floating)) and np.isnan(value):
                value = None
            row[name] = value
        if "effective_tol" in row and row["effective_tol"] is None and row["krylov"]:
            row["effective_tol"] = f.attrs.get(row["krylov"] + "_tol")
        yield row


def _cell(value):
    if value is None or value == "":
        return "-"
    if isinstance(value, (float, np.floating)):
        return f"{value:.6g}"
    return str(value)


def _progress(path, csv_path):
    """Show incomplete frequencies first and export the full sweep in file order."""
    with h5py.File(path, "r") as f:
        rows = _progress_rows(f)
        first = next(rows)
        output = _csv_output(csv_path, first.keys()) if csv_path else nullcontext()
        pending, retries, complete = [], [], []
        with output as writer:
            for count, row in enumerate(chain([first], rows), 1):
                if writer:
                    writer.writerow(row.values())
                if row["status"] != "complete":
                    group = pending
                elif (row.get("matrix_rebuilt")
                      or row.get("direct_method") in ("fallback", "qr_retry")
                      or row.get("initial_pressure_ratio") is not None):
                    group = retries
                else:
                    group = complete
                if len(group) < _PREVIEW:
                    group.append(row)
    preview = (pending + retries + complete)[:_PREVIEW]
    labels = [axis_value(row["frequency_hz"]) for row in preview]
    columns = {
        "frequency_hz": ("Hz", max(12, *map(len, labels))),
        "status": ("Status", 17), "seconds": ("Seconds", 10),
        "matrix_rebuilt": ("Rebuilt", 8),
        "direct_method": ("Method", 10), "refinement_steps": ("Steps", 7),
        "refinement_residual": ("Row residual", 14), "krylov": ("Krylov", 7),
        "iterations": ("Steps", 7), "residual": ("Residual", 12), "products": ("Products", 10),
        "single_products": ("Single", 8), "initial_pressure_ratio": ("First ratio", 12),
        "pressure_ratio": ("Final ratio" if "initial_pressure_ratio" in first
                           else "Pressure ratio", 15),
        "refined_columns": ("Corrected", 10), "correction_residual": ("After", 12),
        "history_size": ("History", 8), "reused_receivers": ("Reused", 8),
        "row_residual": ("Row residual", 14), "effective_tol": ("Tolerance", 11),
        "ilu_gain": ("ILU gain", 11), "ilu_shifted": ("Shifted", 8),
        "ilu_cutoff": ("ILU cutoff", 11),
        "equation_residual": ("Original residual", 18),
    }
    fmt = " ".join("{:>" + str(columns[key][1]) + "}" for key in first)
    print(fmt.format(*(columns[key][0] for key in first)))
    for label, row in zip(labels, preview):
        print(fmt.format(label, *(_cell(row[key]) for key in first if key != "frequency_hz")))
    if csv_path:
        print(f"Saved {count} rows to {file_label(csv_path)}")
    elif count > _PREVIEW:
        print(f"Showing {_PREVIEW} of {count} frequencies. Use --csv FILE to save all rows.")


def _warn_previous(f, hz, pos, sources):
    warn_unverified_solve(f, slice(None))
    if notice := previous_precision_notice(f, hz, pos, sources):
        warnings.warn(notice, RuntimeWarning, stacklevel=3)


def _spectrum(args):
    """Read one microphone and one elevation in bounded frequency blocks."""
    mic = args.spectrum
    with h5py.File(args.table, "r") as f:
        hz, grid, pos, sources, done = pressure_axes(f)
        if not 1 <= mic <= len(pos):
            raise ValueError(f"choose a microphone number from 1 to {len(pos)}")
        if not done.all():
            raise ValueError(f"incomplete table at {axis_value(hz[~done][0])} Hz. "
                             "Resume the calculation "
                             "before requesting a spectrum.")
        indices = _ring_indices(grid, sources, args.elevation, args.distance)
        _warn_previous(f, hz, pos[mic - 1:mic], None if sources is None else sources[indices])
        distance = None if sources is None else np.linalg.norm(sources[indices[0]])
        order = np.argsort(hz, kind="stable")
        if np.any(np.diff(hz[order]) == 0):
            raise ValueError("a spectrum requires unique frequencies")
        rms = np.empty(len(hz))
        step = max(1, 2**20 // len(indices))
        for start in range(0, len(hz), step):
            band = np.arange(start, min(start + step, len(hz)))
            p = read_pressure(f["p"], np.array([mic - 1]), indices, band)
            if (sources is None and "setup_sha256" in f.attrs
                    and not np.all(p[:, :, hz[band] == 0] == plane_wave_dc(f.attrs))):
                raise ValueError("inconsistent plane-wave pressure at 0 Hz")
            rms[band] = _rms_magnitude(p)[0]
    with np.errstate(divide="ignore"):
        levels = 20 * np.log10(rms)
    if args.csv:
        columns = ("microphone", "frequency_hz", "elevation_deg", "distance_m", "directions",
                   "rms_magnitude", "level_db")
        with _csv_output(args.csv, columns) as writer:
            for i in order:
                writer.writerow([mic, hz[i], args.elevation, distance, len(indices),
                                 rms[i], levels[i]])
    label = f"Microphone {mic}, elevation {args.elevation:g} deg, {len(indices)} directions"
    if distance is not None:
        label += f", distance {distance:g} m"
    print(label)
    print("RMS over azimuth relative to the incident pressure at the origin.")
    for name, i in (("Maximum", order[rms[order].argmax()]),
                    ("Minimum", order[rms[order].argmin()])):
        print(f"{name} on the sampled grid: {rms[i]:.6g} at {axis_value(hz[i])} Hz")
    preview = order[:_PREVIEW]
    labels = [axis_value(hz[i]) for i in preview]
    width = max(12, *map(len, labels))
    print(f"{'Hz':>{width}}        RMS    Level (dB)")
    for label, i in zip(labels, preview):
        print(f"{label:>{width}} {rms[i]:10.6g} {levels[i]:13.5f}")
    if args.csv:
        print(f"Saved {len(hz)} rows to {file_label(args.csv)}")
    elif len(hz) > _PREVIEW:
        print(f"Showing {_PREVIEW} of {len(hz)} frequencies. Use --csv FILE to save all rows.")


def _responses(table, args):
    """Yield azimuth, elevation, optional distance and one pressure vector per source."""
    radii = None if table.sources is None else np.linalg.norm(table.sources, axis=1)
    if args.azimuth is not None:
        az, el = args.azimuth % 360, args.elevation
        p = table.response(table.freqs[0], az, el, distance=args.distance)
        distance = args.distance
        if radii is not None and distance is None:
            ray = direction_grid(az, el)[0]
            distance = radii[np.argmin(np.linalg.norm(table.doa - ray, axis=1))]
        yield az, el, distance, p
        return
    if len(table.freqs) > 1 and not np.all(table.p == table.p[:, :, :1]):
        raise ValueError("duplicate frequency entries disagree")
    azimuths, elevations = table.az_el
    for i, (az, el) in enumerate(zip(_azimuths(azimuths), elevations)):
        yield az, el, None if radii is None else radii[i], table.p[:, i, 0]


def _rows(table, args):
    """Return microphone values in the selected pressure reference."""
    for az, el, distance, pressure in _responses(table, args):
        for mic, value in enumerate(pressure, 1):
            p = complex(value)
            magnitude = abs(p)
            level = 20 * np.log10(magnitude) if magnitude else -np.inf
            phase = np.angle(p, deg=True) if magnitude else None
            yield mic, table.freqs[0], az, el, distance, magnitude, level, phase, p.real, p.imag


_RESPONSE_COLUMNS = ("microphone", "frequency_hz", "azimuth_deg", "elevation_deg", "distance_m",
                     "magnitude", "level_db", "phase_deg", "real", "imag")


@contextmanager
def _csv_output(path, columns=None):
    """Make a closed CSV visible only if the destination is still unused."""
    with new_output(path) as partial:
        with partial.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns if columns is not None else _RESPONSE_COLUMNS)
            yield writer


class _Selection(NamedTuple):
    azimuth: float | None
    elevation: float
    distance: float | None


def write_csv(table, path, *, azimuth=None, elevation=0, distance=None,
              original_microphones=False):
    """Write microphone responses in order of frequency, direction and channel.

    Parameters
    ----------
    table : Table, str or Path
        A table in memory or an HDF5 file. Files are read one frequency at a time.
    path : str or Path
        New CSV file. An existing file is never replaced.
    azimuth, elevation : float, optional
        Source angles in degrees. Omit azimuth to include all directions.
    distance : float, optional
        Range in metres for point sources in the same direction.
    original_microphones : bool, optional
        Append the one-based input row as ``original_microphone``. The ``microphone``
        column always numbers the rows of the supplied table.

    Returns
    -------
    int
        Number of data rows, excluding the column names.

    Raises
    ------
    ValueError
        If the selection is invalid or the requested input rows are unknown.
    """
    unmasked((azimuth, elevation, distance), "source selection")
    if azimuth is None and (elevation != 0 or distance is not None):
        raise ValueError("elevation and distance require azimuth")
    return _export_csv(table, path, _Selection(azimuth, elevation, distance),
                       original_microphones=original_microphones)


def _export_csv(table, path, angles, *, original_microphones=False, ring=False):
    source = nullcontext(table) if isinstance(table, Table) else h5py.File(table, "r")
    with source as f:
        if isinstance(f, Table):
            hz, grid = frequencies(f.freqs), directions(f.doa, stored=True)
            pos = coordinates(f.positions, "receivers")
            sources = unmasked(f.sources, "sources")
            pressure = unmasked(f.p, "pressure")
            if pressure.shape != (len(pos), len(grid), len(hz)):
                raise ValueError("pressure dimensions differ from the table axes")
        else:
            hz, grid, pos, sources, done = pressure_axes(f)
            if not done.all():
                missing = hz[~done].min()
                raise ValueError(f"incomplete table at {axis_value(missing)} Hz. "
                                 "Resume the calculation or use --frequency "
                                 "to export a completed frequency.")
            pressure = f["p"]
            _warn_previous(f, hz, pos, sources)

        original = None
        if original_microphones:
            original = (f.original_microphones if isinstance(f, Table)
                        else np.arange(1, len(pos) + 1))
            if original is None or len(original) != len(pos):
                raise ValueError("original microphone numbers are unavailable for this table")
        indices = slice(None)
        if ring:
            indices = _ring_indices(grid, sources, angles.elevation, angles.distance,
                                    explicit=f.attrs.get("explicit_ranges", False))
            grid = grid[indices]
            if sources is not None:
                sources = sources[indices]

        attrs = {key: f.attrs[key] for key in ("normalized_directions", "explicit_ranges")
                 if key in f.attrs}

        def columns():
            for i in np.argsort(hz):
                p = pressure[:, indices, i:i + 1]
                if (hz[i] == 0 and sources is None and "setup_sha256" in f.attrs
                        and not np.all(p == plane_wave_dc(f.attrs))):
                    raise ValueError("inconsistent plane-wave pressure at 0 Hz")
                yield Table(p, grid, hz[i:i + 1], pos, attrs=attrs, sources=sources)

        return _write_tables(path, columns(), angles, original)


def _write_directions(args):
    from .adjoint import _direction_tables

    columns = _direction_tables(args.table, args.azimuths, args.elevations, band=args.band,
                                backend=args.backend, doa_chunk=args.doa_chunk, ordered=True,
                                precision=args.precision)
    with closing(columns):
        return _write_tables(args.csv, (t for _, t in columns), _Selection(None, 0, None))


def _write_tables(path, tables, angles, original=None):
    """Write sorted single-frequency tables, checking repeated frequencies once."""
    columns = _RESPONSE_COLUMNS
    if original is not None:
        columns += ("original_microphone",)
    with _csv_output(Path(path), columns) as writer:
        count = 0
        previous = None
        for table in tables:
            freq = table.freqs[0]
            if not np.isfinite(table.p).all():
                raise ValueError(f"non-finite pressure at {axis_value(freq)} Hz")
            if previous is not None and previous.freqs[0] == freq:
                if not np.array_equal(previous.p, table.p):
                    raise ValueError("duplicate frequency entries disagree")
                continue
            rows = _rows(table, angles)
            if original is None:
                writer.writerows(rows)
            else:
                writer.writerows((*row, original[row[0] - 1]) for row in rows)
            count += len(table.positions) * (1 if angles.azimuth is not None else len(table.doa))
            previous = table
    return count


def _show(args):
    """Read the requested slice, print a preview and optionally save all rows."""
    ring = (args.elevation, args.distance) if args.ring else None
    table = _load_table(args.table, band=(args.frequency, args.frequency), ring=ring)
    if args.relative_to_free_field:
        incident = free_field(table).p
        if not np.isfinite(incident).all() or np.any(incident == 0):
            raise ValueError("invalid free-field pressure at a microphone")
        table.p = table.p / incident
        if not np.isfinite(table.p).all():
            raise ValueError("non-finite pressure relative to the free field")
    rows = _rows(table, args)
    first = next(rows, None)
    if first is None:
        raise ValueError("no microphone responses in the selected table")
    count = len(table.positions) * (1 if args.azimuth is not None else len(table.doa))
    selected = chain([first], rows)
    columns = None
    if args.relative_to_free_field:
        columns = _RESPONSE_COLUMNS[:5] + tuple("relative_" + key for key in _RESPONSE_COLUMNS[5:])
    output = _csv_output(args.csv, columns) if args.csv else nullcontext()
    with output as writer:
        if writer is None:
            selected = islice(selected, _PREVIEW)
        print(f"{file_label(args.table)}: {axis_value(table.freqs[0])} Hz")
        with h5py.File(args.table, "r") as f:
            hz = f["freqs"][:]
            selected_hz = hz == table.freqs[0]
            if "chief_weight" in f:
                i = int(np.flatnonzero(selected_hz)[0])
                weight = f["chief_weight"][i]
                if weight and "solver_krylov" in f and f["solver_krylov"][i] == b"gmres":
                    print("CHIEF points used for the residual check only")
                else:
                    print(f"CHIEF weight: {weight:.6g}")
            _solve_time(f, hz, selected_hz)
        if args.relative_to_free_field:
            print("Pressure relative to the free field at each microphone. Angles in degrees.")
        else:
            print("Levels relative to the incident pressure at the origin. Angles in degrees.")
        print("  Mic       Az       El   Range(m)   Magnitude   Level(dB)     Phase"
              "         Real         Imag")
        for index, row in enumerate(selected):
            if writer is not None:
                writer.writerow(row)
            if index < _PREVIEW:
                mic, _, az, el, distance, magnitude, level, phase, real, imag = row
                radius = "-" if distance is None else f"{distance:g}"
                angle = "-" if phase is None else f"{phase:.3f}"
                print(f"{mic:5d} {az:8.3f} {el:8.3f} {radius:>10} {magnitude:11.6g}"
                      f" {level:11.4f} {angle:>9} {real:12.6g} {imag:12.6g}")
    if args.csv:
        print(f"Saved {count} rows to {file_label(args.csv)}")
    elif count > _PREVIEW:
        print(f"Showing {_PREVIEW} of {count} rows. Use --csv FILE to save all rows.")


def main(argv=None):
    """Inspect a pressure table or export microphone responses to CSV.

    Parameters
    ----------
    argv : list of str, optional
        Arguments after the inspect command.

    Returns
    -------
    int
        Zero on success.
    """
    parser = argparse.ArgumentParser("stl2bem inspect", description=__doc__)
    parser.add_argument("table", type=Path, help="HDF5 pressure table")
    view = parser.add_mutually_exclusive_group()
    view.add_argument("--frequency", type=float, help="stored frequency in Hz")
    parser.add_argument("--relative-to-free-field", action="store_true",
                        help="with --frequency, divide complex pressure by the free-field "
                             "pressure at each microphone, including in CSV output")
    view.add_argument("--spectrum", type=int, metavar="MIC",
                      help="RMS over azimuth at one elevation for microphone MIC (starting at 1)")
    view.add_argument("--progress", action="store_true",
                      help="show status, time and solver diagnostics by frequency")
    parser.add_argument("--azimuth", type=float, help="degrees from +x towards +y")
    parser.add_argument("--elevation", type=float,
                        help="select a ring in degrees above the xy plane. "
                             "Defaults to 0 with --azimuth or --spectrum")
    parser.add_argument("--distance", type=float, help="point-source distance from the origin in m")
    parser.add_argument("--csv", type=Path,
                        help="new CSV file for all frequencies or the selected frequency")
    args = parser.parse_args(argv)
    if args.relative_to_free_field and args.frequency is None:
        parser.error("--relative-to-free-field requires --frequency")
    if args.progress and (args.azimuth is not None or args.elevation is not None
                          or args.distance is not None):
        parser.error("--progress reports all directions together")
    if args.spectrum is not None and args.azimuth is not None:
        parser.error("--spectrum averages over azimuth. Omit --azimuth")
    args.ring = args.elevation is not None and args.azimuth is None and args.spectrum is None
    if args.ring and args.frequency is None and not args.csv:
        parser.error("--elevation requires --frequency, --csv or --spectrum")
    if (args.distance is not None and args.azimuth is None and args.elevation is None
            and args.spectrum is None):
        parser.error("--distance requires --azimuth, --elevation or --spectrum")
    if args.elevation is None:
        args.elevation = 0.
    if args.azimuth is not None and args.frequency is None and not args.csv:
        parser.error("--azimuth requires --frequency or --csv")
    try:
        if args.spectrum is not None:
            _spectrum(args)
        elif args.progress:
            _progress(args.table, args.csv)
        elif args.frequency is None and args.csv:
            angles = _Selection(args.azimuth, args.elevation, args.distance)
            count = _export_csv(args.table, args.csv, angles, ring=args.ring)
            print(f"Saved {count} rows to {file_label(args.csv)}")
        elif args.frequency is None:
            _summary(args.table)
        else:
            if not np.isfinite(args.frequency) or args.frequency < 0:
                raise ValueError("--frequency must be finite and nonnegative")
            _show(args)
    except FileExistsError:
        raise SystemExit(f"{file_label(args.csv)} already exists") from None
    except OSError as exc:
        raise SystemExit(file_error(exc)) from None
    except (KeyError, TypeError, IndexError):
        raise SystemExit("invalid pressure table") from None
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    return 0
