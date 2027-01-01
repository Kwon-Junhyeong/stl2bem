"""Differences between complex pressures at matching microphones and source directions."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from itertools import chain
from pathlib import Path
import warnings

import h5py
import numpy as np

from ._inputs import (axis_value, coordinates, directions, elevation_groups, frequencies,
                      positive_count, source_positions, unmasked)
from ._metadata import file_error, file_label
from ._table_io import (plane_wave_dc, pressure_axes, previous_precision_notice, read_pressure,
                        warn_unverified_solve)
from .analysis import Table, _requested_positions, _ring_indices
from .report import _azimuths, _csv_output, _mesh_summary


@contextmanager
def _open(table):
    if isinstance(table, Table):
        unmasked(table.p, "pressure")
        hz = frequencies(table.freqs)
        grid = directions(table.doa, stored=True)
        pos = coordinates(table.positions, "receivers")
        if table.p.shape != (len(pos), len(grid), len(hz)):
            raise ValueError("pressure dimensions differ from the table axes")
        sources = None
        if table.sources is not None:
            sources, unit = source_positions(table.sources)
            if unit.shape != grid.shape or not np.allclose(unit, grid, rtol=1e-6, atol=1e-12):
                raise ValueError("point sources and directions disagree")
        expected = "point" if sources is not None else "plane"
        if table.attrs.get("incidence", expected) not in (expected, expected.encode()):
            raise ValueError("source_positions and incidence disagree")
        data = Table(table.p, grid, np.asarray(table.freqs), pos, table.attrs, sources,
                     requested_positions=_requested_positions(table.requested_positions, pos),
                     _input_rows=table._input_rows)
        yield data, np.ones(len(hz), bool)
    else:
        with h5py.File(table, "r") as f:
            hz, grid, pos, sources, done = pressure_axes(f)
            points = f["requested_positions"][:] if "requested_positions" in f else None
            yield Table(f["p"], grid, hz, pos, dict(f.attrs), sources,
                        requested_positions=_requested_positions(points, pos)), done


def _warn_selected(table, done, columns):
    """Check the saved solves used in a comparison or frequency join."""
    if isinstance(table.p, h5py.Dataset):
        f = table.p.file
        used = columns[done[columns]]
        warn_unverified_solve(f, used)
        if notice := previous_precision_notice(f, table.freqs[used], table.positions,
                                               table.sources):
            warnings.warn(notice, RuntimeWarning, stacklevel=3)


def _same(a, b, label, atol):
    if np.shape(a) != np.shape(b) or not np.allclose(a, b, rtol=0, atol=atol):
        raise ValueError(f"{label} differ between the tables")


def _convention(table):
    text = table.attrs.get("convention")
    if isinstance(text, bytes):
        text = text.decode()
    if isinstance(text, str) and _free_field(table):
        text = text.removesuffix(" Free field: p = p_inc (no body).")
    return text


def _free_field(table):
    return table.attrs.get("mesh_type") in ("free_field", b"free_field")


def _match(a, b, max_shift, *, joining=False):
    if joining and a.attrs.get("rigid_plane_z") != b.attrs.get("rigid_plane_z"):
        raise ValueError("cannot join tables with different rigid_plane_z settings")
    left, right = _convention(a), _convention(b)
    if left is not None and right is not None and left != right:
        raise ValueError("pressure conventions differ between the tables")
    if (a.sources is None) != (b.sources is None):
        raise ValueError("cannot compare point sources with plane waves")
    if a.sources is not None:
        _same(a.sources, b.sources, "source positions", 0. if joining else 1e-8)
    else:
        u, v = a._wave_directions, b._wave_directions
        if joining and (bool(a.attrs.get("normalized_directions")) !=
                        bool(b.attrs.get("normalized_directions"))):
            # Direction length affects the phase per metre even at equal angles.
            _same(np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1),
                  "plane-wave direction lengths", 8 * np.finfo(float).eps)
        tol = 8 * np.finfo(float).eps if joining else 1e-7
        _same(u, v, "source directions or their order", tol)
    origin_a = a.attrs.get("origin_shift", np.zeros(3))
    origin_b = b.attrs.get("origin_shift", np.zeros(3))
    if np.shape(origin_a) != (3,) or np.shape(origin_b) != (3,):
        raise ValueError("origin_shift must have three coordinates")
    if not np.allclose(origin_a, origin_b, rtol=0, atol=0. if joining else 1e-8):
        if "origin_shift" not in a.attrs or "origin_shift" not in b.attrs:
            raise ValueError("one table has no origin_shift and the other uses a shifted origin. "
                             "Check the CAD frame and the phase reference.")
        raise ValueError("origin_shift differs between the tables. Use the same CAD frame "
                         "and recenter setting.")
    _same(a.attrs.get("c_sound", 343.), b.attrs.get("c_sound", 343.), "sound speeds",
          0. if joining else 1e-6)
    if a.positions.shape != b.positions.shape:
        raise ValueError("microphone counts differ between the tables")
    shift = np.linalg.norm(a.positions - b.positions, axis=1)
    if shift.max() > max_shift:
        i = int(shift.argmax())

        def xyz(point):
            return ", ".join(f"{1000 * float(x):.10g}" for x in point)

        raise ValueError(f"microphone {i + 1} positions differ by {1000 * shift[i]:.6g} mm. "
                         f"Relative to the phase origin the table uses ({xyz(a.positions[i])}) mm "
                         f"and the reference uses ({xyz(b.positions[i])}) mm. "
                         "Check the channel order, units and surface projection.")
    if a.requested_positions is not None and b.requested_positions is not None:
        offsets = np.linalg.norm(a.requested_positions - b.requested_positions, axis=1)
        if offsets.max() > max_shift:
            warnings.warn(f"Requested positions differ for microphone {offsets.argmax()+1}. "
                          "Calculations use the evaluated positions.", stacklevel=3)
    return shift


def _indices(hz, frequency):
    if frequency is None:
        return np.arange(len(hz))
    indices = np.flatnonzero(hz == frequency)
    if len(indices) != 1:
        raise ValueError(f"expected exactly one sample at {axis_value(frequency)} Hz in each table")
    return indices


def _pressure(table, done, index, receivers, sources):
    hz = table.freqs[index]
    if not done[index]:
        raise ValueError(f"incomplete pressure table at {axis_value(hz)} Hz")
    p = read_pressure(table.p, receivers, sources, np.array([index]))
    p = np.asarray(p[:, :, 0], dtype=np.complex128)
    if not np.isfinite(p).all():
        raise ValueError(f"non-finite pressure at {axis_value(hz)} Hz")
    if (hz == 0 and table.sources is None and "setup_sha256" in table.attrs
            and not np.all(p == plane_wave_dc(table.attrs))):
        raise ValueError("inconsistent plane-wave pressure at 0 Hz")
    return p


def _metrics(p, ref, az, sources=None):
    """Compare directions in one elevation ring for one microphone."""
    delta = np.abs(p - ref)
    norm = np.hypot.reduce(np.abs(ref))
    change = np.hypot.reduce(delta)
    valid = (p != 0) & (ref != 0)
    if valid.any():
        level = np.abs(20 * (np.log10(np.abs(p[valid])) - np.log10(np.abs(ref[valid]))))
        phase = np.abs(np.angle(p[valid], deg=True) - np.angle(ref[valid], deg=True))
        phase = np.minimum(phase, 360. - phase)
        db, deg = np.percentile([level, phase], 95, axis=1)
        db_max, deg_max = level.max(), phase.max()
    else:
        db = deg = db_max = deg_max = np.nan
    peak = delta.argmax()
    result = dict(directions=len(p), nulls=int((~valid).sum()),
                  relative_pct=100 * (change / norm) if norm else np.nan,
                  incident_rms_pct=100 * (change / np.sqrt(len(p))),
                  level_db_p95=db, phase_deg_p95=deg, level_db_max=db_max, phase_deg_max=deg_max,
                  peak_delta_pct=100 * delta[peak], peak_azimuth_deg=az[peak])
    if sources is not None:
        indices = np.flatnonzero(valid)
        maxima = (("peak", peak),
                  ("level", indices[level.argmax()] if indices.size else None),
                  ("phase", indices[phase.argmax()] if indices.size else None))
        for name, i in maxima:
            result[name + "_source"] = int(sources[i]) + 1 if i is not None else None
            result[name + "_azimuth_deg"] = az[i] if i is not None else np.nan
            result[name + "_magnitude"] = abs(p[i]) if i is not None else np.nan
            result[name + "_reference_magnitude"] = abs(ref[i]) if i is not None else np.nan
    return result


_LIMIT_KEYS = ("relative_pct", "level_db_p95", "phase_deg_p95")


def _difference_status(metrics, limits):
    """Report which of the three requested tolerances the samples exceed."""
    failed = [key for key, limit in zip(_LIMIT_KEYS, limits) if metrics[key] > limit]
    if metrics["nulls"] or not all(np.isfinite(metrics[k]) for k in _LIMIT_KEYS):
        failed.append("undefined")
    return " ".join(failed) or "within"


def _frequency_indices(tables, frequency, common, phase_step):
    """Select matching columns, keeping the original order unless common is set."""
    axes = [t.freqs for t in tables]
    if common:
        if any(len(np.unique(hz)) != len(hz) for hz in axes):
            raise ValueError("common frequencies require unique samples in each table")
        samples = axes[0]
        for hz in axes[1:]:
            samples = np.intersect1d(samples, hz, assume_unique=True)
        if not len(samples):
            raise ValueError("no common frequencies between the tables")
        indices = []
        for hz in axes:
            order = np.argsort(hz)
            indices.append(order[np.searchsorted(hz[order], samples)])
    else:
        indices = [_indices(hz, frequency) for hz in axes]
        for hz, ix in zip(axes[1:], indices[1:]):
            _same(axes[0][indices[0]], hz[ix], "frequencies or their order", 0.)
    if phase_step:
        selected = axes[0][indices[0]]
        if len(selected) < 2 or np.any(selected[1:] <= selected[:-1]):
            raise ValueError("phase steps require at least two frequencies in increasing order")
    return indices


_PAIRS = ((0, 1, "table/reference"), (0, 2, "table/second_reference"),
          (1, 2, "reference/second_reference"))


def _phase_change(previous_hz, change, azimuth):
    """Measure the change in relative phase on one elevation ring."""
    p95 = maximum = angle = np.nan
    omitted = 0
    if change is not None:
        valid = np.isfinite(change)
        omitted = len(change) - valid.sum()
        if valid.any():
            degrees = np.abs((change[valid] + 180) % 360 - 180)
            p95 = np.percentile(degrees, 95)
            peak = degrees.argmax()
            maximum, angle = degrees[peak], azimuth[valid][peak]
    return dict(step_from_hz=previous_hz, step_nulls=omitted, phase_step_deg_p95=p95,
                phase_step_deg_max=maximum, phase_step_azimuth_deg=angle)


def _compare(inputs, frequency, max_shift, limits, common, maxima, microphone, elevation,
             distance, phase_step):
    with ExitStack() as stack:
        opened = [stack.enter_context(_open(item)) for item in inputs]
        tables = [t for t, _ in opened]
        a = tables[0]
        pairs = _PAIRS if len(tables) == 3 else _PAIRS[:1]
        shifts = {}
        for i, j, pair in pairs:
            try:
                shifts[pair] = _match(tables[i], tables[j], max_shift)
            except ValueError as exc:
                if len(tables) == 2:
                    raise
                raise ValueError(f"{pair}: {exc}") from exc
        indices = _frequency_indices(tables, frequency, common, phase_step)
        receivers = np.arange(len(a.positions))
        if microphone is not None:
            if microphone > len(receivers):
                raise ValueError(f"choose a microphone number from 1 to {len(receivers)}")
            receivers = receivers[microphone - 1:microphone]
        az = [_azimuths(t.az_el[0]) for t in tables[:-1]]
        if elevation is None:
            sources = np.arange(len(a.doa))
        else:
            sources = _ring_indices(a.doa, a.sources, elevation, distance)
            for b in tables[1:]:
                other = _ring_indices(b.doa, b.sources, elevation, distance)
                if not np.array_equal(sources, other):
                    raise ValueError("different sources selected in the tables")
        levels, groups = elevation_groups(a.doa[sources])
        order = np.argsort(groups, kind="stable")
        rings = np.split(order, np.cumsum(np.bincount(groups))[:-1])
        previous = None
        previous_hz = np.nan
        for (t, done), columns in zip(opened, indices):
            _warn_selected(t, done, columns)
        for cols in zip(*indices):
            p = []
            for k, ((t, done), col) in enumerate(zip(opened, cols)):
                try:
                    p.append(_pressure(t, done, col, receivers, sources))
                except ValueError as exc:
                    if len(tables) == 2:
                        raise
                    label = ("table", "reference", "second reference")[k]
                    raise ValueError(f"{label}: {exc}") from exc
            if phase_step:
                phases = [np.where(q != 0, np.angle(q, deg=True), np.nan) for q in p]
                if previous is not None:
                    changes = [x - y for x, y in zip(phases, previous)]
            for el, ring in zip(levels, rings):
                original = sources[ring]
                for local, mic in enumerate(receivers):
                    for i, j, pair in pairs:
                        metrics = _metrics(p[i][local, ring], p[j][local, ring], az[i][original],
                                           original if maxima else None)
                        if phase_step:
                            delta = None
                            if previous is not None:
                                delta = changes[i][local, ring] - changes[j][local, ring]
                            metrics.update(_phase_change(previous_hz, delta, az[i][original]))
                        if limits is not None:
                            metrics["status"] = _difference_status(metrics, limits)
                        row = dict(frequency_hz=a.freqs[cols[0]], microphone=mic + 1,
                                   elevation_deg=el, shift_mm=1000 * shifts[pair][mic], **metrics)
                        if len(tables) == 3:
                            row["pair"] = pair
                        yield row
            if phase_step:
                previous = phases
                previous_hz = a.freqs[cols[0]]


def join_frequencies(*tables):
    """Combine disjoint frequency samples into a pressure table in ascending order.

    Parameters
    ----------
    *tables : Table, str or Path
        Two or more tables with the same microphones, sources, sound speed and
        phase origin. The input order and the frequency order may differ.

    Returns
    -------
    Table
        Complex pressures at the stored frequencies. The result keeps the acoustic
        coordinates and convention. Mesh and solver settings remain in the inputs.
        Requested positions are kept only when all inputs record the same ones.
        If any input comes from frequency interpolation, the result has
        `attrs["frequency_interpolated"] = True`.

    Raises
    ------
    ValueError
        If a sample is incomplete, a frequency occurs twice, or the axes differ.
    """
    if len(tables) < 2:
        raise ValueError("provide at least two pressure tables")
    with ExitStack() as stack:
        opened = [stack.enter_context(_open(t)) for t in tables]
        first = opened[0][0]
        records = []
        incidence = "point" if first.sources is not None else "plane"
        for index, (table, done) in enumerate(opened):
            frequencies(table.freqs, table.attrs.get("c_sound", 343.))
            if _free_field(table) != _free_field(first):
                raise ValueError("cannot join free-field and scattering responses")
            _match(first, table, 0., joining=True)
            if _convention(table) != _convention(first):
                raise ValueError("pressure conventions differ between the tables")
            if not done.all():
                hz = table.freqs[np.flatnonzero(~done)[0]]
                raise ValueError(f"incomplete pressure table at {axis_value(hz)} Hz")
            _warn_selected(table, done, np.arange(len(table.freqs)))
            records.extend((hz, index, column) for column, hz in enumerate(table.freqs))
        records.sort()
        hz = np.array([row[0] for row in records])
        duplicate = np.flatnonzero(hz[1:] == hz[:-1])
        if duplicate.size:
            raise ValueError(f"duplicate frequency {axis_value(hz[duplicate[0]])} Hz")
        admittances = {complex(t.attrs.get("normalized_admittance", 0.))
                       for t, _ in opened if "setup_sha256" in t.attrs and "rho" not in t.attrs}
        if len(admittances) > 1:
            warnings.warn("The tables use different uniform boundary admittances. "
                          "Check the intended material at each frequency.", stacklevel=2)
        receivers = np.arange(len(first.positions))
        directions = np.arange(len(first.doa))
        dtype = np.result_type(np.complex64, *(t.p.dtype for t, _ in opened))
        p = np.empty((len(receivers), len(directions), len(hz)), dtype=dtype)
        for i, (_, index, column) in enumerate(records):
            table, done = opened[index]
            p[:, :, i] = _pressure(table, done, column, receivers, directions)
        keys = ("c_sound", "origin_shift", "convention", "normalized_directions",
                "rigid_plane_z")
        attrs = {k: first.attrs[k] for k in keys if k in first.attrs}
        attrs["incidence"] = incidence
        mode = first.attrs.get("receiver_mode")
        if mode is not None and all(t.attrs.get("receiver_mode") == mode for t, _ in opened):
            attrs["receiver_mode"] = mode
        if incidence == "point" and any(t.attrs.get("explicit_ranges") for t, _ in opened):
            attrs["explicit_ranges"] = True
        if any(table._frequency_interpolated for table, _ in opened):
            attrs["frequency_interpolated"] = True
            gap = max(table.attrs.get("interpolation_spacing_hz", 0.) for table, _ in opened)
            if gap:
                attrs["interpolation_spacing_hz"] = gap
        if "origin_shift" in attrs:
            attrs["origin_shift"] = np.array(attrs["origin_shift"], copy=True)
        if _free_field(first):
            attrs["mesh_type"] = "free_field"
            refs = {}
            for table, _ in opened:
                origin = table.attrs.get("plane_reference_m")
                if origin is not None:
                    for f in table.freqs:
                        refs[f] = origin.get(f) if isinstance(origin, dict) else origin
            if refs:
                common = next(iter(refs.values()))
                attrs["plane_reference_m"] = (common if len(refs) == len(hz)
                                              and all(r == common for r in refs.values()) else refs)
        sources = None if first.sources is None else first.sources.copy()
        rows = first._input_rows
        for table, _ in opened[1:]:
            if rows != table._input_rows and not np.array_equal(
                    first.original_microphones, table.original_microphones):
                rows = None
                break
        targets = first.requested_positions
        if targets is not None:
            if all(np.array_equal(targets, t.requested_positions) for t, _ in opened):
                targets = targets.copy()
            else:
                targets = None
        return Table(p, first.doa.copy(), hz, first.positions.copy(), attrs, sources,
                     requested_positions=targets, _input_rows=rows)


def compare_tables(table, reference, *, frequency=None, max_shift=1e-6, limits=None,
                   common=False, maxima=False, microphone=None, elevation=None, distance=None,
                   second_reference=None, phase_step=False):
    """Compare pairs of pressure tables by frequency, microphone and elevation.

    Parameters
    ----------
    table, reference : Table, str or Path
        Responses in memory or HDF5 files with matching channel and direction order.
        The reference supplies the denominator for relative differences.
    frequency : float, optional
        Select one stored frequency in Hz. All frequency grids must match by default.
    max_shift : float
        Maximum separation in metres between corresponding microphone positions.
    limits : tuple of three floats, optional
        Limits on the relative complex difference in percent and the 95th
        percentiles of absolute level and phase differences in dB and degrees.
        Adds a status field with the names of the exceeded limits, "undefined"
        for exact nulls, or "within" when all three criteria hold.
    common : bool
        Compare exact frequency matches in ascending order. Each grid must contain
        unique frequencies. Cannot be combined with `frequency`.
    maxima : bool
        Add the source number (from one), azimuth and both pressure magnitudes
        at the largest absolute complex, level and phase differences in each row.
        Ties use the first source in table order. Level and phase have no source
        number if no source gives a nonzero response in both tables.
    microphone : int, optional
        Select one microphone by its number in the output, starting at 1.
        The coordinate check still covers every microphone.
    elevation : float, optional
        Select one stored elevation in degrees. Source numbers retain their
        original positions in the table.
    distance : float, optional
        Select a point source distance in metres at the requested elevation.
        Required when that elevation has more than one source distance.
    second_reference : Table, str or Path, optional
        Compare all three pairs on the same samples. With `common=True`, use only
        frequencies present in all three tables.
    phase_step : bool
        Compare the phase changes between consecutive frequencies in increasing
        order. The three limits still apply to individual frequencies.

    Returns
    -------
    iterator of dict
        One row per pair, frequency, microphone (numbered from one) and elevation in degrees.
        Each row includes relative complex difference, RMS difference in percent of
        incident pressure, and the 95th percentile and maximum absolute differences
        in level (dB) and wrapped phase (degrees). Exact nulls in either response
        are counted and excluded from level and phase statistics. An undefined
        statistic is NaN. Files are read one frequency at a time.
        With a second reference, each selection yields three rows. The `pair` field
        is `table/reference`, `table/second_reference` or `reference/second_reference`.
        The right side supplies the denominator and the reference magnitudes.
        With `phase_step=True`, `step_from_hz` is the preceding frequency. The
        wrapped absolute differences in phase change are `phase_step_deg_p95` and
        `phase_step_deg_max`, with peak azimuth `phase_step_azimuth_deg`. They are
        NaN at the first frequency. `step_nulls` counts directions excluded because
        either table has zero pressure at either endpoint.
    """
    shift = np.asarray(max_shift)
    if shift.ndim or shift.dtype.kind not in "iuf" or not np.isfinite(shift) or shift < 0:
        raise ValueError("max_shift must be a finite nonnegative distance in metres")
    if frequency is not None:
        if common:
            raise ValueError("choose either frequency or common")
        frequency = frequencies([frequency])[0]
    if limits is not None:
        limits = np.asarray(limits)
        if (limits.shape != (3,) or limits.dtype.kind not in "iuf"
                or not np.isfinite(limits).all() or (limits < 0).any()):
            raise ValueError("limits must contain three finite nonnegative values")
    if microphone is not None:
        microphone = positive_count(microphone, "microphone")
    if distance is not None and elevation is None:
        raise ValueError("distance requires an elevation")
    inputs = (table, reference)
    if second_reference is not None:
        inputs += (second_reference,)
    return _compare(inputs, frequency, float(shift), limits, common, maxima, microphone, elevation,
                    distance, phase_step)


def _location(row):
    return (f"{axis_value(row['frequency_hz'])} Hz, microphone {row['microphone']}, "
            f"elevation {row['elevation_deg']:.6g} deg")


def _limit_details(row, limits):
    """Identify failed comparisons at one microphone and elevation."""
    details = []
    labels = ("relative pressure", "level (95th percentile)", "phase (95th percentile)")
    for key, limit, name, unit in zip(_LIMIT_KEYS, limits, labels, ("%", "dB", "deg")):
        value = row[key]
        if value > limit:
            actual, threshold = f"{value:.5g}", f"{limit:.5g}"
            if actual == threshold:
                actual, threshold = str(float(value)), str(float(limit))
            details.append(f"{name} {actual} {unit} > {threshold} {unit}")
    if row["nulls"]:
        details.append("undefined level and phase at zero pressure")
    pair = f", {row['pair']}" if "pair" in row else ""
    return f"{_location(row)}{pair}: " + ", ".join(details)


def main(argv=None):
    """Report the largest differences between pressure tables.

    Parameters
    ----------
    argv : list of str, optional
        Arguments after the compare command.

    Returns
    -------
    int
        Zero on success.
    """
    parser = argparse.ArgumentParser("stl2bem compare", description=__doc__)
    parser.add_argument("table", type=Path, help="pressure table")
    parser.add_argument("reference", type=Path, help="reference pressure table")
    parser.add_argument("--second_reference", type=Path,
                        help="compare each pair of the three tables on the same samples")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--frequency", type=float, help="select a single frequency in Hz")
    selection.add_argument("--common", action="store_true",
                           help="compare only frequencies present in every table")
    parser.add_argument("--max_shift", type=float, default=1e-6,
                        help="maximum microphone displacement in metres (default 1e-6)")
    parser.add_argument("--microphone", type=int, help="compare one microphone, numbered from 1")
    parser.add_argument("--elevation", type=float, help="compare one elevation in degrees")
    parser.add_argument("--distance", type=float,
                        help="point source distance in metres at the selected elevation")
    parser.add_argument("--limits", type=float, nargs=3, metavar=("PERCENT", "DB", "DEG"),
                        help="flag changes in relative pressure and in the 95th percentiles "
                             "of level and phase differences")
    parser.add_argument("--phase_step", action="store_true",
                        help="compare phase changes between successive frequencies")
    parser.add_argument("--maxima", action="store_true",
                        help="locate individual sources with the largest differences")
    parser.add_argument("--csv", type=Path, help="write all comparisons to a new CSV file")
    args = parser.parse_args(argv)
    metrics = [("relative_pct", "Relative complex difference", "%"),
               ("incident_rms_pct", "RMS difference relative to incident pressure", "%"),
               ("level_db_p95", "Level difference, 95th percentile", "dB"),
               ("phase_deg_p95", "Phase difference, 95th percentile", "deg")]
    if args.phase_step:
        metrics += [("phase_step_deg_p95", "Difference in phase change, 95th percentile", "deg"),
                    ("phase_step_deg_max", "Maximum difference in phase change", "deg")]
    detail = {}
    if args.maxima:
        metrics += [("peak_delta_pct", "Maximum pressure difference", "% of incident pressure"),
                    ("level_db_max", "Maximum level difference", "dB"),
                    ("phase_deg_max", "Maximum phase difference", "deg")]
        detail = {"peak_delta_pct": "peak", "level_db_max": "level", "phase_deg_max": "phase"}
    rows = compare_tables(args.table, args.reference, frequency=args.frequency,
                          max_shift=args.max_shift, limits=args.limits, common=args.common,
                          maxima=args.maxima, microphone=args.microphone,
                          elevation=args.elevation, distance=args.distance,
                          second_reference=args.second_reference, phase_step=args.phase_step)
    outside = set()
    reference_outside = set()
    lowest_outside = None
    relative_peaks = {}
    frequencies_seen = set()
    peak = {}
    nulls = 0
    step_nulls = 0
    shift = 0.
    try:
        first = next(rows)
        paths = [("Table", args.table), ("Reference", args.reference)]
        if args.second_reference is not None:
            paths.append(("Second reference", args.second_reference))
        for label, path in paths:
            with h5py.File(path, "r") as f:
                if mesh := _mesh_summary(f):
                    print(f"{label}: {mesh}")
        output = _csv_output(args.csv, first.keys()) if args.csv else nullcontext()
        with output as writer:
            for count, row in enumerate(chain([first], rows), 1):
                if writer:
                    writer.writerow(row.values())
                hz = row["frequency_hz"]
                frequencies_seen.add(hz)
                if args.limits is not None and row["status"] != "within":
                    outside.add(hz)
                    if lowest_outside is None or hz < lowest_outside["frequency_hz"]:
                        lowest_outside = row
                    if row.get("pair") == "reference/second_reference":
                        reference_outside.add(hz)
                if "pair" in row and np.isfinite(row["relative_pct"]):
                    old = relative_peaks.get(row["pair"])
                    if old is None or row["relative_pct"] > old["relative_pct"]:
                        relative_peaks[row["pair"]] = row
                shift = max(shift, row["shift_mm"])
                nulls += row["nulls"]
                step_nulls += row.get("step_nulls", 0)
                for key, _, _ in metrics:
                    if np.isfinite(row[key]) and (key not in peak or row[key] > peak[key][key]):
                        peak[key] = row
    except FileExistsError:
        raise SystemExit(f"{file_label(args.csv)} already exists") from None
    except OSError as exc:
        raise SystemExit(file_error(exc)) from None
    except (KeyError, StopIteration, IndexError):
        raise SystemExit("invalid or empty pressure table") from None
    if args.common:
        names = ", ".join(axis_value(hz) for hz in sorted(frequencies_seen)[:12])
        rest = f" and {len(frequencies_seen) - 12} more" if len(frequencies_seen) > 12 else ""
        print(f"Common frequencies ({len(frequencies_seen)}): {names} Hz{rest}")
    if args.microphone is not None:
        print(f"Microphone {args.microphone}")
    if args.elevation is not None:
        print(f"Elevation: {args.elevation:g} deg")
    if args.distance is not None:
        print(f"Source distance: {args.distance:g} m")
    comparisons = "comparison" if count == 1 else "comparisons"
    print(f"{count} {comparisons}, maximum microphone displacement {shift:.5g} mm")
    if args.second_reference is not None:
        print("Relative complex difference by pair")
        for _, _, pair in _PAIRS:
            row = relative_peaks.get(pair)
            if row is None:
                print(f"  {pair}: undefined")
            else:
                print(f"  {pair}: {row['relative_pct']:.5g} % at {_location(row)}")
        metrics = metrics[1:]
    for key, name, unit in metrics:
        if key in peak:
            row = peak[key]
            where = _location(row)
            if key.startswith("phase_step_"):
                where = f"{axis_value(row['step_from_hz'])} to {where}"
                if key == "phase_step_deg_max":
                    where += f", azimuth {row['phase_step_azimuth_deg']:.6g} deg"
            if "pair" in row:
                where += f", {row['pair']}"
            if key in detail:
                tag = detail[key]
                where += (f", azimuth {row[tag + '_azimuth_deg']:.6g} deg"
                          f" (source {row[tag + '_source']})")
            print(f"{name}: {row[key]:.5g} {unit} at {where}")
            if key in detail:
                left, right = row.get("pair", "table/reference").split("/")
                print(f"  Magnitudes: {left} {row[tag + '_magnitude']:.6g}, "
                      f"{right} {row[tag + '_reference_magnitude']:.6g}")
        else:
            print(f"{name}: undefined")
    if args.limits is not None:
        if args.phase_step:
            print("Limits apply to individual frequencies only.")
        scope = ("at every microphone and elevation"
                 if args.microphone is None and args.elevation is None else "for the selection")
        if args.second_reference is not None:
            scope = f"for all three pairs {scope}"
        print(f"Within limits {scope}: "
              f"{len(frequencies_seen) - len(outside)} of {len(frequencies_seen)} frequencies")
        if lowest_outside is not None:
            print("Lowest frequency outside limits or undefined:",
                  _limit_details(lowest_outside, args.limits))
        for title, values in (("Outside limits or undefined", outside),
                              ("References outside limits or undefined", reference_outside)):
            if values:
                names = ", ".join(axis_value(hz) for hz in sorted(values)[:12])
                rest = f" and {len(values) - 12} more" if len(values) > 12 else ""
                print(f"{title}: {names} Hz{rest}")
    if step_nulls:
        print(f"Phase changes exclude {step_nulls} samples with zero pressure at either endpoint.")
    if nulls:
        unit = ("sample pairs with zero pressure" if args.second_reference
                else "zero-pressure samples")
        print(f"Level and phase exclude {nulls} {unit}.")
    if args.csv:
        unit = "row" if count == 1 else "rows"
        print(f"Saved {count} {unit} to {file_label(args.csv)}")
    return 0
