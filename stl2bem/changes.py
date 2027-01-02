"""Signed changes between designs at fixed observation points."""
from __future__ import annotations

import argparse
import warnings
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path

import numpy as np

from .comparison import (_frequency_indices, _match, _open, _pressure, _warn_selected)
from ._inputs import axis_value, distinct_sources, unmasked
from ._metadata import file_label
from .analysis import Table
from .report import _azimuths, _csv_output


def _bounds(p):
    p = np.asarray(p)
    magnitudes = np.hypot(p.real, p.imag)
    return magnitudes.min(axis=0), magnitudes.max(axis=0)


def _level_change(after, before):
    # Divide first so a tenfold gain gives exactly 20 dB even for 7 to 70.
    with np.errstate(over="ignore", under="ignore"):
        ratio = after / before
    outside = ~np.isfinite(ratio) | (ratio < np.finfo(float).tiny)
    result = 20 * np.log10(np.where(outside, 1., ratio))
    if outside.any():
        result[outside] = 20 * (np.log10(after[outside]) - np.log10(before[outside]))
    return result


def _levels(p, q, floor):
    """Report q relative to p, including all cross-mesh magnitude ratios."""
    a, b = _bounds(p)
    c, d = _bounds(q)
    valid = (a > floor) & (c > floor)
    delta = q[0] - p[0]
    if not np.isfinite(delta).all() or not (np.isfinite(b).all() and np.isfinite(d).all()):
        raise ValueError("pressure change exceeds the supported numeric range")
    db, phase, low, high = np.full((4, *a.shape), np.nan)
    x, y = p[0][valid], q[0][valid]
    db[valid] = _level_change(np.hypot(y.real, y.imag), np.hypot(x.real, x.imag))
    phase[valid] = (np.angle(y, deg=True) - np.angle(x, deg=True) + 180) % 360 - 180
    low[valid] = _level_change(c[valid], b[valid])
    high[valid] = _level_change(d[valid], a[valid])
    return delta, db, phase, low, high


def _status(low, high, threshold):
    if not np.isfinite(low):
        return "weak"
    if threshold is None:
        return "observed"
    # Flag changes within one observed spread of a decision boundary.
    spread = high - low
    if low - spread > threshold:
        return "sampled_increase"
    if high + spread < -threshold:
        return "sampled_decrease"
    if low - spread >= -threshold and high + spread <= threshold:
        return "sampled_within"
    return "recheck"


def _distinct(items):
    seen = set()
    for item in items:
        if isinstance(item, Table):
            key = ("memory", id(item))
        else:
            stat = Path(item).stat()
            key = ("file", stat.st_dev, stat.st_ino)
        if key in seen:
            raise ValueError("use a different table for every input when checking meshes")
        seen.add(key)


def _settings(table):
    if len(np.unique(table.freqs)) != len(table.freqs):
        raise ValueError("design changes require unique frequencies")
    grid = table.sources if table.sources is not None else table._wave_directions
    if not distinct_sources(grid):
        raise ValueError("design changes require unique point sources or plane-wave directions")
    origin = np.asarray(table.attrs.get("origin_shift", np.zeros(3)))
    if origin.shape != (3,) or origin.dtype.kind not in "iuf" or not np.isfinite(origin).all():
        raise ValueError("origin_shift must have three finite coordinates")
    if not _number(table.attrs.get("c_sound", 343.), "c_sound"):
        raise ValueError("c_sound must be positive")
    mode = table.attrs.get("receiver_mode")
    if isinstance(mode, bytes):
        mode = mode.decode()
    if mode is not None and not isinstance(mode, str):
        raise ValueError("receiver_mode must be a string")
    return mode, table.attrs.get("rigid_plane_z")


def _identifier(table, field):
    key = table.attrs.get(field)
    if isinstance(key, bytes):
        key = key.decode()
    if key is not None and (not isinstance(key, str) or not key):
        raise ValueError(f"invalid {field}")
    return key


def _check_setups(tables):
    seen = set()
    for table in tables:
        key = _identifier(table, "setup_sha256")
        if key is not None:
            if key in seen:
                raise ValueError("a check repeats the same solver setup")
            seen.add(key)
    # A pair can compare two materials on a common mesh. Its check needs a new mesh.
    meshes = set()
    for i in range(0, len(tables), 2):
        pair = {_identifier(t, "mesh_sha256") for t in tables[i:i+2]}
        if any(key is not None and key in meshes for key in pair):
            raise ValueError("a check uses the same mesh as an earlier pair")
        meshes.update(pair)
    if None in meshes:
        warnings.warn("Missing mesh identifiers. Check that each pair uses new meshes.",
                      RuntimeWarning, stacklevel=5)


def _number(value, label):
    value = unmasked(value, label)
    if (np.asarray(value).dtype.kind not in "iuf" or np.ndim(value)
            or not np.isfinite(float(value)) or value < 0):
        raise ValueError(f"{label} must be a nonnegative finite number")
    return float(value)


@contextmanager
def _open_pressure(item):
    """Reject missing datasets and text that could be converted to numbers."""
    with ExitStack() as stack:
        try:
            t, done = stack.enter_context(_open(item))
            kind = t.p.dtype.kind
        except (KeyError, TypeError, IndexError, AttributeError) as exc:
            raise ValueError("invalid pressure table or missing dataset") from exc
        if kind not in "iufc":
            raise ValueError("pressure samples must be numeric")
        yield t, done


@contextmanager
def _matched(inputs, frequency, max_shift, *, receivers=None):
    """Open compatible tables and read one common frequency at a time."""
    if len(inputs) > 2:
        _distinct(inputs)
    with ExitStack() as stack:
        opened = [stack.enter_context(_open_pressure(item)) for item in inputs]
        tables = [t for t, _ in opened]
        if len(tables) > 2:
            _check_setups(tables)
        base = tables[0]
        settings = _settings(base)
        shift = np.zeros(len(base.positions))
        for i, t in enumerate(tables):
            if i and _settings(t) != settings:
                raise ValueError("receiver_mode or rigid_plane_z differs between the tables")
            for other in tables[:i]:
                shift = np.maximum(shift, _match(t, other, max_shift))
        indices = _frequency_indices(tables, frequency, False, False)
        for (t, done), cols in zip(opened, indices):
            if not done[cols].all():
                raise ValueError("incomplete pressure table at a selected frequency")
            _warn_selected(t, done, cols)

        def samples():
            rows = np.arange(len(base.positions)) if receivers is None else np.asarray(receivers)
            sources = np.arange(len(base.doa))
            for cols in zip(*indices):
                values = [_pressure(t, done, col, rows, sources)
                          for (t, done), col in zip(opened, cols)]
                yield base.freqs[cols[0]], values

        yield tables, shift, samples()


def design_changes(before, after, *, checks=(), threshold_db=None, floor=0.,
                   frequency=None, max_shift=1e-6):
    """Compare complex pressures at each microphone, source and frequency.

    Parameters
    ----------
    before, after : Table or path
        Responses of the original and modified designs in a common frame.
    checks : iterable of pairs, optional
        Additional (before, after) tables, e.g. on finer meshes. Supply the same
        physical cases and receiver definitions at each resolution. Use distinct
        tables and solver setups throughout. Each pair needs new meshes. Missing
        mesh identifiers trigger a warning.
    threshold_db : float, optional
        With at least one check pair, classify the range across all pairings.
        For the decision only, extend each end by the width of the range.
        Return "recheck" if the extended interval crosses either threshold.
        The sampled_increase, sampled_decrease and sampled_within labels
        describe only these tables. A finer mesh can even reverse the sign.
        Without a threshold, return observations only.
    floor : float, optional
        Minimum usable magnitude relative to incident pressure at the origin.
        If any sample is at or below this value, omit ratios and phase.
    frequency : float, optional
        Restrict the comparison to one stored frequency in Hz.
    max_shift : float, optional
        Maximum microphone displacement in metres between any two inputs.

    Yields
    ------
    dict
        Complex pressure components, signed level and phase changes of the
        first pair, range over all mesh pairings and status. The range describes
        the supplied samples only. It is not a bound on discretization error.
    """
    floor = _number(floor, "floor")
    max_shift = _number(max_shift, "max_shift")
    inputs = [before, after]
    for first, second in checks:
        inputs.extend([first, second])
    if threshold_db is not None:
        threshold_db = _number(threshold_db, "threshold_db")
        if len(inputs) == 2:
            raise ValueError("a threshold requires at least one additional pair of tables")
    if frequency is not None:
        frequency = _number(frequency, "frequency")
    with _matched(inputs, frequency, max_shift) as (tables, shift, samples):
        base = tables[0]
        az, el = base.az_el
        az = _azimuths(az)
        radii = None if base.sources is None else np.linalg.norm(base.sources, axis=1)
        for hz, values in samples:
            delta, db, phase, low, high = _levels(values[::2], values[1::2], floor)
            for i, j in np.ndindex(delta.shape):
                p, q = values[0][i, j], values[1][i, j]
                x, y, z = base.positions[i]
                yield dict(microphone=i + 1, source=j + 1, frequency_hz=hz,
                           azimuth_deg=az[j], elevation_deg=el[j],
                           distance_m=None if radii is None else radii[j],
                           x_m=x, y_m=y, z_m=z, max_shift_m=shift[i],
                           before_real=p.real, before_imag=p.imag,
                           after_real=q.real, after_imag=q.imag,
                           change_real=delta[i, j].real, change_imag=delta[i, j].imag,
                           change_db=db[i, j], phase_deg=phase[i, j],
                           min_db=low[i, j], max_db=high[i, j],
                           pairs=len(tables) // 2, threshold_db=threshold_db, floor=floor,
                           status=_status(low[i, j], high[i, j], threshold_db))


def main(argv=None):
    """Write directional changes and show the largest observed level change."""
    parser = argparse.ArgumentParser("stl2bem changes", description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--check", type=Path, nargs=2, action="append", default=[],
                        metavar=("BEFORE", "AFTER"), help="additional mesh pair (repeatable)")
    parser.add_argument("--threshold-db", type=float, help="level change threshold with --check")
    parser.add_argument("--floor", type=float, default=0., help="minimum usable pressure magnitude")
    parser.add_argument("--frequency", type=float, help="a stored frequency in Hz")
    parser.add_argument("--csv", type=Path, help="new CSV file for all samples")
    args = parser.parse_args(argv)
    try:
        return _report(args)
    except FileExistsError:
        raise SystemExit(f"{file_label(args.csv)} already exists") from None
    except (KeyError, TypeError, IndexError):
        raise SystemExit("invalid pressure table") from None


def _report(args):
    rows = design_changes(args.before, args.after, checks=args.check,
                          threshold_db=args.threshold_db, frequency=args.frequency,
                          floor=args.floor)
    counts = {}
    largest = None
    with closing(rows), ExitStack() as stack:
        writer = None
        for row in rows:
            if args.csv and writer is None:
                writer = stack.enter_context(_csv_output(args.csv, row.keys()))
            if writer:
                writer.writerow(row.values())
            status = row["status"]
            counts[status] = counts.get(status, 0) + 1
            if status != "weak" and (largest is None or
                                     abs(row["change_db"]) > abs(largest["change_db"])):
                largest = row
    print("After relative to before, sampled points only")
    if args.threshold_db is not None:
        print(f"Threshold {args.threshold_db:g} dB across {1 + len(args.check)} pairs. "
              "Finer meshes can change the result, including its sign.")
    print("  ".join(f"{key} {counts[key]}" for key in sorted(counts)))
    if largest is not None:
        print("Largest absolute level change in the first pair")
        radius = largest["distance_m"]
        distance = "" if radius is None else f", distance {axis_value(radius)} m"
        hz = axis_value(largest["frequency_hz"])
        print(f"{largest['change_db']:+.5g} dB at {hz} Hz, microphone {largest['microphone']}, "
              f"source {largest['source']}, azimuth {largest['azimuth_deg']:g}, "
              f"elevation {largest['elevation_deg']:g}{distance} ({largest['status']})")
    if args.csv:
        print(f"Saved {sum(counts.values())} rows to {file_label(args.csv)}")
    return 0
