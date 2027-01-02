"""Pressure ratios between two microphones and their changes across designs."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
from fractions import Fraction
from pathlib import Path

import numpy as np

from ._inputs import axis_value, positive_count
from ._metadata import file_label
from .changes import _matched, _number, _status
from .report import _azimuths, _csv_output


def _receivers(table, mic, ref, shift):
    """Identify the two points in the first table's phase frame."""
    original = table.original_microphones
    requested = table.requested_positions
    row = dict(microphone=mic + 1, reference=ref + 1)
    for label, index in (("mic", mic), ("reference", ref)):
        if index >= len(table.positions):
            raise ValueError(f"{label} {index + 1} exceeds the number of microphones")
        key = "original_microphone" if label == "mic" else "original_reference"
        row[key] = None if original is None else original[index]
        for k, axis in enumerate("xyz"):
            row[f"{label}_{axis}_m"] = table.positions[index, k]
            row[f"{label}_requested_{axis}_m"] = None if requested is None else requested[index, k]
        row[f"{label}_shift_m"] = shift[index]
    for axis, offset in zip("xyz", table.attrs.get("origin_shift", np.zeros(3))):
        row[f"origin_shift_{axis}_m"] = offset
    return row


def _phase(product):
    degrees = np.angle(product, deg=True)
    degrees[degrees == 180.] = -180.
    return degrees


def _product(a, b):
    # Round both terms before subtraction so identical products cancel exactly.
    z = np.empty_like(a)
    with np.errstate(under="ignore"):
        z.real = a.real * b.real + a.imag * b.imag
        z.imag = a.imag * b.real - a.real * b.imag
    return z


def _scaled(p, floor):
    """Scale each pressure independently by a power of two before division."""
    exponent = np.frexp(np.maximum(abs(p.real), abs(p.imag)))[1]
    scaled = np.empty_like(p)
    with np.errstate(over="ignore", under="ignore"):
        valid = np.hypot(p.real, p.imag) > floor
        np.ldexp(p.real, -exponent, out=scaled.real)
        np.ldexp(p.imag, -exponent, out=scaled.imag)
    scaled[~valid] = 1.
    return scaled, exponent, valid


def _power(z):
    # Scaling keeps one component at least 0.5. Its partner can still be tiny.
    with np.errstate(under="ignore"):
        return z.real * z.real + z.imag * z.imag


def _level(numerator, denominator, difference):
    # Normalize the quotient before taking logs. For example, 1/7 and 3/21
    # must give the same level despite different input exponents.
    fraction, exponent = np.frexp(numerator / denominator)
    exponent += 2 * difference
    shift = np.clip(exponent, -1021, 1023)
    power = np.ldexp(fraction, shift)
    return 10 * (np.log10(power) + (exponent - shift) * np.log10(2.))


def _exact_power(z):
    """Squared pressure as two integers. Both denominators are powers of two."""
    a, x = float(z.real).as_integer_ratio()
    b, y = float(z.imag).as_integer_ratio()
    scale = max(x, y)
    return (a * (scale // x))**2 + (b * (scale // y))**2, scale**2


def _relative_levels(mic, ref, difference, valid, p, q):
    """Express all ratios relative to the first before table, prior to taking logs."""
    # Keeping a common reference preserves extrema when another mesh is added.
    level = _level(mic * ref[0], ref * mic[0], difference - difference[0])
    level[~(valid & valid[0])] = np.nan

    # Near unity even the power products can round to the same value.
    # Evaluate the fractional change exactly before using log1p. The cutoff
    # chooses the calculation, never the outcome of a comparison.
    near = abs(level) < 1e-11
    near[0] = False
    near &= (p != p[0]) | (q != q[0])
    if near.any():
        q = np.broadcast_to(q, p.shape)

        def ratio(key):
            a, x = _exact_power(p[key])
            b, y = _exact_power(q[key])
            return Fraction(a * y, b * x)

        for key in zip(*np.nonzero(near)):
            gain = ratio(key) / ratio((0,) + key[1:])
            delta = float(gain - 1)
            with np.errstate(under="ignore"):
                level[key] = (10 / np.log(10.)) * np.log1p(delta)
    return level


def _ratios(values, mic, ref, floor):
    """Compute each ratio on (table, source) axes before comparing meshes."""
    p = np.stack([v[[mic, ref]] for v in values])
    scaled, exponent, valid = _scaled(p, floor)
    usable = valid.all(axis=1)
    difference = exponent[:, 0] - exponent[:, 1]
    numerator, denominator = scaled[:, 0], scaled[:, 1]
    with np.errstate(over="ignore", under="ignore"):
        product = _product(numerator, denominator)
        power = _power(denominator)
        real = np.ldexp(product.real / power, difference)
        imag = np.ldexp(product.imag / power, difference)
        mic_power = _power(numerator)
        level = _level(mic_power, power, difference)
    for array in (real, imag, level, product):
        array[~usable] = np.nan
    relative = None
    if len(values) > 1:
        relative = _relative_levels(mic_power, power, difference, usable, p[:, 0], p[:, 1])
    outside = np.isinf(real) | np.isinf(imag) | ((real == 0) & (imag == 0))
    if outside.any():
        real = np.where(outside, None, real)
        imag = np.where(outside, None, imag)
    fields = dict(mic_real=p[:, 0].real, mic_imag=p[:, 0].imag,
                  reference_real=p[:, 1].real, reference_imag=p[:, 1].imag,
                  ratio_real=real, ratio_imag=imag, db=level, phase_deg=_phase(product))
    return fields, product, relative


def _ratio_range(levels):
    """Return the range over all cross-mesh differences of ratio levels in dB."""
    before, after = levels[::2], levels[1::2]
    return after.min(axis=0) - before.max(axis=0), after.max(axis=0) - before.min(axis=0)


def _ratio_bounds(values, rows, reference, floor):
    """Share the reference across receivers without forming complex ratios."""
    reference_values = np.stack([v[[reference]] for v in values])
    ref, y, usable = _scaled(reference_values, floor)
    # Limit temporary storage to 32768 pressures or one row across all tables.
    size = max(1, 32768 // (len(values) * values[0].shape[1]))
    bounds = np.empty((2, len(rows), values[0].shape[1]))
    for start in range(0, len(rows), size):
        part = slice(start, start + size)
        pressures = np.stack([v[rows[part]] for v in values])
        mic, x, valid = _scaled(pressures, floor)
        level = _relative_levels(_power(mic), _power(ref), x - y, valid & usable,
                                 pressures, reference_values)
        bounds[:, part] = _ratio_range(level)
    return bounds


def _columns(values, mic, ref, floor):
    """Return one vector per output column at the selected frequency."""
    fields, product, relative = _ratios(values, mic, ref, floor)
    columns = {}
    for i, label in enumerate(("before", "after")):
        for name, data in fields.items():
            columns[f"{label}_{name}"] = data[i] if i < len(values) else None
    if len(values) == 1:
        columns.update(change_db=None, phase_deg=fields["phase_deg"][0], min_db=None, max_db=None)
    else:
        low, high = _ratio_range(relative)
        change = relative[1]
        angle = _phase(_product(product[1], product[0]))
        change[np.isnan(low)] = angle[np.isnan(low)] = np.nan
        columns.update(change_db=change, phase_deg=angle, min_db=low, max_db=high)
    return columns


def pressure_ratios(before, after=None, *, microphone, reference, checks=(), threshold_db=None,
                    frequency=None, floor=0., max_shift=1e-6):
    """Measure microphone pressure relative to a reference at each source and frequency.

    Parameters
    ----------
    before, after : Table or path
        Pressure tables in a common coordinate frame. Omit after to report
        the ratio in before alone.
    microphone, reference : int
        Distinct one-based row numbers in each table, numerator first.
    checks : iterable of pairs, optional
        Additional (before, after) tables for the same designs on new meshes.
    threshold_db : float, optional
        Classify the change in ratio level with at least one check pair.
        Extend both ends of the observed range by its width for this test.
    frequency : float, optional
        Select one stored frequency in Hz.
    floor : float, optional
        Omit a ratio when either pressure magnitude is at or below this value
        relative to incident pressure at the origin.
    max_shift : float, optional
        Maximum displacement in metres for each microphone between any two tables.

    Yields
    ------
    dict
        Positions in the first table, complex pressures and ratios, levels
        in dB and phases in degrees in [-180, 180). With two designs,
        change_db and phase_deg describe the after ratio divided by the
        before ratio. With one design, phase_deg is the ratio phase.
        The range min_db to max_db uses all combinations of before and
        after meshes. A weak pressure in any table suppresses the comparison.
        Ratios outside the range of complex double precision have empty
        real and imaginary components but retain their level and phase.
    """
    mic = positive_count(microphone, "microphone") - 1
    ref = positive_count(reference, "reference") - 1
    if mic == ref:
        raise ValueError("microphone and reference must be different")
    floor = _number(floor, "floor")
    max_shift = _number(max_shift, "max_shift")
    if frequency is not None:
        frequency = _number(frequency, "frequency")
    inputs = [before] if after is None else [before, after]
    for first, second in checks:
        if after is None:
            raise ValueError("checks require an after table")
        inputs.extend((first, second))
    pairs = len(inputs) // 2
    if threshold_db is not None:
        threshold_db = _number(threshold_db, "threshold_db")
        if pairs < 2:
            raise ValueError("a threshold requires at least one additional pair of tables")
    rows = sorted((mic, ref))
    with _matched(inputs, frequency, max_shift, receivers=rows) as (tables, shift, samples):
        base = tables[0]
        points = _receivers(base, mic, ref, shift)
        az, el = base.az_el
        az = _azimuths(az)
        radii = None if base.sources is None else np.linalg.norm(base.sources, axis=1)
        for hz, values in samples:
            columns = _columns(values, rows.index(mic), rows.index(ref), floor)
            for j in range(len(az)):
                row = dict(points, source=j + 1, frequency_hz=hz, azimuth_deg=az[j],
                           elevation_deg=el[j], distance_m=None if radii is None else radii[j])
                for key, data in columns.items():
                    row[key] = data[j] if data is not None else None
                low = row["min_db"] if pairs else row["before_db"]
                high = row["max_db"] if pairs else row["before_db"]
                row.update(pairs=pairs, threshold_db=threshold_db, floor=floor,
                           status=_status(low, high, threshold_db))
                yield row


def main(argv=None):
    """Print a pressure ratio summary and optionally write the samples as CSV.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments following the ratio command.

    Returns
    -------
    int
        Zero on success.
    """
    parser = argparse.ArgumentParser("stl2bem ratio", description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path, nargs="?", help="compare ratios with this design")
    parser.add_argument("--mic", type=int, required=True, help="numerator microphone (one-based)")
    parser.add_argument("--reference", type=int, required=True,
                        help="denominator microphone (one-based)")
    parser.add_argument("--check", type=Path, nargs=2, action="append", default=[],
                        metavar=("BEFORE", "AFTER"), help="additional mesh pair (repeatable)")
    parser.add_argument("--threshold-db", type=float, help="ratio change threshold with --check")
    parser.add_argument("--floor", type=float, default=0., help="minimum usable pressure magnitude")
    parser.add_argument("--frequency", type=float, help="one stored frequency in Hz")
    parser.add_argument("--max-shift", type=float, default=1e-6,
                        help="maximum receiver displacement in metres (default 1e-6)")
    parser.add_argument("--csv", type=Path, help="new CSV file for all samples")
    args = parser.parse_args(argv)
    try:
        return _report(args)
    except FileExistsError:
        raise SystemExit(f"{file_label(args.csv)} already exists") from None
    except (KeyError, TypeError, IndexError):
        raise SystemExit("invalid pressure table") from None


def _report(args):
    rows = pressure_ratios(args.before, args.after, microphone=args.mic, reference=args.reference,
                           checks=args.check, threshold_db=args.threshold_db, floor=args.floor,
                           frequency=args.frequency, max_shift=args.max_shift)
    key = "before_db" if args.after is None else "change_db"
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
            if status != "weak" and (largest is None or abs(row[key]) > abs(largest[key])):
                largest = row
    print(f"Microphone {args.mic} relative to microphone {args.reference}, sampled points only")
    if args.threshold_db is not None:
        print(f"Threshold {args.threshold_db:g} dB across {1 + len(args.check)} pairs. "
              "Finer meshes can change the result, including its sign.")
    print("  ".join(f"{name} {counts[name]}" for name in sorted(counts)))
    if largest is not None:
        if args.after is None:
            print("Largest absolute level difference between microphones")
        else:
            print("Largest absolute change in ratio level, after relative to before (first pair)")
        radius = largest["distance_m"]
        distance = "" if radius is None else f", distance {axis_value(radius)} m"
        hz = axis_value(largest["frequency_hz"])
        print(f"{largest[key]:+.6g} dB, phase {largest['phase_deg']:+.6g} deg at {hz} Hz, "
              f"source {largest['source']}, azimuth {largest['azimuth_deg']:g}, "
              f"elevation {largest['elevation_deg']:g}{distance} ({largest['status']})")
        for label in ("before", "after"):
            real, imag = largest[f"{label}_ratio_real"], largest[f"{label}_ratio_imag"]
            if real is not None:
                print(f"  {label} ratio {real:.6g}{imag:+.6g}j")
    if args.csv:
        print(f"Saved {sum(counts.values())} rows to {file_label(args.csv)}")
    return 0
