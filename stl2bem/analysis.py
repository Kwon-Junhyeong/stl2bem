"""Read pressure tables, compute free-field responses and estimate localization errors."""
from __future__ import annotations

from dataclasses import dataclass, field

import h5py
import numpy as np

from ._inputs import coordinates, directions, elevation_groups, frequencies, positive_count
from ._table_io import frequency_status, read_pressure
from .bem_core import direction_grid


@dataclass
class Table:
    """Pressure responses for R receivers, D directions and F frequencies.

    Attributes
    ----------
    p : ndarray of complex, shape (R, D, F)
        Complex pressure relative to the incident pressure at the origin.
    doa : ndarray, shape (D, 3)
        Unit vectors towards the sources.
    freqs : ndarray, shape (F,)
        Frequencies [Hz].
    positions : ndarray, shape (R, 3)
        Receiver positions [m].
    attrs : dict
        Table metadata.
    sources : ndarray, shape (D, 3), optional
        Positions of the point sources [m] (near field). None for plane waves.
    """

    p: np.ndarray
    doa: np.ndarray
    freqs: np.ndarray
    positions: np.ndarray
    attrs: dict = field(default_factory=dict)
    sources: np.ndarray | None = None

    @property
    def az_el(self):
        """Azimuth and elevation of every direction, in degrees."""
        x, y, z = self.doa.T
        az = np.degrees(np.arctan2(y, x)) % 360
        el = np.degrees(np.arctan2(z, np.hypot(x, y)))
        return az, el

    @property
    def level_db(self):
        """Pressure level relative to the incident pressure at the origin, shape (R, D, F).

        The level is 20 log10(abs(p)) in dB. Zero pressure gives negative infinity.
        """
        level = np.hypot(self.p.real, self.p.imag, dtype=np.float64)
        with np.errstate(divide="ignore"):
            np.log10(level, out=level)
        level *= 20
        return level

    def response(self, frequency, azimuth, elevation=0, *, distance=None):
        """Return the complex pressure at each microphone for one stored source and frequency.

        Parameters
        ----------
        frequency : float
            Frequency in Hz.
        azimuth : float
            Source azimuth in degrees from +x towards +y.
        elevation : float
            Elevation in degrees above the xy plane, from -90 to 90.
        distance : float, optional
            Distance from the origin in metres for point sources on the same ray.

        Returns
        -------
        ndarray of complex, shape (R,)
            Pressure relative to the incident pressure at the origin, in channel order.

        Raises
        ------
        ValueError
            If the requested frequency or source is absent or ambiguous.
        """
        hz = _scalar(frequency, "frequency")
        az = _scalar(azimuth, "azimuth") % 360
        el = _scalar(elevation, "elevation")
        direction = direction_grid(az, el)[0]
        if not self.freqs.size or not self.doa.size:
            raise ValueError("the table has no frequencies or directions")
        f = np.flatnonzero(_band_mask(self.freqs, (hz, hz)))
        if not f.size:
            nearest = self.freqs[np.argmin(abs(self.freqs.astype(np.float64) - hz))]
            raise ValueError(f"{hz:.15g} Hz is absent. Nearest frequency: {nearest:.15g} Hz")

        # Direction cosines are stored as float32, including repeated poles.
        match = np.isclose(self.doa, direction, rtol=np.finfo(np.float32).eps / 2,
                           atol=16 * np.finfo(float).eps)
        d = np.flatnonzero(match.all(axis=1))
        if not d.size:
            nearest = np.argmin(angle_between(self.doa, direction))
            a, e = self.az_el
            raise ValueError(f"({az:g}, {el:g}) deg is absent. Nearest direction: "
                             f"({a[nearest]:.8g}, {e[nearest]:.8g}) deg")
        if self.sources is not None:
            d = _source_indices(self.sources, d, distance)
        elif distance is not None:
            raise ValueError("distance applies only to point sources")
        result = self.p[:, d[0], f[0]]
        if d.size > 1 or f.size > 1:
            values = self.p[:, d[:, None], f]
            if not np.allclose(values, result[:, None, None], rtol=0, atol=1e-12):
                raise ValueError("duplicate entries disagree. Use Table.select to choose one")
        return result

    def interpolate_frequencies(self, freqs, *, rational_order=None) -> "Table":
        """Estimate complex pressures at frequencies within the sampled range.

        Parameters
        ----------
        freqs : float or array_like
            Requested frequencies in Hz, in output order.
        rational_order : int, optional
            Fit a common denominator of degree m and a numerator of degree m + 2
            per response. Requires at least m + 4 frequencies and enough independent
            responses to determine the denominator. Omit for cubic splines.

        Returns
        -------
        Table
            Responses at the original receivers and sources. The input frequencies
            are stored in `attrs["frequency_nodes_hz"]`.

        Raises
        ------
        ValueError
            If fewer than four frequencies are available, they are not strictly
            increasing, the requested frequencies extend outside the table, or the
            rational fit is underdetermined or singular at an evaluation point.

        Notes
        -----
        Cubic splines interpolate the real and imaginary parts separately.
        The optional rational fit uses all channels and directions together.
        At stored frequencies both methods return the original samples.
        Check intermediate frequencies against independent solves. A resonance
        between two samples can go undetected.
        """
        from scipy.interpolate import CubicSpline

        f, p = _pressure_grid(self)
        if f.size < 4 or (np.diff(f) <= 0).any():
            raise ValueError("interpolation requires at least four increasing frequencies")
        target = frequencies(np.atleast_1d(freqs))
        if target.min() < f[0] or target.max() > f[-1]:
            raise ValueError(f"requested frequencies must be within {f[0]:g} to {f[-1]:g} Hz")

        result = np.empty((*p.shape[:2], target.size), dtype=np.complex128)
        index = np.searchsorted(f, target)
        stored = f[index] == target
        missing = target[~stored]
        for channel, out in zip(p, result):
            out[:, stored] = channel[:, index[stored]]
            if rational_order is None and missing.size:
                spline = CubicSpline(f, channel, axis=-1, extrapolate=False)
                out[:, ~stored] = spline(missing)
        if rational_order is not None:
            order = positive_count(rational_order, "rational_order")
            if f.size < order + 4:
                raise ValueError(f"rational_order={order} requires at least {order + 4} samples")
            if missing.size:
                _rational_estimate(f, p, missing, order, result, ~stored)

        keys = ("c_sound", "origin_shift", "convention", "incidence", "azimuth_step_deg")
        attrs = {k: self.attrs[k] for k in keys if k in self.attrs}
        if self.attrs.get("mesh_type") == "free_field":
            attrs["mesh_type"] = "free_field"
        attrs["frequency_nodes_hz"] = f.copy()
        if rational_order is not None:
            attrs["frequency_rational_order"] = order
        sources = None if self.sources is None else self.sources.copy()
        return Table(result, self.doa.copy(), target.copy(), self.positions.copy(), attrs, sources)

    @property
    def _frequency_interpolated(self):
        return "frequency_nodes_hz" in self.attrs or self.attrs.get("frequency_interpolated", False)

    def suggest_frequency_checks(self, freqs, *, count, min_spacing=0., rational_order=None,
                                 scales=(1., .1, 1.)):
        """Select frequencies for direct solves where two interpolants disagree most.

        Parameters
        ----------
        freqs : array_like
            Candidate frequencies in Hz within the sampled band. Repeated values
            and frequencies already in the table are skipped.
        count : int
            Maximum number of frequencies to return.
        min_spacing : float
            Minimum separation in Hz between selected checks.
        rational_order : int, optional
            Compare rational fits of degrees m and m - 1 in the denominator.
            Requires m of at least two. Omit to compare cubic and linear interpolation.
        scales : tuple of three floats
            Positive scales for relative complex difference in percent, level
            difference in dB and phase difference in degrees.

        Returns
        -------
        ndarray
            Frequencies in Hz, highest priority first. Ties favor lower frequencies.
            Fewer than `count` may remain after filtering.

        Raises
        ------
        ValueError
            If the candidates fall outside the band, the input table already
            contains frequency estimates or either fit cannot be determined.

        Notes
        -----
        At each microphone and elevation, divide the relative difference and the
        95th percentiles of absolute level and phase differences by their scales.
        The largest of these ratios sets the priority. The degree m fit supplies
        the reference pressure when requested. Otherwise the spline is the reference.
        Exact nulls take priority over finite scores.
        Both fits can miss the same resonance. Compare with direct solves before
        using the interpolated pressures.
        """
        if self._frequency_interpolated:
            raise ValueError("use the original samples to select frequency checks")
        order = None
        if rational_order is not None:
            order = positive_count(rational_order, "rational_order")
            if order < 2:
                raise ValueError("frequency checks require rational_order of at least two")
        count = positive_count(count, "count")
        spacing = _scalar(min_spacing, "min_spacing")
        if spacing < 0:
            raise ValueError("min_spacing must be nonnegative")
        scales = np.asarray(scales)
        if (scales.shape != (3,) or scales.dtype.kind not in "iuf"
                or not np.isfinite(scales).all() or (scales <= 0).any()):
            raise ValueError("scales must contain three positive finite values")
        f, p = _pressure_grid(self)
        minimum = (order or 0) + 4
        if len(f) < minimum or (np.diff(f) <= 0).any():
            raise ValueError(f"frequency checks require at least {minimum} increasing samples")
        candidates = np.unique(frequencies(np.atleast_1d(freqs)))
        if candidates[0] < f[0] or candidates[-1] > f[-1]:
            raise ValueError(f"requested frequencies must be within {f[0]:g} to {f[-1]:g} Hz")
        candidates = np.setdiff1d(candidates, f, assume_unique=True)
        if not candidates.size:
            return candidates
        _, groups = elevation_groups(directions(self.doa))
        scores = _frequency_scores(f, p, candidates, order, groups, scales)
        ranked = np.argsort(-scores, kind="stable")
        if spacing == 0:
            return candidates[ranked[:count]]
        selected = []
        for i in ranked:
            if all(abs(candidates[i] - hz) >= spacing for hz in selected):
                selected.append(candidates[i])
                if len(selected) == count:
                    break
        return np.asarray(selected)

    def impulse_response(self, *, sample_rate, taper_from=None):
        """Return one period of the real impulse response centred on the time origin.

        Parameters
        ----------
        sample_rate : float
            Output sampling rate in Hz. It must be an integer multiple of the
            frequency spacing and at least twice the highest frequency.
        taper_from : float, optional
            Frequency in Hz at which a half cosine starts to reduce the pressure
            to zero at the highest frequency. By default all bins have unit weight.

        Returns
        -------
        time : ndarray, shape (N,)
            Time in seconds relative to the arrival of the incident wave at the
            origin. N is the sample rate divided by the frequency spacing.
        response : ndarray, shape (R, D, N)
            Real samples in receiver and source order. Frequencies above the
            table are set to zero.

        Raises
        ------
        ValueError
            If the frequencies do not form a uniform grid starting at zero,
            the sampling rate or taper is invalid, or a complex DC or Nyquist
            value would lose its imaginary part.
        """
        f, p = _pressure_grid(self)
        if f.size < 2 or f[0] != 0 or (np.diff(f) <= 0).any():
            raise ValueError("expected increasing frequencies starting at 0 Hz")
        spacing = float(f[1])
        if not np.allclose(f, spacing * np.arange(f.size), rtol=1e-12, atol=0):
            raise ValueError("impulse responses require equally spaced frequencies")
        rate = _scalar(sample_rate, "sample_rate")
        length = rate / spacing
        if not np.isfinite(length) or length > np.iinfo(np.intp).max:
            raise ValueError("sample_rate divided by the frequency spacing is too large")
        n = round(length)
        if n < 2 * (f.size - 1):
            raise ValueError("sample_rate must be at least twice the highest frequency")
        if not np.isclose(length, n, rtol=1e-12, atol=0):
            raise ValueError("sample_rate must be an integer multiple of the frequency spacing")
        if np.any(p[..., 0].imag != 0):
            raise ValueError("pressure at 0 Hz must be real")
        weight = np.ones_like(f)
        if taper_from is not None:
            start = _scalar(taper_from, "taper_from")
            if not 0 <= start < f[-1]:
                raise ValueError("taper_from must lie between 0 Hz and the last frequency, "
                                 "excluding the last frequency")
            x = np.maximum(f - start, 0) / (f[-1] - start)
            weight = 0.5 + 0.5 * np.cos(np.pi * x)
            weight[-1] = 0
        elif n == 2 * (f.size - 1):
            edge = p[..., -1]
            if np.any(np.abs(edge.imag) > 1e-12 * np.abs(edge.real)):
                raise ValueError("complex pressure at the Nyquist frequency. Increase "
                                 "sample_rate or set taper_from to end the band at zero")

        time = (np.arange(n) - n // 2) / rate
        response = np.empty((*p.shape[:2], n))
        for i, channel in enumerate(p):
            values = np.fft.irfft(channel * weight, n=n, axis=-1)
            response[i] = np.fft.fftshift(values, axes=-1)
        return time, response

    def azimuth_rms(self, elevation=0, *, distance=None):
        """Compute the root mean square of pressure magnitudes at one elevation.

        Parameters
        ----------
        elevation : float
            Stored elevation in degrees above the xy plane.
        distance : float, optional
            Distance in metres from the origin for point sources. Required
            when the elevation includes more than one distance.

        Returns
        -------
        ndarray of float, shape (R, F)
            Magnitudes relative to the incident pressure at the origin.
            Each selected source has equal weight, including repeated directions.
            Frequencies follow the order of `freqs`.

        Raises
        ------
        ValueError
            If the requested elevation or distance is absent or ambiguous.
        """
        indices = _ring_indices(self.doa, self.sources, elevation, distance)
        return _rms_magnitude(self.p[:, indices, :])

    def interpolate_azimuths(self, azimuths, elevation=0, *, distance=None) -> "Table":
        """Interpolate complex pressures around a circle using a periodic cubic spline.

        Parameters
        ----------
        azimuths : float or array_like
            Output angles in degrees from +x towards +y, in the requested order.
        elevation : float
            Stored elevation in degrees above the xy plane.
        distance : float, optional
            Point source distance in metres. Required for multiple ranges.

        Returns
        -------
        Table
            Interpolated pressures at the original microphones and frequencies.
            The input angular spacing in degrees is recorded in `attrs["azimuth_step_deg"]`.

        Raises
        ------
        ValueError
            If the selected samples do not cover a full circle at equal intervals,
            contain fewer than four directions or have an ambiguous source distance.

        Notes
        -----
        The spline interpolates the real and imaginary parts. Check it against
        pressures computed at directions between the input samples.
        """
        from scipy.interpolate import CubicSpline

        ids = _ring_indices(self.doa, self.sources, elevation, distance)
        grid = direction_grid(azimuths, elevation)
        if len(ids) < 4 or abs(elevation) == 90:
            raise ValueError("interpolation requires at least four directions away from the poles")
        closed, step, target, _ = _azimuth_axis(self.doa, ids, azimuths)
        spline = CubicSpline(step * np.arange(len(closed)), self.p[:, closed, :],
                             axis=1, bc_type="periodic")
        sources = None
        if self.sources is not None:
            radius = np.linalg.norm(self.sources[ids], axis=1).mean()
            sources = grid * radius
        attrs = dict(self.attrs, azimuth_step_deg=step)
        return Table(spline(target), grid, self.freqs.copy(), self.positions.copy(), attrs, sources)

    def interpolate_directions(self, azimuths, elevations, *, distance=None,
                               normalize=True) -> "Table":
        """Interpolate pressures on a grid of azimuths and elevations.

        Parameters
        ----------
        azimuths : float or array_like
            Angles in degrees from +x towards +y.
        elevations : float or array_like
            Angles in degrees above the xy plane, within the sampled range.
        distance : float, optional
            Source distance in metres for point sources with multiple ranges.
        normalize : bool, optional
            Divide by the free-field pressure before interpolation and multiply
            by the free-field pressure at the requested directions afterwards.

        Returns
        -------
        Table
            Pressures at every combination of the requested angles, with
            elevation varying fastest. Existing samples retain their values.

        Raises
        ------
        ValueError
            If there are fewer than four elevations, an incomplete azimuth ring,
            conflicting pressures at a pole or an ambiguous source distance.

        Notes
        -----
        A periodic cubic spline interpolates each azimuth ring. A cubic spline
        then interpolates in elevation. The default normalization uses the
        microphone positions and the sound speed in the table, or 343 m/s if
        absent. Check intermediate directions against a separate calculation.
        """
        if not isinstance(normalize, (bool, np.bool_)):
            raise ValueError("normalize must be a boolean")
        grid = direction_grid(azimuths, elevations)
        az = np.atleast_1d(azimuths).astype(float)
        el = np.atleast_1d(elevations).astype(float)
        table = self
        sources = None
        if self.sources is not None:
            ids = _source_indices(self.sources, np.arange(len(self.doa)), distance, ring=True)
            table = self.select(doa=ids)
            radius = np.linalg.norm(table.sources, axis=1).mean()
            sources = grid * radius
        elif distance is not None:
            raise ValueError("distance applies only to point sources")
        f, p = _pressure_grid(table)
        levels, rings, target, exact = _direction_axes(table, az, el)
        keys = ("c_sound", "origin_shift", "convention", "incidence", "frequency_nodes_hz",
                "frequency_rational_order", "frequency_interpolated")
        attrs = {k: table.attrs[k] for k in keys if k in table.attrs}
        if table.attrs.get("mesh_type") == "free_field":
            attrs["mesh_type"] = "free_field"
        attrs.update(elevation_nodes_deg=levels, free_field_normalized=bool(normalize))
        result = np.empty((len(table.positions), len(grid), len(f)), dtype=np.complex128)
        out = Table(result, grid, f.copy(), table.positions.copy(), attrs, sources)
        size = max(len(grid), len(table.doa), len(az) * len(levels)) * len(table.positions)
        step = max(1, _SPLINE_BLOCK_BYTES // max(1, 16 * size))
        keep = exact >= 0
        for start in range(0, len(f), step):
            block = slice(start, start + step)
            values = p[:, :, block]
            if normalize:
                values = values / free_field(table.select(freqs=block)).p
            y = _direction_spline(values, levels, rings, target, len(az))
            if normalize:
                y *= free_field(out.select(freqs=block)).p
            y[:, keep] = p[:, exact[keep], block]
            result[:, :, block] = y
        return out

    def select(self, receivers=None, doa=None, freqs=None) -> "Table":
        """Select receivers, directions and frequencies by index, slice or mask."""
        def index(item):
            if item is None:
                return slice(None)
            return [item] if isinstance(item, (int, np.integer)) else item

        r, d, f = index(receivers), index(doa), index(freqs)
        pressure = self.p[r][:, d][:, :, f]
        attrs = dict(self.attrs)
        for key, size in zip(("n_panels", "n_doa", "n_freq"), pressure.shape):
            if key in attrs:
                attrs[key] = size
        return Table(pressure, self.doa[d], self.freqs[f], self.positions[r], attrs,
                     None if self.sources is None else self.sources[d])


_ANGLE_TOL = np.degrees(np.finfo(np.float32).eps)
_SPLINE_BLOCK_BYTES = 8 * 1024**2


def _azimuth_axis(grid, ids, azimuths):
    """Order a full ring and snap targets to the precision of stored directions."""
    if len(ids) < 4:
        raise ValueError("interpolation requires at least four directions away from the poles")
    x, y = grid[ids, :2].astype(np.float64).T
    az = np.degrees(np.arctan2(y, x)) % 360
    order = np.argsort(az)
    step = 360. / len(ids)
    offsets = az[order] - step * np.arange(len(ids))
    origin = offsets.mean()
    if not np.allclose(offsets, origin, rtol=0, atol=_ANGLE_TOL):
        raise ValueError("expected a full circle of equally spaced azimuths")
    closed = ids[np.r_[order, order[0]]]
    target = (np.atleast_1d(azimuths).astype(float) - origin) % 360
    index = np.rint(target / step).astype(np.intp)
    on_grid = abs(target - step * index) <= _ANGLE_TOL
    target[on_grid] = step * index[on_grid]
    return closed, step, target, np.where(on_grid, closed[index], -1)


def _direction_axes(table, az, el):
    """Collect the rings, elevation knots and indices of requested samples."""
    levels, groups = elevation_groups(directions(table.doa))
    if len(levels) < 4:
        raise ValueError("interpolation requires at least four elevations")
    if el.min() < levels[0] - _ANGLE_TOL or el.max() > levels[-1] + _ANGLE_TOL:
        raise ValueError("requested elevations extend outside the sampled range")
    target = el.copy()
    exact = np.full((len(az), len(el)), -1, dtype=np.intp)
    rings = []
    for i, level in enumerate(levels):
        ids = np.flatnonzero(groups == i)
        if abs(level) >= 90 - _ANGLE_TOL:
            reference = table.p[:, ids[:1]]
            if not np.allclose(table.p[:, ids], reference, rtol=1e-6, atol=1e-7):
                raise ValueError("conflicting pressures at a pole")
            rings.append((ids[:1], None, None))
            nodes = np.full(len(az), ids[0])
        else:
            closed, step, angles, nodes = _azimuth_axis(table.doa, ids, az)
            rings.append((closed, step, angles))
        match = abs(el - level) <= _ANGLE_TOL
        target[match] = level
        exact[:, match] = nodes[:, None]
    return levels, rings, target, exact.ravel()


def _direction_spline(values, levels, rings, target, n_az):
    """Interpolate one frequency block, with elevation varying fastest."""
    from scipy.interpolate import CubicSpline

    r, _, f = values.shape
    aligned = np.empty((r, n_az, len(rings), f), dtype=np.complex128)
    for i, (ids, step, angles) in enumerate(rings):
        if step is None:
            aligned[:, :, i] = values[:, ids]
        else:
            ring = CubicSpline(step * np.arange(len(ids)), values[:, ids],
                               axis=1, bc_type="periodic")
            aligned[:, :, i] = ring(angles)
    spline = CubicSpline(levels, aligned, axis=2, extrapolate=False)
    return spline(target).reshape(r, n_az * len(target), f)


_FIT_BLOCK_BYTES = 8 * 1024**2


def _rational_fit(f, p, targets, order):
    """Return the evaluation and projection matrices for a shared rational denominator."""
    width = f[-1] - f[0]
    x = 2 * ((f - f[0]) / width) - 1
    u = 2 * ((targets - f[0]) / width) - 1
    if (len(f) - order - 3) * p.shape[0] * p.shape[1] < order:
        raise ValueError("the frequency samples do not determine a unique denominator")
    basis = np.vander(x, order + 3)
    if np.linalg.matrix_rank(basis) < basis.shape[1]:
        raise ValueError("frequency samples do not resolve the rational numerator")
    q, r = np.linalg.qr(basis)
    size = 16 * (len(f) * (2 * order + 8) + len(u))
    step = max(1, _FIT_BLOCK_BYTES // size)

    # Eliminate each trace's numerator before fitting the shared denominator.
    factor = np.empty((0, order + 1), dtype=np.complex128)
    norm = 0.
    for _, _, values in _fit_blocks(p, step):
        norm = np.hypot(norm, np.linalg.norm(values))
        columns = np.empty((order + 1, values.size), dtype=np.complex128)
        for j in range(order + 1):
            weighted = x[:, None]**j * values
            columns[j] = (weighted - q @ (q.T @ weighted)).ravel()
        factor = np.linalg.qr(np.vstack((factor, columns.T)), mode="r")

    eps = np.finfo(float).eps
    if not np.isfinite(factor).all() or np.linalg.norm(factor[:, 0]) <= 64 * eps * norm:
        raise ValueError("insufficient variation to fit a rational denominator")
    coeff, _, rank, singular = np.linalg.lstsq(factor[:, :-1], -factor[:, -1], rcond=None)
    if rank < order or singular[-1] <= 64 * eps * norm:
        raise ValueError("the frequency samples do not determine a unique denominator")
    denom = np.r_[1., coeff[::-1]]
    at_nodes = np.polyval(denom, x)
    at_targets = np.polyval(denom, u)
    cutoff = 64 * eps * np.linalg.norm(denom, 1)
    if np.any(abs(at_nodes) <= cutoff) or np.any(abs(at_targets) <= cutoff):
        raise ValueError("rational denominator vanishes at a sampled or requested frequency")

    evaluate = np.vander(u, order + 3) / at_targets[:, None]
    project = np.linalg.solve(r, q.T) * at_nodes
    return evaluate, project, step


def _fit_blocks(p, step):
    for i, channel in enumerate(p):
        for start in range(0, len(channel), step):
            block = slice(start, start + step)
            yield i, block, channel[block].T.astype(np.complex128, copy=False)


def _rational_estimate(f, p, targets, order, result, mask):
    """Fit a common denominator to pressure traces and fill missing frequencies."""
    evaluate, project, step = _rational_fit(f, p, targets, order)
    for i, block, values in _fit_blocks(p, step):
        fitted = evaluate @ (project @ values)
        if not np.isfinite(fitted).all():
            raise ValueError("non-finite pressure in the rational fit")
        result[i, block][:, mask] = fitted.T


def _frequency_scores(f, p, candidates, order, groups, scales):
    """Maximum scaled discrepancy per candidate over receivers and elevations."""
    if order is None:
        from scipy.interpolate import CubicSpline

        j = np.searchsorted(f, candidates)
        weight = ((candidates - f[j - 1]) / (f[j] - f[j - 1]))[:, None]
    else:
        a, x, _ = _rational_fit(f, p, candidates, order)
        b, y, _ = _rational_fit(f, p, candidates, order - 1)
    scores = np.zeros(len(candidates))
    indices = np.argsort(groups, kind="stable")
    for ring in np.split(indices, np.cumsum(np.bincount(groups))[:-1]):
        # Limit the size of the two complex pressure arrays and percentile workspaces.
        step = max(1, _FIT_BLOCK_BYTES // (128 * len(ring)))
        for channel in p:
            values = channel[ring].T.astype(np.complex128, copy=False)
            if order is None:
                spline = CubicSpline(f, values, axis=0)
            else:
                high, low = x @ values, y @ values
            for i in range(0, len(candidates), step):
                sl = slice(i, i + step)
                if order is None:
                    ref = spline(candidates[sl])
                    left, right = values[j[sl] - 1], values[j[sl]]
                    alt = left + weight[sl] * (right - left)
                else:
                    ref, alt = a[sl] @ high, b[sl] @ low
                if not np.isfinite(ref).all() or not np.isfinite(alt).all():
                    raise ValueError("non-finite pressure at a candidate frequency")
                scores[sl] = np.maximum(scores[sl], _ring_disagreement(alt, ref, scales))
    return scores


def _ring_disagreement(alt, ref, scales):
    """Compare two fits across the azimuths of one elevation ring."""
    valid = ((ref != 0) & (alt != 0)).all(axis=1)
    score = np.full(len(ref), np.inf)
    if valid.any():
        a, b = alt[valid], ref[valid]
        relative = 100 * np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)
        level = 20 * np.abs(np.log10(abs(a)) - np.log10(abs(b)))
        phase = np.abs(np.angle(a * np.conj(b), deg=True))
        db, deg = np.percentile([level, phase], 95, axis=2)
        score[valid] = np.maximum.reduce((relative / scales[0], db / scales[1], deg / scales[2]))
    return score


def _pressure_grid(table):
    f = frequencies(table.freqs)
    p = np.asarray(table.p)
    if p.shape != (len(table.positions), len(table.doa), f.size) or p.dtype.kind not in "iufc":
        raise ValueError("expected one pressure per microphone, direction and frequency")
    if not np.isfinite(p).all():
        raise ValueError("pressures must be finite")
    return f, p


def _scalar(value, name):
    x = np.asarray(value)
    if x.ndim or x.dtype.kind not in "iuf" or not np.isfinite(x):
        raise ValueError(f"{name} must be a finite scalar")
    return float(x)


def _ring_indices(grid, sources, elevation, distance):
    """Select one stored elevation and, for point sources, one range."""
    el = _scalar(elevation, "elevation")
    if not -90 <= el <= 90:
        raise ValueError("elevation must be between -90 and 90 degrees")
    if not len(grid):
        raise ValueError("the table has no directions")
    levels, groups = elevation_groups(grid)
    match = np.flatnonzero(abs(levels - el) <= np.degrees(np.finfo(np.float32).eps))
    if not match.size:
        nearest = levels[np.argmin(abs(levels - el))]
        raise ValueError(f"{el:g} deg is absent. Nearest elevation: {nearest:.8g} deg")
    if match.size != 1:
        raise ValueError(f"multiple elevations match {el:g} deg")
    indices = np.flatnonzero(groups == match[0])
    if sources is not None:
        return _source_indices(sources, indices, distance, ring=True)
    if distance is not None:
        raise ValueError("distance applies only to point sources")
    return indices


def _rms_magnitude(p):
    """RMS over the direction axis of a pressure block (R, D, F)."""
    magnitude = np.hypot(p.real, p.imag, dtype=np.float64)
    if not np.isfinite(magnitude).all():
        raise ValueError("selected pressures contain non-finite values")
    np.square(magnitude, out=magnitude)
    return np.sqrt(magnitude.mean(axis=1))


def _source_indices(sources, indices, distance, *, ring=False):
    """Select point sources by range after matching the direction."""
    radii = np.linalg.norm(sources[indices], axis=1)
    tol = 8 * np.finfo(radii.dtype).eps
    if distance is None:
        if not np.allclose(radii, radii[0], rtol=tol, atol=0):
            if ring:
                raise ValueError("multiple ranges at this elevation. Specify distance in metres")
            raise ValueError("multiple point sources in this direction. Specify distance in metres")
        return indices
    distance = _scalar(distance, "distance")
    if distance <= 0:
        raise ValueError("distance must be positive")
    same = np.isclose(radii, distance, rtol=tol, atol=0)
    if not same.any():
        nearest = radii[np.argmin(abs(radii - distance))]
        raise ValueError(f"{distance:g} m is absent. Nearest distance: {nearest:g} m")
    return indices[same]


def _band_mask(freqs, band):
    """Compare both endpoints in the stored frequency precision."""
    if band is None:
        return np.ones(len(freqs), bool)
    if band[0] > band[1]:
        raise ValueError("the lower frequency must not exceed the upper frequency")
    dtype = freqs.dtype if freqs.dtype.kind == "f" else np.float64
    lo, hi = np.asarray(band, dtype=dtype)
    return (freqs >= lo) & (freqs <= hi)


def load_table(path, receivers=None, elevations=None, band=None) -> Table:
    """Read a response table written by `solve_table`.

    Parameters
    ----------
    path : str or Path
        HDF5 file.
    receivers : array_like of int, optional
        Receiver indices in output order. Repeated indices repeat the channel. Default: all.
    elevations : float or array_like, optional
        Elevations [deg]. Only the directions of the nearest elevation rows of an azimuth by
        elevation grid are read. Default: all directions.
    band : tuple of float, optional
        ``(lo, hi)``: only the frequencies within the band are read [Hz]. Default: all.

    Returns
    -------
    table : Table

    Raises
    ------
    ValueError
        If the band is empty, the selected frequencies include unfinished or unconverged results,
        or the selected pressures contain non-finite values.
    """
    with h5py.File(path, "r") as f:
        doa = f["doa_grid"][:].astype(np.float64)
        freqs = f["freqs"][:]
        pos = (f["positions"] if "positions" in f else f["centroids"])[:].astype(np.float64)
        attrs = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in f.attrs.items()}
        if ("incidence" in attrs
                and attrs["incidence"] != ("point" if "source_positions" in f else "plane")):
            raise ValueError("source_positions and incidence disagree")
        if f["p"].shape != (len(pos), len(doa), len(freqs)):
            raise ValueError("pressure dimensions differ from the table axes")
        r_idx = np.arange(len(pos))
        if receivers is not None:
            index = np.atleast_1d(receivers)
            if index.ndim != 1 or (index.size and index.dtype.kind not in "iub"):
                raise ValueError("receivers must be a one-dimensional array of indices")
            r_idx = r_idx[index] if index.size else r_idx[:0]
        if elevations is not None:
            requested = np.atleast_1d(elevations)
            if requested.ndim != 1 or not len(requested) or not np.isfinite(requested).all():
                raise ValueError("elevations must contain finite angles")
            levels, groups = elevation_groups(doa)
            nearest = [np.argmin(np.abs(levels - e)) for e in requested]
            d_idx = np.flatnonzero(np.isin(groups, nearest))
        else:
            d_idx = np.arange(len(doa))
        f_idx = np.flatnonzero(_band_mask(freqs, band))
        if not f_idx.size:
            raise ValueError("no frequencies in the selected band")
        done, failed, mismatch = frequency_status(f, freqs)
        if failed[f_idx].any():
            hz = freqs[f_idx[failed[f_idx]][0]]
            if "direct_method" in f:
                raise ValueError(f"invalid refinement record at {hz:g} Hz. "
                                 "Resume the calculation or select a completed band.")
            raise ValueError(f"iterative solver did not converge at {hz:g} Hz. "
                             "Resume with a higher iteration limit or select a converged band.")
        if mismatch[f_idx].any():
            hz = freqs[f_idx[mismatch[f_idx]][0]]
            raise ValueError(f"pressure check incomplete or failed at {hz:g} Hz")
        if not done[f_idx].all():
            hz = freqs[f_idx[~done[f_idx]][0]]
            raise ValueError(f"incomplete table at {hz:g} Hz. Resume the calculation "
                             "or select a completed band.")
        p = read_pressure(f["p"], r_idx, d_idx, f_idx)
        if not np.isfinite(p).all():
            raise ValueError("selected pressures contain non-finite values")
        if ("setup_sha256" in attrs and attrs.get("incidence") == "plane"
                and not np.all(p[:, :, freqs[f_idx] == 0] == 1)):
            raise ValueError("inconsistent plane-wave pressure at 0 Hz")
        src = f["source_positions"][:][d_idx] if "source_positions" in f else None
    return Table(p, doa[d_idx], freqs[f_idx], pos[r_idx], attrs, src)


def free_field(t: Table, positions=None, doa=None, c: float | None = None) -> Table:
    """Compute free-field pressures at the receiver positions.

    Parameters
    ----------
    t : Table
        Reference frequencies, directions and optional point-source positions.
    positions : array_like, shape (R, 3), optional
        Receiver positions [m]. By default, use the positions in `t`.
    doa : array_like, shape (D, 3), optional
        Plane-wave directions. By default, use the sources of `t`.
    c : float, optional
        Speed of sound [m/s]. Defaults to the table's sound speed, or 343 if absent.

    Returns
    -------
    table : Table
        Free-field pressure normalized to unity at the origin.
    """
    pos = t.positions if positions is None else coordinates(positions, 'positions')
    if c is None:
        c = t.attrs.get("c_sound", 343.0)
    if not np.isfinite(c) or c <= 0:
        raise ValueError("c must be positive and finite")
    point = t.sources is not None and doa is None
    attrs = dict(mesh_type="free_field", c_sound=c, incidence="point" if point else "plane")
    if "origin_shift" in t.attrs:
        attrs["origin_shift"] = np.array(t.attrs["origin_shift"], copy=True)
    if "convention" in t.attrs:
        attrs["convention"] = t.attrs["convention"]
    k = 2 * np.pi * t.freqs.astype(np.float64) / c
    if point:
        s = t.sources
        r = np.linalg.norm(pos[:, None] - s[None], axis=2)  # (R, D)
        if (r == 0).any():
            raise ValueError("point sources must not coincide with receivers")
        r0 = np.linalg.norm(s, axis=1)[None]
        if (r0 == 0).any():
            raise ValueError("a point source at the origin cannot be normalized")
        dr = ((pos * pos).sum(1)[:, None] - 2 * pos @ s.T) / (r + r0)
        p = (r0 / r)[:, :, None] * np.exp(-1j * dr[:, :, None] * k[None, None, :])
        return Table(p, t.doa.copy(), t.freqs.copy(), pos, attrs, s.copy())
    d = t.doa if doa is None else directions(doa)
    p = np.exp(1j * (pos @ d.T)[:, :, None] * k[None, None, :])
    return Table(p, d, t.freqs.copy(), pos, attrs)


def azimuth_ring(n: int = 360, elevation_deg: float = 0.0) -> np.ndarray:
    """Unit vectors of `n` equally spaced azimuths at one elevation, shape (n, 3)."""
    a = np.radians(np.arange(n) * 360.0 / n)
    e = np.radians(elevation_deg)
    return np.column_stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.full(n, np.sin(e))])


def _srp_phat(X, S):
    """SRP-PHAT scores for observations (R, F) or (R, B, F) and steering vectors (R, G, F).

    Sum phase correlations over microphone pairs and frequencies (DiBiase 2000).
    Return one score per steering direction, shape (G,) or (B, G).
    """
    R = X.shape[0]
    out = np.zeros((*X.shape[1:-1], S.shape[1]))
    for i in range(R):
        for j in range(i + 1, R):
            g = X[i] * np.conj(X[j])
            g = g / (np.abs(g) + 1e-30)
            s = S[i] * np.conj(S[j])
            s = s / (np.abs(s) + 1e-30)
            out += (np.conj(s) @ g.T).real.T
    return out


def _music(X, S):
    """MUSIC map (G,) of one source X (R, F) for the steering vectors S (R, G, F).

    For one source the noise projector is I - x x^H, with x the normalized observation.
    Sum the normalized pseudo-spectra over nonzero frequency bins.
    """
    out = np.zeros(S.shape[1])
    for fi in range(X.shape[1]):
        x = X[:, fi:fi + 1].astype(np.complex128, copy=False)
        norm = np.linalg.norm(x)
        if norm == 0:
            continue
        x = x / norm
        a = S[:, :, fi].astype(np.complex128, copy=False)
        norms = np.linalg.norm(a, axis=0)
        if not norms.any():
            continue
        a = a / np.where(norms == 0, 1., norms)
        noise = a - x * (x.conj().T @ a)
        ps = 1.0 / (np.sum(np.abs(noise) ** 2, axis=0) + 1e-12)
        ps[norms == 0] = 0.
        out += ps / ps.max()
    return out


_SRP_BLOCK_BYTES = 16 * 1024**2


def _phase_pairs(p):
    """Normalized cross-spectra (directions, 2 * microphone pairs * frequencies)."""
    r, d, f = p.shape
    pairs = np.empty((d, r * (r - 1) // 2, f, 2), np.float64)
    k = 0
    for i in range(r):
        for j in range(i + 1, r):
            cross = p[i] * np.conj(p[j])
            cross = cross / (np.abs(cross) + 1e-30)
            pairs[:, k, :, 0] = cross.real
            pairs[:, k, :, 1] = cross.imag
            k += 1
    return pairs.reshape(d, -1)


def _direction_scores(p, sources, band, steering, method):
    """Yield the source index and one score per steering direction."""
    if method == "music":
        for i in sources:
            yield i, _music(p[:, i, band], steering)
        return
    r, g, f = steering.shape
    # The last row held by the caller can keep the previous score matrix alive.
    scratch = 16 * (2 * r + 4) * f + 64
    column_bytes = 64 * f + 16
    columns = min(g, max(1, _SRP_BLOCK_BYTES // (2 * column_bytes)))
    available = _SRP_BLOCK_BYTES - column_bytes * columns
    step = max(1, available // (16 * g + 24 * columns + scratch))
    bins = np.flatnonzero(band)
    obs = np.result_type(p.real.dtype, np.float32)
    model = np.result_type(steering.real.dtype, np.float32)
    pair_eps = max(np.finfo(obs).eps, np.finfo(model).eps)
    dot_eps = np.finfo(np.result_type(obs, model)).eps
    # Each normalized cross-spectrum has unit magnitude at most.
    scale = r * (r - 1) // 2 * f
    tolerance = 8 * (pair_eps + f * dot_eps) * scale
    pairs = None
    width = 2 * scale
    # The real dot product sums the real parts of all complex pair correlations.
    per_source = 8 * (width + 2 * g) + scratch
    batch = (_SRP_BLOCK_BYTES - (column_bytes + 8 * width) * g) // per_source
    if (min(len(sources), batch) >= 64 and g > 1 and r > 1
            and max(obs.itemsize, model.itemsize) <= 8):
        step = batch
        pairs = _phase_pairs(steering)
        tolerance += (2e-12 + 8 * width * np.finfo(np.float64).eps) * scale
    for start in range(0, len(sources), step):
        block = sources[start:start + step]
        if len(block) == 1:
            i = block[0]
            yield i, _srp_phat(p[:, i, band], steering)
            continue
        x = p[:, block[:, None], bins]
        if pairs is not None:
            scores = _phase_pairs(x) @ pairs.T
        elif columns == g:
            scores = _srp_phat(x, steering)
        else:
            scores = np.empty((len(block), g))
            for j in range(0, g, columns):
                sel = slice(j, j + columns)
                scores[:, sel] = _srp_phat(x, steering[:, sel])
        for i, row in zip(block, scores):
            if g > 1:
                second, first = np.partition(row, -2)[-2:]
                # A matrix product can round differently from a single dot product.
                if first - second <= tolerance:
                    row = _srp_phat(p[:, i, band], steering)
            yield i, row


def angle_between(u, v) -> np.ndarray:
    """Angle between direction vectors along the last axis, in degrees."""
    def unit(a):
        a = np.asarray(a, dtype=np.float64)
        norm = np.linalg.norm(a, axis=-1, keepdims=True)
        if (norm == 0).any() or not np.isfinite(norm).all():
            raise ValueError("direction vectors must be finite and nonzero")
        return a / norm

    a, b = unit(u), unit(v)
    return np.degrees(2 * np.arctan2(np.linalg.norm(a - b, axis=-1),
                                    np.linalg.norm(a + b, axis=-1)))


def _elevation_degrees(directions):
    x, y, z = np.asarray(directions, dtype=np.float64).T
    return np.degrees(np.arctan2(z, np.hypot(x, y)))


def doa_error(truth: Table, model: Table, band=None, method: str = "srp-phat",
              search: str = "azimuth", sources=None) -> dict:
    """Estimate the angular error for each source direction using a steering table.

    Parameters
    ----------
    truth : Table
        Observed pressures for each source direction.
    model : Table
        Steering pressures on the search grid, with the same receivers and frequencies
        as `truth`.
    band : tuple of float, optional
        ``(lo, hi)``: frequencies used [Hz]. Default: all.
    method : {"srp-phat", "music"}
        Estimator.
    search : {"azimuth", "full"}
        ``"azimuth"`` adds the signed azimuth error, for planar arrays and sources near the
        horizon. Both settings report great-circle and elevation errors.
    sources : array_like of int, optional
        Indices of the directions of `truth` to test, in output order.
        Each source is compared with all directions in `model`. Default: all sources.

    Returns
    -------
    result : dict
        ``"true"`` and ``"estimate"`` (unit vectors, shape (S, 3)), ``"angle"`` (great-circle
        error [deg], shape (S,)) and, with ``search="azimuth"``, ``"azimuth_error"`` [deg].
        ``"elevation_error"`` is the estimated elevation minus the true elevation [deg].
        ``"ambiguous"`` marks sources with distinct directions tied for the highest score.
        ``"angle_bounds"`` gives the minimum and maximum great-circle errors [deg] among
        the tied directions, shape (S, 2). ``"elevation_bounds"`` gives the corresponding
        range of signed elevation errors. The estimate uses the first maximum.

    Raises
    ------
    ValueError
        If receiver counts or frequencies differ, the band is empty, the method,
        search or source selection is invalid, or scores are constant or non-finite.
    """
    if (truth.p.shape[0] != model.p.shape[0] or truth.freqs.shape != model.freqs.shape
            or not np.allclose(truth.freqs, model.freqs)):
        raise ValueError("truth and model need the same receivers and frequencies")
    f_sel = _band_mask(truth.freqs, band)
    if not f_sel.any():
        raise ValueError("no frequencies in the selected band")
    if method not in ("srp-phat", "music"):
        raise ValueError("method must be 'srp-phat' or 'music'")
    if search not in ("azimuth", "full"):
        raise ValueError("search must be 'azimuth' or 'full'")
    src = np.arange(len(truth.doa)) if sources is None else np.asarray(sources)
    if src.ndim != 1 or (src.size and src.dtype.kind not in "iu"):
        raise ValueError("sources must be a one-dimensional array of integer indices")
    if not src.size:
        src = src.astype(np.intp)
    S = model.p[:, :, f_sel]
    est = np.empty((len(src), 3))
    bounds = np.empty((len(src), 2))
    elevation_bounds = np.empty_like(bounds)
    true = truth.doa[src]
    elevation = _elevation_degrees(true)
    ambiguous = np.zeros(len(src), dtype=bool)
    for n, (s, scores) in enumerate(_direction_scores(truth.p, src, f_sel, S, method)):
        if (not np.isfinite(scores).all() or not scores.any()
                or (scores.size > 1 and np.allclose(scores, scores[0], rtol=1e-12, atol=1e-14))):
            raise ValueError(f"no direction can be resolved for source {s} in the selected band")
        best = int(np.argmax(scores))
        est[n] = model.doa[best]
        tied = np.flatnonzero(scores[best] - scores <= 1e-14 + 1e-12 * abs(scores[best]))
        if tied.size > 1:
            candidates = model.doa[tied]
            if np.any(angle_between(est[n], candidates) > 1e-9):
                ambiguous[n] = True
                errors = angle_between(truth.doa[s], candidates)
                bounds[n] = errors.min(), errors.max()
                dz = _elevation_degrees(candidates) - elevation[n]
                elevation_bounds[n] = dz.min(), dz.max()
    elevation_error = _elevation_degrees(est) - elevation
    elevation_bounds[~ambiguous] = elevation_error[~ambiguous, None]
    angle = angle_between(true, est)
    bounds[~ambiguous] = angle[~ambiguous, None]
    out = {"true": true, "estimate": est, "angle": angle, "ambiguous": ambiguous,
           "angle_bounds": bounds, "elevation_error": elevation_error,
           "elevation_bounds": elevation_bounds}
    if search == "azimuth":
        az_t = np.degrees(np.arctan2(true[:, 1], true[:, 0]))
        az_e = np.degrees(np.arctan2(est[:, 1], est[:, 0]))
        out["azimuth_error"] = (az_e - az_t + 180) % 360 - 180
    return out


def summarize(err: dict, key: str = None) -> str:
    """Summarize absolute and signed angular errors in degrees."""
    e = err[key or ("azimuth_error" if "azimuth_error" in err else "angle")]
    a = np.abs(e)
    summary = (f"mean |err| {a.mean():.2f} deg, 95th pct {np.percentile(a, 95):.2f}, "
               f"max {a.max():.2f}, mean signed {e.mean():+.2f}")
    count = np.count_nonzero(err.get("ambiguous", False))
    if count:
        summary += f", {count} of {len(a)} with tied directions"
    return summary
