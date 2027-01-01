"""Read pressure tables, compute free-field responses and estimate localization errors."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import warnings

import h5py
import numpy as np

from ._inputs import (axis_value, check_source_distance, coordinates, directions,
                      elevation_groups, frequencies, positive_count, unit_directions, unmasked)
from .kernels import _free_field_spectrum, _plane_origin, _plane_paths, _point_paths
from ._table_io import (frequency_status, krylov_failure, plane_wave_dc, precision_failure,
                        pressure_axes, pressure_tile, previous_precision_notice, read_pressure,
                        warn_unverified_solve)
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
    requested_positions : ndarray of float, shape (R, 3), or None
        Microphone inputs before placement, in the same frame and units [m] as
        positions. None if the table does not record these coordinates.
    original_microphones : ndarray of int, shape (R,), or None
        One-based row numbers in the original table, or None if the mapping is unknown.
    """

    p: np.ndarray
    doa: np.ndarray
    freqs: np.ndarray
    positions: np.ndarray
    attrs: dict = field(default_factory=dict)
    sources: np.ndarray | None = None
    requested_positions: np.ndarray | None = field(default=None, kw_only=True)
    _input_rows: tuple[int, ...] | None = field(default=(), kw_only=True, repr=False)

    @property
    def original_microphones(self):
        """One-based input rows in channel order, or None for an unknown mapping."""
        if self._input_rows is None:
            return None
        if not self._input_rows:
            return np.arange(1, len(self.positions) + 1)
        return np.asarray(self._input_rows, dtype=np.intp)

    @property
    def _wave_directions(self):
        """Directions used for the phase, retaining the convention of older tables."""
        if self.attrs.get("normalized_directions"):
            return unit_directions(np.asarray(self.doa, np.float64))
        return self.doa

    @property
    def az_el(self):
        """Azimuth and elevation of every direction, in degrees."""
        x, y, z = np.asarray(unmasked(self.doa, "directions"), dtype=np.float64).T
        az = np.degrees(np.arctan2(y, x)) % 360
        el = np.degrees(np.arctan2(z, np.hypot(x, y)))
        return az, el

    @property
    def level_db(self):
        """Pressure level relative to the incident pressure at the origin, shape (R, D, F).

        The level is 20 log10(abs(p)) in dB. Zero pressure gives negative infinity.
        """
        p = unmasked(self.p, "pressure")
        level = np.hypot(p.real, p.imag, dtype=np.float64)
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
        d = self._matching_sources(azimuth, elevation, distance)
        f = np.flatnonzero(_band_mask(self.freqs, (hz, hz)))
        if not f.size:
            nearest = self.freqs[np.argmin(abs(self.freqs.astype(np.float64) - hz))]
            raise ValueError(f"{axis_value(hz)} Hz is absent. "
                             f"Nearest frequency: {axis_value(nearest)} Hz")
        result = self.p[:, d[0], f[0]]
        if d.size > 1 or f.size > 1:
            _check_duplicates(self.p[:, d[:, None], f], result[:, None, None])
        return result

    def spectrum(self, azimuth, elevation=0, *, distance=None):
        """Return the complex pressure at every microphone and frequency for one source.

        Parameters
        ----------
        azimuth : float
            Source azimuth in degrees from +x towards +y.
        elevation : float
            Elevation in degrees above the xy plane, from -90 to 90.
        distance : float, optional
            Distance from the origin in metres for point sources on the same ray.

        Returns
        -------
        ndarray of complex, shape (R, F)
            Pressure relative to the incident pressure at the origin. Rows follow
            channel order and columns follow `freqs`, including repeated frequencies.

        Raises
        ------
        ValueError
            If the source is absent or ambiguous, the frequency axis is empty
            or duplicate samples disagree.
        """
        d = self._matching_sources(azimuth, elevation, distance)
        result = self.p[:, d[0], :]
        reference = result
        if np.any(self.freqs[1:] <= self.freqs[:-1]):
            _, first, inverse = np.unique(self.freqs, return_index=True, return_inverse=True)
            if first.size < self.freqs.size:
                reference = result[:, first[inverse]]
                _check_duplicates(result, reference)
        for i in d[1:]:
            _check_duplicates(self.p[:, i, :], reference)
        return result

    def _matching_sources(self, azimuth, elevation, distance):
        """Find all stored samples on the requested ray and at the requested range."""
        unmasked((self.doa, self.sources, self.freqs, self.p), "pressure table")
        az = _scalar(azimuth, "azimuth") % 360
        el = _scalar(elevation, "elevation")
        direction = direction_grid(az, el)[0]
        if not self.freqs.size or not self.doa.size:
            raise ValueError("the table has no frequencies or directions")

        # Allow half a float32 spacing for stored direction cosines.
        match = np.isclose(self.doa, direction, rtol=np.finfo(np.float32).eps / 2,
                           atol=_DIRECTION_ATOL).all(axis=1)
        if self.attrs.get("normalized_directions"):
            match |= np.isclose(self._wave_directions, direction, rtol=np.finfo(np.float32).eps / 2,
                                atol=_DIRECTION_ATOL).all(axis=1)
        if self.sources is not None:
            # Rounded source coordinates are normalized before storing the direction.
            near = np.isclose(self.doa, direction, rtol=_ROUND_TOL, atol=_DIRECTION_ATOL)
            extra = np.flatnonzero(near.all(axis=1) & ~match)
            points = self.sources[extra]
            match[extra] = (points == points.astype(np.float32)).all(axis=1)
            # A rounded direction may also have been scaled in double precision.
            grid = direction.astype(np.float32)
            axis = np.argmax(abs(grid))
            scale = points[:, axis] / grid[axis]
            match[extra] |= np.isclose(points / scale[:, None], grid,
                                       rtol=_RANGE_TOL, atol=_DIRECTION_ATOL).all(axis=1)
        d = np.flatnonzero(match)
        if not d.size:
            nearest = np.argmin(angle_between(self.doa, direction))
            a, e = self.az_el
            requested = f"({axis_value(az)}, {axis_value(el)})"
            closest = f"({axis_value(a[nearest])}, {axis_value(e[nearest])})"
            raise ValueError(f"{requested} deg is absent. Nearest direction: {closest} deg")
        if self.sources is not None:
            if distance is not None:
                # An angle read back from the table already includes coordinate rounding.
                gap = angle_between(self.doa[d], direction)
                if np.all(gap <= np.degrees(_DIRECTION_ATOL)):
                    direction = None
            d = _source_indices(self.sources, d, distance, direction=direction,
                                explicit=self.attrs.get("explicit_ranges", False))
        elif distance is not None:
            raise ValueError("distance applies only to point sources")
        return d

    def interpolate_frequencies(self, freqs, *, rational_order=None,
                                spline_residual=False) -> "Table":
        """Estimate complex pressures at frequencies within the sampled range.

        Parameters
        ----------
        freqs : float or array_like
            Requested frequencies in Hz, in output order.
        rational_order : int, optional
            Fit a common denominator of degree m and a numerator of degree m + 2
            per response. Requires at least m + 4 frequencies and enough independent
            responses to determine the denominator. Omit for cubic splines.
        spline_residual : bool, optional
            With a rational fit, interpolate the numerator residuals using cubic
            splines so the fitted curve passes through the samples.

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
        At stored frequencies all methods return the original samples. A rational
        least-squares curve can differ from them as it approaches a sample.
        Correcting the residuals restores continuity but can amplify errors near a pole.
        Check intermediate frequencies against independent solves. A resonance
        between two samples can go undetected. A finer interpolated grid
        cannot recover arrivals lost to coarse frequency sampling.
        """
        from scipy.interpolate import CubicSpline

        f, p = _pressure_grid(self)
        if f.size < 4 or (np.diff(f) <= 0).any():
            raise ValueError("interpolation requires at least four increasing frequencies")
        target = frequencies(np.atleast_1d(unmasked(freqs, "freqs")))
        if target.min() < f[0] or target.max() > f[-1]:
            raise ValueError("requested frequencies must be within "
                             f"{axis_value(f[0])} to {axis_value(f[-1])} Hz")

        _check_spline_residual(spline_residual, rational_order)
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
                _rational_estimate(f, p, missing, order, result, ~stored, spline_residual)

        keys = ("c_sound", "origin_shift", "convention", "incidence", "azimuth_step_deg",
                "normalized_directions", "explicit_ranges", "rigid_plane_z", "plane_reference_m")
        attrs = {k: self.attrs[k] for k in keys if k in self.attrs}
        if self.attrs.get("mesh_type") == "free_field":
            attrs["mesh_type"] = "free_field"
        attrs["frequency_nodes_hz"] = f.copy()
        gap = self.attrs.get("interpolation_spacing_hz", 0.)
        if missing.size:
            gap = max(gap, float(np.diff(f).max()))
            _warn_direct_delay(self, gap, interpolating=True)
        if gap:
            attrs["interpolation_spacing_hz"] = gap
        if rational_order is not None:
            attrs["frequency_rational_order"] = order
            if spline_residual:
                attrs["frequency_spline_residual"] = True
        sources = None if self.sources is None else self.sources.copy()
        return Table(result, self.doa.copy(), target.copy(), self.positions.copy(), attrs,
                     sources, requested_positions=self.requested_positions,
                     _input_rows=self._input_rows)

    @property
    def _frequency_interpolated(self):
        return "frequency_nodes_hz" in self.attrs or self.attrs.get("frequency_interpolated", False)

    def suggest_frequency_checks(self, freqs, *, count, min_spacing=0., rational_order=None,
                                 scales=(1., .1, 1.), compare_order=None, spline_residual=False):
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
            Denominator degree of the reference fit. Omit to compare cubic and
            linear interpolation.
        scales : tuple of three floats
            Positive scales for relative complex difference in percent, level
            difference in dB and phase difference in degrees.
        compare_order : int, optional
            A different positive denominator degree for the second fit. Defaults
            to one less than `rational_order`. Each fit needs at least four more
            samples than its degree.
        spline_residual : bool, optional
            Apply the numerator correction in `interpolate_frequencies` to both fits.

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
        The largest of these ratios sets the priority. The reference pressure
        comes from the fit of degree `rational_order` or from the cubic spline.
        Exact nulls take priority over finite scores.
        Both fits can miss the same resonance. Compare with direct solves before
        using the interpolated pressures.
        """
        if self._frequency_interpolated:
            raise ValueError("use the original samples to select frequency checks")
        _check_spline_residual(spline_residual, rational_order)
        order = other = None
        if rational_order is not None:
            order = positive_count(rational_order, "rational_order")
            if compare_order is None:
                if order < 2:
                    raise ValueError("frequency checks require rational_order of at least two "
                                     "unless compare_order is specified")
                other = order - 1
            else:
                other = positive_count(compare_order, "compare_order")
                if other == order:
                    raise ValueError("compare_order must differ from rational_order")
        elif compare_order is not None:
            raise ValueError("compare_order requires rational_order")
        count = positive_count(count, "count")
        spacing = _scalar(min_spacing, "min_spacing")
        if spacing < 0:
            raise ValueError("min_spacing must be nonnegative")
        scales = np.asarray(scales)
        if (scales.shape != (3,) or scales.dtype.kind not in "iuf"
                or not np.isfinite(scales).all() or (scales <= 0).any()):
            raise ValueError("scales must contain three positive finite values")
        f, p = _pressure_grid(self)
        minimum = max(order or 0, other or 0) + 4
        if len(f) < minimum or (np.diff(f) <= 0).any():
            raise ValueError(f"frequency checks require at least {minimum} increasing samples")
        candidates = np.unique(frequencies(np.atleast_1d(unmasked(freqs, "freqs"))))
        if candidates[0] < f[0] or candidates[-1] > f[-1]:
            raise ValueError("requested frequencies must be within "
                             f"{axis_value(f[0])} to {axis_value(f[-1])} Hz")
        candidates = np.setdiff1d(candidates, f, assume_unique=True)
        if not candidates.size:
            return candidates
        _, groups = elevation_groups(directions(self.doa, stored=True))
        scores = _frequency_scores(f, p, candidates, order, other, groups, scales,
                                   spline_residual)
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

        Warns
        -----
        UserWarning
            If the table gives a sound speed and a direct arrival or a specular
            reflection from the rigid plane falls outside the centred period.
            The check excludes scattering by the body.
        """
        f, p = _pressure_grid(self)
        rate, n, weight = self._impulse_grid(f, sample_rate, taper_from)
        _check_impulse_edges(p, n, weight)
        time = (np.arange(n) - n // 2) / rate
        response = np.empty((*p.shape[:2], n))
        for i, channel in enumerate(p):
            response[i] = _impulse_samples(channel, n, weight)
        return time, response

    def _impulse_grid(self, f, sample_rate, taper_from):
        """Check the frequency grid and return the sampling rate, length and window."""
        if not np.any(f == 0):
            raise ValueError("impulse responses require equally spaced frequencies starting "
                             "at 0 Hz. Compute the missing frequencies with the same settings "
                             "and combine the tables with join_frequencies.")
        if f.size < 2 or f[0] != 0 or (np.diff(f) <= 0).any():
            raise ValueError("expected increasing frequencies starting at 0 Hz")
        spacing = float(f[1])
        if not np.allclose(f, spacing * np.arange(f.size), rtol=1e-12, atol=0):
            raise ValueError("impulse responses require equally spaced frequencies")
        rate = _scalar(sample_rate, "sample_rate")
        length = rate / spacing
        if not np.isfinite(length) or length > np.iinfo(np.intp).max // 8:
            raise ValueError("sample_rate divided by the frequency spacing is too large")
        n = round(length)
        if n < 2 * (f.size - 1):
            raise ValueError("sample_rate must be at least twice the highest frequency")
        if not np.isclose(length, n, rtol=1e-12, atol=0):
            raise ValueError("sample_rate must be an integer multiple of the frequency spacing")
        weight = np.ones_like(f)
        if taper_from is not None:
            start = _scalar(taper_from, "taper_from")
            if not 0 <= start < f[-1]:
                raise ValueError("taper_from must lie between 0 Hz and the last frequency, "
                                 "excluding the last frequency")
            x = np.maximum(f - start, 0) / (f[-1] - start)
            weight = 0.5 + 0.5 * np.cos(np.pi * x)
            weight[-1] = 0
        gap = self.attrs.get("interpolation_spacing_hz", 0.)
        _warn_direct_delay(self, max(spacing, gap), interpolating=gap > spacing)
        return rate, n, weight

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
        indices = _ring_indices(self.doa, self.sources, elevation, distance,
                                explicit=self.attrs.get("explicit_ranges", False))
        return _rms_magnitude(unmasked(self.p, "pressure")[:, indices, :])

    def interpolate_azimuths(self, azimuths, elevation=0, *, distance=None,
                             normalize=False) -> "Table":
        """Interpolate complex pressures around a circle using a periodic cubic spline.

        Parameters
        ----------
        azimuths : float or array_like
            Output angles in degrees from +x towards +y, in the requested order.
        elevation : float
            Stored elevation in degrees above the xy plane.
        distance : float, optional
            Point source distance in metres. Required for multiple ranges.
        normalize : bool, optional
            If True, divide out the free-field pressure at each microphone
            and restore it at the requested angles. The default fits the
            complex pressures directly.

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
        if not isinstance(normalize, (bool, np.bool_)):
            raise ValueError("normalize must be a boolean")
        ids = _ring_indices(self.doa, self.sources, elevation, distance,
                            explicit=self.attrs.get("explicit_ranges", False))
        grid = direction_grid(azimuths, elevation)
        if len(ids) < 4 or abs(elevation) == 90:
            raise ValueError("interpolation requires at least four directions away from the poles")
        ring = self if len(ids) == len(self.doa) else self.select(doa=ids)
        closed, step, target, exact = _azimuth_axis(ring.doa, np.arange(len(ids)), azimuths)
        sources = _angular_sources(ring, grid, exact, azimuths, elevation, distance)
        attrs = self._direction_attrs()
        attrs["azimuth_step_deg"] = step

        def spline(values):
            return _ring_spline(values, closed, step, target)

        return ring._interpolate_angles(grid, sources, exact, attrs, normalize, spline)

    def _direction_attrs(self):
        """Keep the acoustic reference and frequency provenance on a new direction grid."""
        keys = ("c_sound", "origin_shift", "convention", "incidence", "normalized_directions",
                "frequency_nodes_hz", "frequency_rational_order", "frequency_interpolated",
                "frequency_spline_residual", "explicit_ranges", "rigid_plane_z",
                "interpolation_spacing_hz", "plane_reference_m")
        attrs = {k: self.attrs[k] for k in keys if k in self.attrs}
        if self.attrs.get("mesh_type") == "free_field":
            attrs["mesh_type"] = "free_field"
        return attrs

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
            elevation varying fastest. Stored samples retain their pressures
            and the source coordinates used for their phase.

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
        az = np.atleast_1d(unmasked(azimuths, "azimuths")).astype(float)
        el = np.atleast_1d(unmasked(elevations, "elevations")).astype(float)
        table = self
        if self.sources is not None:
            ids = _source_indices(self.sources, np.arange(len(self.doa)), distance,
                                  explicit=self.attrs.get("explicit_ranges", False))
            table = self.select(doa=ids)
        elif distance is not None:
            raise ValueError("distance applies only to point sources")
        levels, rings, target, exact = _direction_axes(table, az, el)
        sources = _angular_sources(table, grid, exact, az, el, distance)
        attrs = table._direction_attrs()
        attrs["elevation_nodes_deg"] = levels
        if "rigid_plane_z" in attrs:
            _check_reflected_angles(table, levels, target)

        def spline(values):
            return _direction_spline(values, levels, rings, target, len(az))

        return table._interpolate_angles(grid, sources, exact, attrs, normalize, spline,
                                         len(az) * len(levels))

    def _interpolate_angles(self, grid, sources, exact, attrs, normalize, spline, aligned=0):
        """Apply the angular spline in frequency blocks and preserve original samples."""
        f, p = _pressure_grid(self)
        if sources is not None and not normalize:
            check_source_distance(sources, self.positions)
        attrs["free_field_normalized"] = bool(normalize)
        result = np.empty((len(self.positions), len(grid), len(f)), dtype=np.complex128)
        out = Table(result, grid, np.asarray(self.freqs).copy(), self.positions.copy(),
                    attrs, sources, requested_positions=self.requested_positions,
                    _input_rows=self._input_rows)
        size = max(len(grid), len(self.doa), aligned) * len(self.positions)
        step = max(1, _SPLINE_BLOCK_BYTES // max(1, 16 * size))
        keep = _stored_directions(self, grid, sources, exact)
        for start in range(0, len(f), step):
            block = slice(start, start + step)
            values = p[:, :, block]
            if normalize:
                values = values / free_field(self.select(freqs=block)).p
            y = spline(values)
            if normalize:
                y *= free_field(out.select(freqs=block)).p
            y[:, keep] = p[:, exact[keep], block]
            result[:, :, block] = y
        return out

    def select(self, receivers=None, doa=None, freqs=None) -> "Table":
        """Select receivers, directions and frequencies by index, slice or mask."""
        r = _axis_index(receivers, "receivers", len(self.positions))
        d = _axis_index(doa, "directions", len(self.doa))
        f = _axis_index(freqs, "frequencies", len(self.freqs))
        pressure = self.p[r][:, d][:, :, f]
        indices = None if doa is None else np.arange(len(self.doa))[d]
        attrs = _selection_attrs(self.attrs, pressure.shape, len(self.doa), indices)
        rows = self._input_rows
        if receivers is not None and rows is not None:
            rows = tuple(self.original_microphones[r].tolist())
        return Table(pressure, self.doa[d], self.freqs[f], self.positions[r], attrs,
                     None if self.sources is None else self.sources[d], _input_rows=rows,
                     requested_positions=(None if self.requested_positions is None
                                          else self.requested_positions[r]))


def _check_duplicates(values, reference):
    if not np.allclose(values, reference, rtol=0, atol=1e-12):
        raise ValueError("duplicate entries disagree. Use Table.select to choose one")


def _check_bounds(index, name, size):
    # Check before NumPy converts unsigned indices to signed machine integers.
    if index.size and index.dtype.kind in "iu":
        if int(index.max()) >= size or int(index.min()) < -size:
            raise IndexError(f"{name} index out of bounds for axis of size {size}")


def _axis_index(item, name, size):
    """Keep one axis for scalar indices and treat tuples as sequences of indices."""
    if item is None:
        return slice(None)
    if isinstance(item, slice):
        unmasked((item.start, item.stop, item.step), name)
        return item
    index = np.atleast_1d(unmasked(item, name))
    if index.ndim != 1 or (index.size and index.dtype.kind not in "iub"):
        raise ValueError(f"{name} must be a one-dimensional array of indices")
    _check_bounds(index, name, size)
    return index if index.size else slice(0)


def _grid_shape(indices, count, n_az, n_el):
    """Check that every selected azimuth retains the same ordered elevations."""
    if not all(isinstance(n, (int, np.integer)) and n > 0 for n in (n_az, n_el)):
        return None
    if not indices.size or int(n_az) * int(n_el) != count:
        return None
    az, el = np.divmod(indices, int(n_el))
    width = np.unique(el).size
    if indices.size % width:
        return None
    az = az.reshape(-1, width)
    el = el.reshape(-1, width)
    if (np.all(el == el[0]) and np.all(az == az[:, :1])
            and np.unique(az[:, 0]).size == len(az)):
        return az.shape
    return None


def _selection_attrs(attrs, shape, count, indices):
    """Update axis counts and omit grid dimensions for arbitrary direction selections."""
    result = dict(attrs)
    for key, size in zip(("n_panels", "n_doa", "n_freq"), shape):
        if key in result:
            result[key] = size
    if indices is not None:
        grid = _grid_shape(indices, count, result.pop("n_az", None), result.pop("n_el", None))
        if grid is not None:
            result["n_az"], result["n_el"] = grid
    return result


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
    angles = np.atleast_1d(unmasked(azimuths, "azimuths")).astype(float)
    target = (angles - origin) % 360
    index = np.rint(target / step).astype(np.intp)
    on_grid = abs(target - step * index) <= _ANGLE_TOL
    target[on_grid] = step * index[on_grid]
    return closed, step, target, np.where(on_grid, closed[index], -1)


def _angular_sources(table, grid, exact, az, el, distance):
    """Preserve point sources at their stored angles when no radius is specified."""
    if table.sources is None:
        return None
    sources = grid * _source_radius(table.sources, distance)
    if distance is None:
        a, e = table.az_el
        same = (exact >= 0) & (np.tile(el, np.size(az)) == e[exact])
        same &= (np.repeat(az, np.size(el)) % 360 == a[exact]) | (abs(e[exact]) == 90)
        sources[same] = table.sources[exact[same]]
        grid[same] = table.doa[exact[same]]
    return sources


def _stored_directions(table, grid, sources, exact):
    """Identify stored samples among the nearby angular knots."""
    keep = exact >= 0
    if sources is not None:
        # A small angular change can move a point source past a receiver.
        keep[keep] = np.all(sources[keep] == table.sources[exact[keep]], axis=1)
    elif keep.any():
        # Preserve both the stored coordinates and their phase convention.
        stored = table.doa[exact[keep]]
        target = grid[keep]
        match = np.all(stored == target, axis=1)
        match |= np.all(stored == target.astype(np.float32), axis=1)
        # A single elevation can represent a whole ring of rounded vectors.
        # Angles from az_el recover the azimuth of each one, but not its length.
        rounded = ~match & np.all(stored == stored.astype(np.float32), axis=1)
        if rounded.any():
            x, y, z = np.asarray(stored[rounded], np.float64).T
            u, v = target[rounded, :2].T
            length = np.hypot(x, y) * np.hypot(u, v)
            same_level = z == target[rounded, 2].astype(np.float32)
            same_az = abs(x*v - y*u) <= _DIRECTION_ATOL * length
            match[rounded] = (abs(z) < 1.) & same_level & same_az
        keep[keep] = match
        grid[keep] = stored[match]
    return keep


def _check_reflected_angles(table, levels, target):
    """Check the phase difference of direct and reflected waves between elevations."""
    new = target[~np.isin(target, levels)]
    if not new.size:
        return
    index = np.searchsorted(levels, new) - 1
    step = np.diff(np.sin(np.deg2rad(levels)))[index].max()
    height = np.max(table.positions[:, 2]) - table.attrs["rigid_plane_z"]
    speed = float(table.attrs.get("c_sound", 343.))
    if 2 * height * step * np.max(table.freqs) >= .5 * speed * (1 - 1e-12):
        warnings.warn("The phase difference between direct and reflected waves spans at "
                      "least half a cycle between sampled elevations. Use a finer elevation "
                      "grid or evaluate_directions with saved adjoint rows.", stacklevel=3)


def _direction_axes(table, az, el):
    """Collect the rings, elevation knots and indices of requested samples."""
    levels, groups = elevation_groups(directions(table.doa, stored=True))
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


def _ring_spline(values, ids, step, angles):
    """Evaluate a periodic spline on a closed ring of azimuths."""
    from scipy.interpolate import CubicSpline

    ring = CubicSpline(step * np.arange(len(ids)), values[:, ids], axis=1, bc_type="periodic")
    return ring(angles)


def _direction_spline(values, levels, rings, target, n_az):
    """Interpolate one frequency block, with elevation varying fastest."""
    from scipy.interpolate import CubicSpline

    r, _, f = values.shape
    aligned = np.empty((r, n_az, len(rings), f), dtype=np.complex128)
    for i, (ids, step, angles) in enumerate(rings):
        if step is None:
            aligned[:, :, i] = values[:, ids]
        else:
            aligned[:, :, i] = _ring_spline(values, ids, step, angles)
    spline = CubicSpline(levels, aligned, axis=2, extrapolate=False)
    return spline(target).reshape(r, n_az * len(target), f)


_FIT_BLOCK_BYTES = 8 * 1024**2


def _check_spline_residual(enabled, order):
    if not isinstance(enabled, (bool, np.bool_)):
        raise ValueError("spline_residual must be a boolean")
    if enabled and order is None:
        raise ValueError("spline_residual requires rational_order")


def _rational_fit(f, p, targets, order, spline_residual):
    """Fit the shared denominator and return a block evaluator and its column limit."""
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

    def prepare(values):
        coefficients = project @ values
        if not spline_residual:
            return lambda sl: evaluate[sl] @ coefficients

        from scipy.interpolate import CubicSpline

        residual = at_nodes[:, None] * values - basis @ coefficients
        spline = CubicSpline(f, residual, axis=0, extrapolate=False)

        def predict(sl):
            fit = evaluate[sl] @ coefficients
            return fit + spline(targets[sl]) / at_targets[sl, None]

        return predict

    return prepare, step


def _fit_blocks(p, step):
    for i, channel in enumerate(p):
        for start in range(0, len(channel), step):
            block = slice(start, start + step)
            yield i, block, channel[block].T.astype(np.complex128, copy=False)


def _rational_estimate(f, p, targets, order, result, mask, spline_residual):
    """Fit a common denominator to pressure traces and fill missing frequencies."""
    prepare, step = _rational_fit(f, p, targets, order, spline_residual)
    for i, block, values in _fit_blocks(p, step):
        predict = prepare(values)
        fitted = predict(slice(None))
        if not np.isfinite(fitted).all():
            raise ValueError("non-finite pressure in the rational fit")
        result[i, block][:, mask] = fitted.T


def _frequency_scores(f, p, candidates, order, other, groups, scales, spline_residual):
    """Maximum scaled discrepancy per candidate over receivers and elevations."""
    if order is None:
        from scipy.interpolate import CubicSpline

        j = np.searchsorted(f, candidates)
        weight = ((candidates - f[j - 1]) / (f[j] - f[j - 1]))[:, None]
    else:
        first, _ = _rational_fit(f, p, candidates, order, spline_residual)
        second, _ = _rational_fit(f, p, candidates, other, spline_residual)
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
                reference, alternative = first(values), second(values)
            for i in range(0, len(candidates), step):
                sl = slice(i, i + step)
                if order is None:
                    ref = spline(candidates[sl])
                    left, right = values[j[sl] - 1], values[j[sl]]
                    alt = left + weight[sl] * (right - left)
                else:
                    ref, alt = reference(sl), alternative(sl)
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


def _warn_direct_delay(table, spacing, *, interpolating=False):
    """Check geometric delays relative to the incident wave at the phase origin."""
    speed = np.asarray(table.attrs.get("c_sound"))
    if speed.ndim or speed.dtype.kind not in "iuf" or not np.isfinite(speed) or speed <= 0:
        return
    half = 0.5 / spacing
    # The negative endpoint is included. Allow for rounding at both endpoints.
    tol = 8 * np.spacing(half)
    positions = np.asarray(table.positions, dtype=np.float64)
    paths = [("direct arrival", positions)]
    if "rigid_plane_z" in table.attrs:
        image = positions.copy()
        image[:, 2] = 2 * table.attrs["rigid_plane_z"] - positions[:, 2]
        paths.append(("plane reflection", image))
    if table.sources is None:
        wave = np.asarray(table._wave_directions, dtype=np.float64)
    else:
        sources = np.asarray(table.sources, dtype=np.float64)
        reference = np.linalg.norm(sources, axis=1)
    for name, receivers in paths:
        for i, x in enumerate(receivers):
            if table.sources is None:
                path = -(wave @ x)
            else:
                distance = np.linalg.norm(sources - x, axis=1)
                # Rationalize the difference for distant sources.
                path = (x @ x - 2 * (sources @ x)) / (distance + reference)
            delay = path / speed
            outside = (np.abs(delay) >= half - tol if interpolating else
                       (delay < -half - tol) | (delay >= half - tol))
            if outside.any():
                j = np.argmax(outside)
                which = (f"The {name} at microphone {i + 1} from source {j + 1} "
                         f"({delay[j] * 1000:.6g} ms relative to the origin)")
                if interpolating:
                    warnings.warn(f"{which} spans at least half a cycle across a {spacing:g} Hz "
                                  "gap in the input table. Interpolation can miss this arrival. "
                                  "Solve at a smaller frequency spacing.", stacklevel=3)
                else:
                    warnings.warn(f"{which} falls outside the centred {2000 * half:.6g} ms "
                                  "period and wraps in time. Use a smaller frequency spacing.",
                                  stacklevel=3)
                return


def _check_impulse_edges(p, n, weight):
    """Reject complex DC and untapered Nyquist bins before a real inverse FFT."""
    if np.any(p[..., 0].imag != 0):
        raise ValueError("pressure at 0 Hz must be real")
    if n == 2 * (len(weight) - 1) and weight[-1]:
        edge = p[..., -1]
        if np.any(np.abs(edge.imag) > 1e-12 * np.abs(edge.real)):
            raise ValueError("complex pressure at the Nyquist frequency. Increase "
                             "sample_rate or set taper_from to end the band at zero")


def _impulse_samples(p, n, weight):
    """Return real samples centred at the incident wave's arrival at the origin."""
    values = np.fft.irfft(p * weight, n=n, axis=-1)
    return np.fft.fftshift(values, axes=-1)


def _pressure_grid(table):
    unmasked((table.doa, table.sources, table.positions), "table coordinates")
    f = frequencies(table.freqs)
    p = np.asarray(unmasked(table.p, "pressure"))
    if p.shape != (len(table.positions), len(table.doa), f.size) or p.dtype.kind not in "iufc":
        raise ValueError("expected one pressure per microphone, direction and frequency")
    if not np.isfinite(p).all():
        raise ValueError("pressures must be finite")
    return f, p


def _scalar(value, name):
    x = np.asarray(unmasked(value, name))
    if x.ndim or x.dtype.kind not in "iuf" or not np.isfinite(x):
        raise ValueError(f"{name} must be a finite scalar")
    return float(x)


def _ring_indices(grid, sources, elevation, distance, *, explicit=False):
    """Select one stored elevation and, for point sources, one range."""
    unmasked((grid, sources), "source grid")
    el = _scalar(elevation, "elevation")
    if not -90 <= el <= 90:
        raise ValueError("elevation must be between -90 and 90 degrees")
    if not len(grid):
        raise ValueError("the table has no directions")
    levels, groups = elevation_groups(grid)
    match = np.flatnonzero(abs(levels - el) <= np.degrees(np.finfo(np.float32).eps))
    if not match.size:
        nearest = levels[np.argmin(abs(levels - el))]
        raise ValueError(f"{axis_value(el)} deg is absent. "
                         f"Nearest elevation: {axis_value(nearest)} deg")
    if match.size != 1:
        raise ValueError(f"multiple elevations match {el:g} deg")
    indices = np.flatnonzero(groups == match[0])
    if sources is not None:
        return _source_indices(sources, indices, distance, explicit=explicit)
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


_RANGE_TOL = 8 * np.finfo(float).eps
_ROUND_TOL = 2 * np.finfo(np.float32).eps
_DIRECTION_ATOL = 16 * np.finfo(float).eps


def _radius_bounds(low, high):
    """Norm bounds before rounding nonnegative coordinates to float32."""
    lo = (low.astype(float) + np.nextafter(low, np.float32(0))) / 2
    hi = (high.astype(float) + np.nextafter(high, np.float32(np.inf))) / 2
    return np.linalg.norm(lo, axis=1), np.linalg.norm(hi, axis=1)


def _source_radius(points, distance, radii=None):
    """Recover a common scale for a ring of rounded positions or direction cosines."""
    if distance is not None:
        return float(distance)
    points = np.abs(np.asarray(points, dtype=float))
    if radii is None:
        radii = np.linalg.norm(points, axis=1)
    mean = radii.mean()
    if not _RANGE_TOL * mean < np.ptp(radii) <= 2 * _ROUND_TOL * mean:
        return mean
    single = points.astype(np.float32)
    precise = (points != single).any(axis=1)
    if precise.any():
        # One full-precision row fixes the radius or scales a rounded unit vector.
        # Normalization can shift its largest direction cosine by one float32 step.
        i = np.argmax(precise)
        peak = points[i].max()
        axis = np.float32(peak / radii[i])
        below = np.nextafter(axis, np.float32(0))
        above = np.nextafter(axis, np.float32(np.inf))
        for scale in (radii[i], peak / axis, peak / below, peak / above):
            exact = np.isclose(radii, scale, rtol=_RANGE_TOL, atol=0)
            if _rounded_ranges(points[~exact], scale).all():
                return scale
        return mean
    low, high = _radius_bounds(single, single)
    lo, hi = low.max(), high.min()
    scale = float(np.float32(mean))
    return (lo + hi) / 2 if lo < hi and not lo < scale < hi else scale


def _rounded_ranges(points, target):
    """Identify ranges consistent with single-precision coordinates or directions."""
    points = np.abs(points)
    single = points.astype(np.float32)
    stored = (points == single).all(axis=1)
    same = np.empty(len(points), dtype=bool)
    if stored.any():
        same[stored] = _rounded_positions(single[stored], target)
    if not stored.all():
        same[~stored] = _scaled_directions(points[~stored], target)
    return same


def _scaled_directions(points, scale):
    """Check whether removing the scale recovers a rounded grid of unit vectors."""
    unit = points / scale
    grid = unit.astype(np.float32)
    scaled = np.isclose(unit, grid, rtol=_RANGE_TOL, atol=0).all(axis=1)
    low, high = _radius_bounds(grid, grid)
    return scaled & (low < 1) & (1 < high)


def _rounded_positions(single, target):
    """Check single-precision positions against a possible source radius."""
    low, high = _radius_bounds(single, single)
    same = (low < target) & (target < high)
    if same.all():
        return same
    # A float32 grid scaled in single precision rounds a second time.
    scale = np.float32(target)
    unit = single / scale
    below = np.nextafter(unit, np.float32(0))
    above = np.nextafter(unit, np.float32(np.inf))
    first = np.where(below * scale == single, below, unit)
    last = np.where(above * scale == single, above, unit)
    valid = np.all((first * scale == single) | (last * scale == single), axis=1)
    low, high = _radius_bounds(first, last)
    return same | (valid & (low < 1) & (1 < high))


def _rounded_on_ray(points, direction, target):
    """Match positions rounded before or after scaling the specified direction."""
    grid = direction.astype(np.float32)
    candidates = ((direction * target).astype(np.float32), grid * np.float32(target),
                  grid.astype(float) * target)
    return np.logical_or.reduce([
        np.isclose(points, pos, rtol=_RANGE_TOL, atol=_DIRECTION_ATOL * target).all(axis=1)
        for pos in candidates
    ])


def _source_indices(sources, indices, distance, *, direction=None, explicit=False):
    """Select point sources by range after matching the direction."""
    if distance is not None:
        distance = _scalar(distance, "distance")
        if distance <= 0:
            raise ValueError("distance must be positive")
    points = np.asarray(sources[indices], dtype=np.float64)
    radii = np.linalg.norm(points, axis=1)
    # An explicit radius scales a unit vector in double precision. A coordinate
    # on an axis can look like a rounded float32 position by coincidence.
    if explicit and distance is None:
        target = radii.mean()
    else:
        target = _source_radius(points, distance, radii)
    same = np.isclose(radii, target, rtol=_RANGE_TOL, atol=0)
    rounded = ~same & np.isclose(radii, target, rtol=_ROUND_TOL, atol=0)
    if not explicit and rounded.any():
        rounded[rounded] = _rounded_ranges(points[rounded], target)
        if same.any() and rounded.any():
            from scipy.spatial import cKDTree

            # An exact range takes precedence only on its own ray.
            rays = points[same] / radii[same, None]
            _, nearest = cKDTree(rays).query(points[rounded] / radii[rounded, None])
            rounded[rounded] = ~_rounded_on_ray(points[rounded], rays[nearest], target)
        if rounded.any() and _overlapping_ranges(points[rounded], radii[rounded]):
            raise ValueError("multiple ranges on the same ray. Use Table.select to choose one")
        if direction is not None and distance is not None and rounded.any():
            rounded[rounded] = _rounded_on_ray(points[rounded], direction, target)
        same |= rounded
    if distance is None:
        if not same.all():
            if direction is None:
                raise ValueError("multiple ranges at this elevation. Specify distance in metres")
            raise ValueError("multiple point sources in this direction. Specify distance in metres")
        return indices
    if not same.any():
        nearest = radii[np.argmin(abs(radii - distance))]
        raise ValueError(f"{axis_value(distance)} m is absent. "
                         f"Nearest distance: {axis_value(nearest)} m")
    return indices[same]


def _overlapping_ranges(points, radii):
    """Detect distinct rounded ranges on the same ray, allowing repeated samples."""
    if np.ptp(radii) <= _RANGE_TOL * radii.max():
        return False
    from scipy.spatial import cKDTree

    _, unique = np.unique(points, axis=0, return_index=True)
    radii = radii[unique]
    rays = points[unique] / radii[:, None]
    tree = cKDTree(rays)
    counts = tree.query_ball_point(rays, _ROUND_TOL, return_length=True)
    close = np.flatnonzero(counts > 1)
    if not close.size or np.ptp(radii[close]) <= _RANGE_TOL * radii.max():
        return False
    for i in close:
        neighbors = tree.query_ball_point(rays[i], _ROUND_TOL)
        other = abs(radii[neighbors] - radii[i]) > _RANGE_TOL * radii[i]
        if np.isclose(rays[neighbors][other], rays[i], rtol=_ROUND_TOL,
                      atol=_DIRECTION_ATOL).all(axis=1).any():
            return True
    return False


def _band_mask(freqs, band):
    """Compare both endpoints in the stored frequency precision."""
    if band is None:
        return np.ones(len(freqs), bool)
    band = unmasked(band, "band")
    if band[0] > band[1]:
        raise ValueError("the lower frequency must not exceed the upper frequency")
    dtype = freqs.dtype if freqs.dtype.kind == "f" else np.float64
    lo, hi = np.asarray(band, dtype=dtype)
    return (freqs >= lo) & (freqs <= hi)


def _requested_positions(points, positions):
    if points is None:
        return None
    targets = coordinates(points, "requested_positions")
    if targets.shape != positions.shape:
        raise ValueError("expected one requested position per receiver")
    return targets


def load_table(path, receivers=None, elevations=None, band=None) -> Table:
    """Read a response table written by `solve_table`.

    Parameters
    ----------
    path : str or Path
        HDF5 file.
    receivers : int, slice or array_like, optional
        Zero-based indices or a boolean mask. Repeated indices repeat the channel.
        Default: all receivers.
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
        If the axes are invalid, the band is empty, the selected frequencies include
        unfinished or unconverged results, or the selected pressures contain non-finite values.
    IndexError
        If a receiver index is out of bounds or a nonempty mask has the wrong length.
    """
    return _load_table(path, receivers, elevations, band)


def _require_complete(f, freqs, done, f_idx):
    """Check convergence and pressure records for the selected frequency indices."""
    if not done[f_idx].all():
        _, failed, mismatch = frequency_status(f, freqs)
        if failed[f_idx].any():
            hz = freqs[f_idx[failed[f_idx]][0]]
            if "direct_method" in f:
                raise ValueError(f"invalid refinement record at {axis_value(hz)} Hz. "
                                 "Resume the calculation or select a completed band.")
            index = f_idx[failed[f_idx]][0]
            detail = krylov_failure(f, index)
            if precision_failure(f, index):
                raise ValueError(f"incomplete iterative result at {axis_value(hz)} Hz. "
                                 f"{detail}")
            detail = detail or "Increase the iteration limit or select a converged band."
            raise ValueError(f"iterative solver did not converge at {axis_value(hz)} Hz. "
                             f"{detail}")
        if mismatch[f_idx].any():
            hz = freqs[f_idx[mismatch[f_idx]][0]]
            raise ValueError(f"pressure check incomplete or failed at {axis_value(hz)} Hz")
        hz = freqs[f_idx[~done[f_idx]][0]]
        raise ValueError(f"incomplete table at {axis_value(hz)} Hz. Resume the calculation "
                         "or select a completed band.")
    warn_unverified_solve(f, f_idx)


def _validate_pressure(p, hz, attrs):
    """Check finite pressures and the plane-wave reference at zero frequency."""
    if not np.isfinite(p).all():
        raise ValueError("selected pressures contain non-finite values")
    if ("setup_sha256" in attrs and attrs.get("incidence") == "plane"
            and not np.all(p[:, :, hz == 0] == plane_wave_dc(attrs))):
        raise ValueError("inconsistent plane-wave pressure at 0 Hz")


def _load_table(path, receivers=None, elevations=None, band=None, *, ring=None):
    """Read selected samples. A ring requires an exact elevation and a single range."""
    with h5py.File(path, "r") as f:
        freqs, doa, pos, sources, done = pressure_axes(f)
        if freqs.dtype != f["freqs"].dtype:
            freqs = f["freqs"][:]
        attrs = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in f.attrs.items()}
        r_idx = np.arange(len(pos))[_axis_index(receivers, "receivers", len(pos))]
        targets = None
        if "requested_positions" in f:
            targets = _requested_positions(f["requested_positions"][:], pos)[r_idx]
        if ring is not None:
            d_idx = _ring_indices(doa, sources, *ring)
        elif elevations is not None:
            requested = np.atleast_1d(unmasked(elevations, "elevations"))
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
        _require_complete(f, freqs, done, f_idx)
        p = read_pressure(f["p"], r_idx, d_idx, f_idx)
        _validate_pressure(p, freqs[f_idx], attrs)
        src = sources[d_idx] if sources is not None else None
        if notice := previous_precision_notice(f, freqs[f_idx], pos[r_idx], src):
            warnings.warn(notice, RuntimeWarning, stacklevel=2)
    indices = d_idx if elevations is not None or ring is not None else None
    attrs = _selection_attrs(attrs, p.shape, len(doa), indices)
    rows = () if receivers is None else tuple((r_idx + 1).tolist())
    return Table(p, doa[d_idx], freqs[f_idx], pos[r_idx], attrs, src, _input_rows=rows,
                 requested_positions=targets)


def _reference_blocks(reference, hz):
    """Group contiguous frequencies with the same plane wave phase reference."""
    if not isinstance(reference, dict):
        yield slice(None), reference
        return
    start = 0
    origin = reference.get(hz[0])
    for i in range(1, len(hz)):
        current = reference.get(hz[i])
        if current != origin:
            yield slice(start, i), origin
            start, origin = i, current
    yield slice(start, None), origin


def free_field(t: Table, positions=None, doa=None, c: float | None = None, *,
               source_distance=None) -> Table:
    """Compute free-field pressures at the receiver positions.

    Parameters
    ----------
    t : Table
        Reference frequencies, directions and optional point-source positions.
    positions : array_like, shape (R, 3), optional
        Receiver positions [m]. By default, use the positions in `t`.
    doa : array_like, shape (D, 3), optional
        Unit vectors towards the sources. A new grid specifies plane waves
        unless `source_distance` is given. Omit both to keep the sources of `t`.
    c : float, optional
        Speed of sound [m/s]. Defaults to the table's sound speed, or 343 if absent.
    source_distance : float or array_like, shape (D,), optional
        Point source distance from the phase origin in metres. Supply one
        positive value for the grid or one per direction, in direction order.
        Use the same precision for the distance when selecting a response.

    Returns
    -------
    table : Table
        Free-field pressure normalized to unity at the origin.
    """
    pos = (unmasked(t.positions, "positions") if positions is None
           else coordinates(positions, "positions"))
    hz = unmasked(t.freqs, "freqs")
    rows = t._input_rows if positions is None else None
    targets = t.requested_positions if positions is None else None
    if c is None:
        c = t.attrs.get("c_sound", 343.0)
    c = _scalar(c, "c")
    if c <= 0:
        raise ValueError("c must be positive and finite")
    d = unmasked(t.doa, "directions") if doa is None else directions(doa)
    s = unmasked(t.sources, "sources") if doa is None and source_distance is None else None
    if source_distance is not None:
        distance = np.asarray(unmasked(source_distance, "source_distance"))
        if (distance.shape not in ((), (len(d),)) or distance.dtype.kind not in "iuf"
                or not np.isfinite(distance).all() or np.any(distance <= 0)):
            raise ValueError("source_distance must be positive and finite, "
                             "with one value for the grid or one per direction")
        wave = directions(d, stored=doa is None)
        s = (wave / np.linalg.norm(wave, axis=1, keepdims=True)) * distance[..., None]
    elif doa is not None and t.sources is not None:
        warnings.warn("Specifying doa switches point sources to plane waves. "
                      "Set source_distance in metres to use point sources on the new grid.",
                      UserWarning, stacklevel=2)
    attrs = dict(mesh_type="free_field", c_sound=c, incidence="point" if s is not None else "plane")
    if "origin_shift" in t.attrs:
        attrs["origin_shift"] = np.array(t.attrs["origin_shift"], copy=True)
    if "convention" in t.attrs:
        attrs["convention"] = t.attrs["convention"]
    k = 2 * np.pi * hz.astype(np.float64) / c
    if s is not None:
        if source_distance is not None or t.attrs.get("explicit_ranges"):
            attrs["explicit_ranges"] = True
        wave = d
    else:
        wave = t._wave_directions if doa is None else unit_directions(d)
        if wave is not d:
            attrs["normalized_directions"] = True
    p = np.empty((len(pos), len(d), len(k)), np.complex128)
    if p.size:
        reference = None
        if s is None:
            # Normalize angular samples using the same reference as the stored
            # pressures, even after excluding the original first receiver.
            if positions is None and t.attrs.get("mesh_type") == "free_field":
                reference = t.attrs.get("plane_reference_m")
            default = tuple(float(v) for v in pos[0])
            if isinstance(reference, dict):
                # A file or an interpolated band can lack a reference for some bins.
                reference = {f: reference[f] if reference.get(f) is not None else default
                             for f in hz}
            elif reference is None:
                reference = default
            attrs["plane_reference_m"] = reference
        nr, nd, _ = pressure_tile(len(pos), len(d))
        for band, point in _reference_blocks(reference, hz):
            origin = None if point is None else _plane_origin([point])
            for r in range(0, len(pos), nr):
                for j in range(0, len(d), nd):
                    src = None if s is None else s[j:j + nd]
                    _free_field_spectrum(p[r:r + nr, j:j + nd, band], k[band], pos[r:r + nr],
                                         wave[j:j + nd], src, origin)
    if s is not None:
        return Table(p, d.copy(), t.freqs.copy(), pos, attrs, s.copy(), _input_rows=rows,
                     requested_positions=targets)
    return Table(p, d, t.freqs.copy(), pos, attrs, _input_rows=rows,
                 requested_positions=targets)


def azimuth_ring(n: int = 360, elevation_deg: float = 0.0) -> np.ndarray:
    """Unit vectors at one elevation in degrees, shape (n, 3).

    Supply a positive integer for the number of equally spaced azimuths
    and a finite scalar for the elevation.
    """
    count = _scalar(n, "n")
    if count < 1 or not count.is_integer():
        raise ValueError("n must be a positive integer")
    e = np.radians(_scalar(elevation_deg, "elevation_deg"))
    a = np.radians(np.arange(int(count)) * 360.0 / count)
    return np.column_stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.full(n, np.sin(e))])


def _phase_product(a, b):
    """Normalize each microphone pair before combining frequencies."""
    cross = np.multiply(a, np.conj(b), dtype=np.complex128)
    cross /= np.abs(cross) + 1e-30
    return cross


def _srp_phat(X, S):
    """SRP-PHAT scores for observations (R, F) or (R, B, F) and steering vectors (R, G, F).

    Sum phase correlations over microphone pairs and frequencies (DiBiase 2000).
    Return one score per steering direction, shape (G,) or (B, G).
    """
    R = X.shape[0]
    out = np.zeros((*X.shape[1:-1], S.shape[1]))
    for i in range(R):
        for j in range(i + 1, R):
            g = _phase_product(X[i], X[j])
            s = _phase_product(S[i], S[j])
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
            cross = _phase_product(p[i], p[j])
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


def _permuted_microphones(truth, model):
    """Require a unique one-to-one match within one micrometre, as in compare_tables."""
    if np.array_equal(truth, model):
        return False
    from scipy.spatial import cKDTree

    distances, indices = cKDTree(model).query(truth, k=2)
    order = indices[:, 0]
    return (np.all(distances[:, 0] <= 1e-6) and np.all(distances[:, 1] > 1e-6)
            and np.unique(order).size == len(truth) and np.any(order != np.arange(len(truth))))


def _steering_inputs(table):
    """Strip empty masks without modifying the caller's table."""
    fields = {}
    for name in ("freqs", "doa", "positions", "p", "sources"):
        values = getattr(table, name)
        data = unmasked(values, name)
        if data is not values:
            fields[name] = data
    return replace(table, **fields) if fields else table


def _steering_roundoff(model, band, best, other, method):
    """Reconstruct roundoff for geometrically indistinguishable sources."""
    pos = np.asarray(model.positions, dtype=np.float64)
    hz = model.freqs[band].astype(np.float64)
    k = 2 * np.pi * hz / model.attrs["c_sound"]
    eps = 4 * np.finfo(float).eps

    def rotation(path, w):
        # Subtracting two large angles would introduce another rounding error.
        phase = np.exp(1j * (path[:, :, None] * w))
        return phase[:, :1] * phase[:, 1:].conj()

    def matching_phases(delta, scale):
        close = (abs(delta) <= eps * scale).all(axis=0)
        if not close.all():
            # A nonzero delay can span whole cycles at every selected frequency.
            rate = hz / model.attrs["c_sound"]
            cycles = delta[:, ~close, None] * rate
            error = abs(cycles - np.rint(cycles))
            bound = eps * np.broadcast_to(scale, delta.shape)[:, ~close, None] * rate
            close[~close] = (error <= bound).all(axis=(0, 2))
        return close

    if model.sources is not None:
        sources = np.vstack([model.sources[best], model.sources[other]])
        path, r, _ = _point_paths(pos, sources)
        # Only delays between microphones affect the steering vector up to scale.
        relative = path - path[:1]
        radius = np.linalg.norm(pos, axis=1)[:, None]
        close = matching_phases(relative[:, :1] - relative[:, 1:], 4 * (radius + radius[:1]))
        if method == "music":
            # Amplitudes are proportional if the distance ratios are constant.
            farthest = r.max(axis=0)
            scaled = r / farthest
            error = 2 * eps * (radius.max() + np.linalg.norm(sources, axis=1)) / farthest
            close &= (abs(scaled[:, :1] - scaled[:, 1:]) <= error[:1] + error[1:]).all(axis=0)
        if not close.any():
            return None
        shift = rotation(path, k)
        if method == "music":
            shift *= (r[:, 1:] / r[:, :1])[:, :, None]
    else:
        x = pos - pos[0]
        wave = model._wave_directions
        a, b = wave[best], wave[other]
        scale = (abs(pos) + abs(pos[0]) + abs(x)) @ (abs(a) + abs(b)).T
        close = matching_phases(x @ (a - b).T, scale)
        if not close.any():
            return None
        shift = np.ones((len(pos), len(other), len(k)), dtype=np.complex128)
        for block, origin in _reference_blocks(model.attrs["plane_reference_m"], hz):
            if origin is not None:
                path = _plane_paths(pos - origin, np.vstack([a, b]))
                shift[:, :, block] = rotation(path, k[block])
    shift[:, ~close] = 1.
    return shift


def _stored_aliases(steering, method, model=None, band=None):
    """Find directions with matching relative microphone responses."""
    if min(steering.shape[:2]) < 2:
        return None

    def phases(z):
        magnitude = np.abs(z)
        return z / np.where(magnitude > 0, magnitude, 1.)

    # A single pair screens the grid. Confirm each match with every receiver
    # and frequency, using the strongest channel as the phase reference.
    count, _, bins = steering.shape
    pair = steering[[0, -1], :, -1].astype(np.complex128)
    signature = phases(pair[0] * pair[1].conj())
    # Two cross products contain four rounded factors, each with unit
    # roundoff eps/2. Allow for their products and phase normalization.
    single = 3 * np.finfo(np.float32).eps
    double = 64 * np.finfo(float).eps

    def stored(z):
        # Selecting stored nodes during interpolation can promote them to complex128.
        with np.errstate(over="ignore", under="ignore"):
            return np.all(z == z.astype(np.complex64), axis=0)

    analytic = (model is not None and model.attrs.get("mesh_type") == "free_field"
                and "c_sound" in model.attrs and steering.dtype == np.complex128
                and (model.sources is not None or "plane_reference_m" in model.attrs))
    columns = max(1, _SRP_BLOCK_BYTES // (128 * count * bins))

    def matches(best):
        other = np.flatnonzero(abs(signature - signature[best]) <= single)
        other = other[other != best]
        if not other.size:
            return other
        a = steering[:, best, :].astype(np.complex128)
        ref = np.argmax(abs(a), axis=0)
        a_stored = stored(a)
        f = np.arange(bins)
        if method == "srp-phat":
            a = phases(a)
        keep = np.empty(len(other), bool)
        for start in range(0, len(other), columns):
            rows = slice(start, start + columns)
            b = steering[:, other[rows], :].astype(np.complex128)
            tol = np.where(a_stored & stored(b), single, double)
            if method == "srp-phat":
                b = phases(b)
            left = a[:, None, :] * b[ref, :, f].T
            right = b * a[ref, f]
            limit = tol * np.maximum(abs(left), abs(right))
            same = abs(left - right) <= limit
            if analytic and not same.all():
                shift = _steering_roundoff(model, band, best, other[rows], method)
                if shift is not None:
                    shift /= shift[ref, :, f].T
                    same |= abs(left - right * shift) <= limit
            same &= (a[:, None, :] == 0) == (b == 0)
            keep[rows] = same.all(axis=(0, 2))
        return other[keep]

    return matches


def doa_error(truth: Table, model: Table, band=None, method: str = "srp-phat",
              search: str = "azimuth", sources=None, *, min_separation=None) -> dict:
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
    min_separation : float, optional
        Report the strongest alternative direction at least this many degrees from the
        estimate. The separation is a great-circle angle in (0, 180].

    Returns
    -------
    result : dict
        ``"true"`` and ``"estimate"`` (unit vectors, shape (S, 3)), ``"angle"`` (great-circle
        error [deg], shape (S,)) and, with ``search="azimuth"``, ``"azimuth_error"`` [deg].
        ``"elevation_error"`` is the estimated elevation minus the true elevation [deg].
        ``"ambiguous"`` marks ties between distinct directions. This includes directions
        with indistinguishable relative microphone responses at the stored precision,
        even if roundoff changes the score. For free-field sources, this includes
        rounding in relative delays and in the distance ratios of point sources.
        SRP-PHAT compares phases only.
        ``"angle_bounds"`` gives the minimum and maximum great-circle errors [deg] among
        the tied directions, shape (S, 2). ``"elevation_bounds"`` gives the corresponding
        range of signed elevation errors. The estimate uses the first maximum.

        With ``min_separation``, ``alternative`` gives the competing unit vectors, shape (S, 3).
        ``separation`` is their angular distance from the estimates [deg]. ``score_gap`` is the
        difference between the highest and competing scores, averaged over frequency bins
        and, for SRP-PHAT, microphone pairs.
        All three fields contain NaN where no direction meets the separation requirement.

    Raises
    ------
    ValueError
        If receiver counts or frequencies differ, the band is empty, the method or
        search is invalid, or scores are constant or non-finite. Also raised if
        ``sources`` has the wrong shape or contains non-integer indices.
    IndexError
        If a source index is out of bounds for ``truth.doa``.

    Warns
    -----
    UserWarning
        If microphone positions match uniquely within one micrometre but in a
        different order. The calculation uses the supplied channel order.
    """
    truth = _steering_inputs(truth)
    model = _steering_inputs(model)
    if (truth.p.shape[0] != model.p.shape[0] or truth.freqs.shape != model.freqs.shape
            or not np.array_equal(truth.freqs, model.freqs)):
        raise ValueError("truth and model need the same receivers and frequencies")
    f_sel = _band_mask(truth.freqs, band)
    if not f_sel.any():
        raise ValueError("no frequencies in the selected band")
    if method not in ("srp-phat", "music"):
        raise ValueError("method must be 'srp-phat' or 'music'")
    if search not in ("azimuth", "full"):
        raise ValueError("search must be 'azimuth' or 'full'")
    if min_separation is not None:
        gap = np.asarray(unmasked(min_separation, "min_separation"))
        if gap.ndim or gap.dtype.kind not in "iuf" or not 0 < gap <= 180:
            raise ValueError("min_separation must be an angle in (0, 180] degrees")
        gap = float(gap)
    src = (np.arange(len(truth.doa)) if sources is None
           else np.asarray(unmasked(sources, "sources")))
    if src.ndim != 1 or (src.size and src.dtype.kind not in "iu"):
        raise ValueError("sources must be a one-dimensional array of integer indices")
    _check_bounds(src, "sources", len(truth.doa))
    if not src.size:
        src = src.astype(np.intp)
    elif _permuted_microphones(truth.positions, model.positions):
        warnings.warn("Microphone positions match in a different order. "
                      "Check the channel order in truth and model.", stacklevel=2)
    S = model.p[:, :, f_sel]
    aliases = _stored_aliases(S, method, model, f_sel)
    est = np.empty((len(src), 3))
    bounds = np.empty((len(src), 2))
    elevation_bounds = np.empty_like(bounds)
    true = truth.doa[src]
    elevation = _elevation_degrees(true)
    ambiguous = np.zeros(len(src), dtype=bool)
    if min_separation is not None:
        alternative = np.full_like(est, np.nan)
        separation = np.full(len(src), np.nan)
        score_gap = np.full(len(src), np.nan)
        scale = int(f_sel.sum())
        if method == "srp-phat":
            r = len(model.p)
            scale *= r * (r - 1) // 2
    for n, (s, scores) in enumerate(_direction_scores(truth.p, src, f_sel, S, method)):
        if (not np.isfinite(scores).all() or not scores.any()
                or (scores.size > 1 and np.allclose(scores, scores[0], rtol=1e-12, atol=1e-14))):
            raise ValueError(f"no direction can be resolved for source {s} in the selected band")
        best = int(np.argmax(scores))
        est[n] = model.doa[best]
        if min_separation is not None:
            angles = angle_between(est[n], model.doa)
            eligible = np.flatnonzero((angles > 1e-9) & (angles >= gap - 1e-12))
            if eligible.size:
                second = eligible[np.argmax(scores[eligible])]
                alternative[n] = model.doa[second]
                separation[n] = angles[second]
                score_gap[n] = (scores[best] - scores[second]) / scale
        tied = np.flatnonzero(scores[best] - scores <= 1e-14 + 1e-12 * abs(scores[best]))
        if aliases is not None:
            extra = aliases(best)
            if extra.size:
                tied = np.union1d(tied, extra)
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
    if min_separation is not None:
        out.update(alternative=alternative, separation=separation, score_gap=score_gap)
    if search == "azimuth":
        az_t = np.degrees(np.arctan2(true[:, 1], true[:, 0]))
        az_e = np.degrees(np.arctan2(est[:, 1], est[:, 0]))
        out["azimuth_error"] = (az_e - az_t + 180) % 360 - 180
    return out


def summarize(err: dict, key: str = None) -> str:
    """Summarize angular errors in degrees, including bias for azimuth and elevation."""
    key = key or ("azimuth_error" if "azimuth_error" in err else "angle")
    e = err[key]
    a = np.abs(e)
    measure = "great-circle error" if key == "angle" else "|err|"
    summary = (f"mean {measure} {a.mean():.2f} deg, 95th pct {np.percentile(a, 95):.2f}, "
               f"max {a.max():.2f}")
    if key != "angle":
        summary += f", mean signed {e.mean():+.2f}"
    count = np.count_nonzero(err.get("ambiguous", False))
    if count:
        summary += f", {count} of {len(a)} with tied directions"
    return summary
