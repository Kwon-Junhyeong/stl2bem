"""Compare synchronized microphone spectra with a simulated response table."""
from __future__ import annotations

import numpy as np

from ._inputs import directions, frequencies, is_sequence, source_positions, unmasked
from .comparison import _open, _pressure, _same, _warn_selected


def _threshold(value, name):
    x = np.asarray(unmasked(value, name))
    if x.ndim or x.dtype.kind not in "iuf" or not np.isfinite(x) or x < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return float(x)


def _channels(indices, rows, count):
    if indices is None:
        if count != rows:
            raise ValueError("give channels to select one recording channel per microphone")
        return np.arange(rows)
    indices = np.asarray(unmasked(indices, "channels"))
    if indices.shape != (rows,) or indices.dtype.kind not in "iu":
        raise ValueError("channels must contain one integer per model microphone")
    if (indices < 0).any() or (indices >= count).any():
        raise IndexError("recording channel out of range")
    if len(np.unique(indices)) != rows:
        raise ValueError("a recording channel cannot be assigned to several microphones")
    return indices.astype(np.intp, copy=False)


def _selected(values, order, shape, name):
    # Array conversion can discard masks inside a list of frequency vectors.
    if is_sequence(values) and len(values) == shape[0]:
        for i in order:
            unmasked(values[i], name)
    data = np.asanyarray(values)
    if data.shape != shape or data.dtype.kind not in "iufc":
        raise ValueError(f"{name} must be numeric with shape {shape}")
    rows = unmasked(data[order], name)
    return np.asarray(rows, dtype=np.complex128)


def _normalize(values):
    """Scale a channel vector before forming its squared norm."""
    peak = np.maximum(abs(values.real).max(axis=0), abs(values.imag).max(axis=0))
    scale = np.where(peak > 0, peak, 1.)
    scaled = np.empty_like(values)
    np.divide(values.real, scale, out=scaled.real)
    np.divide(values.imag, scale, out=scaled.imag)
    return scaled, peak > 0


def _relative_error(y, p):
    """Fit one common complex amplitude per source and frequency."""
    a, recorded = _normalize(y)
    b, predicted = _normalize(p)
    coefficient = (b.conj() * a).sum(axis=0) / np.where(predicted, (abs(b)**2).sum(axis=0), 1.)
    error = np.linalg.norm(a - b * coefficient, axis=0)
    return np.divide(error, np.linalg.norm(a, axis=0), out=np.full_like(error, np.nan),
                     where=recorded & predicted)


def _divide(values, divisor, out, use=True):
    """Rescale tiny complex denominators before taking a reciprocal."""
    tiny = np.maximum(abs(divisor.real), abs(divisor.imag)) < np.finfo(float).tiny
    if np.any(tiny & use):
        scale = np.where(tiny, 2.**512, 1.)
        values = values * scale
        divisor = divisor * scale
    np.divide(values, divisor, out=out, where=use)


def _ratios(values, ref, use):
    ratios = np.full(values.shape, np.nan + 1j * np.nan)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        _divide(values, values[ref], ratios, use)
    if not np.isfinite(abs(ratios[use])).all() or (ratios[use] == 0).any():
        raise ValueError("unrepresentable channel ratio. Check the amplitude thresholds.")
    return ratios


def compare_recordings(model, spectra, *, freqs, doa=None, sources=None, channels=None,
                       reference=0, channel_response=None, min_amplitude=0., min_pressure=0.):
    """Compare recorded and predicted microphone responses to one source at a time.

    Parameters
    ----------
    model : Table or path-like
        Simulated pressures for R microphones, D sources and F frequencies.
    spectra : array_like, shape (C, D, F)
        Synchronized spectra in recording channel order, using the sign of numpy.fft.rfft.
        All channels must share the same time origin for each source.
        Selected channels must have no missing samples or calibration values.
    freqs : array_like, shape (F,)
        Frequencies of the recordings [Hz], in model order.
    doa : array_like, shape (D, 3), optional
        Unit vectors towards the sources for a plane-wave model, in model order.
    sources : array_like, shape (D, 3), optional
        Source positions [m] for a point-source model, in the model coordinate frame and order.
    channels : array_like of int, shape (R,), optional
        Zero-based recording channel for each model row. Default is the model order.
    reference : int, optional
        Zero-based model row for the channel ratios. Default is the first row.
    channel_response : array_like, shape (C, F), optional
        Measured gain and phase per recording channel. The spectra are divided by this response.
        A delay of t seconds contributes exp(-2j*pi*f*t).
    min_amplitude, min_pressure : float, optional
        Lower limits for channel ratios, in recorded units before calibration and in model
        pressure units, respectively. Both default to zero.

    Returns
    -------
    result : dict
        ``relative_error`` of shape (D, F) is the residual norm divided by the recorded norm
        after fitting one complex source amplitude across all microphones. It uses all selected
        channels, including nulls. An all-zero vector gives NaN.
        ``recorded`` and ``predicted`` are complex ratios to the reference, shape (R, D, F).
        ``level_db`` and ``phase_deg`` give recorded minus predicted level and wrapped phase.
        ``valid`` is true where both microphones exceed both limits. Invalid ratios and their
        differences are NaN. ``channels`` gives the recording indices in model order.
    """
    floor = _threshold(min_amplitude, "min_amplitude")
    bound = _threshold(min_pressure, "min_pressure")
    freq = frequencies(freqs)
    with _open(model) as (table, done):
        _same(freq, table.freqs, "frequencies", 0.)
        if table.sources is None:
            if doa is None or sources is not None:
                raise ValueError("provide doa for a plane-wave model")
            _same(directions(doa, stored=True), table.doa, "source directions", 1e-7)
        else:
            if sources is None or doa is not None:
                raise ValueError("provide sources for a point-source model")
            _same(source_positions(sources)[0], table.sources, "source positions", 1e-8)
        rows, count, bins = table.p.shape
        if rows < 2:
            raise ValueError("comparison requires at least two microphones")
        ref = np.asarray(unmasked(reference, "reference"))
        if ref.ndim or ref.dtype.kind not in "iu" or not 0 <= ref < rows:
            raise ValueError("reference must be a zero-based model row")
        ref = int(ref)
        if not is_sequence(spectra):
            spectra = np.asanyarray(spectra)
            if spectra.ndim != 3:
                raise ValueError("spectra must have shape (channels, sources, frequencies)")
        size = len(spectra)
        order = _channels(channels, rows, size)
        y = _selected(spectra, order, (size, count, bins), "spectra")
        if not np.isfinite(y).all():
            raise ValueError("non-finite spectrum in a selected channel")
        strong = abs(y) > floor
        if channel_response is not None:
            gains = _selected(channel_response, order, (size, bins), "channel_response")
            if not np.isfinite(gains).all() or (gains == 0).any():
                raise ValueError("selected channel responses must be finite and nonzero")
            active = y != 0
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                _divide(y, gains[:, None, :], y)
            if not np.isfinite(y).all() or np.any(active & (y == 0)):
                raise ValueError("calibrated spectrum is outside the numeric range")
        _warn_selected(table, done, np.arange(bins))
        p = np.empty_like(y)
        m, d = np.arange(rows), np.arange(count)
        for i in range(bins):
            p[:, :, i] = _pressure(table, done, i, m, d)
    strong &= abs(p) > bound
    valid = strong & strong[ref]
    observed = _ratios(y, ref, valid)
    predicted = _ratios(p, ref, valid)
    level = 20 * (np.log10(abs(observed)) - np.log10(abs(predicted)))
    diff = np.angle(observed) - np.angle(predicted)
    phase = np.rad2deg(np.arctan2(np.sin(diff), np.cos(diff)))
    return dict(relative_error=_relative_error(y, p), recorded=observed, predicted=predicted,
                level_db=level, phase_deg=phase, valid=valid, channels=order)
