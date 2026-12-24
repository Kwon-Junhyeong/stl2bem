"""Read pressure tables, compute free-field responses and estimate localization errors."""
from __future__ import annotations

from dataclasses import dataclass, field

import h5py
import numpy as np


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
        az = np.degrees(np.arctan2(self.doa[:, 1], self.doa[:, 0])) % 360
        el = np.degrees(np.arcsin(np.clip(self.doa[:, 2], -1, 1)))
        return az, el

    def select(self, receivers=None, doa=None, freqs=None) -> "Table":
        """Select receivers, directions and frequencies by index array, slice or mask."""
        r = slice(None) if receivers is None else receivers
        d = slice(None) if doa is None else doa
        f = slice(None) if freqs is None else freqs
        return Table(self.p[r][:, d][:, :, f], self.doa[d], self.freqs[f], self.positions[r],
                     dict(self.attrs), None if self.sources is None else self.sources[d])


def _slices(indices):
    """Pair positive-stride HDF5 slices with consecutive output slices."""
    steps = np.diff(indices)
    if not len(steps) or (steps[0] > 0 and np.all(steps == steps[0])):
        step = int(steps[0]) if len(steps) else 1
        return [(slice(indices[0], indices[-1] + 1, step), slice(None))]
    runs = []
    start = 0
    while start < len(indices):
        stop = start + 1
        step = max(1, steps[start]) if start < len(steps) else 1
        while stop < len(indices) and steps[stop - 1] == step:
            stop += 1
        runs.append((slice(indices[start], indices[stop - 1] + 1, step), slice(start, stop)))
        start = stop
    return runs


def _read_pressure(dataset, receivers, directions, frequencies):
    """Read only the requested (receiver, direction, frequency) blocks."""
    axes = receivers, directions, frequencies
    shape = tuple(map(len, axes))
    if not all(shape):
        return np.empty(shape, dtype=dataset.dtype)
    rows, cols, bands = map(_slices, axes)
    if len(rows) == len(cols) == len(bands) == 1:
        return dataset[rows[0][0], cols[0][0], bands[0][0]]
    p = np.empty(shape, dtype=dataset.dtype)
    for r, i in rows:
        for d, j in cols:
            for f, k in bands:
                p[i, j, k] = dataset[r, d, f]
    return p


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
        freqs = f["freqs"][:].astype(np.float64)
        pos = (f["positions"] if "positions" in f else f["centroids"])[:].astype(np.float64)
        attrs = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in f.attrs.items()}
        r_idx = np.arange(len(pos))
        if receivers is not None:
            index = np.atleast_1d(receivers)
            if index.ndim != 1 or (index.size and index.dtype.kind not in "iub"):
                raise ValueError("receivers must be a one-dimensional array of indices")
            r_idx = r_idx[index] if index.size else r_idx[:0]
        if elevations is not None:
            el = np.degrees(np.arcsin(np.clip(doa[:, 2], -1, 1)))
            levels = np.unique(np.round(el, 6))
            d_idx = np.concatenate(
                [np.nonzero(np.isclose(el, levels[np.argmin(np.abs(levels - e))]))[0]
                 for e in np.atleast_1d(elevations)])
            d_idx.sort()
        else:
            d_idx = np.arange(len(doa))
        f_idx = (np.arange(len(freqs)) if band is None
                 else np.nonzero((freqs >= band[0]) & (freqs <= band[1]))[0])
        if not f_idx.size:
            raise ValueError("no frequencies in the selected band")
        if "solver_converged" in f:
            failed = ((f["solver_iterations"][:][f_idx] >= 0)
                      & (f["solver_converged"][:][f_idx] == 0))
            if failed.any():
                hz = freqs[f_idx[failed][0]]
                raise ValueError(f"iterative solver did not converge at {hz:g} Hz. "
                                 "Resume with a higher iteration limit or select a converged band.")
        if f.attrs.get("check_pressure", False):
            if "solver_pressure_ratio" not in f:
                raise ValueError("missing pressure check results")
            ratio = f["solver_pressure_ratio"][:][f_idx]
            failed = ~np.isfinite(ratio) | (ratio < 0) | (ratio > 1)
            if failed.any():
                hz = freqs[f_idx[failed][0]]
                raise ValueError(f"pressure check incomplete or failed at {hz:g} Hz")
        if "freq_done" in f:
            pending = f["freq_done"][:][f_idx] == 0
            if pending.any():
                hz = freqs[f_idx[pending][0]]
                raise ValueError(f"incomplete table at {hz:g} Hz. Resume the calculation "
                                 "or select a completed band.")
        p = _read_pressure(f["p"], r_idx, d_idx, f_idx)
        if not np.isfinite(p).all():
            raise ValueError("selected pressures contain non-finite values")
        src = f["source_positions"][:][d_idx] if "source_positions" in f else None
    return Table(p, doa[d_idx], freqs[f_idx], pos[r_idx], attrs, src)


def free_field(t: Table, positions=None, doa=None, c: float = 343.0) -> Table:
    """Compute free-field pressures at the receiver positions.

    Parameters
    ----------
    t : Table
        Reference frequencies, directions and optional point-source positions.
    positions : array_like, shape (R, 3), optional
        Receiver positions [m]. By default, use the positions in `t`.
    doa : array_like, shape (D, 3), optional
        Plane-wave directions. By default, use the sources of `t`.
    c : float
        Speed of sound [m/s].

    Returns
    -------
    table : Table
        Free-field pressure normalized to unity at the origin.
    """
    pos = t.positions if positions is None else np.asarray(positions, np.float64)
    k = 2 * np.pi * t.freqs / c
    if t.sources is not None and doa is None:
        s = t.sources
        r = np.linalg.norm(pos[:, None] - s[None], axis=2)  # (R, D)
        if (r == 0).any():
            raise ValueError("point sources must not coincide with receivers")
        r0 = np.linalg.norm(s, axis=1)[None]
        if (r0 == 0).any():
            raise ValueError("a point source at the origin cannot be normalized")
        dr = ((pos * pos).sum(1)[:, None] - 2 * pos @ s.T) / (r + r0)
        p = (r0 / r)[:, :, None] * np.exp(-1j * dr[:, :, None] * k[None, None, :])
        return Table(p, t.doa.copy(), t.freqs.copy(), pos, {"mesh_type": "free_field"}, s.copy())
    d = t.doa if doa is None else np.asarray(doa, np.float64)
    p = np.exp(1j * (pos @ d.T)[:, :, None] * k[None, None, :])
    return Table(p, d, t.freqs.copy(), pos, {"mesh_type": "free_field"})


def azimuth_ring(n: int = 360, elevation_deg: float = 0.0) -> np.ndarray:
    """Unit vectors of `n` equally spaced azimuths at one elevation, shape (n, 3)."""
    a = np.radians(np.arange(n) * 360.0 / n)
    e = np.radians(elevation_deg)
    return np.column_stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.full(n, np.sin(e))])


def _srp_phat(X, S):
    """SRP-PHAT map (G,) of one source X (R, F) for the steering vectors S (R, G, F).

    The PHAT-weighted cross-spectra are projected on the steering phases and summed over the
    microphone pairs and the frequency bins (DiBiase 2000).
    """
    R = X.shape[0]
    out = np.zeros(S.shape[1])
    for i in range(R):
        for j in range(i + 1, R):
            g = X[i] * np.conj(X[j])
            g = g / (np.abs(g) + 1e-30)
            s = S[i] * np.conj(S[j])
            s = s / (np.abs(s) + 1e-30)
            out += np.real(np.conj(s) @ g)
    return out


def _music(X, S, n_src: int = 1):
    """MUSIC map (G,) of one source X (R, F) for the steering vectors S (R, G, F).

    Narrowband MUSIC is applied in every bin to the rank-one covariance of X, and the normalized
    pseudo-spectra are summed over the bins.
    """
    R, F = X.shape
    out = np.zeros(S.shape[1])
    for fi in range(F):
        x = X[:, fi:fi + 1]
        C = x @ x.conj().T + 1e-9 * np.real(np.vdot(x, x)) * np.eye(R)
        w, V = np.linalg.eigh(C)
        En = V[:, : R - n_src]
        a = S[:, :, fi]
        a = a / (np.linalg.norm(a, axis=0, keepdims=True) + 1e-30)
        ps = 1.0 / (np.sum(np.abs(En.conj().T @ a) ** 2, axis=0) + 1e-12)
        out += ps / ps.max()
    return out


def angle_between(u, v) -> np.ndarray:
    """Angle between unit vectors along the last axis, in degrees."""
    return np.degrees(np.arccos(np.clip(np.sum(u * v, -1), -1, 1)))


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
        horizon. ``"full"`` reports the great-circle angle only.
    sources : array_like of int, optional
        Indices of the directions of `truth` to test. Default: all.

    Returns
    -------
    result : dict
        ``"true"`` and ``"estimate"`` (unit vectors, shape (S, 3)), ``"angle"`` (great-circle
        error [deg], shape (S,)) and, with ``search="azimuth"``, ``"azimuth_error"`` [deg].

    Raises
    ------
    ValueError
        If the receiver counts or frequencies differ, or the band contains no samples.
    """
    if (truth.p.shape[0] != model.p.shape[0] or truth.freqs.shape != model.freqs.shape
            or not np.allclose(truth.freqs, model.freqs)):
        raise ValueError("truth and model need the same receivers and frequencies")
    f_sel = (np.ones(len(truth.freqs), bool) if band is None
             else (truth.freqs >= band[0]) & (truth.freqs <= band[1]))
    if not f_sel.any():
        raise ValueError("no frequencies in the selected band")
    S = model.p[:, :, f_sel]
    est_fn = {"srp-phat": _srp_phat, "music": _music}[method]
    src = np.arange(len(truth.doa)) if sources is None else np.asarray(sources)
    est = np.empty((len(src), 3))
    for n, s in enumerate(src):
        est[n] = model.doa[int(np.argmax(est_fn(truth.p[:, s, f_sel], S)))]
    true = truth.doa[src]
    out = {"true": true, "estimate": est, "angle": angle_between(true, est)}
    if search == "azimuth":
        az_t = np.degrees(np.arctan2(true[:, 1], true[:, 0]))
        az_e = np.degrees(np.arctan2(est[:, 1], est[:, 0]))
        out["azimuth_error"] = (az_e - az_t + 180) % 360 - 180
    return out


def summarize(err: dict, key: str = None) -> str:
    """Summarize absolute and signed angular errors in degrees."""
    e = err[key or ("azimuth_error" if "azimuth_error" in err else "angle")]
    a = np.abs(e)
    return (f"mean |err| {a.mean():.2f} deg, 95th pct {np.percentile(a, 95):.2f}, "
            f"max {a.max():.2f}, mean signed {e.mean():+.2f}")
