"""Evaluate spherical scattering solutions in the exp(+jωt) convention.

The source direction is opposite to the propagation direction. Outgoing waves
use spherical Hankel functions of the second kind.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import eval_legendre, spherical_jn, spherical_yn

from ._inputs import check_separation, coordinates, directions, unit_directions


def _n_terms(x_max: float) -> int:
    """Truncation order for the scattered field at x_max = ka."""
    return int(x_max + 10 * max(x_max, 1e-3) ** (1 / 3) + 12)


def _hankel(n, x, derivative=False):
    """Spherical Hankel function h_n^(1)(x), or its derivative.

    The value is assembled from its real and imaginary parts, because ``j + 1j * y`` would turn an
    overflowed ``y = -inf`` into ``nan + inf j``. Overflowed entries stay non-finite.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        j, y = spherical_jn(n, x, derivative), spherical_yn(n, x, derivative)
    h = np.empty(np.broadcast(j, y).shape, np.complex128)
    h.real, h.imag = j, y
    return h


def _check_dropped(mag, first_dropped, n_total=None, rtol=1e-14):
    """Raise FloatingPointError if terms were dropped before the series converged.

    `mag` (n,) bounds the term of every order. The terms from `first_dropped` on were set to zero
    because h_n'(ka) overflowed, or cut off because h_n(k r_s) or h_n(kr) overflowed before the
    `n_total` planned terms. The last kept terms must be below `rtol` times the largest one.
    """
    if first_dropped >= (len(mag) if n_total is None else n_total):
        return
    if first_dropped == 0:
        raise FloatingPointError("series overflow at the first term (ka too small)")
    tail = mag[max(0, first_dropped - 3):first_dropped].max()
    if not np.isfinite(tail) or tail > rtol * np.nanmax(mag[:first_dropped]):
        raise FloatingPointError("series overflow: a factor overflowed before the series converged "
                                 "(sources very close to the points, or ka very small)")


def _sphere_inputs(k, a, points):
    for value, name in ((k, "wavenumber"), (a, "radius")):
        x = np.asarray(value)
        if x.ndim or x.dtype.kind not in "iuf" or not np.isfinite(x):
            raise ValueError(f"{name} must be a finite real scalar")
    if k < 0 or a <= 0:
        raise ValueError("expected a nonnegative wavenumber and a positive radius")
    x = coordinates(np.atleast_2d(points), "points")
    r = np.linalg.norm(x, axis=1)
    if (r < a * (1 - 1e-6)).any():
        raise ValueError("points inside the sphere")
    # Accept the small inward rounding of a surface point stored in single precision.
    if (r < a).any():
        x = x * (np.maximum(r, a) / r)[:, None]
        r = np.maximum(r, a)
    return float(k), float(a), x, r


@np.errstate(under="ignore")
def _sphere_coefficients(z, order):
    """Return the outgoing Hankel ratios and rigid scattering coefficients at z = ka."""
    # R[n] = z h[n+1] / h[n] for h of the second kind. The outgoing solution
    # is dominant at large orders. Recur forwards for R and backwards for
    # B[n] = i z j[n] h[n] using the Wronskian, without forming h[n] itself.
    # Start the backward recurrence 16 orders beyond the last retained term.
    ratio = np.empty(order + 1 + 16, complex)
    ratio[0] = 1 + 1j * z
    for n in range(1, len(ratio)):
        ratio[n] = 2 * n + 1 - z * z / ratio[n - 1]
    product = 0j
    coeff = np.empty(order + 1, complex)
    for n in range(len(ratio) - 1, -1, -1):
        product = (product * (z * z / ratio[n]) - 1) / ratio[n]
        if n <= order:
            # z h'[n] / h[n] = n - R[n].
            coeff[n] = (2 * n + 1) * (product - 1 / (n - ratio[n]))
    return ratio, coeff


def _static_scattering(a, x, r, directions, s):
    """Sum the Neumann image series for a point source at zero frequency."""
    u = (a / r)[:, None]
    q = u * (a / s)
    # The distance to the image can be small even when both radii round to a.
    gap = ((r - a) / r)[:, None] + u * ((s - a) / s)
    angle = cdist(x / r[:, None], directions)
    d = np.hypot(gap, np.sqrt(q) * angle)
    # The integral of the Legendre generating function supplies 1 / (n + 1).
    integral = np.log1p(2 * q / (d + gap))
    np.divide(integral, q, out=integral, where=q > 0)
    return np.where(q > 0, u * (1 / d - integral), 0.)


@np.errstate(under="ignore")
def _add_scattering(out, mu, k, a, r, s, ratio, coeff):
    """Accumulate one block of point and source pairs with two Legendre orders."""
    z = k * a
    u = (a / r)[:, None]
    v = a / s if s is not None else 0.
    # Start at order zero. At each order the receiver factor is h(kr)/h(ka).
    # The source factor also divides out the free field at the origin.
    receiver = u * np.exp(-1j * k * (r - a)[:, None])
    source = np.exp(1j * z)
    rx = u + 1j * z
    rs = v + 1j * z
    prev, poly = 0., 1.
    for n, weight in enumerate(coeff):
        out += (weight * receiver) * source * poly
        receiver *= rx / ratio[n]
        source = source * (rs / ratio[n])
        rx = (2 * n + 3) * u - z * z / rx
        if s is not None:
            rs = (2 * n + 3) * v - z * z / rs
        prev, poly = poly, ((2 * n + 1) * mu * poly - n * prev) / (n + 1)


def _rigid_pressure(k, a, x, r, dirs, sources=None, s=None):
    if k > 0:
        order = _n_terms(k * a)
        if s is not None:
            q = (a / r.min()) * (a / s.min())
            if q > 1e-15 ** (1 / 3000):
                raise ValueError("source and receiver too close to the sphere for the series")
            if q > 0:
                order += int(np.ceil(np.log(1e-15) / np.log(q)))
        ratio, coeff = _sphere_coefficients(k * a, order)
    out = np.empty((len(x), len(dirs)), complex)
    rows = max(1, 65536 // len(dirs))
    for start in range(0, len(x), rows):
        sl = slice(start, start + rows)
        pos, radii, p = x[sl], r[sl], out[sl]
        if sources is None:
            p[:] = np.exp(1j * k * (pos @ dirs.T))
        else:
            dist = cdist(pos, sources)
            check_separation(dist, s)
            # Rationalize |x - source| - s for distant sources.
            dr = (radii[:, None] ** 2 - 2 * (pos @ sources.T)) / (dist + s)
            p[:] = (s / dist) * np.exp(-1j * k * dr)
        if k > 0:
            mu = np.clip((pos / radii[:, None]) @ dirs.T, -1., 1.)
            _add_scattering(p, mu, k, a, radii, s, ratio, coeff)
        elif sources is not None:
            p += _static_scattering(a, pos, radii, dirs, s)
    if not np.isfinite(out).all():
        raise FloatingPointError("nonfinite pressure in the rigid sphere solution")
    return out


def rigid_sphere(k: float, a: float, points, doa) -> np.ndarray:
    """Total pressure on or outside a rigid sphere for plane waves.

    Parameters
    ----------
    k : float
        Nonnegative wavenumber [rad/m].
    a : float
        Radius of the sphere, centred at the origin [m].
    points : array_like, shape (P, 3)
        Points on or outside the sphere [m].
    doa : array_like, shape (D, 3)
        Unit vectors towards the sources.

    Returns
    -------
    p : ndarray of complex, shape (P, D)
        Total pressure in the package convention, for incident waves of unit amplitude at the
        origin.

    Notes
    -----
    At zero frequency the total pressure is one for every pair.
    """
    k, a, x, r = _sphere_inputs(k, a, points)
    d = unit_directions(directions(np.atleast_2d(doa)))
    return _rigid_pressure(k, a, x, r, d)


def impedance_sphere(k, a, points, doa, normalized_admittance):
    """Plane-wave pressure on or outside a sphere with constant beta = rho*c/Z."""
    beta = complex(normalized_admittance)
    if not np.isfinite(beta) or beta.real < 0 or a <= 0 or k < 0:
        raise ValueError("expected a positive radius, nonnegative k and finite passive beta")
    points = np.atleast_2d(np.asarray(points, np.float64))
    doa = unit_directions(directions(np.atleast_2d(doa)))
    r = np.linalg.norm(points, axis=1)
    if (r < a * (1 - 1e-12)).any():
        raise ValueError("points inside the sphere")
    p = np.exp(1j * k * (points @ doa.T))
    if k == 0:
        return p
    mu = (points / r[:, None]) @ doa.T
    z = k * a
    n = np.arange(_n_terms(z) + 1)
    # Outgoing h^(2) for exp(+i omega t), with dp/dn = ik beta p on the sphere.
    with np.errstate(invalid="ignore", over="ignore"):
        den = _hankel(n, z, True).conj() - 1j * beta * _hankel(n, z).conj()
    bad = np.flatnonzero(~np.isfinite(den))
    count = int(bad[0]) if bad.size else len(n)
    m = n[:count]
    num = spherical_jn(m, z, True) - 1j * beta * spherical_jn(m, z)
    coef = -(2 * m + 1) * 1j ** m * num / den[:count]
    radial = coef[:, None] * _hankel(m[:, None], k * r[None]).conj()
    _check_dropped(np.abs(radial).max(axis=1), count, len(n))
    for order, term in zip(m, radial):
        p += term[:, None] * eval_legendre(order, mu)
    return p


def rigid_sphere_point(k: float, a: float, points, sources) -> np.ndarray:
    """Total pressure on or outside a rigid sphere for point sources.

    Parameters
    ----------
    k : float
        Nonnegative wavenumber [rad/m].
    a : float
        Radius of the sphere, centred at the origin [m].
    points : array_like, shape (P, 3)
        Points on or outside the sphere [m].
    sources : array_like, shape (S, 3)
        Source positions [m], outside the sphere and distinct from all receivers.

    Returns
    -------
    p : ndarray of complex, shape (P, S)
        Total pressure in the package convention, divided by the free-field pressure that the
        source produces at the origin, like the tables of stl2bem.

    Notes
    -----
    The incident pressure is evaluated directly, so receivers may be farther
    from the centre than the sources. At zero frequency the scattered field
    is the static solution with zero normal derivative of the total pressure.

    For positive frequencies the series for the scattered field decays as
    (a**2 / (r * s))**n at high orders, where r and s are the distances of
    the receiver and source from the centre. A ValueError is raised if this
    factor needs more than 3000 orders to fall below 1e-15.
    """
    k, a, x, r = _sphere_inputs(k, a, points)
    src = coordinates(np.atleast_2d(sources), "sources")
    s = np.linalg.norm(src, axis=1)
    if (s <= a).any():
        raise ValueError("sources must lie outside the sphere")
    return _rigid_pressure(k, a, x, r, src / s[:, None], src, s)


def interior_dirichlet_ka(n_max: int = 3, count: int = 3) -> list[tuple[float, int]]:
    """Irregular frequencies of the CBIE for a sphere.

    They are the zeros ka of j_n, the interior Dirichlet eigenvalues.

    Parameters
    ----------
    n_max : int
        Largest order n.
    count : int
        Number of zeros of every order.

    Returns
    -------
    zeros : list of (float, int)
        Pairs ``(ka, n)``, sorted by ka.
    """
    from scipy.optimize import brentq

    for name, value in (("n_max", n_max), ("count", count)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    n_max, count = int(n_max), int(count)
    out = []
    for n in range(n_max + 1):
        # The first positive zero exceeds n. Successive zeros are at least pi apart.
        left = max(0.5, float(n))
        value = spherical_jn(n, left)
        found = 0
        while found < count:
            right = left + np.pi / 2
            end = spherical_jn(n, right)
            if end == 0 or (value != 0 and np.signbit(end) != np.signbit(value)):
                root = brentq(lambda x: spherical_jn(n, x), left, right)
                out.append((root, n))
                found += 1
            left, value = right, end
    return sorted(out)
