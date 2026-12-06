"""Reference solution: plane wave scattered by a rigid sphere (in the package convention).

Physics form (e^{-iwt}, incident exp(i k u.r), u the propagation direction):
    p = sum_n (2n + 1) i^n [ j_n(kr) - j_n'(ka) / h_n'(ka) h_n(kr) ] P_n(cos gamma),   cos gamma = u . r_hat
and on the surface r = a (Wronskian):  p = sum_n (2n + 1) i^n (i / (ka)^2) / h_n'(ka) P_n(cos gamma).
The package convention (e^{+jwt}, incident exp(+jk d.r), d towards the source) is the complex conjugate with u = -d.

Small ka. The scattered part of every term carries 1 / h_n'(ka), and |h_n'(ka)| grows like (n + 1) (2n - 1)!! /
(ka)^(n + 2): at ka = 0.1 it exceeds the double-precision range from n = 106 on (ka = 0.2: 116), while the term count
follows the largest kr or the distance of the sources. Those terms are far below the rounding of the sum; they are
set to zero, and the series is checked to have converged before that point.
"""
from __future__ import annotations

import numpy as np
from scipy.special import eval_legendre, spherical_jn, spherical_yn


def _n_terms(x_max: float) -> int:
    return int(x_max + 10 * max(x_max, 1e-3) ** (1 / 3) + 12)


def _hankel(n, x, derivative=False):
    """Spherical Hankel function h_n^(1)(x) (or its derivative) from its real and imaginary parts: j + 1j * y would
    turn an overflowed y = -inf into NaN + inf j (1j * inf has a NaN real part). Overflowed entries stay non-finite."""
    with np.errstate(over="ignore", invalid="ignore"):
        j, y = spherical_jn(n, x, derivative), spherical_yn(n, x, derivative)
    h = np.empty(np.broadcast(j, y).shape, np.complex128)
    h.real, h.imag = j, y
    return h


def _inverse_hprime(n, ka):
    """1 / h_n'(ka), zero where h_n'(ka) overflows (|1 / h_n'| < 1e-308 there), and the index of the first such n."""
    hp = _hankel(n, ka, True)
    ok = np.isfinite(hp)
    inv = np.zeros(len(n), np.complex128)
    inv[ok] = 1.0 / hp[ok]
    bad = np.nonzero(~ok)[0]
    return inv, (int(bad[0]) if len(bad) else len(n))


def _check_dropped(mag, first_dropped, n_total=None, rtol=1e-14):
    """mag (n,): bound of the term of order n. Terms from first_dropped on were set to zero (h_n'(ka) overflowed) or
    cut off (n_total terms were planned, but h_n(k r_s) or h_n(kr) overflowed first): the last kept terms must be
    below rtol times the largest one."""
    if first_dropped >= (len(mag) if n_total is None else n_total):
        return
    if first_dropped == 0:
        raise FloatingPointError("series overflow at the first term (ka too small)")
    tail = mag[max(0, first_dropped - 3):first_dropped].max()
    if not np.isfinite(tail) or tail > rtol * np.nanmax(mag[:first_dropped]):
        raise FloatingPointError("series overflow: a factor overflowed before the series converged "
                                 "(sources very close to the points, or ka very small)")


def _radial(n, ka, kr, inv_hp):
    """Bracket j_n(kr) - j_n'(ka) / h_n'(ka) h_n(kr) (n, P) for points off the surface, and the size of its scattered
    part per n. Where h_n'(ka) overflowed (inv_hp = 0) the scattered part is zero: |h_n(kr)| <= |h_n'(ka)| for
    kr >= ka, so that is also where h_n(kr) may overflow, and its true size is below |j_n'(ka)| (tiny)."""
    jn = spherical_jn(n[:, None], kr[None])
    live = inv_hp != 0
    sc = np.zeros((len(n), len(kr)), np.complex128)
    if live.any():
        sc[live] = (spherical_jn(n[live], ka, True) * inv_hp[live])[:, None] * _hankel(n[live, None], kr[None])
    return jn - sc, np.abs(sc).max(axis=1)


def rigid_sphere(k: float, a: float, points, doa) -> np.ndarray:
    """Total pressure (P, D) at points (P, 3) on or outside a rigid sphere of radius a centered at the origin, for
    plane waves from directions doa (D, 3) (unit vectors towards the source). Package convention."""
    points = np.atleast_2d(np.asarray(points, np.float64))
    doa = np.atleast_2d(np.asarray(doa, np.float64))
    r = np.linalg.norm(points, axis=1)
    if (r < a * (1 - 1e-6)).any():
        raise ValueError("points inside the sphere")
    rhat = points / r[:, None]
    cos_g = -(rhat @ doa.T)                                          # u = -d
    ka = k * a
    n = np.arange(_n_terms(k * r.max()) + 1)
    inv_hp, first = _inverse_hprime(n, ka)                           # 1 / h_n^(1)'(ka)
    P = np.stack([eval_legendre(int(m), cos_g) for m in n])           # (n, P, D)
    on = np.isclose(r, a, rtol=1e-6)
    out = np.empty(cos_g.shape, np.complex128)
    if on.any():
        coef = (2 * n + 1) * (1j ** n) * (1j / ka ** 2) * inv_hp
        _check_dropped(np.abs(coef), first)
        out[on] = np.einsum("n,npd->pd", coef, P[:, on])
    if (~on).any():
        radial, sc_max = _radial(n, ka, k * r[~on], inv_hp)          # (n, P')
        _check_dropped((2 * n + 1) * sc_max, first)
        coef = (2 * n + 1) * (1j ** n)
        out[~on] = np.einsum("n,np,npd->pd", coef, radial, P[:, ~on])
    return np.conj(out)


def rigid_sphere_point(k: float, a: float, points, sources) -> np.ndarray:
    """Total pressure (P, S) at points (P, 3) on or outside a rigid sphere of radius a centered at the origin, for
    point sources at positions sources (S, 3), each farther from the center than every point. Normalized like
    stl2bem tables: divided by the free-field pressure the source produces at the origin. Package convention.

    Physics form (e^{-iwt}), source at distance r_s, a <= r < r_s, cos gamma = r_hat . s_hat:
        p = (ik / 4 pi) sum_n (2n + 1) h_n(k r_s) [ j_n(kr) - j_n'(ka) / h_n'(ka) h_n(kr) ] P_n(cos gamma),
    on the surface the bracket is i / ((ka)^2 h_n'(ka)) (Wronskian); free field at the origin exp(i k r_s) / (4 pi r_s).
    Terms: those of the plane-wave series at the largest kr (the bracket decays fast beyond n ~ kr, whatever the
    source distance), plus enough for (r_max / r_s,min)^n to fall below 1e-13 (h_n(k r_s) grows for n > k r_s).
    """
    points = np.atleast_2d(np.asarray(points, np.float64))
    sources = np.atleast_2d(np.asarray(sources, np.float64))
    r = np.linalg.norm(points, axis=1)
    rs = np.linalg.norm(sources, axis=1)
    if (r < a * (1 - 1e-6)).any():
        raise ValueError("points inside the sphere")
    if r.max() >= rs.min():
        raise ValueError("every point must be closer to the center than every source")
    cos_g = (points / r[:, None]) @ (sources / rs[:, None]).T                    # (P, S)
    ka = k * a
    ratio = r.max() / rs.min()                                                    # terms decay like ratio^n
    n_max = _n_terms(k * r.max()) + int(np.ceil(np.log(1e-13) / np.log(ratio)))
    if n_max > 3000:
        raise ValueError(f"points too close to the sources for the series ({n_max} terms, r / r_s = {ratio:.4f})")
    n = np.arange(n_max + 1)
    on = np.isclose(r, a, rtol=1e-6)
    hs = _hankel(n[:, None], k * rs[None])                                        # (n, S)
    # sources close to the points need many terms, and h_n(k r_s) grows without bound in n: keep the terms before
    # it overflows, which must have converged (checked below with the whole terms)
    ok = np.isfinite(hs).all(axis=1)
    cut = int(np.argmin(ok)) if not ok.all() else len(n)
    n, hs = n[:cut], hs[:cut]
    inv_hp, first = _inverse_hprime(n, ka)                                        # 1 / h_n'(ka)
    P = np.stack([eval_legendre(int(m), cos_g) for m in n])                       # (n, P, S)
    out = np.empty(cos_g.shape, np.complex128)
    hs_max = np.abs(hs).max(axis=1)
    if on.any():
        coef = (2 * n + 1) * (1j / ka ** 2) * inv_hp                              # (n,)
        _check_dropped(np.abs(coef) * hs_max, first)
        _check_dropped(np.abs(coef) * hs_max, cut, n_total=n_max + 1, rtol=1e-10)
        out[on] = np.einsum("n,ns,nps->ps", coef, hs, P[:, on])
    if (~on).any():
        radial, sc_max = _radial(n, ka, k * r[~on], inv_hp)                      # (n, P')
        _check_dropped((2 * n + 1) * sc_max * hs_max, first)
        _check_dropped((2 * n + 1) * np.abs(radial).max(axis=1) * hs_max, cut, n_total=n_max + 1, rtol=1e-10)
        out[~on] = np.einsum("n,np,ns,nps->ps", 2 * n + 1, radial, hs, P[:, ~on])
    out *= 1j * k / (4 * np.pi)
    if not np.isfinite(out).all():
        raise FloatingPointError("series overflow; move the sources farther from the points")
    free0 = np.exp(1j * k * rs) / (4 * np.pi * rs)                                # free field at the origin
    return np.conj(out / free0[None, :])


def interior_dirichlet_ka(n_max: int = 3, count: int = 3) -> list[tuple[float, int]]:
    """Irregular frequencies of the CBIE for a sphere: zeros ka of j_n (interior Dirichlet eigenvalues)."""
    from scipy.optimize import brentq
    out = []
    for n in range(n_max + 1):
        f = lambda x: spherical_jn(n, x)
        xs = np.linspace(0.5, 20, 4000)
        v = f(xs)
        roots = [brentq(f, xs[i], xs[i + 1]) for i in range(len(xs) - 1) if v[i] * v[i + 1] < 0][:count]
        out += [(float(x), n) for x in roots]
    return sorted(out)
