"""Assemble boundary matrices and compute matrix products with Numba.

Geometry arrays have shape (3, N). Each thread writes disjoint rows of A X or
Aᴴ Y. The impedance term uses cached single-layer entries for near interactions.
"""
from __future__ import annotations

import math

import numpy as np

from ._solid_angle import _product

try:
    import numba as nb
    from numba import types
    from numba.extending import overload
except ImportError:  # numba is optional
    nb = None

# tiles of at most this many rows (or columns, for A^H)
MAX_TILE = 64


def available() -> bool:
    """True if Numba can compile the kernels."""
    return nb is not None and not nb.config.DISABLE_JIT


def supported(el, integration: str) -> bool:
    """True if the compiled products apply: Numba installed, NumPy arrays, analytic integration."""
    return (available() and not el.bk.gpu and integration == "analytic"
            and (not el._guard_angles or el.real_dtype == np.float64))


def phase_in_range(k, x, el) -> bool:
    """Bound kr over all target and quadrature point pairs for Cephes range reduction."""
    if not x.size or not el.n:
        return True
    if not hasattr(el, "_cpu_qp_bounds"):
        q = el.qp.reshape(-1, 3)
        el._cpu_qp_bounds = q.min(axis=0), q.max(axis=0)
    lo, hi = el._cpu_qp_bounds
    span = np.maximum(x.max(axis=0) - lo, hi - x.min(axis=0))
    # Beyond these ranges the split multiples of pi/2 lose precision.
    limit = 2**13 if el.real_dtype == np.float32 else 2**20
    return abs(float(k)) * math.hypot(*span) <= limit


def _use_phase_shift(k, targets, el):
    """Bound the phase difference from the first quadrature point on each panel."""
    if el.real_dtype != np.float64 or targets.dtype != np.float64 or len(el.qw) != 3:
        return False
    # For kr >= 0.1 the divisor r cubed must stay in the normal double range.
    if not 2.**-300 <= k <= 2.**300 or not phase_in_range(k, targets, el):
        return False
    if not hasattr(el, "_cpu_phase_span"):
        el._cpu_phase_span = max(np.linalg.norm(q - el.qp[0], axis=1).max(initial=0.)
                                 for q in el.qp[1:])
    # Allow for roundoff in two phases of up to 2**20 radians.
    return bool(k * el._cpu_phase_span <= .125 - 32 * np.finfo(np.float64).eps * 2**20)


def _sincos(u):
    raise NotImplementedError  # compiled only


def _atan2(y, x):
    raise NotImplementedError  # compiled only


def _constants(x):
    raise NotImplementedError  # compiled only


if nb is not None:
    f4, i4 = np.float32, np.int32
    jit = dict(error_model="numpy", cache=True)

    @nb.njit(**jit)
    def _sincos32(u):  # Cephes sinf, cosf
        n = i4(u * f4(0.63661977236758134) + f4(0.5))
        nf = f4(n)
        y = (((u - nf * f4(1.5703125)) - nf * f4(4.837512969970703125e-4))
             - nf * f4(7.54978995489188216e-8))
        z = y * y
        s = ((f4(-1.9515295891e-4) * z + f4(8.3321608736e-3)) * z
             + f4(-1.6666654611e-1)) * z * y + y
        c = (((f4(2.443315711809948e-5) * z + f4(-1.388731625493765e-3)) * z
              + f4(4.166664568298827e-2))
             * z * z - f4(0.5) * z + f4(1.0))
        q = n & 3
        sv = c if (q & 1) == 1 else s
        cv = s if (q & 1) == 1 else c
        sv = -sv if q >= 2 else sv
        cv = -cv if (q == 1 or q == 2) else cv
        return sv, cv

    @nb.njit(inline="always", **jit)
    def _atan2_32(y, x):  # Cephes atanf
        ay, ax = abs(y), abs(x)
        mx = ax if ax > ay else ay
        mn = ay if ax > ay else ax
        t = mn / (mx if mx > f4(0.0) else f4(1.0))
        big = t > f4(0.41421356237309503)
        t = (t - f4(1.0)) / (t + f4(1.0)) if big else t
        z = t * t
        r = (((f4(8.05374449538e-2) * z + f4(-1.38776856032e-1)) * z + f4(1.99777106478e-1)) * z
             + f4(-3.33329491539e-1)) * z * t + t
        r = r + f4(0.78539816339744831) if big else r
        r = f4(1.5707963267948966) - r if ay > ax else r
        r = f4(3.1415926535897931) - r if x < f4(0.0) else r
        return math.copysign(r, y)

    @nb.njit(**jit)
    def _sincos64(u):  # Cephes sin, cos
        n = i4(u * 0.63661977236758134 + 0.5)
        nf = float(n)
        y = (u - nf * 1.57079632673412561417e+00) - nf * 6.07710050650619224932e-11
        z = y * y
        s = y + y * z * (((((1.58962301576546568060e-10 * z - 2.50507477628578072866e-8) * z
                            + 2.75573136213857245213e-6) * z - 1.98412698295895385996e-4) * z
                          + 8.33333333332211858878e-3) * z - 1.66666666666666307295e-1)
        c = 1.0 - 0.5 * z + z * z * (((((-1.13585365213876817300e-11 * z
                                         + 2.08757008419747316778e-9) * z
                                        - 2.75573141792967388112e-7) * z
                                       + 2.48015872888517045348e-5) * z
                                      - 1.38888888888730564116e-3) * z
                                     + 4.16666666666665929218e-2)
        q = n & 3
        sv = c if (q & 1) == 1 else s
        cv = s if (q & 1) == 1 else c
        sv = -sv if q >= 2 else sv
        cv = -cv if (q == 1 or q == 2) else cv
        return sv, cv

    @nb.njit(inline="always", **jit)
    def _atan2_64(y, x):  # Cephes atan; the constants carry the rounding error of pi/2
        ay, ax = abs(y), abs(x)
        mx = ax if ax > ay else ay
        mn = ay if ax > ay else ax
        t = mn / (mx if mx > 0.0 else 1.0)
        big = t > 0.66
        t = (t - 1.0) / (t + 1.0) if big else t
        z = t * t
        p = (((-8.750608600031904122785e-1 * z - 1.615753718733365076637e1) * z
              - 7.500855792314704667340e1) * z
             - 1.228866684490136173410e2) * z - 6.485021904942025371773e1
        qq = ((((z + 2.485846490142306297962e1) * z + 1.650270098316988542046e2) * z
               + 4.328810604912902668951e2) * z
              + 4.853903996359136964868e2) * z + 1.945506571482613964425e2
        r = t + t * z * p / qq
        r = r + (0.78539816339744831 + 3.061616997868382943065e-17) if big else r
        r = (1.5707963267948966 + 6.123233995736765886130e-17) - r if ay > ax else r
        r = (3.1415926535897931 + 1.2246467991473532e-16) - r if x < 0.0 else r
        return math.copysign(r, y)

    @nb.njit(inline="always", **jit)
    def _constants32(x):
        return (f4(1.0), f4(0.0), f4(0.5), f4(1 / (2 * math.pi)), f4(1 / (4 * math.pi)), f4(0.1),
                f4(1 / 8), f4(1 / 144), f4(1 / 3), f4(1 / 30))

    @nb.njit(inline="always", **jit)
    def _constants64(x):
        return (1.0, 0.0, 0.5, 1 / (2 * math.pi), 1 / (4 * math.pi), 0.1,
                1 / 8, 1 / 144, 1 / 3, 1 / 30)

    @overload(_sincos, inline="always")
    def _ov_sincos(u):
        return (lambda u: _sincos32(u)) if u == types.float32 else (lambda u: _sincos64(u))

    @overload(_atan2, inline="always")
    def _ov_atan2(y, x):
        return ((lambda y, x: _atan2_32(y, x)) if y == types.float32
                else (lambda y, x: _atan2_64(y, x)))

    @overload(_constants, inline="always")
    def _ov_constants(x):
        return (lambda x: _constants32(x)) if x == types.float32 else (lambda x: _constants64(x))

    @nb.njit(inline="always", **jit)
    def _dynamic(k, r):
        """Numerator and denominator of ((z - 1) exp(z) + 1) / r^2 for z = -jkr."""
        u = k * r
        sn, cs = _sincos(u)
        return _dynamic_parts(k, r, u, sn, cs)

    @nb.njit(inline="always", **jit)
    def _dynamic_parts(k, r, u, sn, cs):
        one, zero, half, inv2pi, inv4pi, small, e8, e144, e3, e30 = _constants(u)
        u2 = u * u
        # Cancel r^2 before division when the quadrature point is close to the target.
        sr = (k * k) * (-half + u2 * (e8 - u2 * e144))
        si = u * (k * k) * (e3 - u2 * e30)
        nr = sr if u < small else one - cs - u * sn
        ni = si if u < small else sn - u * cs
        return nr, ni, sn, cs, one if u < small else r * r

    _split = nb.njit(**jit)(_product)

    @nb.njit(**jit)
    def _component(a, b, da, db, i, j):
        p, dp = _split(a[i], b[j])
        q, dq = _split(a[j], b[i])
        r = (da[i] * b[j] - da[j] * b[i]) + (a[i] * db[j] - a[j] * db[i])
        return ((p - q) + (dp - dq)) + r

    @nb.njit(**jit)
    def _sine(a, b, da, db, length):
        u = _component(a, b, da, db, 1, 2) / length
        v = _component(a, b, da, db, 2, 0) / length
        w = _component(a, b, da, db, 0, 1) / length
        d = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / length
        h = (u * u + v * v + w * w) / (1. - d) if d < 0. else 1. + d
        return u, v, w, h

    @nb.njit(**jit)
    def _roundoff(a, v, x):
        d = a - v
        return (v - (a - d)) - (x + d)

    @nb.njit(**jit)
    def _low(a, v, j, x):
        return (_roundoff(a[0], v[0, j], x[0]), _roundoff(a[1], v[1, j], x[1]),
                _roundoff(a[2], v[2, j], x[2]))

    @nb.njit(**jit)
    def _slender_angle(x, a, b, c, v0, v1, v2, j, la, lb, lc):
        """Keep the small terms of the ray differences and the three cross products."""
        ab = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) * lc
        ac = (a[0] * c[0] + a[1] * c[1] + a[2] * c[2]) * lb
        bc = (b[0] * c[0] + b[1] * c[1] + b[2] * c[2]) * la
        da, db, dc = _low(a, v0, j, x), _low(b, v1, j, x), _low(c, v2, j, x)
        if ac > bc and ac >= ab:
            a, b, c, da, db, dc, la, lb, lc = b, c, a, db, dc, da, lb, lc, la
        elif ab > bc:
            a, b, c, da, db, dc, la, lb, lc = c, a, b, dc, da, db, lc, la, lb
        u, v, w, g = _sine(a, b, da, db, la * lb)
        p, q, r, h = _sine(a, c, da, dc, la * lc)
        n = a[0] * (v * r - w * q) + a[1] * (w * p - u * r) + a[2] * (u * q - v * p)
        return math.atan2(n / la + 0., u * p + v * q + w * r + g * h)

    @nb.njit(inline="always", **jit)
    def _panel_angle(x0, x1, x2, V0, V1, V2, N2, j, zero):
        a0 = V0[0, j] - x0; a1 = V0[1, j] - x1; a2 = V0[2, j] - x2
        b0 = V1[0, j] - x0; b1 = V1[1, j] - x1; b2 = V1[2, j] - x2
        c0 = V2[0, j] - x0; c1 = V2[1, j] - x1; c2 = V2[2, j] - x2
        la = math.sqrt(a0 * a0 + a1 * a1 + a2 * a2)
        lb = math.sqrt(b0 * b0 + b1 * b1 + b2 * b2)
        lc = math.sqrt(c0 * c0 + c1 * c1 + c2 * c2)
        trip = a0 * N2[0][j] + a1 * N2[1][j] + a2 * N2[2][j]
        den = (la * lb * lc + (a0 * b0 + a1 * b1 + a2 * b2) * lc
               + (a0 * c0 + a1 * c1 + a2 * c2) * lb + (b0 * c0 + b1 * c1 + b2 * c2) * la)
        edge = (trip == zero) & (den >= -(f4(32) * np.finfo(V0.dtype).eps) * la * lb * lc)
        angle = zero if edge else _atan2(trip, den)
        if (isinstance(N2, tuple) and trip != 0. and lb != 0. and lc != 0.
                and abs(den) + abs(trip) < 1.e-4 * la * (la + lb) * (la + lc)):
            angle = _slender_angle((x0, x1, x2), (a0, a1, a2), (b0, b1, b2),
                                    (c0, c1, c2), V0, V1, V2, j, la, lb, lc)
        return angle

    @nb.njit(inline="always", **jit)
    def _shifted_dynamic(k, r, phase, sn, cs):
        # The first omitted Taylor terms are below 3e-18 for |d| <= 1/8.
        u = k * r
        d = u - phase
        y = d * d
        sd = d + d * y * (-1/6 + y * (1/120 + y * (-1/5040 + y/362880)))
        cd = 1 + y * (-1/2 + y * (1/24 + y * (-1/720 + y * (1/40320 - y/3628800))))
        return _dynamic_parts(k, r, u, sn * cd + cs * sd, cs * cd - sn * sd)

    @nb.njit(inline="always", **jit)
    def _separation(x, y, z, qp, normal, q, j):
        dx = x - qp[q, 0, j]
        dy = y - qp[q, 1, j]
        dz = z - qp[q, 2, j]
        return (math.sqrt(dx * dx + dy * dy + dz * dz),
                dx * normal[0, j] + dy * normal[1, j] + dz * normal[2, j])

    @nb.njit(**jit)
    def _shifted_row(x, y, z, k, V0, V1, V2, N2, NR, QP, wq, er, ei, first, stop):
        """Use one sine and cosine pair per triangle for the three-point rule."""
        inv2pi, inv4pi = 1 / (2 * math.pi), 1 / (4 * math.pi)
        # Nonnegative indices let the compiler vectorize the panel loop.
        for offset in range(stop - first):
            j = np.uint64(first + offset)
            angle = _panel_angle(x, y, z, V0, V1, V2, N2, j, 0.)
            r0, h0 = _separation(x, y, z, QP, NR, 0, j)
            r1, h1 = _separation(x, y, z, QP, NR, 1, j)
            r2, h2 = _separation(x, y, z, QP, NR, 2, j)
            a0, b0, sn, cs, t0 = _dynamic(k, r0)
            a1, b1, _, _, t1 = _shifted_dynamic(k, r1, k * r0, sn, cs)
            a2, b2, _, _, t2 = _shifted_dynamic(k, r2, k * r0, sn, cs)
            w0 = wq[0, j] * (h0 / ((r0 if r0 > 0. else 1.) * t0)) * inv4pi
            w1 = wq[1, j] * (h1 / ((r1 if r1 > 0. else 1.) * t1)) * inv4pi
            w2 = wq[2, j] * (h2 / ((r2 if r2 > 0. else 1.) * t2)) * inv4pi
            er[j] = angle * inv2pi + w0 * a0 + w1 * a1 + w2 * a2
            ei[j] = w0 * b0 + w1 * b1 + w2 * b2

    @nb.njit(**jit)
    def _planar_row(x, y, z, k, V0, V1, V2, N2, NR, QP, wq, er, ei, first, stop, h):
        """Retain near panels and all panels outside the target's plane."""
        # Keep a margin around the target where rounding can affect the solid angle.
        lo, hi = stop, first
        for j in range(first, stop):
            if (abs(V0[0, j] - x) <= 4 * h and abs(V0[1, j] - y) <= 4 * h
                    and abs(V0[2, j] - z) <= 4 * h):
                lo = min(j, lo)
                hi = j + 1
        er[first:stop] = 0.
        ei[first:stop] = 0.
        for a, b in ((0, first), (lo, hi), (stop, len(er))):
            if a < b:
                _shifted_row(x, y, z, k, V0, V1, V2, N2, NR, QP, wq, er, ei, a, b)

    @nb.njit(**jit)
    def _row(x0, x1, x2, k, V0, V1, V2, N2, NR, QP, wq, er, ei, v):
        """er + j ei = row of M for the target x (every element)."""
        one, zero, half, inv2pi, inv4pi, small, e8, e144, e3, e30 = _constants(x0)
        N = V0.shape[1]
        for j in range(N):
            angle = _panel_angle(x0, x1, x2, V0, V1, V2, N2, j, zero)
            r0 = x0 - QP[0, 0, j]; r1 = x1 - QP[0, 1, j]; r2 = x2 - QP[0, 2, j]
            r = math.sqrt(r0 * r0 + r1 * r1 + r2 * r2)
            rn = r0 * NR[0, j] + r1 * NR[1, j] + r2 * NR[2, j]
            rs = r if r > zero else one
            nr, ni, sn, cs, divisor = _dynamic(k, r)
            w = wq[0, j] * (rn / rs) * inv4pi / divisor
            er[j] = angle * inv2pi + w * nr
            ei[j] = w * ni
            if v is not None:
                v[j] = complex(cs, -sn) * (wq[0, j] * inv4pi / rs)
        for q in range(1, QP.shape[0]):
            for j in range(N):
                r0 = x0 - QP[q, 0, j]; r1 = x1 - QP[q, 1, j]; r2 = x2 - QP[q, 2, j]
                r = math.sqrt(r0 * r0 + r1 * r1 + r2 * r2)
                rn = r0 * NR[0, j] + r1 * NR[1, j] + r2 * NR[2, j]
                rs = r if r > zero else one
                nr, ni, sn, cs, divisor = _dynamic(k, r)
                w = wq[q, j] * (rn / rs) * inv4pi / divisor
                er[j] += w * nr
                ei[j] += w * ni
                if v is not None:
                    v[j] += complex(cs, -sn) * (wq[q, j] * inv4pi / rs)

    @nb.njit(**jit)
    def _col(j, XT, k, V0, V1, V2, N2, NR, QP, wq, er, ei, v):
        """er + j ei = column j of M (every target)."""
        one, zero, half, inv2pi, inv4pi, small, e8, e144, e3, e30 = _constants(k)
        v00, v01, v02 = V0[0, j], V0[1, j], V0[2, j]
        v10, v11, v12 = V1[0, j], V1[1, j], V1[2, j]
        v20, v21, v22 = V2[0, j], V2[1, j], V2[2, j]
        n0, n1, n2 = N2[0][j], N2[1][j], N2[2][j]
        m0, m1, m2 = NR[0, j], NR[1, j], NR[2, j]
        T = XT.shape[1]
        q0, q1, q2, wj = QP[0, 0, j], QP[0, 1, j], QP[0, 2, j], wq[0, j]
        for t in range(T):
            x0, x1, x2 = XT[0, t], XT[1, t], XT[2, t]
            a0 = v00 - x0; a1 = v01 - x1; a2 = v02 - x2
            b0 = v10 - x0; b1 = v11 - x1; b2 = v12 - x2
            c0 = v20 - x0; c1 = v21 - x1; c2 = v22 - x2
            la = math.sqrt(a0 * a0 + a1 * a1 + a2 * a2)
            lb = math.sqrt(b0 * b0 + b1 * b1 + b2 * b2)
            lc = math.sqrt(c0 * c0 + c1 * c1 + c2 * c2)
            trip = a0 * n0 + a1 * n1 + a2 * n2
            den = (la * lb * lc + (a0 * b0 + a1 * b1 + a2 * b2) * lc
                   + (a0 * c0 + a1 * c1 + a2 * c2) * lb + (b0 * c0 + b1 * c1 + b2 * c2) * la)
            r0 = x0 - q0; r1 = x1 - q1; r2 = x2 - q2
            r = math.sqrt(r0 * r0 + r1 * r1 + r2 * r2)
            rn = r0 * m0 + r1 * m1 + r2 * m2
            rs = r if r > zero else one
            nr, ni, sn, cs, divisor = _dynamic(k, r)
            w = wj * (rn / rs) * inv4pi / divisor
            edge = (trip == zero) & (den >= -(f4(32) * np.finfo(V0.dtype).eps) * la * lb * lc)
            angle = zero if edge else _atan2(trip, den)
            if (isinstance(N2, tuple) and trip != 0. and lb != 0. and lc != 0.
                    and abs(den) + abs(trip) < 1.e-4 * la * (la + lb) * (la + lc)):
                angle = _slender_angle((x0, x1, x2), (a0, a1, a2), (b0, b1, b2),
                                        (c0, c1, c2), V0, V1, V2, j, la, lb, lc)
            er[t] = angle * inv2pi + w * nr
            ei[t] = w * ni
            if v is not None:
                v[t] = complex(cs, -sn) * (wj * inv4pi / rs)
        for q in range(1, QP.shape[0]):
            q0, q1, q2, wj = QP[q, 0, j], QP[q, 1, j], QP[q, 2, j], wq[q, j]
            for t in range(T):
                r0 = XT[0, t] - q0; r1 = XT[1, t] - q1; r2 = XT[2, t] - q2
                r = math.sqrt(r0 * r0 + r1 * r1 + r2 * r2)
                rn = r0 * m0 + r1 * m1 + r2 * m2
                rs = r if r > zero else one
                nr, ni, sn, cs, divisor = _dynamic(k, r)
                w = wj * (rn / rs) * inv4pi / divisor
                er[t] += w * nr
                ei[t] += w * ni
                if v is not None:
                    v[t] += complex(cs, -sn) * (wj * inv4pi / rs)

    @nb.njit(parallel=True, **jit)
    def _columns(xt, k, v0, v1, v2, n2, normals, qp, weights, out, boundary=True):
        """Fill a double-layer matrix in column order."""
        n = xt.shape[1]
        for j in nb.prange(v0.shape[1]):
            er = np.empty(n, xt.dtype)
            ei = np.empty(n, xt.dtype)
            _col(j, xt, k, v0, v1, v2, n2, normals, qp, weights, er, ei, None)
            for i in range(n):
                out[i, j] = complex(er[i], ei[i])
            if boundary:
                out[j, j] = 0.

    @nb.njit(parallel=True, **jit)
    def _image_columns(xt, image, k, v0, v1, v2, n2, normals, qp, weights, out):
        """Accumulate the physical and image contributions in one boundary column."""
        n = xt.shape[1]
        for j in nb.prange(n):
            er = np.empty(n, xt.dtype)
            ei = np.empty(n, xt.dtype)
            _col(j, xt, k, v0, v1, v2, n2, normals, qp, weights, er, ei, None)
            for i in range(n):
                out[i, j] = complex(er[i], ei[i])
            out[j, j] = 0.
            _col(j, image, k, v0, v1, v2, n2, normals, qp, weights, er, ei, None)
            for i in range(n):
                out[i, j] += complex(er[i], ei[i])

    @nb.njit(nogil=True, **jit)
    def _serial_columns(xt, k, v0, v1, v2, n2, normals, qp, weights, out):
        """Assemble one frequency without starting a nested parallel region."""
        n = xt.shape[1]
        er = np.empty(n, xt.dtype)
        ei = np.empty(n, xt.dtype)
        for j in range(n):
            _col(j, xt, k, v0, v1, v2, n2, normals, qp, weights, er, ei, None)
            for i in range(n):
                out[i, j] = complex(er[i], ei[i])
            out[j, j] = 0.

    @nb.njit(inline="always", **jit)
    def _edge_gradient(a0, a1, a2, b0, b1, b2, la, lb):
        """Contribution of one edge to the solid angle gradient."""
        cx, cy, cz = a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0
        ll = la * lb
        dot = a0 * b0 + a1 * b1 + a2 * b2
        # Near an edge, ll + dot can cancel.
        den = (cx * cx + cy * cy + cz * cz) / (ll - dot) if dot < 0 else ll + dot
        factor = (la + lb) / (ll * den)
        return cx * factor, cy * factor, cz * factor

    @nb.njit(**jit)
    def _hyper_col(j, k, v0, v1, v2, x, normal, area, qp, weights, er, ei):
        """Normal derivative for one source triangle and all target centroids."""
        n = x.shape[1]
        for i in range(n):
            a0, a1, a2 = v0[0] - x[0, i], v0[1] - x[1, i], v0[2] - x[2, i]
            b0, b1, b2 = v1[0] - x[0, i], v1[1] - x[1, i], v1[2] - x[2, i]
            c0, c1, c2 = v2[0] - x[0, i], v2[1] - x[1, i], v2[2] - x[2, i]
            la = math.sqrt(a0 * a0 + a1 * a1 + a2 * a2)
            lb = math.sqrt(b0 * b0 + b1 * b1 + b2 * b2)
            lc = math.sqrt(c0 * c0 + c1 * c1 + c2 * c2)
            ax, ay, az = _edge_gradient(a0, a1, a2, b0, b1, b2, la, lb)
            bx, by, bz = _edge_gradient(b0, b1, b2, c0, c1, c2, lb, lc)
            cx, cy, cz = _edge_gradient(c0, c1, c2, a0, a1, a2, lc, la)
            er[i] = ((ax + bx + cx) * normal[0, i] + (ay + by + cy) * normal[1, i]
                     + (az + bz + cz) * normal[2, i]) / (4 * math.pi)
            ei[i] = 0.
        if k == 0.:
            return
        ny0, ny1, ny2 = normal[0, j], normal[1, j], normal[2, j]
        for q in range(len(weights)):
            y0, y1, y2 = qp[q, j, 0], qp[q, j, 1], qp[q, j, 2]
            w = weights[q] * area
            for i in range(n):
                rx, ry, rz = x[0, i] - y0, x[1, i] - y1, x[2, i] - y2
                nx0, nx1, nx2 = normal[0, i], normal[1, i], normal[2, i]
                nxny = nx0 * ny0 + nx1 * ny1 + nx2 * ny2
                rnx = rx * nx0 + ry * nx1 + rz * nx2
                rny = rx * ny0 + ry * ny1 + rz * ny2
                r = math.sqrt(rx * rx + ry * ry + rz * rz)
                rs = r if r > 0. else 1.
                s = k * r
                u = s * s
                fr, fi, sn, cs, div = _dynamic(k, r)
                ar = -k * k * (.5 + u * (.125 - u / 48.)) if s < .1 else 3. * fr + u * cs
                ai = k * k * u * s / 15. if s < .1 else 3. * fi - u * sn
                scale = w / (4 * math.pi * rs * div) if r > 0. else 0.
                orient = (rnx / rs) * (rny / rs)
                er[i] += scale * (fr * nxny - ar * orient)
                ei[i] += scale * (fi * nxny - ai * orient)

    @nb.njit(parallel=True, **jit)
    def _hyper_columns(out, k, alpha, v0, v1, v2, x, normals, areas, qp, weights, diagonal):
        """Add the hypersingular term using the analytic finite part on the diagonal."""
        n = x.shape[1]
        for j in nb.prange(n):
            er = np.empty(n, np.float64)
            ei = np.empty(n, np.float64)
            _hyper_col(j, k, v0[j], v1[j], v2[j], x, normals, areas[j], qp, weights, er, ei)
            er[j], ei[j] = diagonal[j].real, diagonal[j].imag
            for i in range(n):
                out[i, j] += alpha[i] * complex(er[i], ei[i])

    @nb.njit(parallel=True, **jit)
    def _forward(x, k, n_self, diag, tile, V0, V1, V2, N2, NR, QP, wq, X, out, layer):
        T, N = x.shape[0], V0.shape[1]
        for c in nb.prange((T + tile - 1) // tile):
            t0 = c * tile
            t1 = min(T, t0 + tile)
            er = np.empty(N, x.dtype)
            ei = np.empty(N, x.dtype)
            v = None if layer is None else np.empty(N, np.complex128)
            blk = np.empty((t1 - t0, N), X.dtype)
            for t in range(t0, t1):
                _row(x[t, 0], x[t, 1], x[t, 2], k, V0, V1, V2, N2, NR, QP, wq, er, ei, v)
                for j in range(N):
                    blk[t - t0, j] = complex(er[j], ei[j])
                if t < n_self:
                    blk[t - t0, t] = diag
                if layer is not None:
                    d, ptr, index, values = layer
                    for i in range(ptr[t], ptr[t + 1]):
                        v[index[i]] = values[i]
                    for j in range(N):
                        blk[t - t0, j] += v[j] * d[j]
            out[t0:t1] = np.dot(blk, X)

    @nb.njit(parallel=True, **jit)
    def _paired_rows(targets, k, V0, V1, V2, N2, NR, QP, wq, x, previous, scale, weight,
                     tile, u, partial, saved, reuse, shift, bounds, width_by_row):
        """Use each row tile for both products before reusing its workspace."""
        n, width = x.shape
        m, groups = len(targets), len(partial)
        for worker in nb.prange(groups):
            first = worker * m // groups
            stop = (worker + 1) * m // groups
            er = np.empty(n, targets.dtype)
            ei = np.empty(n, targets.dtype)
            for start in range(first, stop, tile):
                count = min(tile, stop - start)
                offset = start - first
                keep = offset + count <= saved.shape[1]
                if keep:
                    a = saved[worker, offset:offset + count]
                else:
                    a = np.empty((count, n), x.dtype)
                if not keep or not reuse:
                    for i in range(count):
                        p = targets[start + i]
                        r = start + i
                        if shift and r < len(width_by_row) and 0. < k * width_by_row[r] <= .5:
                            _planar_row(p[0], p[1], p[2], k, V0, V1, V2, N2, NR, QP, wq,
                                        er, ei, bounds[r, 0], bounds[r, 1], width_by_row[r])
                        elif shift:
                            _shifted_row(p[0], p[1], p[2], k, V0, V1, V2, N2, NR, QP, wq,
                                         er, ei, 0, n)
                        else:
                            _row(p[0], p[1], p[2], k, V0, V1, V2, N2, NR, QP, wq, er, ei, None)
                        for j in range(n):
                            a[i, j] = complex(er[j], ei[j])
                        if start + i < n:
                            a[i, start + i] = .5
                z = np.dot(a, x)
                for i in range(count):
                    r = start + i
                    factor = 1. if r < n else weight
                    for j in range(width):
                        value = factor * (z[i, j] + u[r, j])
                        if len(previous):
                            value -= previous[r, j] * scale[j]
                        u[r, j] = value
                        z[i, j] = factor * value.conjugate()
                partial[worker] += np.dot(a.T, z)

    @nb.njit(parallel=True, **jit)
    def _adjoint(XT, k, n_self, diag, tile, V0, V1, V2, N2, NR, QP, wq, Y, out, layer):
        T, N = XT.shape[1], V0.shape[1]
        for c in nb.prange((N + tile - 1) // tile):
            j0 = c * tile
            j1 = min(N, j0 + tile)
            er = np.empty(T, XT.dtype)
            ei = np.empty(T, XT.dtype)
            v = None if layer is None else np.empty(T, np.complex128)
            blk = np.empty((j1 - j0, T), Y.dtype)
            for j in range(j0, j1):
                if layer is None or layer[0][j] == 0:
                    _col(j, XT, k, V0, V1, V2, N2, NR, QP, wq, er, ei, None)
                else:
                    _col(j, XT, k, V0, V1, V2, N2, NR, QP, wq, er, ei, v)
                for t in range(T):
                    blk[j - j0, t] = complex(er[t], -ei[t])
                if j < n_self:
                    blk[j - j0, j] = diag
                if layer is not None:
                    d, ptr, index, values = layer
                    if d[j] != 0:
                        for i in range(ptr[j], ptr[j + 1]):
                            v[index[i]] = values[i]
                        for t in range(T):
                            blk[j - j0, t] += (v[t] * d[j]).conjugate()
            out[j0:j1] = np.dot(blk, Y)


def _geometry(el):
    """Arrays (3, N) of the vertices, scaled normals and normals, (Q, 3, N) of the quadrature
    points and (Q, N) of the weights times the areas, kept on the Elements object."""
    g = getattr(el, "_cpu_geometry", None)
    if g is None:
        rdt = el.real_dtype
        t = lambda a: np.ascontiguousarray(np.asarray(a).T, dtype=rdt)
        wq = np.empty((len(el.qw), el.n), dtype=rdt)
        for i, weight in enumerate(el.qw):
            np.multiply(weight, el.areas, out=wq[i], dtype=np.float64)
        qp = np.ascontiguousarray(np.asarray(el.qp).transpose(0, 2, 1), dtype=rdt)
        # A tuple of coordinate arrays selects the compensated kernel at compile time.
        n2 = t(el.n2)
        if el._guard_angles and rdt == np.float64:
            n2 = tuple(n2)
        g = (t(el.v0), t(el.v1), t(el.v2), n2, t(el.normals), qp, wq)
        el._cpu_geometry = g
    return g


def boundary_columns(k, el, out):
    """Write the double layer at the centroids into the first N rows of out."""
    if out.ndim != 2 or len(out) < el.n or out.shape[1] != el.n:
        raise ValueError("the output must hold the square boundary matrix")
    xt = np.ascontiguousarray(el.centroids.T)
    assemble = _serial_columns if el._frequency_workers > 1 else _columns
    assemble(xt, np.dtype(el.real_dtype).type(k), *_geometry(el), out)


def image_columns(k, image, el, out):
    """Fill the double layer at the centroids and their reflections."""
    xt = np.ascontiguousarray(el.centroids.T)
    _image_columns(xt, np.ascontiguousarray(image.T), k, *_geometry(el), out)


def target_columns(k, targets, el, out):
    """Write the double layer at off-panel targets into out."""
    if out.shape != (len(targets), el.n) or targets.shape != (len(targets), 3):
        raise ValueError("incompatible target and output shapes")
    xt = np.ascontiguousarray(targets.T, dtype=el.real_dtype)
    _columns(xt, np.dtype(el.real_dtype).type(k), *_geometry(el), out, False)


def add_hypersingular(k, el, out, alpha, qp, weights, diagonal):
    """Accumulate the normal derivative in a double precision matrix."""
    if (out.shape != (el.n, el.n) or np.shape(diagonal) != (el.n,)
            or np.shape(qp) != (len(weights), el.n, 3)):
        raise ValueError("invalid hypersingular operator dimensions")
    xt = np.ascontiguousarray(el.centroids.T)
    normals = np.ascontiguousarray(el.normals.T)
    factors = np.ascontiguousarray(np.broadcast_to(alpha, (el.n,)), dtype=np.complex128)
    _hyper_columns(out, float(k), factors, el.v0, el.v1, el.v2, xt,
                   normals, el.areas, np.asarray(qp), weights, diagonal)


def paired_layout(n, columns, budget_mb):
    """Worker count and rows per tile for a double precision LSQR step."""
    capacity = int(budget_mb * 2**20 // 16)
    # A partial sum, its next increment and a complex row per worker.
    fixed = n * (2 * columns + 1)
    per_row = n + columns
    groups = min(nb.get_num_threads(), max(1, capacity // (fixed + 8 * per_row)))
    tile = min(MAX_TILE, (capacity // groups - fixed) // per_row)
    return groups, max(0, tile)


def _saved_shape(n, columns, budget_mb):
    """Reserve at most half the surface rows without changing worker ranges."""
    groups, tile = paired_layout(n, columns, budget_mb)
    if tile != MAX_TILE or groups != nb.get_num_threads():
        return None
    capacity = int(budget_mb * 2**20 // 16) // groups
    workspace = n * (2 * columns + 1) + tile * (n + columns)
    tiles = min(n // (2 * tile * groups), (capacity - workspace) // (n * tile))
    if tiles < 1:
        return None
    return groups, tiles * tile, n


def _saved_rows(n, columns, budget_mb):
    shape = _saved_shape(n, columns, budget_mb)
    if shape is None:
        return None
    try:
        return np.empty(shape, dtype=np.complex128)
    except MemoryError:
        return None


def _plane_runs(el):
    """Contiguous runs of axis-aligned source panels and their shared plane."""
    if hasattr(el, "_cpu_plane_runs"):
        return el._cpu_plane_runs
    n = el.n
    bounds = np.zeros((n, 2), dtype=np.int64)
    width = np.zeros(n)
    for d in range(3):
        p = el.v0[:, d]
        same = (p == el.v1[:, d]) & (p == el.v2[:, d])
        if not same.any():
            continue
        for a in range(3):
            if a != d:
                same &= (el.normals[:, a] == 0.) & (el.n2[:, a] == 0.)
        same &= (np.abs(el.normals[:, d]) <= 1.) & (el.n2[:, d] != 0.)
        cut = np.flatnonzero((p[1:] != p[:-1]) | (same[1:] != same[:-1])) + 1
        edges = np.r_[0, cut, n]
        for i in np.flatnonzero(np.diff(edges) >= 128):
            start, stop = edges[i:i+2]
            if not same[start]:
                continue
            part = slice(start, stop)
            origin = el.v0[part]
            h = max(np.abs(g[part] - origin).max() for g in (el.v1, el.v2, *el.qp))
            if not 2.**-300 <= h <= 2.**300:
                continue
            offset = p[start]
            center = (offset + offset + offset) / 3
            if (abs(center - offset) > 2.**-47 * h
                    or np.max(np.abs(el.qp[:, part, d] - offset)) > 2.**-47 * h
                    or np.max(el.areas[part]) > h * h
                    or not np.all(el.centroids[part, d] == center)):
                continue
            bounds[part] = start, stop
            width[part] = h
    el._cpu_plane_runs = bounds, width if width.any() else np.empty(0)
    return el._cpu_plane_runs


def lsqr_products(k, targets, el, x, previous, scale, weight, corrections, budget_mb,
                  saved=None, reuse=False):
    """Compute u = A x - previous * scale and A^H u with one evaluation of each row."""
    n, m = el.n, len(targets)
    x = np.ascontiguousarray(x, dtype=np.complex128)
    if x.ndim != 2 or x.shape[0] != n or targets.shape != (m, 3) or m < n:
        raise ValueError("invalid LSQR input or target dimensions")
    if previous is None:
        previous = np.empty((0, x.shape[1]), x.dtype)
        scale = np.empty(0)
    else:
        if previous.shape != (m, x.shape[1]) or np.shape(scale) != (x.shape[1],):
            raise ValueError("invalid LSQR recurrence dimensions")
        previous = np.ascontiguousarray(previous)
    groups, tile = paired_layout(n, x.shape[1], budget_mb)
    if not tile:
        raise ValueError("insufficient workspace for paired LSQR products")
    if saved is None:
        saved = np.empty((groups, 0, n), dtype=x.dtype)
    elif (saved.ndim != 3 or saved.shape[0] != groups or saved.shape[2] != n
          or tile != MAX_TILE):
        raise ValueError("inconsistent LSQR row partition")
    partial = np.zeros((groups, n, x.shape[1]), x.dtype)
    u = np.zeros((m, x.shape[1]), x.dtype)
    if corrections:
        for part, correction in corrections:
            u[part] = k**2 * correction.apply(x, False)
    shift = _use_phase_shift(k, targets, el)
    if shift and n >= 128 and np.array_equal(targets[:n], el.centroids):
        bounds, width = _plane_runs(el)
    else:
        bounds, width = np.empty((0, 2), np.int64), np.empty(0)
    _paired_rows(targets, k, *_geometry(el), x, previous, scale, weight, tile, u, partial,
                 saved, reuse, shift, bounds, width)
    h = partial.sum(axis=0)
    del partial
    np.conjugate(h, out=h)
    if corrections:
        for part, correction in corrections:
            y = u[part]
            if weight != 1. and part.start == n:
                y = weight * y
            h += k**2 * correction.apply(y, True)
    return u, h


def double_layer_apply_cpu(k: float, x, el, X, n_self: int = 0, diag: float = 0.0,
                           adjoint: bool = False, budget_mb: float = 256.0, layer=None):
    """A X or A^H X with the compiled kernels; arguments as ``iterative.double_layer_apply``.

    `x` (T, 3) and `X` are NumPy arrays of the real and complex type of `el`. The tiles of all
    threads together take at most about `budget_mb`.
    """
    rdt = np.dtype(el.real_dtype)
    T, N = x.shape[0], el.n
    X = np.ascontiguousarray(X)
    long = T if adjoint else N
    tile = int(max(1, min(MAX_TILE, budget_mb * 2 ** 20
                          // (nb.get_num_threads() * long * X.itemsize))))
    out = np.empty((N if adjoint else T, X.shape[1]), X.dtype)
    args = (rdt.type(k), int(n_self), X.dtype.type(diag), tile, *_geometry(el), X, out, layer)
    if adjoint:
        _adjoint(np.ascontiguousarray(x.T), *args)
    else:
        _forward(np.ascontiguousarray(x), *args)
    return out
