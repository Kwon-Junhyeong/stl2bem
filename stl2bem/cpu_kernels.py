"""Compute boundary matrix products with Numba.

Geometry arrays have shape (3, N). Each thread writes disjoint rows of A X or
Aᴴ Y. The impedance term uses cached single-layer entries for near interactions.
"""
from __future__ import annotations

import math

import numpy as np

try:
    import numba as nb
    from numba import types
    from numba.extending import overload
except ImportError:  # numba is optional
    nb = None

# tiles of at most this many rows (or columns, for A^H)
MAX_TILE = 64


def available() -> bool:
    """True if Numba can be imported."""
    return nb is not None


def supported(el, integration: str) -> bool:
    """True if the compiled products apply: Numba installed, NumPy arrays, analytic integration."""
    return nb is not None and not el.bk.gpu and integration == "analytic"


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
        one, zero, half, inv2pi, inv4pi, small, e8, e144, e3, e30 = _constants(u)
        sn, cs = _sincos(u)
        u2 = u * u
        # Cancel r^2 before division when the quadrature point is close to the target.
        sr = (k * k) * (-half + u2 * (e8 - u2 * e144))
        si = u * (k * k) * (e3 - u2 * e30)
        nr = sr if u < small else one - cs - u * sn
        ni = si if u < small else sn - u * cs
        return nr, ni, sn, cs, one if u < small else r * r

    @nb.njit(**jit)
    def _row(x0, x1, x2, k, V0, V1, V2, N2, NR, QP, wq, er, ei, v):
        """er + j ei = row of M for the target x (every element)."""
        one, zero, half, inv2pi, inv4pi, small, e8, e144, e3, e30 = _constants(x0)
        N = V0.shape[1]
        for j in range(N):
            a0 = V0[0, j] - x0; a1 = V0[1, j] - x1; a2 = V0[2, j] - x2
            b0 = V1[0, j] - x0; b1 = V1[1, j] - x1; b2 = V1[2, j] - x2
            c0 = V2[0, j] - x0; c1 = V2[1, j] - x1; c2 = V2[2, j] - x2
            la = math.sqrt(a0 * a0 + a1 * a1 + a2 * a2)
            lb = math.sqrt(b0 * b0 + b1 * b1 + b2 * b2)
            lc = math.sqrt(c0 * c0 + c1 * c1 + c2 * c2)
            trip = a0 * N2[0, j] + a1 * N2[1, j] + a2 * N2[2, j]
            den = (la * lb * lc + (a0 * b0 + a1 * b1 + a2 * b2) * lc
                   + (a0 * c0 + a1 * c1 + a2 * c2) * lb + (b0 * c0 + b1 * c1 + b2 * c2) * la)
            r0 = x0 - QP[0, 0, j]; r1 = x1 - QP[0, 1, j]; r2 = x2 - QP[0, 2, j]
            r = math.sqrt(r0 * r0 + r1 * r1 + r2 * r2)
            rn = r0 * NR[0, j] + r1 * NR[1, j] + r2 * NR[2, j]
            rs = r if r > zero else one
            nr, ni, sn, cs, divisor = _dynamic(k, r)
            w = wq[0, j] * (rn / rs) * inv4pi / divisor
            er[j] = _atan2(trip, den) * inv2pi + w * nr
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
        n0, n1, n2 = N2[0, j], N2[1, j], N2[2, j]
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
            er[t] = _atan2(trip, den) * inv2pi + w * nr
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
        qp = np.ascontiguousarray(np.asarray(el.qp).transpose(0, 2, 1), dtype=rdt)
        wq = np.ascontiguousarray(np.asarray(el.qw)[:, None] * np.asarray(el.areas)[None],
                                  dtype=rdt)
        g = (t(el.v0), t(el.v1), t(el.v2), t(el.n2), t(el.normals), qp, wq)
        el._cpu_geometry = g
    return g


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
