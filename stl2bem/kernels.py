"""Evaluate Helmholtz boundary operators on constant triangular elements.

The Green function is exp(-jkr)/(4πr) with outward normals. Analytic integration
uses the signed solid angle for the static double layer and a symmetric triangle
rule for the dynamic remainder. See the discretization section of docs/method.md.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np

from ._solid_angle import correct
from ._inputs import SLENDER_RATIO, _close_edge, check_separation, element_arrays

# symmetric triangle rules (barycentric coordinates, weights summing to 1); Dunavant (1985)
_A7, _B7 = 0.059715871789770, 0.470142064105115
_C7, _D7 = 0.797426985353087, 0.101286507323456
QUAD_RULES = {
    1: (np.array([[1 / 3, 1 / 3, 1 / 3]]), np.array([1.0])),
    3: (np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]]),
        np.full(3, 1 / 3)),
    7: (np.array([[1 / 3, 1 / 3, 1 / 3],
                  [_A7, _B7, _B7], [_B7, _A7, _B7], [_B7, _B7, _A7],
                  [_C7, _D7, _D7], [_D7, _C7, _D7], [_D7, _D7, _C7]]),
        np.array([0.225] + [0.132394152788506] * 3 + [0.125939180544827] * 3)),
}


class _CollapsedTriangle(ValueError):
    """Rounding the coordinates to single precision gives a zero-area triangle."""


def _quadrature_rule(dyn_quad):
    if dyn_quad not in QUAD_RULES:
        raise ValueError(f"dyn_quad must be one of {sorted(QUAD_RULES)}")
    return QUAD_RULES[dyn_quad]


class Elements:
    """Geometry of the elements as arrays of the backend.

    Parameters
    ----------
    bk : Backend
        Backend that holds the arrays.
    verts : array_like, shape (V, 3)
        Vertices [m].
    tris : array_like of int, shape (N, 3)
        Vertex indices of the triangles.
    centroids, normals : array_like, shape (N, 3)
        Element centroids [m] and outward unit normals.
    areas : array_like, shape (N,)
        Element areas [m^2].
    dyn_quad : {1, 3, 7}
        Points of the triangle rule for the dynamic part of the kernel.
    real_dtype : dtype
        ``numpy.float32`` or ``numpy.float64``.
    centroid_rule : bool, optional
        Use only the supplied centroids, normals and areas for integration.

    Attributes
    ----------
    n : int
        Number of elements.
    v0, v1, v2 : array, shape (N, 3)
        Vertices of every element.
    n2 : array, shape (N, 3)
        Normals scaled by twice the area.
    centroids, normals : array, shape (N, 3)
    areas : array, shape (N,)
    qp : array, shape (Q, N, 3)
        Quadrature points.
    qw : list of float
        Quadrature weights, which sum to 1.
    """

    def __init__(self, bk, verts, tris, centroids, normals, areas, dyn_quad: int = 1,
                 real_dtype=np.float32, *, centroid_rule=False):
        bary, w = _quadrature_rule(dyn_quad)
        verts, tris, centroids, normals, areas = element_arrays(
            verts, tris, centroids, normals, areas)
        v = verts[tris]  # (N, 3, 3)
        if real_dtype == np.float32 and not centroid_rule:
            rounded = v.astype(np.float32).astype(np.float64)
            edges = rounded[:, 1:] - rounded[:, :1]
            cross = np.cross(edges[:, 0], edges[:, 1])
            if np.any(np.all(cross == 0, axis=1)):
                raise _CollapsedTriangle("triangle collapses in single precision. "
                                         "Recenter the mesh or use double precision.")
        qp = np.einsum("qa,nak->qnk", bary, v)  # (Q, N, 3)
        asr = lambda a: bk.asarray(np.ascontiguousarray(a), dtype=real_dtype)
        self.bk, self.n = bk, len(tris)
        self.v0, self.v1, self.v2 = asr(v[:, 0]), asr(v[:, 1]), asr(v[:, 2])
        self.n2 = asr(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]))  # 2 * area * normal
        self.centroids, self.normals, self.areas = asr(centroids), asr(normals), asr(areas)
        self.qp, self.qw = asr(qp), [float(x) for x in w]
        self.real_dtype = real_dtype
        # At high aspect ratios the two arguments of atan2 can nearly cancel together.
        # Select the compensated formula for sensitive pairs.
        self._slender = False
        if not centroid_rule:
            for i in range(3):
                edge = v[:, i] - v[:, i - 1]
                if np.any((2 * SLENDER_RATIO) * areas < np.einsum("ij,ij->i", edge, edge)):
                    self._slender = True
                    break
        self._guard_angles = self._slender or (not centroid_rule and _close_edge(v, centroids))
        self._near_self = None
        self._cache_boundary = False
        self._frequency_workers = 1
        self._boundary_geometry = None
        self._near_extra = []


def _dynamic_numpy(k, r):
    """Evaluate the double precision dynamic term with real sine and cosine arrays."""
    kr = k * r
    sine, cosine = np.sin(kr), np.cos(kr)
    result = np.empty(r.shape, dtype=np.complex128)
    result.real = 1 - cosine - kr * sine
    result.imag = sine - kr * cosine
    small = kr < .1
    if small.any():
        u = kr[small]
        u2 = u * u
        result.real[small] = -(k * k) * (.5 - u2 * (1 / 8 - u2 / 144))
        result.imag[small] = (k * k) * u * (1 / 3 - u2 / 30)
    radius = np.where(small, 1, r)
    result /= 4 * math.pi * radius * radius
    return result, np.where(r > 0, r, 1)


def _dynamic_factor(xp, k, r, cdtype):
    """D(r) = d/dr[(e^{-jkr} - 1) / (4 pi r)] = ((z - 1) e^z + 1) / (4 pi r^2), z = -jkr.

    A series is used for small kr. Returns D and r with its zeros replaced by 1.
    """
    if xp is np and r.size >= 4096 and cdtype == np.complex128 and r.dtype == np.float64:
        return _dynamic_numpy(float(k), r)
    kr = (k * r).astype(r.dtype)
    z = (-1j * kr).astype(cdtype)
    num_direct = (z - 1) * xp.exp(z) + 1
    # Cancel z^2 / r^2 = -k^2 before dividing. The reciprocal of r^2 can overflow
    # when a quadrature point and a centroid differ only by roundoff.
    small = kr < 0.1
    poly = 0.5 + z * (1 / 3 + z * (1 / 8 + z * (1 / 30 + z / 144)))
    num = xp.where(small, -(float(k) ** 2) * poly, num_direct)
    radius = xp.where(small, 1, r)
    rs = xp.where(r > 0, r, 1)
    return (num / (4 * math.pi * radius * radius)).astype(cdtype), rs


def _compiled_columns(el, out, budget_mb, hyper=False):
    """Use contiguous target columns when CPU geometry and output precision match."""
    if (el.bk.gpu or el.n < 1024 or (el._guard_angles and el.real_dtype != np.float64 and not hyper)
            or out.strides[0] != out.itemsize or out.strides[1] < el.n * out.itemsize):
        return False
    single = el.real_dtype == np.float32
    if (hyper and single) or out.dtype != (np.complex64 if single else np.complex128):
        return False
    from . import cpu_kernels
    if not cpu_kernels.available():
        return False
    # Transposed geometry and one complex column per worker.
    geometry = np.dtype(el.real_dtype).itemsize * (18 + 4 * len(el.qw))
    if hyper:
        geometry += 8 * (6 + 7 * 3) + out.itemsize
    per_element = geometry + cpu_kernels.nb.get_num_threads() * out.itemsize
    # Include array headers and small temporaries in the geometry setup.
    return el.n * per_element + 4096 <= budget_mb * 2**20


def _static_angle(xp, trip, den, la, lb, lc):
    """Half the signed solid angle, with cancellation at a coplanar edge."""
    # A sliver can leave den slightly negative and atan2(0, den) equal to pi.
    error = (32 * np.finfo(trip.dtype).eps) * la * lb * lc
    return xp.where((trip == 0) & (den >= -error), 0, xp.arctan2(trip, den))


def _boundary_bytes(n, quad, itemsize, budget_mb):
    """Bytes for the signed angle, distances and normal components within 1/4 of the budget."""
    size = (1 + 2 * int(quad)) * int(n)**2 * int(itemsize)
    return size if size <= budget_mb * 2**18 else 0


def double_layer(k: float, targets, el: Elements, cdtype, integration: str = "analytic",
                 exclude_self: bool = False, tile: int | None = None, budget_mb: float = 256.0,
                 threads: int | None = None, out=None, fused: bool = True):
    """Double-layer matrix M[t, j] = - int_{T_j} dG/dn_y (x_t, y) dS_y.

    On the GPU one CUDA kernel computes every pair. CPU workers fill row tiles
    or assemble columns directly in the storage used by the factorization.

    Parameters
    ----------
    k : float
        Wavenumber [rad/m].
    targets : array, shape (T, 3)
        Evaluation points, as a backend or NumPy array.
    el : Elements
        Elements of the surface.
    cdtype : dtype
        Complex type of the matrix.
    integration : {"analytic", "near", "centroid"}
        ``"analytic"`` integrates the static part exactly and the dynamic part by quadrature.
        ``"near"`` also integrates the leading dynamic term on nearby elements.
        ``"centroid"`` evaluates the whole kernel at the element centroid.
    exclude_self : bool
        The targets are the element centroids in element order. The diagonal is then the principal
        value over the flat element itself, which is zero.
    tile : int, optional
        Rows per tile on the CPU. Default: from `budget_mb`.
    budget_mb : float
        Memory for the temporaries [MiB].
    threads : int, optional
        Worker threads on the CPU. Default: the number of cores, at most 16.
    out : array, shape (T, N), optional
        Array to fill, of any strides (rows of the system matrix, for example). Default: a new
        array.
    fused : bool
        Use CUDA or Numba kernels when available. False uses array expressions.

    Returns
    -------
    M : array of complex, shape (T, N)
    """
    if integration == "near":
        matrix = double_layer(k, targets, el, cdtype, "analytic", exclude_self, tile,
                              budget_mb, threads, out, fused)
        if k:
            x = el.bk.asarray(targets, dtype=el.real_dtype)
            for rows, block in _near_blocks(x, el, el.n if exclude_self else 0):
                block.add(matrix[rows], k)
        return matrix
    if integration not in ("analytic", "centroid"):
        raise ValueError(f"unknown integration {integration!r} (analytic, near or centroid)")
    bk, xp = el.bk, el.bk.xp
    x_all = bk.asarray(targets, dtype=el.real_dtype)
    if x_all.ndim != 2 or x_all.shape[1] != 3:
        raise ValueError(f"targets must be a (T, 3) array of points, not {tuple(x_all.shape)}")
    T, N = x_all.shape[0], el.n
    if exclude_self and T != N:
        raise ValueError("exclude_self needs the element centroids as targets")
    M = xp.empty((T, N), dtype=cdtype) if out is None else out
    if not isinstance(M, xp.ndarray) or M.shape != (T, N) or M.dtype != np.dtype(cdtype):
        raise ValueError(f"out must be a ({T}, {N}) {xp.__name__} array of {np.dtype(cdtype)}")
    if bk.gpu and fused and (not el._guard_angles or el.real_dtype == np.float64):
        from .cuda_kernels import double_layer_gpu, supported
        if supported(el, M):
            return double_layer_gpu(k, x_all, el, M, integration, exclude_self)
    if (fused and exclude_self and x_all is el.centroids and integration == "analytic"
            and threads is None and tile is None and _compiled_columns(el, M, budget_mb)):
        from . import cpu_kernels
        if cpu_kernels.phase_in_range(k, x_all, el):
            cpu_kernels.boundary_columns(k, el, M)
            return M
    cache = None
    reuse = False
    if (el._cache_boundary and exclude_self and x_all is el.centroids
            and integration == "analytic"):
        size = _boundary_bytes(N, len(el.qw), x_all.itemsize, budget_mb)
        if size:
            budget_mb -= size / 2**20
            cache = el._boundary_geometry
            reuse = cache is not None
            if not reuse:
                cache = np.empty((1 + 2 * len(el.qw), N, N), dtype=x_all.dtype)
    if threads is None:
        threads = 1 if bk.gpu or el._frequency_workers > 1 else max(1, min(16, os.cpu_count() or 1))
    if tile is None:
        per_pair = 160 if el.real_dtype == np.float32 else 320  # bytes of temporaries
        rows = int(budget_mb * 2**20 / max(1, N * per_pair))
        if el._frequency_workers > 1:
            rows = min(64, rows // el._frequency_workers)
        threads = min(threads, max(1, rows // 8))
        tile = max(1, min(T, rows // threads))

    def fill(start):
        stop = min(start + tile, T)
        rows = None if cache is None else cache[:, start:stop]
        _fill_rows(k, x_all, el, M, start, stop, cdtype, integration, rows, reuse)

    starts = range(0, T, tile)
    if threads > 1 and len(starts) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(fill, starts))
    else:
        for start in starts:
            fill(start)
    if cache is not None:
        el._boundary_geometry = cache
    if exclude_self:
        idx = xp.arange(N)
        M[idx, idx] = 0
    return M


def _fill_rows(k, x_all, el, M, t0, t1, cdtype, integration, cache=None, reuse=False):
    """Write the rows t0:t1 of the double-layer matrix into M."""
    xp = el.bk.xp
    two_pi, four_pi = 2 * math.pi, 4 * math.pi
    x = x_all[t0:t1, None, :]
    if integration == "centroid":  # one-point rule
        R = x - el.centroids[None]
        r = xp.sqrt((R * R).sum(-1))
        rs = xp.where(r > 0, r, 1)
        Rn = (R * el.normals[None]).sum(-1)
        G = xp.exp((-1j * k * rs).astype(cdtype)) / (four_pi * rs)
        blk = G * (-1j * k - 1.0 / rs) * Rn / rs * el.areas[None]
        blk = xp.where(r > 0, blk, 0)
    elif integration == "analytic":
        if reuse:
            angle = cache[0]
        else:
            a = el.v0[None] - x
            b = el.v1[None] - x
            c = el.v2[None] - x
            la, lb, lc = (xp.sqrt((u * u).sum(-1)) for u in (a, b, c))
            trip = (a * el.n2[None]).sum(-1)  # (v0 - x) . n2
            den = (la * lb * lc + (a * b).sum(-1) * lc
                   + (a * c).sum(-1) * lb + (b * c).sum(-1) * la)
            del a, b, c
            angle = _static_angle(xp, trip, den, la, lb, lc)
            if el._guard_angles:
                correct(xp, angle, trip, den, la, lb, lc, x[:, 0, :], (el.v0, el.v1, el.v2))
            del la, lb, lc
            del trip, den
            if cache is not None:
                cache[0] = angle
        blk = (angle / two_pi).astype(cdtype)
        del angle
        dyn = None
        for q, w in enumerate(el.qw):
            if reuse:
                r, Rn = cache[1 + 2 * q], cache[2 + 2 * q]
            else:
                R = x - el.qp[q][None]
                r = xp.sqrt((R * R).sum(-1))
                Rn = (R * el.normals[None]).sum(-1)
                del R
                if cache is not None:
                    cache[1 + 2 * q], cache[2 + 2 * q] = r, Rn
            D, rs = _dynamic_factor(xp, k, r, cdtype)
            term = w * D * (Rn / rs)
            dyn = term if dyn is None else dyn + term
            del r, Rn, D, rs
        blk += dyn * el.areas[None]
        del dyn
    else:
        raise ValueError(f"unknown integration {integration!r} (analytic, near or centroid)")
    M[t0:t1] = blk


def _by_rows(xp, n_rows, n_cols, cdtype, fill):
    """Array (n_rows, n_cols) whose rows r0:r1 are ``fill(r0, r1)``.

    On the CPU large arrays are filled in chunks of rows by worker threads, since NumPy releases
    the GIL inside its loops. On the GPU the array is filled in one call.
    """
    threads = max(1, min(16, os.cpu_count() or 1))
    if xp is not np or threads == 1 or n_rows * n_cols < 2 ** 18:
        return fill(0, n_rows).astype(cdtype, copy=False)
    out = np.empty((n_rows, n_cols), dtype=cdtype)
    step = -(-n_rows // (4 * threads))

    def run(r0):
        out[r0:r0 + step] = fill(r0, min(r0 + step, n_rows))

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(run, range(0, n_rows, step)))
    return out


def _bm_terms(k, lengths, normals, xp):
    """Coupling per boundary row and the corresponding incident-field normals."""
    if normals is None or k == 0:
        return None, None
    if lengths is None:
        return -1j / k, normals
    # Keep the derivative weight bounded as k tends to zero. The same
    # factor multiplies both sides, including saved rows at new directions.
    length = xp.minimum(1. / k, (k * lengths) * lengths)
    return -1j * length, normals * (k * length)[:, None]


def plane_waves(k: float, doa, points, cdtype, xp, *, bm_normals=None, parallel=True):
    """Incident field exp(+jk d.x) of plane waves.

    `doa` (D, 3) holds the unit vectors towards the sources and `points` (P, 3) the evaluation
    points, both as arrays of the module `xp`. With `bm_normals`, return the
    Burton-Miller right-hand side (1 + n.d) exp(+jk d.x). Shape (P, D).
    """
    ph = points @ doa.T
    if ph.dtype == np.float64 and cdtype == np.complex64:
        # Keep phase reduction in double precision without a complex128 field.
        ph *= k
        out = xp.empty(ph.shape, dtype=cdtype)
        xp.cos(ph, out=out.real)
        xp.sin(ph, out=out.imag)
    elif not parallel:
        # The other workers can still hold factors while this field is in use.
        out = xp.empty(ph.shape, dtype=cdtype)
        xp.multiply(1j * k, ph, out=out)
        xp.exp(out, out=out)
    else:
        out = _by_rows(xp, *ph.shape, cdtype, lambda r0, r1: xp.exp((1j * k) * ph[r0:r1]))
    if bm_normals is not None and k != 0:
        del ph
        gain = bm_normals.astype(doa.dtype, copy=False) @ doa.T
        gain += 1
        out *= gain
    return out


def _plane_origin(positions):
    """Use the same nearby phase reference for every receiver block."""
    # A receiver lies in the array plane even if the plane is inclined.
    origin = np.asarray(positions[0], dtype=np.float64)
    return origin if origin.any() else None


def _plane_paths(x, grid):
    """Sum the three delay components without losing a small difference."""
    path = x[:, :1] * grid[:, 0]
    correction = np.zeros_like(path)
    for j in (1, 2):
        term = x[:, j:j + 1] * grid[:, j]
        total = path + term
        # TwoSum retains the rounding error when the components nearly cancel.
        part = total - path
        correction += (path - (total - part)) + (term - part)
        path = total
    return path + correction


def _point_paths(x, sources):
    """Point source delays in metres and radii at the receivers and origin."""
    s = np.asarray(sources, dtype=np.float64)
    r = np.linalg.norm(x[:, None] - s[None], axis=2)
    r0 = np.linalg.norm(s, axis=1)[None]
    check_separation(r, r0)
    if (r0 == 0).any():
        raise ValueError("a point source at the origin cannot be normalized")
    # Rationalize r0 - r for sources far from the receiver array.
    path = (2 * _plane_paths(x, s) - (x * x).sum(1)[:, None]) / (r + r0)
    return path, r, r0


def _free_field_spectrum(out, k, positions, grid, sources, origin):
    """Fill a complex128 block for all its frequencies using one set of distances."""
    x = np.asarray(positions, dtype=np.float64)
    if sources is None:
        # Keep a large common phase out of the relative microphone delays.
        path = _plane_paths(x if origin is None else x - origin, grid)
    else:
        path, r, r0 = _point_paths(x, sources)

    out.real.fill(0.)
    np.multiply(path[:, :, None], k, out=out.imag)
    np.exp(out, out=out)
    if sources is not None:
        out *= (r0 / r)[:, :, None]
    elif origin is not None:
        shift = grid @ origin
        step = max(1, 65536 // len(grid))
        for start in range(0, len(k), step):
            band = slice(start, start + step)
            out[:, :, band] *= np.exp(1j * shift[:, None] * k[band])


def point_sources(k: float, sources, points, cdtype, xp, *, bm_normals=None, fused=True):
    """Incident field of point sources (monopoles), normalized to 1 at the origin.

    The field is (r0 / r) exp(-jk (r - r0)) with r = |x - s| and r0 = |s|. Far away (r0 >> |x|) it
    tends to the plane wave exp(+jk d.x) with d = s / r0, so the tables of point sources and of
    plane waves share one normalization. `sources` (S, 3) and `points` (P, 3) are arrays of the
    module `xp`. With `bm_normals`, include the Burton-Miller normal derivative
    for k > 0. Returns an array of shape (P, S).
    """
    if fused and xp is not np and np.dtype(cdtype) in (np.complex64, np.complex128):
        from .cuda_kernels import point_sources_gpu
        return point_sources_gpu(k, sources, points, cdtype, bm_normals)
    # double precision: r - r0 is a small difference of large numbers when the source is far away
    x = points.astype(xp.float64)
    s = sources.astype(xp.float64)
    xs, xx = x @ s.T, (x * x).sum(axis=1)
    r0 = xp.sqrt((s * s).sum(axis=1))[None, :]
    normals = None
    if bm_normals is not None and k != 0:
        normals = bm_normals.astype(xp.float64, copy=False)

    def fill(a, b):
        diff = x[a:b, None, :] - s[None, :, :]
        r = xp.sqrt((diff * diff).sum(axis=2))
        if normals is not None:
            diff *= normals[a:b, None, :]
            projection = diff.sum(axis=2) / r
        del diff
        dr = (xx[a:b, None] - 2 * xs[a:b]) / (r + r0)  # r - r0 without cancellation
        field = (r0 / r) * xp.exp((-1j * k) * dr)
        if normals is not None:
            # (-j/k) dp/dn = p (j/(kr) - 1) (x - s).n/r
            del dr
            gain = xp.empty(r.shape, dtype=xp.complex128)
            xp.subtract(1., projection, out=gain.real)
            xp.divide(projection, r, out=gain.imag)
            gain.imag /= k
            field *= gain
        return field
    return _by_rows(xp, len(x), len(s), cdtype, fill)


def _hyper_factors(xp, k, r, cdtype):
    """A(r) and B(r) of the dynamic hypersingular kernel, and r with its zeros replaced by 1.

    For small kr the factors use a series expansion. Exclude entries with r = 0.
    """
    kr = (k * r).astype(r.dtype)
    z = (-1j * kr).astype(cdtype)
    ez = xp.exp(z)
    f_direct = (z - 1) * ez + 1
    a_direct = 3 * f_direct - z * z * ez
    z2 = z * z
    f_series = z2 * (0.5 + z * (1 / 3 + z * (1 / 8 + z * (1 / 30 + z / 144))))
    a_series = z2 * (0.5 + z * z * (-1 / 8 + z * (-1 / 15 - z / 48)))
    small = kr < 0.1
    rs = xp.where(r > 0, r, 1)
    den = 4 * math.pi * rs * rs * rs
    A = xp.where(small, a_series, a_direct) / den
    B = xp.where(small, f_series, f_direct) / den
    return A.astype(cdtype), B.astype(cdtype), rs


def _b_regular(xp, k, r, cdtype):
    """B(r) + k^2 / (8 pi r): the bounded part of B, also at r = 0."""
    kr = (k * r).astype(r.dtype)
    z = (-1j * kr).astype(cdtype)
    jk3 = (-1j * k) ** 3
    series = jk3 * (1 / 3 + z * (1 / 8 + z * (1 / 30 + z / 144))) / (4 * math.pi)
    rs = xp.where(r > 0, r, 1)
    direct = ((z - 1) * xp.exp(z) + 1 - z * z / 2) / (4 * math.pi * rs * rs * rs)
    return xp.where(kr < 0.1, series, direct).astype(cdtype)


def _grad_solid_angle(xp, x, v0, v1, v2):
    """Gradient of the solid angle of the triangles (v0, v1, v2) seen from x.

    It is the sum over the edges of (u1 x u2)(|u1| + |u2|) / (|u1| |u2| (|u1| |u2| + u1.u2)), with
    u = vertex - x. The arguments broadcast.
    """
    out = None
    for p, q in ((v0, v1), (v1, v2), (v2, v0)):
        u1, u2 = p - x, q - x
        l1 = xp.sqrt((u1 * u1).sum(-1))
        l2 = xp.sqrt((u2 * u2).sum(-1))
        cr = xp.cross(u1, u2)
        ll, dot = l1 * l2, (u1 * u2).sum(-1)
        # l1 l2 + u1.u2 cancels when x is near the edge itself (u1 and u2 opposite); there use the
        # equal form |u1 x u2|^2 / (l1 l2 - u1.u2), which does not (single precision, sliver
        # triangles)
        c2 = (cr * cr).sum(-1)
        neg = dot < 0
        den = xp.where(neg, c2 / xp.where(neg, ll - dot, 1), ll + dot)
        term = cr * ((l1 + l2) / (ll * den))[..., None]
        out = term if out is None else out + term
    return out


def _inv_r_self(xp, v0, v1, v2, c):
    """Integral of dS / r over every flat triangle, from its centroid c.

    The integral is analytic: the sum over the edges of d ln((l2 + s2) / (l1 + s1)), d being the
    distance from c to the line of the edge and s1, s2 the coordinates of its ends along it.
    """
    tot = 0
    for A, B in ((v0, v1), (v1, v2), (v2, v0)):
        e = B - A
        t = e / xp.sqrt((e * e).sum(-1))[:, None]
        pa, pb = A - c, B - c
        s1, s2 = (pa * t).sum(-1), (pb * t).sum(-1)
        l1, l2 = xp.sqrt((pa * pa).sum(-1)), xp.sqrt((pb * pb).sum(-1))
        perp = pa - s1[:, None] * t
        d2 = (perp * perp).sum(-1)
        d = xp.sqrt(d2)
        # l + s cancels for an end behind the foot of the perpendicular (s < 0);
        # l + s = d^2 / (l - s) there
        e1 = xp.where(s1 < 0, d2 / xp.where(s1 < 0, l1 - s1, 1), l1 + s1)
        e2 = xp.where(s2 < 0, d2 / xp.where(s2 < 0, l2 - s2, 1), l2 + s2)
        tot = tot + d * xp.log(e2 / e1)
    return tot


def _triangle_inv_r(points, v0, v1, v2, normals, target_normals=None):
    """Integrate 1/r and optionally differentiate height times the integral."""
    a, b, c = v0 - points, v1 - points, v2 - points

    def dot(u, v):
        return np.einsum("ij,ij->i", u, v)

    signed = dot(a, normals)
    height = np.abs(signed)
    la, lb, lc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
    den = la * lb * lc + dot(a, b) * lc + dot(a, c) * lb + dot(b, c) * la
    trip = dot(a, np.cross(b - a, c - a))
    angle = np.arctan2(trip, den)
    correct(np, angle, trip, den, la, lb, lc, points, (v0, v1, v2))
    omega = 2 * np.abs(angle)
    total = -height * omega
    if target_normals is not None:
        projection = dot(target_normals, normals)
        flux = 0.
    for u, v in ((a, b), (b, c), (c, a)):
        edge = v - u
        tangent = edge / np.linalg.norm(edge, axis=1)[:, None]
        outward = np.cross(tangent, normals)
        dist = dot(u, outward)
        radius = np.hypot(dist, height)
        radius[radius == 0] = 1  # zero edge contribution when the target lies on the line
        line = np.arcsinh(dot(v, tangent) / radius) - np.arcsinh(dot(u, tangent) / radius)
        total += dist * line
        if target_normals is not None:
            flux += dot(target_normals, outward) * line
    if target_normals is None:
        return total
    # The normal component of the gradient gives the solid angle. The
    # tangential component is an edge integral by the divergence theorem.
    return total, projection * (total - height * omega) + signed * flux


def _correction_coefficients(x, points, normals, areas, qp, weights, target_normals=None):
    """Coefficients of k squared for the double layer and its normal derivative."""
    a, b, c = points.transpose(1, 0, 2)
    height = np.einsum("ij,ij->i", x - a, normals)
    exact = _triangle_inv_r(x, a, b, c, normals, target_normals)
    if target_normals is not None:
        exact, derivative = exact
    sampled = 0.
    for q, weight in zip(qp, weights):
        delta = x - q
        radius = np.linalg.norm(delta, axis=1)
        radius[radius == 0] = 1.
        sampled += weight * np.einsum("ij,ij->i", delta, normals) / radius
    value = (sampled * areas - height * exact) / (8 * math.pi)
    if target_normals is None:
        return value, None
    # The hypersingular operator always uses the seven-point triangle rule.
    bary, weights = QUAD_RULES[7]
    projection = np.einsum("ij,ij->i", target_normals, normals)
    sampled = 0.
    for b, weight in zip(bary, weights):
        delta = x - np.einsum("a,nak->nk", b, points)
        radius = np.linalg.norm(delta, axis=1)
        radius[radius == 0] = 1.
        dx = np.einsum("ij,ij->i", delta, target_normals)
        dy = np.einsum("ij,ij->i", delta, normals)
        sampled += weight * (projection - dx * dy / radius**2) / radius
    return value, (sampled * areas - derivative) / (8 * math.pi)


def _correction_radii(vertices, centres):
    return 4 * np.linalg.norm(vertices - centres[:, None], axis=2).max(1)


def _near_indices(points, centres, radii):
    """Exclude distant field points before building the search tree."""
    if not len(centres) or len(points) < max(4096, 2 * len(centres)):
        return None
    keep = np.ones(len(points), dtype=bool)
    for axis in range(3):
        low = np.nextafter(np.min(centres[:, axis] - radii), -np.inf)
        high = np.nextafter(np.max(centres[:, axis] + radii), np.inf)
        keep &= (points[:, axis] >= low) & (points[:, axis] <= high)
    return None if keep.all() else np.flatnonzero(keep)


def count_correction_pairs(mesh, receivers=None):
    """Count candidate pairs for the double-layer correction, excluding the diagonal.

    Parameters
    ----------
    mesh : Mesh
        Surface mesh in metres.
    receivers : array_like of shape (R, 3), optional
        Receiver positions in metres, in the mesh frame. Omit for element receivers.

    Returns
    -------
    int
        Value for `correction_nnz` in `estimate_cost`. Interior points are counted separately.
    """
    from scipy.spatial import cKDTree

    points = mesh.centroids
    radii = _correction_radii(mesh.verts[mesh.tris], mesh.centroids)
    if receivers is not None:
        positions = np.asarray(receivers, dtype=float)
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError("receivers must have shape (R, 3)")
        if not np.isfinite(positions).all():
            raise ValueError("receiver coordinates must be finite")
        selected = _near_indices(positions, points, radii)
        if selected is not None:
            positions = positions[selected]
        if len(positions):
            points = np.vstack((points, positions))
    counts = cKDTree(points).query_ball_point(mesh.centroids, radii, return_length=True)
    return int(counts.sum()) - len(mesh.tris)


def _near_matrix(x, el, n_self, derivative=False):
    """Sparse geometric correction for the leading dynamic term of the double layer."""
    from scipy.sparse import coo_matrix
    from scipy.spatial import cKDTree

    host = el.bk.asnumpy
    vertices = np.stack([host(v) for v in (el.v0, el.v1, el.v2)], axis=1).astype(np.float64)
    centres = host(el.centroids).astype(np.float64)
    normals = host(el.normals).astype(np.float64)
    areas = host(el.areas).astype(np.float64)
    qp = host(el.qp).astype(np.float64)
    radii = _correction_radii(vertices, centres)
    selected = _near_indices(x, centres, radii)
    tree = cKDTree(x if selected is None else x[selected])
    counts = tree.query_ball_point(centres, radii, return_length=True)
    ends = counts.cumsum()
    rows, cols, values, normal_values = [], [], [], []
    start = 0
    chunk = 16384
    while start < el.n:
        # Limit the neighbour lists as well as the arrays of paired coordinates.
        offset = ends[start - 1] if start else 0
        stop = max(start + 1, int(ends.searchsorted(offset + chunk, side="right")))
        group = slice(start, stop)
        start = stop
        if ends[stop - 1] == offset:
            continue
        hits = tree.query_ball_point(centres[group], radii[group], return_sorted=False)
        i = np.concatenate(hits).astype(np.intp, copy=False)
        if selected is not None:
            i = selected[i]
        j = np.repeat(np.arange(group.start, stop), counts[group])
        keep = (i != j) | (i >= n_self)
        i, j = i[keep], j[keep]
        for p in range(0, len(i), chunk):
            r, s = i[p:p + chunk], j[p:p + chunk]
            coeff, normal = _correction_coefficients(
                x[r], vertices[s], normals[s], areas[s], qp[:, s], el.qw,
                normals[r] if derivative else None)
            # Taper the correction between three and four source radii.
            u = np.clip(4 - 4 * np.linalg.norm(x[r] - centres[s], axis=1) / radii[s], 0, 1)
            taper = u * u * (3 - 2 * u)
            coeff *= taper
            use = coeff != 0
            if derivative:
                normal *= taper
                use |= normal != 0
                normal_values.append(normal[use].astype(el.real_dtype))
            rows.append(r[use].astype(np.int32))
            cols.append(s[use].astype(np.int32))
            values.append(coeff[use].astype(el.real_dtype))
    shape = (len(x), el.n)
    if not values:
        return (coo_matrix(shape, dtype=el.real_dtype),
                np.empty(0, dtype=el.real_dtype) if derivative else None)
    matrix = coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                        shape=shape)
    return matrix, np.concatenate(normal_values) if derivative else None


class _NearCorrection:
    """Frequency-independent entries shared by matrix assembly and products."""

    def __init__(self, targets, el, n_self, derivative=False):
        self.targets = targets
        self.n_self = n_self
        start = time.perf_counter()
        self.host, normal = _near_matrix(targets, el, n_self, derivative)
        self.normal = el.bk.asarray(normal) if derivative else None
        self.setup_seconds = time.perf_counter() - start
        self.bk = el.bk
        self.entries = self.operator = self.lookup = None
        self.device_rows = {}

    def add(self, block, k, alpha=None):
        if self.entries is None:
            a = self.host
            self.entries = tuple(self.bk.asarray(t) for t in (a.row, a.col, a.data))
        row, col, values = self.entries
        if alpha is not None:
            if np.ndim(alpha):
                alpha = alpha.astype(block.dtype, copy=False)[row]
            values = values + alpha * self.normal
            del alpha
        block[row, col] += k ** 2 * values

    def apply(self, x, adjoint):
        if self.bk.gpu:
            if x.ndim != 2 or len(x) != self.host.shape[0 if adjoint else 1]:
                raise ValueError("incompatible near correction dimensions")
            from .cuda_kernels import near_product
            if adjoint not in self.device_rows:
                matrix = (self.host.T if adjoint else self.host).tocsr()
                arrays = matrix.indptr, matrix.indices, matrix.data
                self.device_rows[adjoint] = tuple(self.bk.asarray(a) for a in arrays)
            return near_product(self.device_rows[adjoint], x)
        if self.operator is None or self.operator.dtype != x.dtype:
            self.operator = self.host.tocsr().astype(x.dtype)
        # Entries are real, so the adjoint uses the transpose.
        return (self.operator.T if adjoint else self.operator) @ x

    def pairs(self, rows, cols):
        if self.lookup is None:
            self.lookup = self.host.tocsr()
        return np.asarray(self.lookup[rows, cols]).ravel()


def _correct_burton_miller(block, k, el, alpha):
    """Apply both near corrections on the same set of off-diagonal pairs."""
    if el._near_self is None or el._near_self.normal is None:
        centres = el.bk.asnumpy(el.centroids).astype(np.float64)
        el._near_self = _NearCorrection(centres, el, el.n, derivative=True)
    el._near_self.add(block, k, alpha)


def _near_blocks(x, el, n_self=0):
    """Keep the centroid block separate from optional CHIEF and receiver rows."""
    if n_self == el.n:
        if el._near_self is None:
            centres = el.bk.asnumpy(el.centroids).astype(np.float64)
            el._near_self = _NearCorrection(centres, el, el.n)
        yield slice(0, el.n), el._near_self
    start = el.n if n_self == el.n else 0
    if len(x) > start:
        targets = el.bk.asnumpy(x[start:])
        # Interior points and receivers alternate during a frequency sweep.
        for block in el._near_extra:
            if block.n_self == n_self - start and np.array_equal(block.targets, targets):
                el._near_extra.remove(block)
                break
        else:
            block = _NearCorrection(targets.astype(np.float64), el, n_self - start)
        el._near_extra.insert(0, block)
        del el._near_extra[2:]
        yield slice(start, len(x)), block


def _near_radii(el):
    """Source-centred radii for integrating the static part of V analytically."""
    return 8 * np.maximum.reduce([np.linalg.norm(v - el.centroids, axis=1)
                                  for v in (el.v0, el.v1, el.v2)])


def single_layer_pairs(k, targets, el, rows, cols, chunk=32768):
    """Selected entries of V on the host, including self and nearly singular pairs."""
    if el.bk.gpu:
        from .cuda_kernels import single_layer_gpu
        return single_layer_gpu(k, targets, el, pairs=(rows, cols))
    values = np.empty(len(rows), np.complex128)
    radii = _near_radii(el)
    for start in range(0, len(rows), chunk):
        s = slice(start, start + chunk)
        j = cols[s]
        x = targets[rows[s]]
        near = np.linalg.norm(x - el.centroids[j], axis=1) <= radii[j]
        t = j[near]
        block = np.zeros(len(j), np.complex128)
        for q, weight in zip(el.qp, el.qw):
            r = np.linalg.norm(x - q[j], axis=1)
            term = np.exp(-1j * k * r)
            term[near] = np.expm1(-1j * k * r[near])
            block += weight * np.divide(term, r, where=r != 0, out=np.full(r.shape, -1j * k))
        block *= el.areas[j]
        block[near] += _triangle_inv_r(x[near], el.v0[t], el.v1[t], el.v2[t], el.normals[t])
        values[s] = block / (4 * np.pi)
    return values


def add_single_layer(matrix, k, targets, el, coefficient, budget_mb):
    """Add V diag(coefficient) in row tiles, with a scalar or one value per source column."""
    if el.bk.gpu:
        from .cuda_kernels import single_layer_gpu
        return single_layer_gpu(k, targets, el, matrix, coefficient)
    from scipy.spatial.distance import cdist
    if not np.any(coefficient):
        return
    radii = _near_radii(el)
    tile = max(1, int(budget_mb * 2 ** 20 / (512 * el.n)))
    for start in range(0, len(targets), tile):
        x = targets[start:start + tile]
        i, j = np.nonzero(cdist(x, el.centroids) <= radii)
        static = _triangle_inv_r(x[i], el.v0[j], el.v1[j], el.v2[j], el.normals[j])
        block = np.zeros((len(x), el.n), np.complex128)
        for q, weight in zip(el.qp, el.qw):
            r = cdist(x, q)
            near = r[i, j]
            r[i, j] = 1
            term = np.exp(-1j * k * r) / r
            # The regular remainder tends to -ik at coincident quadrature points.
            term[i, j] = np.divide(np.expm1(-1j * k * near), near, where=near != 0,
                                   out=np.full(near.shape, -1j * k))
            block += weight * term
        block *= el.areas
        block[i, j] += static
        matrix[start:start + len(x)] += (coefficient / (4 * np.pi)) * block


def hypersingular(k: float, el: Elements, cdtype, tile: int | None = None,
                  budget_mb: float = 256.0, threads: int | None = None):
    """Hypersingular matrix: the normal derivative of the double-layer matrix at the centroids.

    Parameters
    ----------
    k : float
        Wavenumber [rad/m].
    el : Elements
        Elements of the surface.
    cdtype : dtype
        Complex type of the matrix.
    tile : int, optional
        Rows per tile. Default: from `budget_mb`.
    budget_mb : float
        Memory for the temporaries [MiB].
    threads : int, optional
        Worker threads on the CPU. Default: the number of cores, at most 16.

    Returns
    -------
    H : array of complex, shape (N, N)
        ``H[i, j]`` is d/dn_x of ``M[i, j]`` at the centroid x of element i, with its normal n_i.
    """
    H = el.bk.xp.empty((el.n, el.n), dtype=cdtype)
    _assemble_hypersingular(H, k, el, None, tile=tile, budget_mb=budget_mb, threads=threads)
    return H


def _hypersingular_tiles(n, single, gpu, budget_mb, threads=None):
    """Worker count, rows per tile and estimated workspace in bytes."""
    if threads is None:
        threads = 1 if gpu else max(1, min(16, os.cpu_count() or 1))
    fixed = n * (7 * 3 + 2) * (4 if single else 8)  # quadrature coordinates and diagonal
    row_bytes = n * (480 if single else 960)
    rows = max(1, int((budget_mb * 2**20 - fixed) // max(1, row_bytes)))
    threads = min(threads, rows)
    tile = min(n, rows // threads)
    return threads, tile, fixed + min(n, tile * threads) * row_bytes


def _assemble_hypersingular(out, k, el, alpha, *, tile=None, budget_mb=256., threads=None):
    """Add alpha H to out (N, N), or write H if alpha is None."""
    bk, xp = el.bk, el.bk.xp
    N, cdtype = el.n, out.dtype
    bary, w = QUAD_RULES[7]
    v0, v1, v2 = el.v0, el.v1, el.v2
    qp = xp.empty((len(bary), N, 3), dtype=el.real_dtype)
    for i, b in enumerate(bary):
        qp[i] = b[0] * v0 + b[1] * v1 + b[2] * v2
    diagonal = _hypersingular_diagonal(k, el, cdtype, qp, w, budget_mb)
    if bk.gpu and tile is None and threads is None:
        from .cuda_kernels import hypersingular_gpu, supported
        if supported(el, out):
            hypersingular_gpu(out, k, el, alpha, qp, w, diagonal)
            return
    if alpha is not None:
        alpha = xp.broadcast_to(xp.asarray(alpha, dtype=cdtype), (N,))
    if (alpha is not None and threads is None and tile is None
            and _compiled_columns(el, out, budget_mb, True)):
        from .cpu_kernels import add_hypersingular
        # The seven-point rule can extend beyond the centroids used by the double layer.
        points = qp.reshape(-1, 3)
        span = np.maximum(points.max(0) - el.centroids.min(0),
                          el.centroids.max(0) - points.min(0))
        if 0. <= k * math.hypot(*span) <= 2**20:
            add_hypersingular(k, el, out, alpha, qp, w, diagonal)
            return
    threads, rows_per_tile, _ = _hypersingular_tiles(
        N, el.real_dtype == np.float32, bk.gpu, budget_mb, threads)
    if tile is None:
        tile = rows_per_tile
    idx = xp.arange(N)

    def rows(t0):
        t1 = min(t0 + tile, N)
        x = el.centroids[t0:t1, None, :]
        nx = el.normals[t0:t1, None, :]
        g = _grad_solid_angle(xp, x, v0[None], v1[None], v2[None])  # (T, N, 3)
        blk = ((g * nx).sum(-1) / (4 * math.pi)).astype(cdtype)
        del g
        nxny = (nx * el.normals[None]).sum(-1)
        for q, wq in enumerate(w):
            R = x - qp[q][None]
            r = xp.sqrt((R * R).sum(-1))
            A, B, rs = _hyper_factors(xp, k, r, cdtype)
            Rnx = (R * nx).sum(-1)
            Rny = (R * el.normals[None]).sum(-1)
            blk += float(wq) * (B * nxny - A * (Rnx * Rny) / (rs * rs)) * el.areas[None]
            del R, r, A, B, rs, Rnx, Rny
        blk[idx[:t1 - t0], idx[t0:t1]] = diagonal[t0:t1]
        if alpha is None:
            out[t0:t1] = blk
        else:
            blk *= alpha[t0:t1, None]
            out[t0:t1] += blk

    starts = list(range(0, N, tile))
    if threads > 1 and len(starts) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(rows, starts))
    else:
        for t0 in starts:
            rows(t0)


def _hypersingular_diagonal(k, el, cdtype, qp, w, budget_mb=256.):
    """Static finite part and dynamic part with the 1/r term integrated analytically."""
    xp = el.bk.xp
    diagonal = xp.empty(el.n, dtype=cdtype)
    step = max(1, int(budget_mb * 2**20 // 1024))
    for start in range(0, el.n, step):
        rows = slice(start, start + step)
        v0, v1, v2 = el.v0[rows], el.v1[rows], el.v2[rows]
        c = el.centroids[rows]
        g = _grad_solid_angle(xp, c, v0, v1, v2)
        static = ((g * el.normals[rows]).sum(-1) / (4 * math.pi)).astype(cdtype)
        del g
        dyn = 0
        for q, wq in enumerate(w):
            R = c - qp[q][rows]
            r = xp.sqrt((R * R).sum(-1))
            dyn = dyn + float(wq) * _b_regular(xp, k, r, cdtype)
        dyn = dyn * el.areas[rows] - (k * k / (8 * math.pi)) * _inv_r_self(xp, v0, v1, v2, c)
        diagonal[rows] = static + dyn.astype(cdtype)
    return diagonal


def plane_waves_dn(k: float, doa, points, normals, cdtype, xp):
    """Normal derivative jk (n.d) exp(+jk d.x) of the plane waves, shape (P, D)."""
    if points.dtype == np.float64 and cdtype == np.complex64:
        field = plane_waves(k, doa, points, cdtype, xp)
        field *= 1j * k
        field *= normals @ doa.T
        return field
    nd, ph = normals @ doa.T, points @ doa.T
    return _by_rows(xp, *ph.shape, cdtype,
                    lambda r0, r1: (1j * k) * nd[r0:r1] * xp.exp((1j * k) * ph[r0:r1]))


def point_sources_dn(k: float, sources, points, normals, cdtype, xp):
    """Normal derivative p_inc (-1/r - jk) ((x - s).n) / r of the point sources, shape (P, S)."""
    x = points.astype(xp.float64)
    n = normals.astype(xp.float64)
    s = sources.astype(xp.float64)
    p = point_sources(k, sources, points, np.complex128, xp)

    def fill(a, b):
        diff = x[a:b, None, :] - s[None, :, :]
        r = xp.sqrt((diff * diff).sum(axis=2))
        rn = (diff * n[a:b, None, :]).sum(axis=2)
        return p[a:b] * (-1.0 / r - 1j * k) * rn / r
    return _by_rows(xp, len(x), len(s), cdtype, fill)
