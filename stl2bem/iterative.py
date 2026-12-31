"""Solve boundary integral equations with matrix-free LSQR or GMRES.

The rigid-body operator has N surface rows and one additional row per CHIEF point.
For impedance boundaries the double layer includes V diag(jk beta). Products with
the operator and its adjoint use blocks of right-hand sides. See the iterative
solver section of docs/method.md for preconditioning and stopping criteria.
"""
from __future__ import annotations

import contextlib
import functools
import math
import time
from contextvars import ContextVar
from typing import NamedTuple

import numpy as np

from ._solid_angle import correct
from ._cost import gmres_columns, gmres_long_cycle, gmres_restart, gmres_tolerance
from .kernels import (_dynamic_factor, _near_blocks, _near_radii, _static_angle, add_single_layer,
                      double_layer, single_layer_pairs)

# near-field radius of the preconditioner, in mean element edges
NEARFIELD_RADIUS = 2.0
# SuperLU incomplete factorization of the sparse near-field matrix.
ILU_DROP_TOL = 1e-3
ILU_FILL_FACTOR = 1.0
ILU_ORDERING = "MMD_AT_PLUS_A"
# A diagonal CBIE preconditioner multiplies a vector by two on inversion.
ILU_GAIN_LIMIT = 4.
GAP_ILU_CUTOFF = 1e-2
# krylov="auto" uses GMRES when at least this fraction of the elements lies in thin walls,
THIN_FRACTION = 0.25
# unless the probe solution of GMRES misses the CHIEF rows by more than this (a resonance),
CHIEF_RESIDUAL_MAX = 2e-3
# or the probe needs more GMRES iterations than this; LSQR is used in both cases
PROBE_MAXITER = 200


def thin_fraction(normals, centroids, pairs) -> float:
    """Fraction of the elements that lie in thin walls.

    An element lies in a thin wall when one of its near-field partners faces the other way
    (normals at more than 120 degrees) and lies behind it, across the material.

    Parameters
    ----------
    normals, centroids : array_like, shape (N, 3)
        Unit normals and centroids of the elements.
    pairs : tuple of ndarray
        ``(rows, cols)`` from `nearfield_pairs`.

    Returns
    -------
    fraction : float
    """
    rows, cols = pairs
    if len(rows) == 0:
        return 0.0
    nrm, cen = np.asarray(normals, np.float64), np.asarray(centroids, np.float64)
    thin = np.zeros(len(nrm), bool)
    for start in range(0, len(rows), 65536):
        r = rows[start:start + 65536]
        c = cols[start:start + 65536]
        _mark_thin(thin, nrm, cen, r, c)
    return float(thin.mean())


_PROBE_DIRS = np.array([[1.0, 0.3, 0.2], [-0.4, 1.0, 0.1], [0.2, -0.5, 1.0], [-0.7, -0.6, -0.4]])
_PROBE_WEIGHTS = np.array([1.0, 0.8j, -0.6, 0.5 - 0.5j])


def probe_field(k, centroids, chief, cdtype, xp):
    """Right-hand side (M, 1) of a physical field, for the probe of ``krylov="auto"``.

    The field is four plane waves with fixed weights, at the element centroids and the CHIEF
    points. A solution of the square CBIE for it should satisfy the CHIEF rows up to the
    discretization error.
    """
    from .kernels import plane_waves
    d = xp.asarray(_PROBE_DIRS / np.linalg.norm(_PROBE_DIRS, axis=1, keepdims=True),
                   dtype=centroids.dtype)
    w = xp.asarray(_PROBE_WEIGHTS)
    pts = xp.concatenate([centroids, xp.asarray(chief, dtype=centroids.dtype)])
    return (plane_waves(k, d, pts, np.complex128, xp) @ w)[:, None]


def mean_edge(verts, tris) -> float:
    """Mean edge length of the triangles, as ``mesh.info["edge_mean_m"]``."""
    v = np.asarray(verts, np.float64)[np.asarray(tris)]
    return float(np.linalg.norm(v[:, [1, 2, 0]] - v[:, [0, 1, 2]], axis=2).mean())


def product_kernels(el, integration: str = "analytic") -> str:
    """Implementation of `double_layer_apply` for these elements."""
    if el.bk.gpu and el._guard_angles and el.real_dtype != np.float64:
        return "cupy"
    if el.bk.gpu:
        return "cuda"
    from . import cpu_kernels
    method = "analytic" if integration == "near" else integration
    return "numba" if cpu_kernels.supported(el, method) else "numpy"


class _SingleLayer:
    """Frequency-local coefficients and near entries of V, in the original element order."""

    def __init__(self, k, targets, el, coefficient):
        from scipy.spatial import cKDTree
        from scipy.sparse import csc_matrix

        self.d = np.broadcast_to(np.asarray(coefficient, np.complex128), (el.n,)).copy()
        active = np.flatnonzero(self.d)
        tree = cKDTree(targets)
        # The tree compares squared distances. Include ties that round up there
        # and let single_layer_pairs apply the integration cutoff to each pair.
        radii = _near_radii(el).astype(np.float64) * (1 + 8 * np.finfo(float).eps)
        # Build CSC in source order without holding all neighbour lists as Python objects.
        counts = np.zeros(el.n, np.int64)
        counts[active] = tree.query_ball_point(el.centroids[active], radii[active],
                                                return_length=True)
        ptr = np.r_[0, counts.cumsum()]
        rows = np.empty(ptr[-1], np.int32 if len(targets) < 2**31 else np.int64)
        values = np.empty(ptr[-1], complex)
        for start in range(0, len(active), 1024):
            j = active[start:start + 1024]
            s = slice(ptr[j[0]], ptr[j[-1] + 1])
            neighbours = tree.query_ball_point(el.centroids[j], radii[j])
            rows[s] = np.concatenate(neighbours)
            values[s] = single_layer_pairs(k, targets, el, rows[s], np.repeat(j, counts[j]))
        self.near = csc_matrix((values, rows, ptr), shape=(len(targets), el.n))
        self.buffers = {}

    def arrays(self, count, adjoint):
        """CSR for rows, CSC for conjugated columns, with or without CHIEF targets."""
        key = count, adjoint
        if key not in self.buffers:
            a = self.near if count == self.near.shape[0] else self.near[:count]
            a = a if adjoint else a.tocsr()
            self.buffers[key] = self.d, a.indptr, a.indices, a.data
        return self.buffers[key]


def double_layer_apply(k: float, targets, el, X, cdtype, integration: str = "analytic",
                       n_self: int = 0, diag: float = 0.0, adjoint: bool = False,
                       budget_mb: float = 256.0, fused: bool = True, coefficient=None,
                       layer=None, corrections=None):
    """Product with the double-layer rows of the targets, without storing them.

    The matrix is A[t, j] = M[t, j] (``kernels.double_layer``), except A[t, t] = `diag` for the
    first `n_self` targets. Those must be the element centroids in element order: the CBIE rows,
    whose self term is zero and whose diagonal is the jump 1/2.

    Parameters
    ----------
    k : float
        Wavenumber [rad/m].
    targets : array, shape (T, 3)
        Evaluation points.
    el : kernels.Elements
        Elements of the surface (N of them).
    X : array of complex
        Columns to multiply, of shape (N, m), or (T, m) with `adjoint`.
    cdtype : dtype
        Complex type of the product.
    integration : {"analytic", "near", "centroid"}
        Integration of the kernel.
    n_self : int
        Number of leading targets that are the element centroids.
    diag : float
        Diagonal entry of those targets.
    adjoint : bool
        Multiply by A^H.
    budget_mb : float
        Memory for the tiles of rows on the CPU [MiB]; a tile takes about half of it.
    fused : bool
        Use the compiled kernels: CUDA on the GPU, Numba on the CPU if it is installed (analytic
        integration). False uses tiles of rows assembled by ``kernels.double_layer``.

    coefficient : complex or ndarray, optional
        Add V diag(coefficient) after setting the double-layer diagonal.
    layer : _SingleLayer, optional
        Cached near entries for the leading rows of the same targets and coefficients.
    corrections : tuple, optional
        Double-layer correction blocks for the same targets in the same order.

    Returns
    -------
    Y : array of complex
        A X of shape (T, m), or A^H X of shape (N, m) with `adjoint`.
    """
    bk, xp = el.bk, el.bk.xp
    x = bk.asarray(targets, dtype=el.real_dtype)
    X = xp.asarray(X, dtype=cdtype)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError("targets must have shape (T, 3)")
    T, N = x.shape[0], el.n
    if X.ndim != 2 or X.shape[0] != (T if adjoint else N):
        raise ValueError(f"X must have shape ({T if adjoint else N}, m)")
    if not isinstance(n_self, (int, np.integer)) or not 0 <= n_self <= min(T, N):
        raise ValueError("n_self must be an integer between zero and min(T, N)")
    if integration == "near":
        out = double_layer_apply(k, x, el, X, cdtype, "analytic", n_self, diag, adjoint,
                                 budget_mb, fused, coefficient, layer)
        if k and T and N and X.shape[1]:
            if corrections is None:
                corrections = _near_blocks(x, el, n_self)
            for rows, block in corrections:
                if not block.host.nnz:
                    continue
                delta = block.apply(X[rows] if adjoint else X, adjoint)
                delta *= k ** 2
                if adjoint:
                    out += delta
                else:
                    out[rows] += delta
                del delta
        return out
    if integration not in ("analytic", "centroid"):
        raise ValueError(f"unknown integration {integration!r}")
    m = X.shape[1]
    if coefficient is not None:
        if (not bk.gpu and cdtype != np.complex128) or integration != "analytic":
            raise ValueError("impedance products require analytic integration and double "
                             "precision on the CPU")
        if not bk.gpu and not np.any(coefficient):
            coefficient = None
    if not T or not N or not m:
        return xp.zeros((N if adjoint else T, m), dtype=cdtype)
    if bk.gpu and fused and (not el._guard_angles or el.real_dtype == np.float64):
        from .cuda_kernels import double_layer_apply_gpu, supported
        if supported(el, X):
            return double_layer_apply_gpu(k, x, el, X, integration, n_self=n_self, diag=diag,
                                          adjoint=adjoint, coefficient=coefficient)
    if fused and not bk.gpu:
        from . import cpu_kernels
        if cpu_kernels.supported(el, integration) and cpu_kernels.phase_in_range(k, x, el):
            if coefficient is not None and layer is None:
                layer = _SingleLayer(k, x, el, coefficient)
            arrays = None if layer is None else layer.arrays(len(x), adjoint)
            with _one_blas_thread():
                return cpu_kernels.double_layer_apply_cpu(
                    k, x, el, X, n_self=n_self, diag=diag, adjoint=adjoint, budget_mb=budget_mb,
                    layer=arrays)
    out = xp.zeros((N if adjoint else T, m), dtype=cdtype)
    conjugate_rhs = adjoint and m < N
    rows = int(max(8, min(T, budget_mb * 2 ** 20 / 2 // max(1, N * np.dtype(cdtype).itemsize))))
    for t0 in range(0, T, rows):
        t1 = min(T, t0 + rows)
        blk = double_layer(k, x[t0:t1], el, cdtype, integration, budget_mb=budget_mb / 2)
        if t0 < n_self:
            idx = xp.arange(t0, min(t1, n_self))
            blk[idx - t0, idx] = diag
        if coefficient is not None:
            add_single_layer(blk, k, x[t0:t1], el, coefficient, budget_mb / 2)
        if conjugate_rhs:
            out += blk.T @ X[t0:t1].conj()
        elif adjoint:
            xp.conjugate(blk, out=blk)
            out += blk.T @ X[t0:t1]
        else:
            out[t0:t1] = blk @ X
        del blk
    if conjugate_rhs:
        xp.conjugate(out, out=out)
    return out


def nearfield_pairs(centroids, radius: float):
    """Every ordered pair of distinct elements whose centroids are closer than `radius`.

    Returns ``(rows, cols)``, two index arrays of equal length.
    """
    from scipy.spatial import cKDTree
    pairs = cKDTree(np.asarray(centroids, np.float64)).query_pairs(radius, output_type="ndarray")
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]], dtype=np.int64)
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]], dtype=np.int64)
    return rows, cols


def _mark_thin(thin, nrm, cen, r, c):
    opposite = (nrm[r] * nrm[c]).sum(1) < -0.5
    if opposite.any():
        i, j = r[opposite], c[opposite]
        behind = ((cen[j] - cen[i]) * nrm[i]).sum(1) < 0
        thin[i[behind]] = True


def _nearfield_stats(centroids, normals, radius):
    """Count the diagonal and both orders of each pair, in bounded row blocks."""
    from scipy.spatial import cKDTree
    cen = np.asarray(centroids, np.float64)
    nrm = np.asarray(normals, np.float64)
    tree = cKDTree(cen)
    counts = tree.query_ball_point(cen, radius, return_length=True)
    ends = np.cumsum(counts, dtype=np.int64)
    thin = np.zeros(len(cen), bool)
    first = 0
    while first < len(cen):
        limit = 65536 + (ends[first - 1] if first else 0)
        stop = max(first + 1, np.searchsorted(ends, limit, side="right"))
        rows = np.repeat(np.arange(first, stop), counts[first:stop])
        neighbors = tree.query_ball_point(cen[first:stop], radius, return_sorted=False)
        cols = np.concatenate(neighbors)
        _mark_thin(thin, nrm, cen, rows, cols)
        first = stop
    return int(counts.sum(dtype=np.int64)), float(thin.mean())


class NearField:
    """Near-field pairs and sparse matrix size for a mesh.

    Parameters
    ----------
    mesh : Mesh
        Surface mesh used by the iterative solver.
    store_pairs : bool, optional
        Keep the pair indices for reuse. With False, count the entries in
        blocks and construct the indices only when a solve needs them.

    Attributes
    ----------
    nnz : int
        Number of matrix entries including the diagonal, before factorization.
    thin_fraction : float
        Fraction of elements in thin walls.
    """

    def __init__(self, mesh, *, store_pairs=True):
        self._centroids = np.array(mesh.centroids, dtype=np.float64, copy=True)
        self._normals = np.array(mesh.normals, dtype=np.float64, copy=True)
        self._radius = NEARFIELD_RADIUS * mean_edge(mesh.verts, mesh.tris)
        if not store_pairs:
            self._pairs = None
            self.nnz, self.thin_fraction = _nearfield_stats(
                self._centroids, self._normals, self._radius)
            return
        self._pairs = nearfield_pairs(self._centroids, self._radius)
        self.nnz = len(self._centroids) + len(self._pairs[0])
        self.thin_fraction = thin_fraction(self._normals, self._centroids, self._pairs)

    def _check_mesh(self, centroids, normals, radius):
        if (radius != self._radius or not np.array_equal(centroids, self._centroids)
                or not np.array_equal(normals, self._normals)):
            raise ValueError("nearfield does not match the mesh")

    def _indices(self):
        if self._pairs is None:
            return nearfield_pairs(self._centroids, self._radius)
        return self._pairs


def pair_entries(k: float, el, rows, cols, cdtype, integration: str = "analytic",
                 chunk: int = 2 ** 18):
    """Entries M[rows, cols] of the double-layer matrix at the element centroids.

    The formula of ``kernels._fill_rows`` is evaluated for the given pairs only, in chunks on the
    backend. Returns a NumPy array of the length of `rows`.
    """
    bk, xp = el.bk, el.bk.xp
    out = np.empty(len(rows), dtype=cdtype)
    two_pi, four_pi = 2 * math.pi, 4 * math.pi
    for p0 in range(0, len(rows), chunk):
        r = bk.asarray(rows[p0:p0 + chunk])
        j = bk.asarray(cols[p0:p0 + chunk])
        x = el.centroids[r]
        if integration == "centroid":
            R = x - el.centroids[j]
            d = xp.sqrt((R * R).sum(-1))
            rs = xp.where(d > 0, d, 1)
            Rn = (R * el.normals[j]).sum(-1)
            G = xp.exp((-1j * k * rs).astype(cdtype)) / (four_pi * rs)
            val = xp.where(d > 0, G * (-1j * k - 1.0 / rs) * Rn / rs * el.areas[j], 0)
        else:
            a, b, c = el.v0[j] - x, el.v1[j] - x, el.v2[j] - x
            la, lb, lc = (xp.sqrt((u * u).sum(-1)) for u in (a, b, c))
            trip = (a * el.n2[j]).sum(-1)
            den = la * lb * lc + (a * b).sum(-1) * lc + (a * c).sum(-1) * lb + (b * c).sum(-1) * la
            angle = _static_angle(xp, trip, den, la, lb, lc)
            if el._guard_angles:
                correct(xp, angle, trip, den, la, lb, lc, x, (el.v0, el.v1, el.v2), j)
            val = (angle / two_pi).astype(cdtype)
            nrm = el.normals[j]
            for q, w in enumerate(el.qw):
                R = x - el.qp[q][j]
                d = xp.sqrt((R * R).sum(-1))
                Rn = (R * nrm).sum(-1)
                D, rs = _dynamic_factor(xp, k, d, cdtype)
                val = val + (w * D * (Rn / rs)) * el.areas[j]
        out[p0:p0 + len(r)] = bk.asnumpy(val.astype(cdtype, copy=False))
    if integration == "near" and k and len(rows):
        _, block = next(_near_blocks(el.centroids, el, el.n))
        out += k ** 2 * block.pairs(rows, cols)
    return out


@functools.lru_cache(maxsize=1)
def _blas_controller():
    """Thread-pool controller of threadpoolctl, or None if it is not installed."""
    try:
        from threadpoolctl import ThreadpoolController
        return ThreadpoolController()
    except Exception:  # threadpoolctl is optional
        return None


def _one_blas_thread():
    """Context with BLAS limited to one thread, if threadpoolctl is installed.

    SuperLU calls BLAS on small blocks, where more threads only add overhead.
    """
    ctl = _blas_controller()
    return ctl.limit(limits=1, user_api="blas") if ctl is not None else contextlib.nullcontext()


class NearFieldILU:
    """Right preconditioner from the near-field part of the CBIE block 1/2 I + M.

    The sparse matrix S holds A[i, j] for the given element pairs and the full diagonal. Its
    incomplete LU factorization (scipy ``spilu``) is computed in double precision on the CPU.

    Parameters
    ----------
    k : float
        Wavenumber [rad/m].
    el : kernels.Elements
        Elements of the surface.
    pairs : tuple of ndarray
        ``(rows, cols)`` from `nearfield_pairs`.
    cdtype : dtype
        Complex type in which the entries are computed.
    integration : {"analytic", "near", "centroid"}
        Integration of the kernel.
    drop_tol, fill_factor, ordering
        Settings of ``spilu``.
    coefficient : complex or ndarray, optional
        Single-layer multiplier jk beta for each source, including its self integral.
    shift : complex, optional
        Diagonal shift for the sparse preconditioner only.
    cutoff : float, optional
        Omit small off-diagonal entries before factoring a rigid near field.

    Attributes
    ----------
    nnz_per_row : float
        Entries of S per row.
    fill : float
        Entries of the factors relative to those of S.
    seconds : float
        Time of the setup.
    """

    def __init__(self, k, el, pairs, cdtype, integration="analytic", drop_tol=ILU_DROP_TOL,
                 fill_factor=ILU_FILL_FACTOR, ordering=ILU_ORDERING, coefficient=None, *,
                 shift=0., cutoff=0.):
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla
        t0 = time.perf_counter()
        N = el.n
        rows, cols = pairs
        vals = pair_entries(k, el, rows, cols, cdtype, integration).astype(np.complex128)
        if cutoff:
            if coefficient is not None:
                raise ValueError("ILU cutoff requires a rigid boundary")
            keep = np.abs(vals) > cutoff
            # Spend the freed storage on fill during elimination.
            fill_factor = min(4., (N + len(vals)) / (N + int(keep.sum())))
            rows, cols, vals = rows[keep], cols[keep], vals[keep]
            del keep
        diag = np.arange(N)
        rows = np.concatenate([diag, rows])
        cols = np.concatenate([diag, cols])
        vals = np.concatenate([np.full(N, 0.5 + shift, np.complex128), vals])
        if coefficient is not None:
            d = np.broadcast_to(coefficient, (N,))
            active = d[cols] != 0
            v = single_layer_pairs(k, el.centroids, el, rows[active], cols[active])
            vals[active] += v * d[cols[active]]
        S = sp.csc_matrix((vals, (rows, cols)), shape=(N, N))
        self.nnz_per_row = S.nnz / max(N, 1)
        with _one_blas_thread():
            self.ilu = spla.spilu(S, drop_tol=drop_tol, fill_factor=fill_factor,
                                  permc_spec=ordering)
        self.fill = (self.ilu.L.nnz + self.ilu.U.nnz) / max(S.nnz, 1)
        self.bk = el.bk
        self.seconds = time.perf_counter() - t0

    def inverse_gain(self):
        """Largest amplification of two fixed sign vectors by the sparse inverse."""
        n = self.ilu.shape[0]
        signs = np.random.default_rng(0).choice([-1., 1.], size=(2, n))
        with _one_blas_thread():
            x = self.ilu.solve(signs.T.astype(np.complex128))
        return float(_column_norms(x, np).max() / math.sqrt(n))

    def _solve(self, V, trans):
        # in blocks of 8 columns: the solve of SuperLU slows down by orders of magnitude for many
        # right-hand sides in some SciPy builds
        v = np.asarray(self.bk.asnumpy(V), dtype=np.complex128)
        out = np.empty_like(v)
        with _one_blas_thread():
            for c0 in range(0, v.shape[1], 8):
                out[:, c0:c0 + 8] = self.ilu.solve(np.asfortranarray(v[:, c0:c0 + 8]),
                                                   trans=trans)
        return self.bk.asarray(out)

    def solve(self, V):
        """P^-1 V for a backend array V (N, m)."""
        return self._solve(V, "N")

    def solve_h(self, V):
        """P^-H V for a backend array V (N, m)."""
        return self._solve(V, "H")


class Identity:
    """No preconditioner, with the interface of `NearFieldILU`."""

    nnz_per_row, fill, seconds = 0.0, 0.0, 0.0

    @staticmethod
    def solve(V):
        return V

    solve_h = solve


class _LSQRState(NamedTuple):
    """Recurrence vectors and per-column scalars before the next LSQR step."""

    x: object
    u: object
    v: object
    w: object
    alpha: np.ndarray
    phibar: np.ndarray
    rhobar: np.ndarray
    norm0: np.ndarray
    res: np.ndarray
    its: np.ndarray
    active: np.ndarray


_adjoint_checkpoint = ContextVar("adjoint_checkpoint", default=None)


def _column_norms(a, xp, *, allow_nonfinite=False):
    """Return column norms on the host, including zeros for empty right-hand sides."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        lengths = xp.linalg.norm(a, axis=0)
        norms = lengths if xp is np else xp.asnumpy(lengths)
        # Squaring a finite entry can underflow or overflow before the square root.
        retry = (norms < np.sqrt(np.finfo(norms.dtype).tiny)) | np.isinf(norms)
        if len(a) and retry.any():
            cols = a[:, xp.asarray(retry)]
            peak = xp.max(xp.abs(cols), axis=0)
            scale = xp.where((peak > 0) & xp.isfinite(peak), peak, 1.)
            lengths = scale * xp.linalg.norm(cols / scale, axis=0)
            norms[retry] = lengths if xp is np else xp.asnumpy(lengths)
    if not allow_nonfinite and not np.isfinite(norms).all():
        raise FloatingPointError("nonfinite column norm in iterative solve")
    return np.asarray(norms, np.float64)


def lsqr(op, op_h, b, n: int, tol: float, maxiter: int, consistent: bool, xp, *,
         checkpoint=None, pair=None, pair_h=None, preimage=None, initial_norm=None,
         accept=None):
    """LSQR for the columns of a block of right-hand sides, in lockstep.

    Parameters
    ----------
    op : callable
        ``op(V)`` returns B V for V (n, a), a being the number of columns still iterating. The
        vectors are complex128.
    op_h : callable
        ``op_h(U)`` returns B^H U for U (m, a).
    b : array, shape (m, k)
        Right-hand sides.
    n : int
        Number of unknowns.
    tol : float
        Tolerance of the estimated relative residual.
    maxiter : int
        Largest number of iterations.
    consistent : bool
        True stops a column on ||b - B x|| / ||b||. False, for least squares, stops it on the
        residual of the normal equations ||B^H r|| / ||B^H b||.
    xp : module
        ``numpy`` or ``cupy``.
    checkpoint : optional
        Restore a recurrence or suspend it between iterations.
    pair, pair_h : callable, optional
        A paired step for B followed by B^H, or B^H followed by B. It returns the
        normalized first vector, its column norms and the product with the second
        operator. The reverse order uses the next iteration's first product.
    preimage : array, optional
        For a consistent system, also return y with x = B^H y in this array.
    initial_norm : ndarray, optional
        Norms of the original right-hand sides when solving a correction.
    accept : callable, optional
        Check candidate columns against the original equations before stopping.

    Returns
    -------
    x : array, shape (n, k)
        Solutions.
    iterations : ndarray of int, shape (k,)
    residual : ndarray, shape (k,)
        Residual estimates at the last iteration of every column.
    products : int
        Number of products with B or B^H.
    """
    k = b.shape[1]
    b = xp.asarray(b, dtype=np.complex128)

    def scale(a, s):  # a / s per column, s = 0 left alone
        return a / xp.asarray(np.where(s > 0, s, 1.0))[None, :]

    if pair is not None and pair_h is not None:
        raise ValueError("only one product order can be paired")
    if preimage is not None or initial_norm is not None:
        if not consistent or checkpoint is not None:
            raise ValueError("initial guesses require a consistent solve without checkpoints")
    if checkpoint is not None:
        pair = pair_h = None
    ahead = None
    state = None if checkpoint is None else checkpoint.restore(b, n, xp)
    if state is None:
        beta = _column_norms(b, xp)
        u = scale(b, beta)
        if pair_h is None:
            v = op_h(u)
            products = 1
            alpha = _column_norms(v, xp)
            v = scale(v, alpha)
        else:
            v, alpha, ahead = pair_h(u, None, None)
            products = 2
        w = v.copy()
        x = xp.zeros((n, k), dtype=np.complex128)
        phibar, rhobar = beta.copy(), alpha.copy()
        with np.errstate(over="raise", invalid="raise"):
            norm0 = beta.copy() if consistent else alpha * beta
        res = np.where(norm0 > 0, 1.0, 0.0)
        its = np.zeros(k, np.int64)
        active = (norm0 > 0) & (alpha > 0)
        if initial_norm is not None:
            norm0 = initial_norm
            res = np.divide(beta, norm0, out=np.zeros_like(beta), where=norm0 > 0)
            if accept is not None:
                close = np.flatnonzero(active & (res <= tol))
                if close.size:
                    active[close] = ~accept(x, close)
            else:
                active &= res > tol
        if preimage is not None:
            # v = B^H source, w = B^H direction. Both use the same rotations as x.
            source = scale(u, alpha)
            direction = source.copy()
            preimage.fill(0)
    else:
        x, u, v, w, alpha, phibar, rhobar, norm0, res, its, active = state
        products = 1 + 2 * int(its.max())
        del state
    def update_active(columns, residual, rho):
        res[columns] = residual
        finished = residual <= tol
        if accept is not None and finished.any():
            finished[finished] = accept(x, columns[finished])
        active[columns[finished | (rho == 0)]] = False

    for iteration in range(int(its.max(initial=0)), int(maxiter)):
        act = np.nonzero(active)[0]
        if len(act) == 0:
            break
        if checkpoint is not None and checkpoint.expired():
            checkpoint.pause(_LSQRState(x, u, v, w, alpha, phibar, rhobar, norm0, res, its, active))
        sel = slice(None) if len(act) == k else xp.asarray(act)
        al, ph, rb = alpha[act], phibar[act], rhobar[act]
        if pair is not None:
            ua, be, reverse = pair(v[:, sel], u[:, sel], al)
        else:
            first = op(v[:, sel]) if ahead is None else ahead[:, sel]
            ua = first - xp.asarray(al)[None, :] * u[:, sel]
            be = _column_norms(ua, xp)
            ua = scale(ua, be)
            del first
        rho = np.hypot(rb, be)
        rho_s = np.where(rho > 0, rho, 1.0)
        c, s = rb / rho_s, be / rho_s
        step = xp.asarray(c * ph / rho_s)[None, :]
        wa = w[:, sel]
        x[:, sel] += step * wa
        if preimage is not None:
            old = direction[:, sel]
            preimage[:, sel] += step * old
        its[act] += 1
        if consistent:
            # The residual and solution are available before the next basis vector.
            r = np.where(rho > 0, s * ph / norm0[act], np.abs(ph) / norm0[act])
            update_active(act, r, rho)
            if not active.any() or iteration + 1 == maxiter:
                if pair_h is None:
                    products += 1 if pair is None else 2
                break
        if pair_h is not None:
            va, al, ahead[:, sel] = pair_h(ua, v[:, sel], be)
        else:
            if pair is None:
                reverse = op_h(ua)
            va = reverse - xp.asarray(be)[None, :] * v[:, sel]
            del reverse
            al = _column_norms(va, xp)
            va = scale(va, al)
        products += 2
        phibar[act], rhobar[act], alpha[act] = s * ph, -c * al, al
        turn = xp.asarray(s * al / rho_s)[None, :]
        w[:, sel] = va - turn * wa
        if preimage is not None:
            src = scale(ua - xp.asarray(be)[None, :] * source[:, sel], al)
            direction[:, sel] = src - turn * old
            source[:, sel] = src
            del src, old
        u[:, sel], v[:, sel] = ua, va
        if not consistent:
            r = s * ph * al * np.abs(c) / norm0[act]
            update_active(act, r, rho)
    return x, its, res, products


def _orthogonalize(basis, w, xp):
    """Apply two Gram-Schmidt passes to each column and its Arnoldi basis."""
    if xp is not np:
        from .cuda_kernels import gmres_orthogonalize
        return gmres_orthogonalize(basis, w)
    # The norm check after both passes can reject a nonfinite inner product
    # and repeat the cycle in full precision.
    with _one_blas_thread(), np.errstate(over="ignore", invalid="ignore"):
        for step in range(2):
            h = (basis @ w.T[:, :, None].conj()).conj()
            w -= (h.transpose(0, 2, 1) @ basis)[:, 0].T
            total = h if step == 0 else total + h
    return w, total[:, :, 0].T


def gmres(op, b, tol: float, maxiter: int, restart: int, xp, *, inner=None, basis_mb=None,
          x0=None, right=None, check_roundoff=False, spent=None, accepted=None,
          initial_limit=1.):
    """Restarted GMRES for the columns of a block of right-hand sides, in lockstep.

    The Arnoldi process uses classical Gram-Schmidt with one reorthogonalization, and the complex
    Givens rotations run on the host. Within a cycle every column keeps iterating until all have
    converged, and its solution uses only the steps up to its own convergence. The true residual
    is computed at every restart, and converged columns leave the products from the next cycle on.

    Parameters
    ----------
    op : callable
        ``op(V)`` returns B V for V (n, a), B being square and a the number of columns still
        iterating.
    b : array, shape (n, k)
        Right-hand sides.
    tol : float
        Tolerance of ||b - B x|| / ||b||.
    maxiter : int
        Largest number of iterations of a column.
    restart : int
        Length of a cycle.
    xp : module
        ``numpy`` or ``cupy``.
    inner : callable, optional
        Approximate product for Arnoldi steps. The residual always uses `op`.
    basis_mb : float, optional
        If a restart reduces the residual too slowly, use fewer columns and
        a longer cycle within this budget. The iteration limit stays per column.
    x0 : array, optional
        Initial solution. A column starts from zero if its residual does not improve.
    right : callable, optional
        Apply the inverse right preconditioner to basis vectors and corrections.
        In this case `op` applies the original matrix and `inner` includes the inverse.
    check_roundoff : bool, optional
        Return a column for refinement after two consecutive cycles with
        estimated convergence and a larger measured residual.
    spent : ndarray of int, optional
        Iterations already spent on each column, counted toward `maxiter`.
    accepted : ndarray of bool, optional
        Output mask for initial columns used in the solve.
    initial_limit : float, optional
        Reject initial relative residuals at or above this value.

    Returns
    -------
    x : array, shape (n, k)
        Solutions.
    iterations : ndarray of int, shape (k,)
    residual : ndarray, shape (k,)
        Relative residuals at the last restart.
    products : int
        Number of products with B.
    """
    n, k = b.shape
    b = xp.asarray(b, dtype=np.complex128)

    bnorm = _column_norms(b, xp)
    products = 0
    if accepted is not None:
        accepted.fill(False)
    if x0 is None:
        x = xp.zeros((n, k), dtype=np.complex128)
        r = b.copy()
        beta = bnorm.copy()
    else:
        x = xp.array(x0, dtype=np.complex128, copy=True, order="C")
        if x.shape != b.shape:
            raise ValueError("initial solution must have the same shape as the right-hand sides")
        with np.errstate(over="ignore", invalid="ignore"):
            r = b - op(x)
        products = 1
        beta = _column_norms(r, xp, allow_nonfinite=True)
        reject = ~np.isfinite(beta) | (beta >= initial_limit * bnorm)
        if accepted is not None:
            accepted[:] = ~reject
        if reject.any():
            columns = xp.asarray(reject)
            x[:, columns] = 0.
            r[:, columns] = b[:, columns]
            beta[reject] = bnorm[reject]
    res = beta / np.where(bnorm > 0, bnorm, 1.)
    its = np.zeros(k, np.int64) if spent is None else spent.copy()
    active = (res > tol) & (its < maxiter)
    if check_roundoff:
        missed = np.zeros(k, bool)
    restart = max(1, int(restart))
    width = k
    while active.any():
        act = np.nonzero(active)[0][:width]
        a = len(act)
        m = min(restart, maxiter - int(its[act].min()))
        sel = slice(None) if a == k else xp.asarray(act)
        V = xp.empty((a, m + 1, n), dtype=np.complex128)
        V[:, 0] = (r[:, sel] / xp.asarray(beta[act])[None, :]).T
        H = np.zeros((m + 1, m, a), np.complex128)
        cs, sn = np.zeros((m, a)), np.zeros((m, a), np.complex128)
        g = np.zeros((m + 1, a), np.complex128)
        g[0] = beta[act]
        steps = np.zeros(a, np.int64)  # Arnoldi steps each column uses
        alive = np.ones(a, bool)
        if check_roundoff:
            estimated = np.zeros(a, bool)
        budget = np.minimum(m, maxiter - its[act])
        exact = inner is None
        target = tol if exact else np.maximum(tol, 1e-4 * res[act])
        for j in range(m):
            if not alive.any():
                break
            v = V[:, j].T.copy(order="C")
            if inner is None:
                w = op(v if right is None else right(v))
            else:
                w = inner(v)
            del v
            products += 1
            w, H[:j + 1, j] = _orthogonalize(V[:, :j + 1], w, xp)
            hn = _column_norms(w, xp, allow_nonfinite=inner is not None)
            if inner is not None and not np.isfinite(hn).all():
                its[act[alive]] += 1
                steps.fill(0)
                del w
                break
            H[j + 1, j] = hn
            V[:, j + 1] = (w / xp.asarray(np.where(hn > 0, hn, 1.0))[None, :]).T
            del w
            for i in range(j):  # previous rotations
                t1 = cs[i] * H[i, j] + sn[i] * H[i + 1, j]
                H[i + 1, j] = -np.conj(sn[i]) * H[i, j] + cs[i] * H[i + 1, j]
                H[i, j] = t1
            aa, bb = H[j, j].copy(), H[j + 1, j].copy()
            rho = np.hypot(np.abs(aa), np.abs(bb))
            rho_s = np.where(rho > 0, rho, 1.0)
            zero = np.abs(aa) == 0
            c_ = np.where(zero, 0.0, np.abs(aa) / rho_s)
            s_ = np.where(zero, 1.0 + 0j,
                          aa / np.where(zero, 1.0, np.abs(aa)) * np.conj(bb) / rho_s)
            cs[j], sn[j] = c_, s_
            H[j, j] = c_ * aa + s_ * bb
            H[j + 1, j] = 0
            g[j + 1] = -np.conj(s_) * g[j]
            g[j] = c_ * g[j]
            steps[alive] = j + 1
            its[act[alive]] += 1
            est = np.abs(g[j + 1]) / bnorm[act]
            if check_roundoff:
                estimated |= alive & (est <= tol)
            alive &= ~((est <= target) | (steps >= budget) | (hn == 0))
        upd = xp.zeros((n, a), dtype=np.complex128)
        for c in range(a):  # x += V y with R y = g, per column
            jc = int(steps[c])
            if jc:
                try:
                    R = np.triu(H[:jc, :jc, c])
                    rhs = g[:jc, c]
                    # Some complex solves square the pivot during division.
                    # Rescale extreme rows by powers of two before back substitution.
                    exponent = np.frexp(np.abs(R.diagonal()))[1]
                    extreme = np.abs(exponent) > 500
                    if extreme.any():
                        shift = np.where(extreme, -exponent, 0)
                        factor = np.ldexp(1., np.clip(shift, -1022, 1022))
                        R *= factor[:, None]
                        rhs = rhs * factor
                    y = np.linalg.solve(R, rhs)
                except np.linalg.LinAlgError:
                    if inner is None:
                        raise
                    continue
                if inner is not None and not np.isfinite(y).all():
                    continue
                upd[:, c] = xp.asarray(y) @ V[c, :jc]
        del V
        candidate = upd if right is None else right(upd)
        del upd
        candidate += x[:, sel]
        residual = b[:, sel] - op(candidate)
        products += 1
        norms = _column_norms(residual, xp, allow_nonfinite=inner is not None)
        if inner is not None:
            # Keep only improvements and switch to full precision on stagnation.
            reject = ~np.isfinite(norms) | (norms >= beta[act])
            if np.any(reject | (norms > .5 * beta[act])):
                inner = None
            if reject.any():
                ids = act[reject]
                candidate[:, reject] = x[:, ids]
                residual[:, reject] = r[:, ids]
                norms[reject] = beta[ids]
        x[:, sel], r[:, sel], beta[act] = candidate, residual, norms
        del candidate, residual
        before = res[act]
        res[act] = beta[act] / bnorm[act]
        active[act] = (res[act] > tol) & (its[act] < maxiter)
        if check_roundoff:
            # Allow a restart to correct the first optimistic estimate.
            # A second miss sends the column to the double precision check.
            active[act] &= ~(estimated & missed[act])
            missed[act] = estimated
        if basis_mb is not None and exact and width > 1 and active[act].any():
            # Compare the observed reduction with the rate needed to reach
            # the tolerance in the remaining iterations.
            left = maxiter - its[act]
            goal = before * (tol / before) ** (steps / (left + steps))
            if np.any(active[act] & (res[act] > goal)):
                smaller, longer = gmres_long_cycle(n, a, basis_mb, int(left.max()))
                if longer > restart:
                    width, restart = smaller, longer
    return x, its, res, products


class _AdjointHistory:
    """Receiver rows or LSQR preimages on an equally spaced frequency grid."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.rows = []
        self.last = self.spacing = self.baseline = None
        self.keep = False
        self.disabled = False

    def begin(self, index, hz, weight, changed, method, capacity, next_hz):
        if self.last is not None:
            old, previous, last_weight, last_method = self.last
            step = hz - previous
            if (method != last_method or index != old + 1 or changed or weight != last_weight
                    or not step
                    or (self.spacing is not None
                        and not math.isclose(step, self.spacing, rel_tol=1.e-10))):
                self.reset()
            else:
                self.spacing = step
        self.last = index, hz, weight, method
        self.capacity = capacity
        self.keep = (capacity > 0 and next_hz is not None and next_hz != hz
                     and (self.spacing is None or math.isclose(
                         next_hz - hz, self.spacing, rel_tol=1.e-10)))

    def guess(self, block, n):
        rows = self.rows
        last = rows[-1][block, :n]
        if len(rows) == 1:
            return last.conj().T
        estimate = last - rows[-2][block, :n]
        if len(rows) == 2:
            estimate += last
        else:
            estimate *= 3
            estimate += rows[-3][block, :n]
        return estimate.conj().T

    def retain(self, w, products, checks, stats, maxiter):
        if not self.keep or self.disabled:
            return
        # An improved initial residual can still take more iterations.
        if not stats["converged"] or 2 * stats["iterations"] > maxiter:
            self.reset()
            return
        if not self.rows:
            # Checking a guess costs products even if it is rejected.
            if products <= 3 * checks:
                self.disabled = True
                return
            self.baseline = products
        # Stop early if even the iterations alone cost more than the initial solve.
        elif (stats["reused_receivers"] < len(w) or products - checks > self.baseline
              or (len(self.rows) == self.capacity and products > self.baseline)):
            self.disabled = True
            self.rows.clear()
            return
        self.rows.append(w)
        del self.rows[:-self.capacity]


class IterativeSystem:
    """Products with A = [1/2 I + M; M_chief] (M x N) and the preconditioned Krylov solves.

    Parameters
    ----------
    k : float
        Wavenumber [rad/m].
    el : kernels.Elements
        Elements of the surface.
    chief : array, shape (N_c, 3), optional
        CHIEF points, as a backend array.
    cdtype : dtype
        Complex type of the products.
    integration : {"analytic", "near", "centroid"}
        Integration of the kernel.
    pairs : tuple of ndarray, optional
        ``(rows, cols)`` from `nearfield_pairs` for the preconditioner. Default: no preconditioner.
    tol : float
        Tolerance of the solves.
    maxiter : int
        Largest number of iterations.
    budget_mb : float
        Memory for the products and the Krylov basis [MiB].
    krylov : {"lsqr", "gmres"}
        ``"lsqr"`` solves the least-squares system with the CHIEF rows. ``"gmres"`` solves the
        square CBIE rows only; the CHIEF rows are then used by `chief_residual` alone.
    coefficient : complex or ndarray, optional
        Single-layer multiplier jk beta, uniform or one value per source element.
    chief_weight : float
        Multiplier of the CHIEF rows in LSQR. Scale their right-hand sides by the
        same factor. GMRES checks the unscaled residual.

    Attributes
    ----------
    stats : dict
        Largest iteration count and residual, convergence, number of products and setup time,
        accumulated over all solves.
    """

    def __init__(self, k, el, chief, cdtype, integration="analytic", pairs=None, tol=1e-5,
                 maxiter=1000, budget_mb=256.0, krylov="lsqr", coefficient=None, chief_weight=1.):
        if krylov not in ("lsqr", "gmres"):
            raise ValueError(f"unknown krylov {krylov!r} (lsqr or gmres)")
        self.krylov = krylov
        self.check_roundoff = False
        self.inner_elements = None
        bk, xp = el.bk, el.bk.xp
        self.k, self.el, self.cdt, self.integration, self.budget_mb = (
            k, el, cdtype, integration, budget_mb)
        self.xp = xp
        self.N = el.n
        self.targets = el.centroids if chief is None or len(chief) == 0 else xp.concatenate(
            [el.centroids, bk.asarray(chief, dtype=el.real_dtype)])
        self.M = int(self.targets.shape[0])
        self.chief_weight = chief_weight if self.M > self.N else 1.
        self.tol, self.maxiter = float(tol), int(maxiter)
        self.coefficient = coefficient if coefficient is not None and np.any(coefficient) else None
        self.original_coefficient = self.coefficient
        start = time.perf_counter()
        self.corrections = None
        if integration == "near" and k:
            self.corrections = tuple(_near_blocks(self.targets, el, self.N))
        self.layer = None
        if self.coefficient is not None and product_kernels(el, integration) == "numba":
            self.layer = _SingleLayer(k, self.targets, el, coefficient)
        self.P = (NearFieldILU(k, el, pairs, cdtype, integration, coefficient=self.coefficient)
                  if pairs is not None else Identity())
        if bk.gpu and self.coefficient is not None:
            from .cuda_kernels import _device_coefficients
            self.coefficient = _device_coefficients(el, self.coefficient)
        self.row_tol = None
        self.normal_tol = None
        self.stats = {"iterations": 0, "residual": 0.0, "converged": True, "products": 0,
                      "setup_seconds": time.perf_counter() - start}

    def _apply(self, targets, X, adjoint):
        blocks = self.corrections
        if blocks and len(targets) == self.N:
            blocks = blocks[:1]
        return double_layer_apply(
            self.k, targets, self.el, X, self.cdt, self.integration, n_self=self.N, diag=0.5,
            adjoint=adjoint, budget_mb=self.budget_mb, coefficient=self.coefficient,
            layer=self.layer, corrections=blocks).astype(np.complex128)

    def A(self, X):
        """A X (M, m) for X (N, m), in complex128."""
        out = self._apply(self.targets, X, False)
        if self.chief_weight != 1.:
            out[self.N:] *= self.chief_weight
        return out

    def AH(self, Y):
        """A^H Y (N, m) for Y (M, m), in complex128."""
        if self.chief_weight != 1.:
            Y = Y.copy()
            Y[self.N:] *= self.chief_weight
        return self._apply(self.targets, Y, True)

    def A_sq(self, X):
        """Product with the square CBIE rows."""
        return self._apply(self.el.centroids, X, False)

    def AH_sq(self, Y):
        """Conjugate transpose product with the square CBIE rows."""
        return self._apply(self.el.centroids, Y, True)

    def _inner(self, adjoint):
        """Preconditioned square product for the Arnoldi basis."""
        el = self.inner_elements
        if el is None:
            return None
        method = "analytic" if self.integration == "near" else self.integration
        solve = self.P.solve_h if adjoint else self.P.solve

        def apply(v):
            x = solve(v)
            y = double_layer_apply(self.k, el.centroids, el, x, np.complex64, method,
                                   n_self=self.N, diag=0.5, adjoint=adjoint,
                                   budget_mb=self.budget_mb).astype(np.complex128)
            if self.corrections and self.corrections[0][1].host.nnz:
                delta = self.corrections[0][1].apply(x, adjoint)
                delta *= self.k ** 2
                y += delta
            self.stats["single_products"] = self.stats.get("single_products", 0) + 1
            return y

        return apply

    def restart(self, columns):
        """Restart length of GMRES for a block of right-hand sides."""
        return gmres_restart(self.N, columns, self.budget_mb)

    def chief_residual(self, x, b):
        """Maximum relative CHIEF residual across the columns of the CBIE solution.

        Returns the maximum over the columns of ||M_chief x - b_chief|| / ||b_chief|| for
        solutions x (N, m) of the right-hand sides b (M, m). It is large near the interior
        resonances, where the CBIE alone has no unique solution, and 0 without CHIEF points.
        """
        if self.M == self.N:
            return 0.0
        xp = self.xp
        b = xp.asarray(b, dtype=np.complex128)[self.N:]
        hx = double_layer_apply(self.k, self.targets[self.N:], self.el, x, self.cdt,
                                self.integration, budget_mb=self.budget_mb,
                                coefficient=self.coefficient).astype(np.complex128)
        num = xp.linalg.norm(hx - b, axis=0)
        den = xp.linalg.norm(b, axis=0)
        return float((num / xp.where(den > 0, den, 1)).max())

    def _record(self, its, res, products):
        s = self.stats
        s["iterations"] = max(s["iterations"], int(its.max()) if len(its) else 0)
        s["residual"] = max(s["residual"], float(res.max()) if len(res) else 0.0)
        s["converged"] = bool(s["converged"] and (res <= self.tol).all())
        s["products"] += int(products)

    def adjoint_residual(self, w, t):
        """Maximum relative row residual of W A = t before preconditioning."""
        error = self.AH(w.conj().T)
        self.stats["products"] += 1
        error -= t.conj().T
        rhs = _column_norms(t.T, self.xp)
        return float((_column_norms(error, self.xp) / np.where(rhs > 0, rhs, 1.)).max())

    def normal_residual(self, x, b):
        """Relative residual of the original square system or the normal equations."""
        r = self.A(x)
        r -= b
        if self.M == self.N:
            rhs = _column_norms(b, self.xp)
            error = _column_norms(r, self.xp)
            self.stats["products"] += 1
        else:
            rhs = _column_norms(self.AH(b), self.xp)
            error = _column_norms(self.AH(r), self.xp)
            self.stats["products"] += 3
        return float((error / np.where(rhs > 0, rhs, 1.)).max())

    def replace_ilu(self, pairs, *, shifted):
        """Refactor the rigid near field without holding two sets of factors."""
        options = dict(drop_tol=1e-4, fill_factor=2., shift=1e-3j) if shifted else {}
        self.P = None
        self.P = NearFieldILU(self.k, self.el, pairs, self.cdt, self.integration, **options)

    def prepare_gmres(self, adjoint, gap_pairs=None, *, tight=False):
        """Tighten the stopping test when the near-field inverse amplifies errors."""
        start = time.perf_counter()
        gain = self.P.inverse_gain()
        sensitive = tight or gain > ILU_GAIN_LIMIT
        if sensitive and self.cdt == np.complex128:
            self.tol = min(self.tol, gmres_tolerance(adjoint))
            if gap_pairs is not None and gain > ILU_GAIN_LIMIT and self.coefficient is None:
                self.P = None
                try:
                    self.P = NearFieldILU(self.k, self.el, gap_pairs, self.cdt, self.integration,
                                          drop_tol=1.e-4, cutoff=GAP_ILU_CUTOFF)
                except (RuntimeError, FloatingPointError):
                    self.replace_ilu(gap_pairs, shifted=False)
                else:
                    self.stats["ilu_cutoff"] = GAP_ILU_CUTOFF
        self.stats.update(ilu_gain=gain, effective_tol=self.tol)
        self.stats["setup_seconds"] += time.perf_counter() - start
        return sensitive

    def prepare_lsqr(self, pairs, adjoint):
        """Select a preconditioner and stopping tolerance for a single solve direction."""
        start = time.perf_counter()
        gain = self.P.inverse_gain()
        shifted = False
        # Allow one decade for error in the recurrence estimate at the default
        # tolerance. Respect tighter requests and the single precision noise floor.
        target = max(1e-6, self.tol * .1)
        if gain > ILU_GAIN_LIMIT and self.cdt == np.complex128 and self.M == self.N:
            self.P = None
            try:
                self.P = NearFieldILU(self.k, self.el, pairs, self.cdt, self.integration,
                                      drop_tol=1.e-4, fill_factor=2.)
            except (RuntimeError, FloatingPointError):
                self.replace_ilu(pairs, shifted=False)
            target = 1.e-10
        elif gain > ILU_GAIN_LIMIT and self.cdt == np.complex128:
            try:
                self.replace_ilu(pairs, shifted=True)
                shifted = self.P.inverse_gain() < gain
            except (RuntimeError, FloatingPointError):
                # SuperLU can reject the shifted matrix even if the original factors exist.
                shifted = False
            if not shifted:
                self.replace_ilu(pairs, shifted=False)
            target = 1e-10 if adjoint else 1e-13
        self.tol = min(self.tol, target)
        self.stats.update(ilu_gain=gain, ilu_shifted=shifted, effective_tol=self.tol)
        self.stats["setup_seconds"] += time.perf_counter() - start
        return gain > ILU_GAIN_LIMIT

    def _lsqr_pair(self, columns):
        """Use paired row products for rigid double precision systems."""
        if (self.N < 1024 or self.cdt != np.complex128
                or self.el.real_dtype != np.float64
                or self.coefficient is not None or self.integration not in ("analytic", "near")):
            return None
        if self.el.bk.gpu:
            from .cuda_kernels import lsqr_layout, lsqr_products
            tile, _ = lsqr_layout(self.N, columns, self.budget_mb)
            if not tile:
                return None

            def apply(x, previous, scale):
                return lsqr_products(self.k, self.targets, self.el, x, previous, scale,
                                     self.chief_weight, self.corrections, tile)
        else:
            apply = self._cpu_pair(columns)
            if apply is None:
                return None

        def step(v, previous, scale, *, raw=False):
            if raw:
                return apply(v, previous, scale)
            u, h = apply(self.P.solve(v), previous, scale)
            norms = _column_norms(u, self.xp)
            divisor = self.xp.asarray(np.where(norms > 0, norms, 1.))
            u /= divisor
            h /= divisor
            return u, norms, self.P.solve_h(h)

        return step

    def _cpu_pair(self, columns):
        """Keep a fixed partition of reusable rows for the current solve."""
        from . import cpu_kernels
        if not cpu_kernels.available() or not cpu_kernels.phase_in_range(
                self.k, self.targets, self.el):
            return None
        # Selecting active columns can make both recurrence inputs column-major.
        copies_mb = 16 * (self.N + self.M) * columns / 2**20
        workspace = self.budget_mb - copies_mb
        _, tile = cpu_kernels.paired_layout(self.N, columns, workspace)
        if tile < 8:
            return None
        saved = cpu_kernels._saved_rows(self.N, columns, workspace)
        reuse = False

        def apply(x, previous, scale):
            nonlocal reuse
            with _one_blas_thread():
                u, h = cpu_kernels.lsqr_products(
                    self.k, self.targets, self.el, x, previous, scale, self.chief_weight,
                    self.corrections, workspace, saved, reuse)
            reuse = True
            return u, h

        return apply

    def solve(self, b):
        """Solution x (N, m) for the right-hand sides b (M, m).

        With ``krylov="lsqr"`` it is the least-squares solution of A x = b, by LSQR on A P^-1 with
        x = P^-1 y. With ``krylov="gmres"`` it is the solution of the square CBIE rows, by GMRES on
        (1/2 I + M) P^-1.
        """
        P = self.P
        if self.krylov == "gmres":
            b = self.xp.asarray(b, dtype=np.complex128)[:self.N]
            y, its, res, prods = gmres(lambda V: self.A_sq(P.solve(V)), b, self.tol, self.maxiter,
                                       self.restart(b.shape[1]), self.xp, inner=self._inner(False),
                                       basis_mb=self.budget_mb, check_roundoff=self.check_roundoff)
            if self.check_roundoff:
                previous = self.stats["residual"], self.stats["converged"]
                self.forward_block = its, res, previous
            self._record(its, res, prods)
            return P.solve(y)
        accept = None
        if self.normal_tol is not None:
            # The preconditioner changes the norm of the normal equations.
            square = self.M == self.N
            norms = _column_norms(b if square else self.AH(b), self.xp)
            self.stats["products"] += int(not square)
            errors = np.full(b.shape[1], np.nan)

            def accept(y, columns):
                index = self.xp.asarray(columns)
                defect = self.A(P.solve(y[:, index]))
                defect -= b[:, index]
                if not square:
                    defect = self.AH(defect)
                self.stats["products"] += 1 if square else 2
                scale = np.where(norms[columns] > 0, norms[columns], 1.)
                errors[columns] = _column_norms(defect, self.xp) / scale
                return errors[columns] <= self.normal_tol

        y, its, res, prods = lsqr(lambda V: self.A(P.solve(V)), lambda U: P.solve_h(self.AH(U)), b,
                                  self.N, self.tol, self.maxiter, consistent=self.M == self.N,
                                  xp=self.xp, pair=self._lsqr_pair(b.shape[1]), accept=accept)
        if accept is not None:
            missing = np.flatnonzero(np.isnan(errors) & (res <= self.tol))
            if missing.size:
                accept(y, missing)
            self.stats["equation_residual"] = max(
                float(errors.max()), self.stats.get("equation_residual", 0.))
            self.stats["converged"] &= bool(np.all(errors <= self.normal_tol))
        self._record(its, res, prods)
        return P.solve(y)

    def correction_mask(self, b, x, pressure_tol):
        """Select columns where roundoff or residual error may mask a weak response."""
        steps, residuals, _ = self.forward_block
        scale = self.xp.maximum(self.xp.linalg.norm(b[:self.N], axis=0),
                                self.xp.linalg.norm(x, axis=0))
        noise = np.maximum(residuals, np.finfo(np.float32).eps)
        # The factor of four is empirical. It does not bound the inverse norm.
        weak = 4 * self.el.bk.asnumpy(scale) * noise >= pressure_tol
        return weak | ((residuals > self.tol) & (steps < self.maxiter))

    def _correct(self, el, x, rhs, columns, target, its, res, *, adjoint):
        """Restart selected solutions on the original double precision geometry."""
        inverse = self.P.solve_h if adjoint else self.P.solve
        approximate = self.AH_sq if adjoint else self.A_sq
        selected = self.xp.asarray(columns)

        def product(v):
            return double_layer_apply(self.k, el.centroids, el, v, np.complex128,
                                      self.integration, n_self=self.N, diag=.5, adjoint=adjoint,
                                      budget_mb=self.budget_mb,
                                      coefficient=self.original_coefficient)

        corrected, steps, errors, products = gmres(
            product, rhs, target, self.maxiter, self.restart(len(columns)), self.xp,
            inner=lambda v: approximate(inverse(v)), basis_mb=self.budget_mb,
            x0=x[:, selected], right=inverse, spent=its[columns])
        its[columns], res[columns] = steps, errors
        x[:, selected] = corrected
        self.stats["converged"] &= bool(np.all(errors <= target))
        self.stats["products"] += products
        self.stats["refined_columns"] = self.stats.get("refined_columns", 0) + len(columns)
        self.stats["correction_residual"] = max(self.stats.get("correction_residual", 0.),
                                                float(errors.max()))
        return corrected

    def refine_forward(self, el, x, rhs, columns, target):
        its, res, previous = self.forward_block
        self.stats["residual"], self.stats["converged"] = previous
        corrected = self._correct(el, x, rhs, columns, target, its, res, adjoint=False)
        self._record(its, res, 0)
        return corrected

    def adjoint(self, t, *, dtype=np.complex128, refine=None, near_source=False, history=None):
        """Rows W (R, M) for the receiver rows t (R, N), so that t x = W b.

        With ``krylov="lsqr"``, W = t A^+: the minimum-norm solutions of A^H w = t^H, by LSQR on
        P^-H A^H. With ``krylov="gmres"``, W = t (1/2 I + M)^-1, by GMRES on (1/2 I + M)^H P^-H
        with w = P^-H z, and zero columns for the CHIEF rows. The output dtype
        applies after solving for each block of receiver rows. For single precision
        GMRES, `refine` supplies double precision data for selected receiver rows.
        """
        P = self.P
        if self.krylov == "gmres":
            width = gmres_columns(self.N, len(t), self.budget_mb, self.maxiter, gpu=self.el.bk.gpu,
                                  itemsize=np.dtype(self.cdt).itemsize,
                                  integration=self.integration, dyn_quad=len(self.el.qw))
            W = self.xp.zeros((len(t), self.M), dtype=dtype)
            before = self.stats["products"]
            for start in range(0, len(t), width):
                block = slice(start, start + width)
                th = self.xp.asarray(t[block], dtype=np.complex128).conj().T
                if history is not None and history.rows:
                    accepted = np.empty(th.shape[1], dtype=bool)
                    x, its, res, prods = gmres(
                        self.AH_sq, th, self.tol, self.maxiter, self.restart(th.shape[1]),
                        self.xp, inner=self._inner(True), basis_mb=self.budget_mb,
                        x0=history.guess(block, self.N), right=P.solve_h, accepted=accepted,
                        initial_limit=.5)
                    self.stats["history_size"] = len(history.rows)
                    self.stats["reused_receivers"] = (
                        self.stats.get("reused_receivers", 0) + int(accepted.sum()))
                else:
                    z, its, res, prods = gmres(
                        lambda v: self.AH_sq(P.solve_h(v)), th, self.tol, self.maxiter,
                        self.restart(th.shape[1]), self.xp, inner=self._inner(True),
                        basis_mb=self.budget_mb, check_roundoff=refine is not None)
                    x = P.solve_h(z)
                    del z
                if refine is not None:
                    # The row may later be reused for directions outside this table.
                    scale = self.xp.maximum(1., self.xp.linalg.norm(th, axis=0))
                    gain = self.el.bk.asnumpy(self.xp.linalg.norm(x, axis=0) / scale)
                    selected = (gain > ILU_GAIN_LIMIT) | ((res > self.tol) & (its < self.maxiter))
                    if near_source:
                        selected.fill(True)
                    columns = np.flatnonzero(selected)
                    if len(columns):
                        el, rhs, target = refine(start, len(gain), columns)
                        self._correct(el, x, rhs, columns, target, its, res, adjoint=True)
                        del rhs
                self._record(its, res, prods)
                W[block, :self.N] = x.conj().T
                del th, x
            if history is not None:
                checks = math.ceil(len(t) / width)
                history.retain(W, self.stats["products"] - before, checks, self.stats,
                               self.maxiter)
            return W
        xp = self.xp
        target = xp.asarray(t, dtype=np.complex128).conj().T
        rhs = P.solve_h(target)
        checkpoint = _adjoint_checkpoint.get()
        pair_h = self._lsqr_pair(rhs.shape[1]) if checkpoint is None else None
        reuse = history is not None and not history.disabled and checkpoint is None
        track = reuse and history.keep
        initial_norm = y0 = None
        if reuse and history.rows:
            # Reusing w directly leaves an arbitrary component in the null space of A^H.
            y0 = history.guess(slice(None), self.N)
            if pair_h is None:
                w0 = self.A(y0)
                product = self.AH(w0)
            else:
                w0, product = pair_h(y0, None, None, raw=True)
            defect = P.solve_h(target - product)
            del product
            initial_norm = _column_norms(rhs, xp)
            err = _column_norms(defect, xp, allow_nonfinite=True)
            accepted = np.isfinite(err) & (err < .5 * initial_norm)
            if not accepted.all():
                bad = xp.asarray(np.flatnonzero(~accepted))
                w0[:, bad] = 0
                y0[:, bad] = 0
                defect[:, bad] = rhs[:, bad]
            rhs = defect
            self.stats.update(history_size=len(history.rows), reused_receivers=int(accepted.sum()))
        del target
        accept = None
        if self.row_tol is not None:
            row_errors = np.full(len(t), np.nan)
            norms = _column_norms(t.T, xp)

            def accept(x, columns):
                index = xp.asarray(columns)
                rows = x[:, index]
                if y0 is not None:
                    rows += w0[:, index]
                defect = self.AH(rows) - xp.asarray(t)[index].conj().T
                self.stats["products"] += 1
                scale = np.where(norms[columns] > 0, norms[columns], 1.)
                row_errors[columns] = _column_norms(defect, xp) / scale
                return row_errors[columns] <= self.row_tol

        preimage = xp.empty_like(rhs) if track else None
        w, its, res, prods = lsqr(lambda V: P.solve_h(self.AH(V)), lambda U: self.A(P.solve(U)),
                                  rhs, self.M, self.tol, self.maxiter, consistent=True, xp=xp,
                                  checkpoint=checkpoint, pair_h=pair_h, preimage=preimage,
                                  initial_norm=initial_norm, accept=accept)
        if accept is not None:
            missing = np.flatnonzero(np.isnan(row_errors) & (res <= self.tol))
            if missing.size:
                accept(w, missing)
            self.stats["equation_residual"] = float(row_errors.max())
            self.stats["converged"] &= bool(np.all(row_errors <= self.row_tol))
        if y0 is not None:
            w += w0
            prods += 2
        self._record(its, res, prods)
        if track:
            y = P.solve(preimage)
            if y0 is not None:
                y += y0
            history.retain(y.conj().T, prods, 2, self.stats, self.maxiter)
        return w.conj().T.astype(dtype, copy=False)
