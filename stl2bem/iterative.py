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

from ._cost import gmres_restart
from .kernels import (_dynamic_factor, _near_blocks, _near_radii, add_single_layer,
                      double_layer, single_layer_pairs)

# near-field radius of the preconditioner, in mean element edges
NEARFIELD_RADIUS = 2.0
# SuperLU incomplete factorization of the sparse near-field matrix.
ILU_DROP_TOL = 1e-3
ILU_FILL_FACTOR = 1.0
ILU_ORDERING = "MMD_AT_PLUS_A"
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
        opposite = (nrm[r] * nrm[c]).sum(1) < -0.5
        if opposite.any():
            i, j = r[opposite], c[opposite]
            behind = ((cen[j] - cen[i]) * nrm[i]).sum(1) < 0
            thin[i[behind]] = True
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
    """Implementation of `double_layer_apply` for these elements: "cuda", "numba" or "numpy"."""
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
        Memory for the tiles of rows on the CPU [MB]; a tile takes about half of it.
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
                if adjoint:
                    out += k ** 2 * block.apply(X[rows], True)
                else:
                    out[rows] += k ** 2 * block.apply(X, False)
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
    if bk.gpu and fused:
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
    rows = int(max(8, min(T, budget_mb * 2 ** 20 / 2 // max(1, N * np.dtype(cdtype).itemsize))))
    for t0 in range(0, T, rows):
        t1 = min(T, t0 + rows)
        blk = double_layer(k, x[t0:t1], el, cdtype, integration, budget_mb=budget_mb / 2)
        if t0 < n_self:
            idx = xp.arange(t0, min(t1, n_self))
            blk[idx - t0, idx] = diag
        if coefficient is not None:
            add_single_layer(blk, k, x[t0:t1], el, coefficient, budget_mb / 2)
        if adjoint:
            out += blk.conj().T @ X[t0:t1]
        else:
            out[t0:t1] = blk @ X
        del blk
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


class NearField:
    """Near-field pairs and sparse matrix size for a mesh.

    Parameters
    ----------
    mesh : Mesh
        Surface mesh used by the iterative solver.

    Attributes
    ----------
    nnz : int
        Number of matrix entries including the diagonal, before factorization.
    thin_fraction : float
        Fraction of elements in thin walls.
    """

    def __init__(self, mesh):
        self._centroids = np.array(mesh.centroids, dtype=np.float64, copy=True)
        self._normals = np.array(mesh.normals, dtype=np.float64, copy=True)
        self._radius = NEARFIELD_RADIUS * mean_edge(mesh.verts, mesh.tris)
        self._pairs = nearfield_pairs(self._centroids, self._radius)
        self.nnz = len(self._centroids) + len(self._pairs[0])
        self.thin_fraction = thin_fraction(self._normals, self._centroids, self._pairs)

    def _for_mesh(self, centroids, normals, radius):
        if (radius != self._radius or not np.array_equal(centroids, self._centroids)
                or not np.array_equal(normals, self._normals)):
            raise ValueError("nearfield does not match the mesh")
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
            val = (xp.arctan2(trip, den) / two_pi).astype(cdtype)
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
                 fill_factor=ILU_FILL_FACTOR, ordering=ILU_ORDERING, coefficient=None):
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla
        t0 = time.perf_counter()
        N = el.n
        rows, cols = pairs
        vals = pair_entries(k, el, rows, cols, cdtype, integration).astype(np.complex128)
        diag = np.arange(N)
        rows = np.concatenate([diag, rows])
        cols = np.concatenate([diag, cols])
        vals = np.concatenate([np.full(N, 0.5, np.complex128), vals])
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


def lsqr(op, op_h, b, n: int, tol: float, maxiter: int, consistent: bool, xp, *, checkpoint=None):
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

    def colnorm(a):
        return np.asarray(xp.asnumpy(xp.linalg.norm(a, axis=0)) if xp is not np
                          else np.linalg.norm(a, axis=0), np.float64)

    def scale(a, s):  # a / s per column, s = 0 left alone
        return a / xp.asarray(np.where(s > 0, s, 1.0))[None, :]

    state = None if checkpoint is None else checkpoint.restore(b, n, xp)
    if state is None:
        beta = colnorm(b)
        u = scale(b, beta)
        v = op_h(u)
        products = 1
        alpha = colnorm(v)
        v = scale(v, alpha)
        w = v.copy()
        x = xp.zeros((n, k), dtype=np.complex128)
        phibar, rhobar = beta.copy(), alpha.copy()
        norm0 = beta.copy() if consistent else alpha * beta
        res = np.where(norm0 > 0, 1.0, 0.0)
        its = np.zeros(k, np.int64)
        active = norm0 > 0
    else:
        x, u, v, w, alpha, phibar, rhobar, norm0, res, its, active = state
        products = 1 + 2 * int(its.max())
        del state
    for _ in range(products // 2, int(maxiter)):
        act = np.nonzero(active)[0]
        if len(act) == 0:
            break
        if checkpoint is not None and checkpoint.expired():
            checkpoint.pause(_LSQRState(x, u, v, w, alpha, phibar, rhobar, norm0, res, its, active))
        sel = slice(None) if len(act) == k else xp.asarray(act)
        al, ph, rb = alpha[act], phibar[act], rhobar[act]
        ua = op(v[:, sel]) - xp.asarray(al)[None, :] * u[:, sel]
        be = colnorm(ua)
        ua = scale(ua, be)
        va = op_h(ua) - xp.asarray(be)[None, :] * v[:, sel]
        al = colnorm(va)
        va = scale(va, al)
        products += 2
        rho = np.hypot(rb, be)
        rho_s = np.where(rho > 0, rho, 1.0)
        c, s = rb / rho_s, be / rho_s
        theta = s * al
        phi = c * ph
        phibar[act], rhobar[act], alpha[act] = s * ph, -c * al, al
        wa = w[:, sel]
        x[:, sel] += xp.asarray(phi / rho_s)[None, :] * wa
        w[:, sel] = va - xp.asarray(theta / rho_s)[None, :] * wa
        u[:, sel], v[:, sel] = ua, va
        its[act] += 1
        r = s * ph / norm0[act] if consistent else s * ph * al * np.abs(c) / norm0[act]
        res[act] = r
        active[act[r <= tol]] = False
    return x, its, res, products


def gmres(op, b, tol: float, maxiter: int, restart: int, xp, *, inner=None):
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

    def colnorm(a):
        return np.asarray(xp.asnumpy(xp.linalg.norm(a, axis=0)) if xp is not np
                          else np.linalg.norm(a, axis=0), np.float64)

    def host(a):
        return xp.asnumpy(a) if xp is not np else a

    bnorm = colnorm(b)
    x = xp.zeros((n, k), dtype=np.complex128)
    r = b.copy()
    beta = bnorm.copy()
    res = np.where(bnorm > 0, 1.0, 0.0)
    its = np.zeros(k, np.int64)
    products = 0
    active = bnorm > 0
    m = max(1, int(restart))
    while active.any():
        act = np.nonzero(active)[0]
        a = len(act)
        sel = slice(None) if a == k else xp.asarray(act)
        V = xp.empty((m + 1, n, a), dtype=np.complex128)
        V[0] = r[:, sel] / xp.asarray(beta[act])[None, :]
        H = np.zeros((m + 1, m, a), np.complex128)
        cs, sn = np.zeros((m, a)), np.zeros((m, a), np.complex128)
        g = np.zeros((m + 1, a), np.complex128)
        g[0] = beta[act]
        steps = np.zeros(a, np.int64)  # Arnoldi steps each column uses
        alive = np.ones(a, bool)
        budget = np.minimum(m, maxiter - its[act])
        target = tol if inner is None else np.maximum(tol, 1e-4 * res[act])
        for j in range(m):
            if not alive.any():
                break
            w = op(V[j]) if inner is None else inner(V[j])
            products += 1
            for _ in range(2):  # classical Gram-Schmidt, twice
                h = xp.einsum("inc,nc->ic", V[:j + 1].conj(), w)
                w -= xp.einsum("inc,ic->nc", V[:j + 1], h)
                H[:j + 1, j] += host(h)
            hn = colnorm(w)
            if inner is not None and not np.isfinite(hn).all():
                its[act[alive]] += 1
                steps.fill(0)
                break
            H[j + 1, j] = hn
            V[j + 1] = w / xp.asarray(np.where(hn > 0, hn, 1.0))[None, :]
            for i in range(j):  # previous rotations
                t1 = cs[i] * H[i, j] + sn[i] * H[i + 1, j]
                H[i + 1, j] = -np.conj(sn[i]) * H[i, j] + cs[i] * H[i + 1, j]
                H[i, j] = t1
            aa, bb = H[j, j].copy(), H[j + 1, j].copy()
            rho = np.sqrt(np.abs(aa) ** 2 + np.abs(bb) ** 2)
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
            alive &= ~((est <= target) | (steps >= budget) | (hn == 0))
        upd = xp.zeros((n, a), dtype=np.complex128)
        for c in range(a):  # x += V y with R y = g, per column
            jc = int(steps[c])
            if jc:
                try:
                    y = np.linalg.solve(np.triu(H[:jc, :jc, c]), g[:jc, c])
                except np.linalg.LinAlgError:
                    if inner is None:
                        raise
                    continue
                if inner is not None and not np.isfinite(y).all():
                    continue
                upd[:, c] = xp.einsum("in,i->n", V[:jc, :, c], xp.asarray(y))
        del V
        candidate = upd
        candidate += x[:, sel]
        residual = b[:, sel] - op(candidate)
        products += 1
        norms = colnorm(residual)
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
        del candidate, residual, upd
        res[act] = beta[act] / bnorm[act]
        active[act] = (res[act] > tol) & (its[act] < maxiter)
    return x, its, res, products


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
        Memory for the products and the Krylov basis [MB].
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
            if self.corrections:
                y += self.k ** 2 * self.corrections[0][1].apply(x, adjoint)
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
                                       self.restart(b.shape[1]), self.xp, inner=self._inner(False))
            self._record(its, res, prods)
            return P.solve(y)
        y, its, res, prods = lsqr(lambda V: self.A(P.solve(V)), lambda U: P.solve_h(self.AH(U)), b,
                                  self.N, self.tol, self.maxiter, consistent=self.M == self.N,
                                  xp=self.xp)
        self._record(its, res, prods)
        return P.solve(y)

    def adjoint(self, t):
        """Rows W (R, M) for the receiver rows t (R, N), so that t x = W b.

        With ``krylov="lsqr"``, W = t A^+: the minimum-norm solutions of A^H w = t^H, by LSQR on
        P^-H A^H. With ``krylov="gmres"``, W = t (1/2 I + M)^-1, by GMRES on (1/2 I + M)^H P^-H
        with w = P^-H z, and zero columns for the CHIEF rows.
        """
        P = self.P
        if self.krylov == "gmres":
            th = self.xp.asarray(t, dtype=np.complex128).conj().T
            z, its, res, prods = gmres(lambda V: self.AH_sq(P.solve_h(V)), th, self.tol,
                                       self.maxiter, self.restart(th.shape[1]), self.xp,
                                       inner=self._inner(True))
            self._record(its, res, prods)
            W = self.xp.zeros((th.shape[1], self.M), dtype=np.complex128)
            W[:, :self.N] = P.solve_h(z).conj().T
            return W
        rhs = P.solve_h(self.xp.asarray(t, dtype=np.complex128).conj().T)
        w, its, res, prods = lsqr(lambda V: P.solve_h(self.AH(V)), lambda U: self.A(P.solve(U)),
                                  rhs, self.M, self.tol, self.maxiter, consistent=True, xp=self.xp,
                                  checkpoint=_adjoint_checkpoint.get())
        self._record(its, res, prods)
        return w.conj().T
