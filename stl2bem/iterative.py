"""Matrix-free iterative solver for the CBIE + CHIEF system (solve_table(..., solver="iterative")).

The system matrix A = [1/2 I + M; M_chief] ((N + N_c) x N) is never formed. Products A X and A^H Y with a few columns
(the receiver rows of the solve per receiver, or a block of directions) are computed on the fly from the same
entries as the direct assembly (kernels.double_layer): on the GPU by fused CUDA kernels that evaluate each entry and
accumulate it into the product (cuda_kernels.double_layer_apply_gpu), on the CPU by row tiles of the matrix that are
assembled, multiplied and discarded. Memory is O((N + N_c) k) for k columns instead of O(N^2).

Least squares by LSQR (Paige & Saunders 1982), all columns in lockstep so that every product serves the k columns at
once; a column leaves the products when it has converged. Right preconditioner P: an incomplete LU factorization of
the near-field part of the CBIE block (entries between elements whose centroids are closer than about two mean edges,
the diagonal 1/2 included), assembled on the fly as well.

* Solve per direction: min ||A x - b||, LSQR on A P^-1, x = P^-1 y. With CHIEF rows the system is inconsistent and
  ||A x - b|| stalls at the level of the CHIEF residual, so it stops on the normal-equation residual
  ||(A P^-1)^H r|| / ||(A P^-1)^H b|| <= tol; the square CBIE (no CHIEF points) stops on ||r|| / ||b|| <= tol.
* Solve per receiver: W = t A^+ is the minimum-norm solution of A^H w = t^H (consistent: A has full column rank).
  LSQR started from zero on the equivalent system P^-H A^H w = P^-H t^H returns that minimum-norm solution; it stops
  on ||P^-H (t^H - A^H w)|| / ||P^-H t^H|| <= tol.

The residuals are LSQR's recurrence estimates. With single-precision products the true residual levels off near
1e-6, so tolerances below about 1e-6 need precision="double".
"""
from __future__ import annotations

import contextlib
import functools
import math
import time

import numpy as np

from .kernels import _dynamic_factor, double_layer

NEARFIELD_RADIUS = 2.0           # near-field radius of the preconditioner, in mean element edges
ILU_DROP_TOL = 1e-3              # scipy spilu settings of the preconditioner: factors about as large as S;
ILU_FILL_FACTOR = 1.0            # the minimum-degree ordering of S + S^T (S is structurally symmetric) factorizes
ILU_ORDERING = "MMD_AT_PLUS_A"   # 10-25 times faster than SuperLU's default COLAMD, with the same iterations
THIN_FRACTION = 0.25             # krylov="auto": GMRES when at least this fraction of the elements lies in thin walls
CHIEF_RESIDUAL_MAX = 2e-3        # ... unless its probe solution misses the CHIEF rows by more (a resonance): LSQR
PROBE_MAXITER = 200              # ... or the probe needs more GMRES iterations than this


def thin_fraction(normals, centroids, pairs) -> float:
    """Fraction of the elements in thin walls: elements with a near-field partner (pairs) that faces the other way
    (normals at more than 120 degrees) and lies behind it, across the material."""
    rows, cols = pairs
    if len(rows) == 0:
        return 0.0
    nrm, cen = np.asarray(normals, np.float64), np.asarray(centroids, np.float64)
    opposite = (nrm[rows] * nrm[cols]).sum(1) < -0.5
    behind = ((cen[cols] - cen[rows]) * nrm[rows]).sum(1) < 0
    thin = np.zeros(len(nrm), bool)
    thin[rows[opposite & behind]] = True
    return float(thin.mean())


_PROBE_DIRS = np.array([[1.0, 0.3, 0.2], [-0.4, 1.0, 0.1], [0.2, -0.5, 1.0], [-0.7, -0.6, -0.4]])
_PROBE_WEIGHTS = np.array([1.0, 0.8j, -0.6, 0.5 - 0.5j])


def probe_field(k, centroids, chief, cdtype, xp):
    """A physical right-hand side (M, 1): four plane waves with fixed weights at the element centroids and the CHIEF
    points. A solution of the square CBIE for it should satisfy the CHIEF rows up to the discretization error."""
    from .kernels import plane_waves
    d = xp.asarray(_PROBE_DIRS / np.linalg.norm(_PROBE_DIRS, axis=1, keepdims=True), dtype=centroids.dtype)
    w = xp.asarray(_PROBE_WEIGHTS)
    pts = xp.concatenate([centroids, xp.asarray(chief, dtype=centroids.dtype)])
    return (plane_waves(k, d, pts, np.complex128, xp) @ w)[:, None]


def mean_edge(verts, tris) -> float:
    """Mean edge length of the triangles (every edge of every triangle), as mesh.info["edge_mean_m"]."""
    v = np.asarray(verts, np.float64)[np.asarray(tris)]
    return float(np.linalg.norm(v[:, [1, 2, 0]] - v[:, [0, 1, 2]], axis=2).mean())


# Products -----------------------------------------------------------------------------------------------------------

def double_layer_apply(k: float, targets, el, X, cdtype, integration: str = "analytic", n_self: int = 0,
                       diag: float = 0.0, adjoint: bool = False, budget_mb: float = 256.0, fused: bool = True):
    """Product with the double-layer rows of `targets` (T, 3) without storing them.

    adjoint=False: A X with X (N, m), returns (T, m); adjoint=True: A^H X with X (T, m), returns (N, m), where
    A[t, j] = M[t, j] (kernels.double_layer) except A[t, t] = diag for the first n_self targets, which must then be
    the element centroids in element order (the CBIE rows: zero self term plus the jump 1/2).
    GPU: fused CUDA kernels (fused=False: row tiles as on the CPU). CPU: row tiles of about budget_mb / 2,
    assembled by double_layer, multiplied and discarded. Computed in cdtype."""
    bk, xp = el.bk, el.bk.xp
    x = bk.asarray(targets, dtype=el.real_dtype)
    X = xp.asarray(X, dtype=cdtype)
    if bk.gpu and fused:
        from .cuda_kernels import double_layer_apply_gpu, supported
        if supported(el, X):
            return double_layer_apply_gpu(k, x, el, X, integration, n_self=n_self, diag=diag, adjoint=adjoint)
    T, N = x.shape[0], el.n
    m = X.shape[1]
    out = xp.zeros((N if adjoint else T, m), dtype=cdtype)
    rows = int(max(8, min(T, budget_mb * 2 ** 20 / 2 // max(1, N * np.dtype(cdtype).itemsize))))
    for t0 in range(0, T, rows):
        t1 = min(T, t0 + rows)
        blk = double_layer(k, x[t0:t1], el, cdtype, integration, budget_mb=budget_mb / 2)
        if t0 < n_self:
            idx = xp.arange(t0, min(t1, n_self))
            blk[idx - t0, idx] = diag
        if adjoint:
            out += blk.conj().T @ X[t0:t1]
        else:
            out[t0:t1] = blk @ X
        del blk
    return out


# Near-field preconditioner ------------------------------------------------------------------------------------------

def nearfield_pairs(centroids, radius: float):
    """(rows, cols): every ordered pair of distinct elements whose centroids are closer than radius."""
    from scipy.spatial import cKDTree
    pairs = cKDTree(np.asarray(centroids, np.float64)).query_pairs(radius, output_type="ndarray")
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]]).astype(np.int64)
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]]).astype(np.int64)
    return rows, cols


def pair_entries(k: float, el, rows, cols, cdtype, integration: str = "analytic", chunk: int = 2 ** 18):
    """M[rows, cols] (targets: the element centroids) as a NumPy array: the formula of kernels._fill_rows, evaluated
    only for the given pairs, in chunks (backend arrays)."""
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
    return out


@functools.lru_cache(maxsize=1)
def _blas_controller():
    try:
        from threadpoolctl import ThreadpoolController
        return ThreadpoolController()
    except Exception:                                 # threadpoolctl is optional
        return None


def _one_blas_thread():
    """Context with BLAS limited to one thread (if threadpoolctl is installed). SuperLU calls BLAS on small blocks,
    where more threads only add overhead: on a busy multi-core machine the incomplete factorization took 7 times
    longer with all threads."""
    ctl = _blas_controller()
    return ctl.limit(limits=1, user_api="blas") if ctl is not None else contextlib.nullcontext()


class NearFieldILU:
    """Right preconditioner P ~ the near-field part S of the CBIE block 1/2 I + M: S[i, j] = A[i, j] for the given
    element pairs and the diagonal 1/2; incomplete LU (scipy spilu) in double precision on the CPU.
    solve(V) = P^-1 V, solve_h(V) = P^-H V for backend arrays V (N, m)."""

    def __init__(self, k, el, pairs, cdtype, integration="analytic", drop_tol=ILU_DROP_TOL,
                 fill_factor=ILU_FILL_FACTOR, ordering=ILU_ORDERING):
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla
        t0 = time.perf_counter()
        N = el.n
        rows, cols = pairs
        vals = pair_entries(k, el, rows, cols, cdtype, integration).astype(np.complex128)
        diag = np.arange(N)
        S = sp.csc_matrix((np.concatenate([np.full(N, 0.5, np.complex128), vals]),
                           (np.concatenate([diag, rows]), np.concatenate([diag, cols]))), shape=(N, N))
        self.nnz_per_row = S.nnz / max(N, 1)
        with _one_blas_thread():
            self.ilu = spla.spilu(S, drop_tol=drop_tol, fill_factor=fill_factor, permc_spec=ordering)
        self.fill = (self.ilu.L.nnz + self.ilu.U.nnz) / max(S.nnz, 1)
        self.bk = el.bk
        self.seconds = time.perf_counter() - t0

    def _solve(self, V, trans):
        # in blocks of 8 columns: SuperLU's solve slows down by orders of magnitude for many right-hand sides in
        # some SciPy builds (seen with trans="N" and 60 columns)
        v = np.asarray(self.bk.asnumpy(V), dtype=np.complex128)
        out = np.empty_like(v)
        with _one_blas_thread():
            for c0 in range(0, v.shape[1], 8):
                out[:, c0:c0 + 8] = self.ilu.solve(np.asfortranarray(v[:, c0:c0 + 8]), trans=trans)
        return self.bk.asarray(out)

    def solve(self, V):
        return self._solve(V, "N")

    def solve_h(self, V):
        return self._solve(V, "H")


class Identity:
    nnz_per_row, fill, seconds = 0.0, 0.0, 0.0

    @staticmethod
    def solve(V):
        return V

    solve_h = solve


# LSQR ----------------------------------------------------------------------------------------------------------------

def lsqr(op, op_h, b, n: int, tol: float, maxiter: int, consistent: bool, xp):
    """LSQR for the columns of b (m, k) in lockstep: op(V) = B V for V (n, a), op_h(U) = B^H U for U (m, a), where a is
    the number of columns still iterating (complex128 vectors). Stops a column when its estimated relative
    residual ||b - B x|| / ||b|| (consistent=True) or normal-equation residual ||B^H r|| / ||B^H b|| (consistent=False,
    least squares) is at most tol. Returns x (n, k), iterations (k,), residual estimates (k,), products."""
    k = b.shape[1]
    b = xp.asarray(b, dtype=np.complex128)

    def colnorm(a):
        return np.asarray(xp.asnumpy(xp.linalg.norm(a, axis=0)) if xp is not np else np.linalg.norm(a, axis=0),
                          np.float64)

    def scale(a, s):                                        # a / s per column, s = 0 left alone
        return a / xp.asarray(np.where(s > 0, s, 1.0))[None, :]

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
    res = np.where(norm0 > 0, 1.0, 0.0)                     # b = 0 (or B^H b = 0): x = 0 is the solution
    its = np.zeros(k, np.int64)
    active = norm0 > 0
    for _ in range(int(maxiter)):
        act = np.nonzero(active)[0]
        if len(act) == 0:
            break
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


# GMRES ---------------------------------------------------------------------------------------------------------------

def gmres(op, b, tol: float, maxiter: int, restart: int, xp):
    """Restarted GMRES(restart) for the columns of b (n, k) of a square system in lockstep: op(V) = B V for V (n, a).
    Arnoldi with classical Gram-Schmidt and one reorthogonalization; complex Givens rotations on the host. Within a
    cycle every column keeps iterating until all have converged (its own solution uses only the steps up to its own
    convergence); the true residual is computed at every restart, and converged columns leave the products from the
    next cycle on. Stops a column when ||b - B x|| / ||b|| <= tol or after maxiter iterations.
    Returns x (n, k), iterations (k,), relative residuals (k,), products."""
    n, k = b.shape
    b = xp.asarray(b, dtype=np.complex128)

    def colnorm(a):
        return np.asarray(xp.asnumpy(xp.linalg.norm(a, axis=0)) if xp is not np else np.linalg.norm(a, axis=0),
                          np.float64)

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
        steps = np.zeros(a, np.int64)                   # Arnoldi steps each column uses
        alive = np.ones(a, bool)
        budget = np.minimum(m, maxiter - its[act])
        for j in range(m):
            if not alive.any():
                break
            w = op(V[j])
            products += 1
            for _ in range(2):                          # CGS2
                h = xp.einsum("inc,nc->ic", V[:j + 1].conj(), w)
                w -= xp.einsum("inc,ic->nc", V[:j + 1], h)
                H[:j + 1, j] += host(h)
            hn = colnorm(w)
            H[j + 1, j] = hn
            V[j + 1] = w / xp.asarray(np.where(hn > 0, hn, 1.0))[None, :]
            for i in range(j):                          # previous rotations
                t1 = cs[i] * H[i, j] + sn[i] * H[i + 1, j]
                H[i + 1, j] = -np.conj(sn[i]) * H[i, j] + cs[i] * H[i + 1, j]
                H[i, j] = t1
            aa, bb = H[j, j].copy(), H[j + 1, j].copy()
            rho = np.sqrt(np.abs(aa) ** 2 + np.abs(bb) ** 2)
            rho_s = np.where(rho > 0, rho, 1.0)
            zero = np.abs(aa) == 0
            c_ = np.where(zero, 0.0, np.abs(aa) / rho_s)
            s_ = np.where(zero, 1.0 + 0j, aa / np.where(zero, 1.0, np.abs(aa)) * np.conj(bb) / rho_s)
            cs[j], sn[j] = c_, s_
            H[j, j] = c_ * aa + s_ * bb
            H[j + 1, j] = 0
            g[j + 1] = -np.conj(s_) * g[j]
            g[j] = c_ * g[j]
            steps[alive] = j + 1
            its[act[alive]] += 1
            est = np.abs(g[j + 1]) / bnorm[act]
            alive &= ~((est <= tol) | (steps >= budget) | (hn == 0))
        upd = xp.zeros((n, a), dtype=np.complex128)
        for c in range(a):                              # x += V y with R y = g, per column
            jc = int(steps[c])
            if jc:
                y = np.linalg.solve(np.triu(H[:jc, :jc, c]), g[:jc, c])
                upd[:, c] = xp.einsum("in,i->n", V[:jc, :, c], xp.asarray(y))
        del V
        x[:, sel] += upd
        r[:, sel] = b[:, sel] - op(x[:, sel])           # true residual at the restart
        products += 1
        beta[act] = colnorm(r[:, sel])
        res[act] = beta[act] / bnorm[act]
        active[act] = (res[act] > tol) & (its[act] < maxiter)
    return x, its, res, products


# The system [1/2 I + M; M_chief] at one frequency ---------------------------------------------------------------------

class IterativeSystem:
    """Products with A = [1/2 I + M; M_chief] (M x N) and the preconditioned Krylov solves of solve_table.

    chief: (N_c, 3) backend array of CHIEF points or None. pairs: nearfield_pairs(...) for the preconditioner, None
    for no preconditioner. krylov: "lsqr" (least squares with the CHIEF rows) or "gmres" (the square CBIE rows only;
    the CHIEF rows, if any, are then only evaluated by chief_residual). Statistics of all solves are accumulated in
    `stats`."""

    def __init__(self, k, el, chief, cdtype, integration="analytic", pairs=None, tol=1e-5, maxiter=1000,
                 budget_mb=256.0, krylov="lsqr"):
        if krylov not in ("lsqr", "gmres"):
            raise ValueError(f"unknown krylov {krylov!r} (lsqr or gmres)")
        self.krylov = krylov
        bk, xp = el.bk, el.bk.xp
        self.k, self.el, self.cdt, self.integration, self.budget_mb = k, el, cdtype, integration, budget_mb
        self.xp = xp
        self.N = el.n
        self.targets = el.centroids if chief is None or len(chief) == 0 else xp.concatenate(
            [el.centroids, bk.asarray(chief, dtype=el.real_dtype)])
        self.M = int(self.targets.shape[0])
        self.tol, self.maxiter = float(tol), int(maxiter)
        self.P = NearFieldILU(k, el, pairs, cdtype, integration) if pairs is not None else Identity()
        self.stats = {"iterations": 0, "residual": 0.0, "converged": True, "products": 0,
                      "setup_seconds": self.P.seconds}

    def A(self, X):
        """A X, X (N, m) -> (M, m), complex128."""
        return double_layer_apply(self.k, self.targets, self.el, X, self.cdt, self.integration, n_self=self.N,
                                  diag=0.5, budget_mb=self.budget_mb).astype(np.complex128)

    def AH(self, Y):
        """A^H Y, Y (M, m) -> (N, m), complex128."""
        return double_layer_apply(self.k, self.targets, self.el, Y, self.cdt, self.integration, n_self=self.N,
                                  diag=0.5, adjoint=True, budget_mb=self.budget_mb).astype(np.complex128)

    def A_sq(self, X):
        """(1/2 I + M) X: the square CBIE rows."""
        return double_layer_apply(self.k, self.el.centroids, self.el, X, self.cdt, self.integration, n_self=self.N,
                                  diag=0.5, budget_mb=self.budget_mb).astype(np.complex128)

    def AH_sq(self, Y):
        return double_layer_apply(self.k, self.el.centroids, self.el, Y, self.cdt, self.integration, n_self=self.N,
                                  diag=0.5, adjoint=True, budget_mb=self.budget_mb).astype(np.complex128)

    def restart(self, columns):
        """GMRES restart length: the Krylov basis, 16 (restart + 1) N columns bytes, within budget_mb; 10 to 60."""
        return int(min(60, max(10, self.budget_mb * 2 ** 20 // (16 * self.N * max(columns, 1)) - 1)))

    def chief_residual(self, x, b):
        """max over columns of ||M_chief x - b_chief|| / ||b_chief|| for solutions x (N, m) of right-hand sides b
        (M, m): how far a solution of the square CBIE misses the interior equation (large near the interior
        resonances, where the CBIE alone is not unique). 0 without CHIEF points."""
        if self.M == self.N:
            return 0.0
        xp = self.xp
        b = xp.asarray(b, dtype=np.complex128)[self.N:]
        hx = double_layer_apply(self.k, self.targets[self.N:], self.el, x, self.cdt, self.integration,
                                budget_mb=self.budget_mb).astype(np.complex128)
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
        """Least-squares solution x (N, m) of A x = b for b (M, m): LSQR on A P^-1, x = P^-1 y. With krylov="gmres":
        the solution of the square CBIE rows, GMRES on (1/2 I + M) P^-1."""
        P = self.P
        if self.krylov == "gmres":
            b = self.xp.asarray(b, dtype=np.complex128)[:self.N]
            y, its, res, prods = gmres(lambda V: self.A_sq(P.solve(V)), b, self.tol, self.maxiter,
                                       self.restart(b.shape[1]), self.xp)
            self._record(its, res, prods)
            return P.solve(y)
        y, its, res, prods = lsqr(lambda V: self.A(P.solve(V)), lambda U: P.solve_h(self.AH(U)), b, self.N,
                                  self.tol, self.maxiter, consistent=self.M == self.N, xp=self.xp)
        self._record(its, res, prods)
        return P.solve(y)

    def adjoint(self, t):
        """W = t A^+ (R, M) for rows t (R, N): minimum-norm solutions of A^H w = t^H, LSQR on P^-H A^H. With
        krylov="gmres": W = t (1/2 I + M)^-1, GMRES on (1/2 I + M)^H P^-H with w = P^-H z, and zero columns for the
        CHIEF rows."""
        P = self.P
        if self.krylov == "gmres":
            th = self.xp.asarray(t, dtype=np.complex128).conj().T
            z, its, res, prods = gmres(lambda V: self.AH_sq(P.solve_h(V)), th, self.tol, self.maxiter,
                                       self.restart(th.shape[1]), self.xp)
            self._record(its, res, prods)
            W = self.xp.zeros((th.shape[1], self.M), dtype=np.complex128)
            W[:, :self.N] = P.solve_h(z).conj().T
            return W
        rhs = P.solve_h(self.xp.asarray(t, dtype=np.complex128).conj().T)
        w, its, res, prods = lsqr(lambda V: P.solve_h(self.AH(V)), lambda U: self.A(P.solve(U)), rhs, self.M,
                                  self.tol, self.maxiter, consistent=True, xp=self.xp)
        self._record(its, res, prods)
        return w.conj().T
