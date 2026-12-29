"""Array operations and linear solvers for NumPy, SciPy and CuPy."""
from __future__ import annotations

import warnings

import numpy as np
import scipy.linalg as _sp_la
from scipy.linalg import blas as _sp_blas
from scipy.linalg import lapack as _lapack

import functools

try:  # optional GPU backend
    import cupy as _cp
    import cupyx.scipy.linalg as _cpx_la
    # CuPy can be imported; whether a GPU can be used is checked by gpu_available()
    HAS_CUPY = True
except Exception:  # ImportError, or a CUDA runtime that cannot be loaded
    _cp = _cpx_la = None
    HAS_CUPY = False


@functools.lru_cache(maxsize=1)
def gpu_available() -> tuple[bool, str]:
    """Check whether CuPy can run on a GPU of this machine.

    The check runs once, at the first call. Importing CuPy succeeds on machines without a GPU or
    with a mismatched driver and fails only at the first kernel, so a kernel and a cuSOLVER
    routine are run.

    Returns
    -------
    ok : bool
    reason : str
        Why the GPU cannot be used; empty when it can.
    """
    if not HAS_CUPY:
        return False, "CuPy is not installed"
    try:
        if _cp.cuda.runtime.getDeviceCount() < 1:
            return False, "no CUDA device found"
        a = _cp.arange(16, dtype=_cp.complex64).reshape(4, 4) + 4 * _cp.eye(4, dtype=_cp.complex64)
        float(_cp.abs(_cp.linalg.qr(a)[1]).sum())  # a kernel and cuSOLVER, as the solver uses them
        return True, ""
    except Exception as e:  # driver/runtime mismatch, missing libraries, ...
        return False, f"CuPy cannot use the GPU ({type(e).__name__})"


def _few_chief_rows(n, count):
    return n >= 512 and 0 < count <= min(n // 16, 64)


def _chief_matrix(n, count, dtype, assemble, *, separate):
    """Assemble in the storage used by the double precision factorization."""
    rows = n if separate else n + count
    a = np.empty((rows, n), dtype=np.complex128, order="F")
    if np.dtype(dtype) == np.complex64:
        # Pack single precision columns into the first half of the allocation.
        values = np.ndarray(a.shape, dtype=dtype, buffer=a, order="F")
    else:
        values = a
    extra = np.empty((count, n), dtype=dtype) if separate else values[n:]
    assemble(values[:n], extra)
    if values is not a:
        # Expand from the end so unread columns stay intact.
        for stop in range(n, 0, -64):
            block = slice(max(0, stop - 64), stop)
            a[:, block] = values[:, block].copy(order="F")
    return a, extra if separate else None


def _cpu_chief(b, extra, *, overwrite_a=False):
    """Factor [B; D] through B and the smaller system I + U U^H, U B = D.

    Return None if B is nearly singular or the update is too large.
    """
    n = len(b)
    scale = max(np.abs(b[:, i:i+64]).sum(axis=0).max() for i in range(0, n, 64))
    lu, piv, info = _lapack.zgetrf(b, overwrite_a=overwrite_a)
    if info:
        return None
    reciprocal, info = _lapack.zgecon(lu, scale)
    limit = 64 * np.sqrt(np.finfo(float).eps)
    if info or not reciprocal > limit:
        return None
    u = _sp_la.lu_solve((lu, piv), extra.T, trans=1, check_finite=False).T
    # Even a scalar update can lose digits in the final subtraction.
    if not reciprocal > limit * (1 + np.vdot(u, u).real):
        return None
    h = u @ u.conj().T
    h.flat[::len(h) + 1] += 1.
    factor = _sp_la.cho_factor(h, check_finite=False)
    return "chief", lu, piv, u, factor


def _cpu_qr(a):
    """Column-pivoted QR with the Householder vectors and R in one array."""
    geqp3 = _lapack.get_lapack_funcs("geqp3", (a,))
    _, _, _, work, info = geqp3(a, lwork=-1, overwrite_a=True)
    if info:
        raise np.linalg.LinAlgError(f"geqp3 workspace query failed (info = {info})")
    qr, order, tau, _, info = geqp3(a, lwork=int(work[0].real), overwrite_a=True)
    if info:
        raise np.linalg.LinAlgError(f"geqp3 failed (info = {info})")
    diag = np.abs(qr.diagonal())
    if diag.min() <= np.finfo(float).eps * max(a.shape) * diag.max():
        raise np.linalg.LinAlgError("rank deficient least-squares matrix")
    return "qr_pivoted", qr, tau, order - 1


def _cpu_cholesky(gram):
    """Reject the normal equations when rounding can cost half the available digits."""
    # POCON needs the 1-norm before factorization. Only the upper triangle
    # is defined. Accumulate columns and their reflections in small blocks.
    sums = -gram.diagonal().real.copy()
    for first in range(0, len(gram), 64):
        last = min(first + 64, len(gram))
        part = np.abs(gram[:last, first:last])
        part[first:] = np.triu(part[first:])
        sums[first:last] += part.sum(axis=0)
        sums[:last] += part.sum(axis=1)
    scale = sums.max()
    potrf, pocon = _lapack.get_lapack_funcs(("potrf", "pocon"), (gram,))
    factor, info = potrf(gram, clean=False, overwrite_a=True)
    if info:
        return None
    reciprocal, info = pocon(factor, scale)
    if info or not reciprocal > np.sqrt(np.finfo(float).eps):
        return None
    return factor, False


def _check_info(info, routine):
    """Raise LinAlgError if a cuSOLVER routine reported a failure."""
    if int(info.get()[0]) != 0:
        raise np.linalg.LinAlgError(f"cuSOLVER {routine} failed (info = {int(info.get()[0])})")


def _geqrf(a):
    """QR in place of the column-major complex matrix a (m, n), m >= n.

    R is left in the upper triangle and the Householder vectors below it. Returns their factors
    tau (n,).
    """
    from cupy.cuda import device
    from cupy_backends.cuda.libs import cusolver
    m, n = a.shape
    p = "c" if a.dtype == np.complex64 else "z"
    h = device.get_cusolver_handle()
    lwork = getattr(cusolver, p + "geqrf_bufferSize")(h, m, n, a.data.ptr, m)
    work, tau, info = _cp.empty(lwork, a.dtype), _cp.empty(n, a.dtype), _cp.empty(1, np.int32)
    getattr(cusolver, p + "geqrf")(h, m, n, a.data.ptr, m, tau.data.ptr, work.data.ptr, lwork,
                                   info.data.ptr)
    _check_info(info, "geqrf")
    return tau


# reflectors per unmqr call: its workspace is about 2 x rows x reflectors, whatever c is
_Q_BLOCK = 256


def _apply_q(a, tau, c, adjoint):
    """Overwrite c (m, k), column-major, by Q^H c (adjoint) or Q c.

    Q (m x m) is that of the in-place QR a (m, n). Q = H_1 ... H_n is applied in blocks of
    `_Q_BLOCK` reflectors: block [j0, j1) acts on the rows from j0 on and is the QR of the trailing
    submatrix ``a[j0:, j0:j1]``. Q^H c applies the blocks first to last, Q c last to first.
    """
    if isinstance(a, np.ndarray):
        multiply, trans = (_lapack.zunmqr, "C") if np.iscomplexobj(a) else (_lapack.dormqr, "T")
        args = ("L", trans if adjoint else "N", a, tau, c)
        _, work, info = multiply(*args, -1, overwrite_c=True)
        if info:
            raise np.linalg.LinAlgError(f"apply Q workspace query failed (info = {info})")
        out, _, info = multiply(*args, int(work[0].real), overwrite_c=True)
        if info:
            raise np.linalg.LinAlgError(f"apply Q failed (info = {info})")
        if out is not c:
            c[:] = out
        return
    from cupy.cuda import device
    from cupy_backends.cuda.libs import cublas, cusolver
    m, n = a.shape
    k, sz = c.shape[1], a.itemsize
    p = "c" if a.dtype == np.complex64 else "z"
    bufsize, unmqr = getattr(cusolver, p + "unmqr_bufferSize"), getattr(cusolver, p + "unmqr")
    h = device.get_cusolver_handle()
    side, trans = cublas.CUBLAS_SIDE_LEFT, (cublas.CUBLAS_OP_C if adjoint else cublas.CUBLAS_OP_N)
    blocks = [(j0, min(j0 + _Q_BLOCK, n)) for j0 in range(0, n, _Q_BLOCK)]
    ptrs = {j0: (a.data.ptr + (j0 + j0 * m) * sz, tau.data.ptr + j0 * sz, c.data.ptr + j0 * sz)
            for j0, _ in blocks}
    lwork = max(bufsize(h, side, trans, m - j0, k, j1 - j0, ptrs[j0][0], m, ptrs[j0][1],
                        ptrs[j0][2], m)
                for j0, j1 in blocks)
    # one status word per block
    work, info = _cp.empty(lwork, a.dtype), _cp.zeros(len(blocks), np.int32)
    for b, (j0, j1) in enumerate(blocks if adjoint else blocks[::-1]):
        pa, pt, pc = ptrs[j0]
        unmqr(h, side, trans, m - j0, k, j1 - j0, pa, m, pt, pc, m, work.data.ptr, lwork,
              info.data.ptr + 4 * b)
    status = info.get()
    if status.any():
        raise np.linalg.LinAlgError(
            f"cuSOLVER unmqr failed (info = {int(status[np.nonzero(status)[0][0]])})")


def _solve_r(a, c, adjoint):
    """Overwrite c[:n] by R^-1 c[:n], or by R^-H c[:n] (adjoint).

    R is the upper n x n triangle of the in-place QR a (m, n), and c (m, k) is column-major.
    """
    if isinstance(a, np.ndarray):
        trtrs = _lapack.get_lapack_funcs("trtrs", (a,))
        out, info = trtrs(a, c, trans=2 if adjoint else 0, overwrite_b=True)
        if info:
            raise np.linalg.LinAlgError(f"trtrs failed (info = {info})")
        if out is not c:
            c[:] = out
        return
    from cupy.cuda import device
    from cupy_backends.cuda.libs import cublas
    m, n = a.shape
    trsm = cublas.ctrsm if a.dtype == np.complex64 else cublas.ztrsm
    one = np.array(1, dtype=a.dtype)
    trsm(device.get_cublas_handle(), cublas.CUBLAS_SIDE_LEFT, cublas.CUBLAS_FILL_MODE_UPPER,
         cublas.CUBLAS_OP_C if adjoint else cublas.CUBLAS_OP_N, cublas.CUBLAS_DIAG_NON_UNIT,
         n, c.shape[1], one.ctypes.data, a.data.ptr, m, c.data.ptr, m)


REFINEMENT_TOL = 1e-11
REFINEMENT_STEPS = 6


class BackendUnavailable(RuntimeError):
    """The requested computation backend cannot run."""


class Backend:
    """Array module and dense linear algebra of the solver, on the CPU or the GPU.

    Parameters
    ----------
    name : {"auto", "cupy", "numpy"}
        ``"auto"`` uses the GPU if one can be used and the CPU otherwise, ``"cupy"`` the GPU and
        ``"numpy"`` the CPU.

    Attributes
    ----------
    name : str
        ``"cupy"`` or ``"numpy"``.
    gpu : bool
        Whether the arrays live on the GPU.
    xp : module
        ``cupy`` or ``numpy``.
    fallback_reason : str
        With ``"auto"``, why the GPU is not used; empty when it is.

    Raises
    ------
    RuntimeError
        If ``"cupy"`` is requested and the GPU cannot be used.
    """

    def __init__(self, name: str = "auto"):
        self.fallback_reason = ""
        if name == "auto":
            ok, why = gpu_available()
            name = "cupy" if ok else "numpy"
            self.fallback_reason = why
        elif name == "cupy":
            ok, why = gpu_available()
            if not ok:
                raise BackendUnavailable(
                    f"backend 'cupy' requested but {why}. Install a matching CuPy build "
                    "or use --backend numpy.")
        if name not in ("cupy", "numpy"):
            raise ValueError(f"unknown backend {name!r} (use auto, cupy or numpy)")
        self.name = name
        self.gpu = name == "cupy"
        self.xp = _cp if self.gpu else np
        self._la = _cpx_la if self.gpu else _sp_la

    def asarray(self, a, dtype=None):
        """Array of the backend."""
        return self.xp.asarray(a, dtype=dtype)

    def asnumpy(self, a) -> np.ndarray:
        """NumPy array on the host."""
        return _cp.asnumpy(a) if self.gpu else np.asarray(a)

    def free(self):
        """Return cached GPU blocks to the driver. Does nothing on the CPU."""
        if self.gpu:
            _cp.get_default_memory_pool().free_all_blocks()

    def free_memory_gb(self) -> float | None:
        """Free GPU memory in GB (10^9 bytes, the unit of `estimate_cost`). None on the CPU."""
        if not self.gpu:
            return None
        return _cp.cuda.Device().mem_info[0] / 1e9

    def qr(self, a):
        """Reduced QR factorization."""
        return self.xp.linalg.qr(a, mode="reduced")

    def solve_triangular(self, r, b):
        """Solution of the upper triangular system r x = b."""
        return self._la.solve_triangular(r, b, lower=False)

    def matrix(self, m, n, dtype):
        """Allocate the system matrix in the layout used by the factorization."""
        # A tall complex64 matrix on the CPU changes layout when promoted to complex128.
        promote = not self.gpu and m > n and np.dtype(dtype) == np.complex64
        return self.xp.empty((m, n), dtype=dtype, order="C" if promote else "F")

    def _chief_adjoint(self, n, count, assemble, t):
        """Try the minimum-norm receiver rows for a small CHIEF update."""
        xp = self.xp
        b = self.matrix(n, n, t.dtype)
        d = self.matrix(count, n, t.dtype)
        assemble(b, d)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", _sp_la.LinAlgWarning)
                lu = self.lu_factor(b)
            pivots = xp.abs(lu[0].diagonal())
            if not bool(pivots.min() > 64 * np.sqrt(np.finfo(float).eps) * pivots.max()):
                return None
            # U B = D and V B = T share the triangular solves.
            rows = self.lu_adjoint(lu, xp.concatenate((d, t)))
            u, v = rows[:count], rows[count:]
            if not float(xp.linalg.norm(u)) < 64:
                return None
            gram = u @ u.conj().T
            gram.flat[::count + 1] += 1.
            y = xp.linalg.solve(gram, u @ v.conj().T).conj().T
            x = v - y @ u
            # Fixed probes screen for large inverse gains outside the receiver
            # span. They do not bound the condition number.
            probes = np.random.default_rng(0).standard_normal((n, 4))
            rhs = xp.column_stack((x.conj().T, xp.asarray(probes)))
            solution = self.lu_solve(lu, xp.asfortranarray(rhs))
            z = solution[:, :len(t)]
            if not float(xp.abs(solution[:, len(t):]).max()) < 1e4:
                return None
            del lu, rows, u, v
        except (np.linalg.LinAlgError, _sp_la.LinAlgWarning, FloatingPointError):
            return None

        # LU overwrote B. Rebuild it in place to test both W A = T and
        # A Z = W^H for A = [B; D] and W = [X Y].
        assemble(b, d)
        norm = xp.linalg.norm
        target = norm(t, axis=1)
        size = norm(x, axis=1) + norm(y, axis=1)
        equation = norm(x @ b + y @ d - t, axis=1)
        distance = norm(b @ z - x.conj().T, axis=0) + norm(d @ z - y.conj().T, axis=0)
        ok = ((target > 0) & (size > 0) & (size <= 64 * target)
              & (norm(z, axis=0) <= 64 * size)
              & (equation <= 1e-11 * target) & (distance <= 1e-11 * size))
        if not bool(ok.all()):
            return None
        return xp.concatenate((x, y), axis=1)

    def _factor_chief(self, n, count, dtype, assemble, *, rebuild=None):
        """Assemble the boundary and CHIEF rows in the layout needed by the solver."""
        if self.gpu:
            a = self.matrix(n + count, n, dtype)
            assemble(a[:n], a[n:])
            return self.lstsq_factor(a, overwrite_a=True)
        compact = _few_chief_rows(n, count)
        if compact:
            b, extra = _chief_matrix(n, count, dtype, assemble, separate=True)
            fac = _cpu_chief(b, extra, overwrite_a=True)
            del b, extra
            if fac is not None:
                return fac
            # LU overwrote the boundary rows. Rebuild them for pivoted QR.
            if rebuild is not None:
                dtype, assemble = np.complex128, rebuild
        a, _ = _chief_matrix(n, count, dtype, assemble, separate=False)
        if compact:
            return _cpu_qr(a)
        return self.lstsq_factor(a, overwrite_a=True)

    def lstsq_factor(self, a, *, overwrite_a=False):
        """Factor a tall matrix (m >= n) for repeated least-squares solves.

        On the GPU the factorization is a Householder QR (cuSOLVER), in place and without forming
        Q when `a` is a column-major complex matrix from `matrix`; `a` is then overwritten.

        On the CPU, a few extra rows can be incorporated after LU of the
        leading square block. Otherwise, solve the full system by Cholesky
        on the double precision normal equations or by column-pivoted QR.
        On the CPU, overwrite_a permits QR to reuse A.

        Returns
        -------
        fac : tuple
            Factorization for `lstsq_solve` and `lstsq_adjoint`.
        """
        if self.gpu:
            if a.dtype.kind == "c" and a.flags.f_contiguous:
                return ("qr_inplace", a, _geqrf(a))
            q, r = self.xp.linalg.qr(a, mode="reduced")
            return ("qr", q, r)
        cplx = np.iscomplexobj(a)
        # column-major for BLAS
        a64 = np.asfortranarray(a, dtype=np.complex128 if cplx else np.float64)
        m, n = a64.shape
        if cplx and _few_chief_rows(n, m - n):
            factor = _cpu_chief(a64[:n], a64[n:])
            if factor is not None:
                return factor
        # upper triangle of the Gram matrix
        gram = _sp_blas.zherk(1.0, a64, trans=2) if cplx else _sp_blas.dsyrk(1.0, a64, trans=1)
        c = _cpu_cholesky(gram)
        if c is None:
            del gram
            if not overwrite_a and np.shares_memory(a, a64):
                a64 = a64.copy(order="F")
            return _cpu_qr(a64)
        return ("chol", a64, c)

    def lstsq_solve(self, fac, b):
        """Least-squares solution (n, k) of the factored system for right-hand sides b (m, k)."""
        if b.ndim == 1:
            return self.lstsq_solve(fac, b[:, None])[:, 0]
        if fac[0] == "chief":
            _, lu, piv, u, h = fac
            n = len(lu)
            y = _sp_la.cho_solve(h, b[n:] - u @ b[:n], check_finite=False)
            rhs = u.conj().T @ y
            rhs += b[:n]
            x = _sp_la.lu_solve((lu, piv), rhs, check_finite=False)
            return x.astype(np.result_type(b.dtype, np.complex64), copy=False)
        if fac[1].dtype.kind != "c" and np.iscomplexobj(b):  # real system, complex right-hand sides
            return (self.lstsq_solve(fac, b.real)
                    + 1j * self.lstsq_solve(fac, b.imag)).astype(b.dtype, copy=False)
        if fac[0] in ("qr_inplace", "qr_pivoted"):
            _, a, tau = fac[:3]
            c = self.xp.array(b, dtype=a.dtype, order="F", copy=True)
            _apply_q(a, tau, c, adjoint=True)
            _solve_r(a, c, adjoint=False)
            if fac[0] == "qr_pivoted":
                out = np.result_type(b.dtype, np.complex64) if a.dtype.kind == "c" else a.dtype
                x = np.empty((a.shape[1], c.shape[1]), dtype=out)
                x[fac[3]] = c[:a.shape[1]]
                return x
            return c[:a.shape[1]]
        if fac[0] == "qr":
            _, q, r = fac
            return self._la.solve_triangular(r, q.conj().T @ b, lower=False)
        _, a64, c = fac
        out = np.result_type(b.dtype, np.complex64) if a64.dtype.kind == "c" else b.dtype
        if out.kind in "biu":
            out = a64.dtype
        b64 = np.asfortranarray(b, dtype=a64.dtype)
        rhs = (_sp_blas.zgemm(1.0, a64, b64, trans_a=2) if a64.dtype.kind == "c"
               else _sp_blas.dgemm(1.0, a64, b64, trans_a=1))  # A^H b, no copy of A
        return _sp_la.cho_solve(c, rhs, overwrite_b=True,
                                check_finite=False).astype(out, copy=False)

    def lstsq_adjoint(self, fac, t):
        """Rows W = t A^+ (k, m) of the factored system for rows t (k, n).

        Then t x = W b for every right-hand side b, at the cost of k solves in place of one per
        right-hand side. With the QR factors W = (Q [R^-H t^H; 0])^H, and with the Cholesky factor
        of the normal equations W = (A G^-1 t^H)^H, G = A^H A. W keeps the precision of the
        factor, which is double on the CPU.
        """
        if t.ndim == 1:
            return self.lstsq_adjoint(fac, t[None, :])[0]
        if fac[0] == "chief":
            _, lu, piv, u, h = fac
            w = _sp_la.lu_solve((lu, piv), t.T, trans=1, check_finite=False).T
            y = _sp_la.cho_solve(h, u @ w.conj().T, check_finite=False).conj().T
            w -= y @ u
            return np.hstack((w, y))
        if fac[1].dtype.kind != "c" and np.iscomplexobj(t):  # real system, complex rows
            return self.lstsq_adjoint(fac, t.real) + 1j * self.lstsq_adjoint(fac, t.imag)
        if fac[0] in ("qr_inplace", "qr_pivoted"):
            _, a, tau = fac[:3]
            if fac[0] == "qr_pivoted":
                t = t[:, fac[3]]
            y = self.xp.zeros((a.shape[0], t.shape[0]), dtype=a.dtype, order="F")
            y[:a.shape[1]] = t.conj().T
            _solve_r(a, y, adjoint=True)
            _apply_q(a, tau, y, adjoint=False)
            return y.conj().T
        if fac[0] == "qr":
            _, q, r = fac
            return (q @ self._la.solve_triangular(r, t.conj().T, trans=2, lower=False)).conj().T
        _, a64, c = fac
        rhs = np.array(t.T, dtype=a64.dtype, order="F", copy=True)
        np.conjugate(rhs, out=rhs)
        z = _sp_la.cho_solve(c, rhs, overwrite_b=True, check_finite=False)
        w = a64 @ z
        np.conjugate(w, out=w)
        return w.T

    def lu_factor(self, a):
        """LU factorization of a square matrix, which is overwritten."""
        return self._la.lu_factor(a, overwrite_a=True)

    def lu_solve(self, lu_piv, b):
        """Solution of the factored square system for right-hand sides b, which are overwritten."""
        return self._la.lu_solve(lu_piv, b, overwrite_b=True)

    def lu_adjoint(self, lu_piv, t):
        """Rows W = t A^-1 (k, n) for rows t (k, n)."""
        if not self.gpu:
            return self._la.lu_solve(lu_piv, t.T, trans=1).T
        return self._la.lu_solve(lu_piv, t.conj().T, trans=2).conj().T

    def _refine_adjoint(self, a, t, *, products=None):
        """Solve W A = T with single precision factors and double precision residuals.

        For a tall matrix the GPU keeps W^H in the column space of A. With
        products supplied the single precision matrix is overwritten. The
        caller can reassemble it in double precision if refinement fails.
        """
        xp = self.xp
        m, n = a.shape
        tall = m > n
        if tall and not self.gpu:
            raise ValueError("QR refinement requires the GPU backend")
        if products is not None and (not tall or a.dtype != xp.complex64):
            raise ValueError("paired products require a tall single precision matrix")
        steps, ratio = 0, np.nan
        try:
            with warnings.catch_warnings(), np.errstate(over="raise", invalid="raise"):
                warnings.simplefilter("error", _sp_la.LinAlgWarning)
                low = a if products is not None else a.astype(xp.complex64, order="F")
                factors = (self.lstsq_factor if tall else self.lu_factor)(low)
                del low
            scale = xp.linalg.norm(t, axis=1)
            scale = xp.where(scale > 0, scale, 1.)
            if tall:
                work = xp.empty((m, len(t)), dtype=xp.complex64, order="F")
                z = xp.zeros((n, len(t)), dtype=xp.complex128, order="F")
            residual = t
            previous = np.inf
            for steps in range(REFINEMENT_STEPS + 1):
                if tall:
                    # R^H R approximates A^H A. Rebuild W from A Z at each step.
                    work[:n] = residual.conj().T
                    _solve_r(factors[1], work, adjoint=True)
                    _solve_r(factors[1], work, adjoint=False)
                    z += work[:n]
                    if products is None:
                        w = (a @ z).conj().T
                    else:
                        y, h = products(z)
                        w = y.conj().T
                        residual = t - h.conj().T
                        del y, h
                else:
                    update = self.lu_adjoint(factors, residual.astype(xp.complex64))
                    if steps == 0:
                        w = update.astype(xp.complex128)
                    else:
                        w += update
                if products is None:
                    residual = t - w @ a
                ratio = float(xp.max(xp.linalg.norm(residual, axis=1) / scale))
                if not np.isfinite(ratio) or ratio >= previous:
                    break
                if ratio <= REFINEMENT_TOL:
                    return w, steps, ratio
                previous = ratio
        except (np.linalg.LinAlgError, _sp_la.LinAlgWarning, FloatingPointError):
            pass
        return None, steps, ratio

    def __repr__(self):
        return f"Backend({self.name})"
