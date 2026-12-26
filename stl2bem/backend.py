"""Array backend: CuPy on an NVIDIA GPU when one can be used, NumPy and SciPy on the CPU otherwise.

The solver is written once against ``Backend.xp`` (the array module) and the linear-algebra methods
of ``Backend``, so the same code runs on the CPU and on the GPU.
"""
from __future__ import annotations

import warnings

import numpy as np
import scipy.linalg as _sp_la
from scipy.linalg import blas as _sp_blas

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


# Householder QR on the GPU without forming Q (cuSOLVER geqrf and unmqr, cuBLAS trsm), for
# column-major complex matrices. Q is applied to the few columns that need it and is not stored,
# which saves one N^2 matrix and the call to orgqr.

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

    # Transfers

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

    # Dense linear algebra

    def qr(self, a):
        """Reduced QR factorization."""
        return self.xp.linalg.qr(a, mode="reduced")

    def solve_triangular(self, r, b):
        """Solution of the upper triangular system r x = b."""
        return self._la.solve_triangular(r, b, lower=False)

    def matrix(self, m, n, dtype):
        """Empty (m, n) system matrix.

        It is column-major on the GPU, where it is factorized in place, and row-major on the CPU,
        where the rows are assembled.
        """
        return self.xp.empty((m, n), dtype=dtype, order="F" if self.gpu else "C")

    def lstsq_factor(self, a):
        """Factor a tall matrix (m >= n) for repeated least-squares solves.

        On the GPU the factorization is a Householder QR (cuSOLVER), in place and without forming
        Q when `a` is a column-major complex matrix from `matrix`; `a` is then overwritten.

        On the CPU the normal equations A^H A x = A^H b are formed in double precision and
        factorized by Cholesky, which is several times faster than dense QR in common LAPACK
        builds. The rounding error of the Gram matrix in complex128, cond(A)^2 * 1e-16, stays far
        below the error already present in a matrix assembled in single precision, for the
        moderate condition numbers of CHIEF-augmented systems. The Gram matrix is a Hermitian
        rank-k update (herk), half the work of a general product.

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
        # upper triangle of the Gram matrix
        gram = _sp_blas.zherk(1.0, a64, trans=2) if cplx else _sp_blas.dsyrk(1.0, a64, trans=1)
        c = _sp_la.cho_factor(gram, lower=False, overwrite_a=True, check_finite=False)
        return ("chol", a64, c)

    def lstsq_solve(self, fac, b):
        """Least-squares solution (n, k) of the factored system for right-hand sides b (m, k)."""
        if fac[0] == "qr_inplace":
            if b.ndim == 1:
                return self.lstsq_solve(fac, b[:, None])[:, 0]
            _, a, tau = fac
            c = _cp.asfortranarray(b, dtype=a.dtype)
            if c is b:
                c = c.copy(order="F")
            _apply_q(a, tau, c, adjoint=True)
            _solve_r(a, c, adjoint=False)
            return c[:a.shape[1]]
        if fac[0] == "qr":
            _, q, r = fac
            return self._la.solve_triangular(r, q.conj().T @ b, lower=False)
        _, a64, c = fac
        if a64.dtype.kind != "c" and np.iscomplexobj(b):  # real system, complex right-hand sides
            return (self.lstsq_solve(fac, b.real)
                    + 1j * self.lstsq_solve(fac, b.imag)).astype(b.dtype, copy=False)
        out = np.result_type(b.dtype, np.complex64) if a64.dtype.kind == "c" else b.dtype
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
        if fac[0] == "qr_inplace":
            _, a, tau = fac
            y = _cp.zeros((a.shape[0], t.shape[0]), dtype=a.dtype, order="F")
            y[:a.shape[1]] = t.conj().T
            _solve_r(a, y, adjoint=True)
            _apply_q(a, tau, y, adjoint=False)
            return y.conj().T
        if fac[0] == "qr":
            _, q, r = fac
            return (q @ self._la.solve_triangular(r, t.conj().T, trans=2, lower=False)).conj().T
        _, a64, c = fac
        if a64.dtype.kind != "c" and np.iscomplexobj(t):  # real system, complex rows
            return self.lstsq_adjoint(fac, t.real) + 1j * self.lstsq_adjoint(fac, t.imag)
        z = _sp_la.cho_solve(c, np.asarray(t, dtype=a64.dtype).conj().T, overwrite_b=True,
                             check_finite=False)
        return (a64 @ z).conj().T

    def lu_factor(self, a):
        """LU factorization of a square matrix, which is overwritten."""
        return self._la.lu_factor(a, overwrite_a=True)

    def lu_solve(self, lu_piv, b):
        """Solution of the factored square system for right-hand sides b, which are overwritten."""
        return self._la.lu_solve(lu_piv, b, overwrite_b=True)

    def lu_adjoint(self, lu_piv, t):
        """Rows W = t A^-1 (k, n) for rows t (k, n), from k solves of A^H W^H = t^H."""
        return self._la.lu_solve(lu_piv, t.conj().T, trans=2).conj().T

    def _refine_adjoint(self, a, t):
        """Solve W A = T with single precision factors and double precision residuals.

        For a tall matrix the GPU keeps W^H in the column space of A. A and T
        remain available for a double precision solve on failure.
        """
        xp = self.xp
        m, n = a.shape
        tall = m > n
        if tall and not self.gpu:
            raise ValueError("QR refinement requires the GPU backend")
        steps, ratio = 0, np.nan
        try:
            with warnings.catch_warnings(), np.errstate(over="raise", invalid="raise"):
                warnings.simplefilter("error", _sp_la.LinAlgWarning)
                factors = (self.lstsq_factor if tall else self.lu_factor)(
                    a.astype(xp.complex64, order="F"))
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
                    w = (a @ z).conj().T
                else:
                    update = self.lu_adjoint(factors, residual.astype(xp.complex64))
                    if steps == 0:
                        w = update.astype(xp.complex128)
                    else:
                        w += update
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
