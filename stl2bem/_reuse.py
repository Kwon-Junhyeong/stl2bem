"""Compute receiver rows for matrices with a common square leading block."""

import numpy as np
from scipy import linalg as la


class UnsafeUpdate(np.linalg.LinAlgError):
    """The complete least-squares system must be factored independently."""


def _block(value, name):
    a = np.asarray(value)
    if a.ndim != 2 or a.dtype.kind not in "iufc":
        raise ValueError(f"{name} must be a numeric matrix")
    return np.asarray_chkfinite(a, dtype=np.complex128)


def _check_factor(lu, scale, name):
    # An upper triangular R is its own packed LU with unit lower factor.
    reciprocal, info = la.lapack.zgecon(lu, scale)
    if info or not reciprocal > 64 * np.sqrt(np.finfo(float).eps):
        raise UnsafeUpdate(f"Poorly conditioned {name}")


def _norm1(a):
    return la.lapack.zlange("1", a) if a.size else 0.


class SharedLU:
    """Factor the fixed block F of A = [[F, B], [C, D]] once per frequency.

    Parameters
    ----------
    F : array_like, shape (f, f)
        Boundary interactions between fixed panels. Keep unchanged for residual checks.

    Raises
    ------
    UnsafeUpdate
        If F cannot be used safely for elimination.
    """

    def __init__(self, F):
        f = _block(F, "F")
        if not len(f) or f.shape[0] != f.shape[1]:
            raise ValueError("F must be nonempty and square")
        self._fixed = np.asfortranarray(f)
        lu, piv, info = la.lapack.zgetrf(self._fixed)
        if info:
            raise UnsafeUpdate("Singular fixed block")
        self._scale = _norm1(self._fixed)
        _check_factor(lu, self._scale, "fixed block")
        self._factor = lu, piv

    def arrays(self):
        """Return the original and packed matrices in column order, then zero-based pivots."""
        lu, piv = self._factor
        return self._fixed.T, lu.T, np.asarray(piv, dtype=np.int32)

    @classmethod
    def from_factors(cls, f, lu, piv):
        """Restore a verified record and repeat the fixed block safety checks."""
        if not np.isfinite(f).all() or not np.isfinite(lu).all():
            raise UnsafeUpdate("Nonfinite fixed block")
        if np.any(piv < np.arange(len(f))) or np.any(piv >= len(f)):
            raise UnsafeUpdate("Invalid LU pivots")
        shared = cls.__new__(cls)
        shared._fixed = f
        shared._scale = _norm1(f)
        _check_factor(lu, shared._scale, "fixed block")
        shared._factor = lu, piv
        return shared

    def adjoint(self, B, C, D, T):
        """Return W = T A^+ for one design, with weighted CHIEF rows last.

        Parameters
        ----------
        B : array_like, shape (f, m)
            Changing panels evaluated at fixed targets.
        C : array_like, shape (m + q, f)
            Fixed panels evaluated at changing targets and q interior points.
        D : array_like, shape (m + q, m)
            Changing panels at those same targets.
        T : array_like, shape (r, f + m)
            Receiver rows, fixed panels first.

        Returns
        -------
        W : ndarray, shape (r, f + m + q)
            Minimum-norm rows to apply to the incident fields with matching weights.

        Raises
        ------
        ValueError
            If blocks have incompatible shapes or nonfinite entries.
        UnsafeUpdate
            If the update requires an independent factorization of the complete system.
        """
        b, c, d, t = (_block(x, name) for x, name in zip((B, C, D, T), "BCDT"))
        f, m, h = len(self._fixed), b.shape[1], len(c)
        if (len(b) != f or c.shape[1] != f or h < m or d.shape != (h, m)
                or t.shape[1] != f + m or not len(t)):
            raise ValueError("Incompatible block dimensions")
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                return self._rows(b, c, d, t)
        except UnsafeUpdate:
            raise
        except (np.linalg.LinAlgError, FloatingPointError) as exc:
            raise UnsafeUpdate("Failed block elimination") from exc

    def _rows(self, b, c, d, t):
        f, m = b.shape
        rhs = np.vstack((c, t[:, :f]))
        rows = la.lu_solve(self._factor, rhs.T, trans=1, check_finite=False).T
        q, p = rows[:len(c)], rows[len(c):]
        if not np.linalg.norm(q) <= 64:
            raise UnsafeUpdate("Large elimination multiplier")
        if m:
            s = d - q @ b
            u, r, perm = la.qr(s, mode="full", pivoting=True)
            r = r[:m]
            scale = max(self._scale, _norm1(b) + _norm1(d), _norm1(c), _norm1(r))
            _check_factor(r, scale, "reduced block")
            k = (t[:, f:] - p @ b)[:, perm]
            y = la.solve_triangular(r, k.T, trans=1).T @ u[:, :m].conj().T
            null = u[:, m:]
        else:
            y = np.zeros((len(t), len(c)), dtype=t.dtype)
            null = np.eye(len(c), dtype=t.dtype)
        x = p - y @ q
        if len(c) > m:
            # [X - Z H, Y + Z N^H] preserves W A = T for every Z.
            nh = null.conj().T
            h = nh @ q
            gram = h @ h.conj().T
            gram.flat[::len(h) + 1] += 1
            z = la.cho_solve(la.cho_factor(gram), h @ x.conj().T).conj().T
            x -= z @ h
            y += z @ nh

        # Recover columns V such that A V = W^H, independently of the Gram solve.
        xh, yh = x.conj().T, y.conj().T
        vm = np.empty((m, len(t)), dtype=t.dtype)
        if m:
            vm[perm] = la.solve_triangular(r, u[:, :m].conj().T @ (yh - q @ xh))
        vf = la.lu_solve(self._factor, xh - b @ vm)
        norm = np.linalg.norm
        target = norm(t, axis=1)
        size = np.hypot(norm(x, axis=1), norm(y, axis=1))
        gain = np.hypot(norm(vf, axis=0), norm(vm, axis=0))
        eq = np.hypot(norm(x @ self._fixed + y @ c - t[:, :f], axis=1),
                      norm(x @ b + y @ d - t[:, f:], axis=1))
        dist = np.hypot(norm(self._fixed @ vf + b @ vm - xh, axis=0),
                        norm(c @ vf + d @ vm - yh, axis=0))
        if not np.all((size <= 64 * target) & (gain <= 64 * size)
                      & (eq <= 1e-11 * target) & (dist <= 1e-11 * size)):
            raise UnsafeUpdate("Receiver gain or residual too large")
        return np.hstack((x, y))
