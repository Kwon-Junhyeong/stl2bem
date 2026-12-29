"""Assemble complex boundary matrices in the frequency order of a CPU direct solve."""

from importlib import import_module
import math
from operator import index
import sys

import numpy as np


def _extension():
    try:
        return import_module("._native_band", __package__)
    except ModuleNotFoundError as exc:
        if exc.name != __package__ + "._native_band":
            raise
        raise RuntimeError(
            "The C++ band extension is missing. Build stl2bem from source with "
            "STL2BEM_BUILD_BAND=1 or use the default CPU solver."
        ) from exc


def _binary64():
    """Check round-to-nearest, ties-to-even and handling of subnormal inputs."""
    one = float(1.)
    ulp = sys.float_info.epsilon
    tiny = sys.float_info.min
    return (sys.float_info.mant_dig == 53 and sys.float_info.radix == 2
            and one + ulp * .5 == one and one + ulp * 1.5 == one + 2 * ulp
            and (tiny * .5) * 2 == tiny)


def _amplification(el, kmax):
    """Bound the per-pair sensitivity to the dynamic phase and series coefficients."""
    if not _binary64() or not math.isfinite(kmax) or kmax < 0.:
        return math.inf
    if el.n == 1 or kmax == 0.:
        return 0.
    k = float(kmax)
    strength = k * k / (4 * math.pi) * el.areas * np.linalg.norm(el.normals, axis=1)
    # Regular part multiplies a phase error by sqrt(1+x^2)/x^2 for x >= 0.1.
    # Add the small-x coefficient bound. The static and near terms are separate.
    cheap = float(np.max(strength)) * (1. + math.hypot(1., 10.) * 10.)
    if not np.isfinite(cheap):
        return math.inf
    if cheap <= 512.:
        return cheap
    from scipy.spatial import cKDTree

    tree = cKDTree(el.centroids)
    targets = np.arange(el.n)
    factors = np.zeros(el.n, dtype=np.float64)
    for point, weight in zip(el.qp, el.qw):
        distances, indices = tree.query(point, k=2, workers=1)
        nearest = np.where(indices[:, 0] == targets, distances[:, 1], distances[:, 0])
        x = np.maximum(.1, k * nearest)
        factors += weight * (1. + np.hypot(1., 1. / x) / x)
    return float(np.max(strength * factors))


def _capacity(n, q, budget_bytes):
    """Return the number of matrices that fit alongside the cached geometry."""
    size = _extension().required(n, q)
    if not size:
        return 0
    return max(0, min(4, (index(budget_bytes) - size) // (16 * n * n)))


def _check_amplification(el, kmax):
    if not _amplification(el, kmax) <= 512.:
        raise ValueError("The geometry or frequency exceeds the precision limit for band "
                         "assembly. Use the default CPU solver.")


class Schedule:
    """Supply one (n, n) matrix per wavenumber, including the diagonal jump of 1/2."""

    def __init__(self, el, axis, budget_bytes, *, threads=1, limit=4):
        n, q = el.n, len(el.qw)
        if (el.bk.gpu or el.real_dtype != np.float64 or q not in (1, 3)
                or any(weight != 1. / q for weight in el.qw)):
            raise ValueError("Band assembly requires double precision CPU quadrature with 1 or 3 "
                             "equally weighted points.")
        budget_bytes, threads, limit = map(index, (budget_bytes, threads, limit))
        if not 1 <= limit <= 4 or not 1 <= threads <= 64:
            raise ValueError("Expected 1 to 4 matrices and 1 to 64 threads.")
        k = np.array(axis, dtype=np.float64, order="C", copy=True)
        if k.ndim != 1 or not len(k) or not np.isfinite(k).all() or np.any(k < 0):
            raise ValueError("Expected a nonempty array of finite nonnegative wavenumbers.")
        self.slots = min(len(k), limit, _capacity(n, q, budget_bytes))
        if not self.slots:
            raise MemoryError("The band budget cannot hold the geometry and one matrix.")
        _check_amplification(el, float(k.max()))
        tri = np.stack((el.v0, el.v1, el.v2), axis=1)
        quad = np.broadcast_to(el.qp, (3, n, 3)).transpose(1, 0, 2)
        data = [np.require(a, dtype=np.float64, requirements=["C", "A"])
                for a in (tri, quad, el.centroids, el.normals, el.areas)]
        self._native = _extension()
        size = self._native.required(n, q)
        self._state = self._native.prepare(n, q, threads, size, *data)
        self._work = np.empty((n, n, self.slots), dtype=np.complex128, order="F")
        self._axis = k
        self._threads = threads
        self._position = self._stop = 0
        self._near = None
        self.used = {1: 0, 2: 0}

    def matrix(self, k, near):
        """Return a read-only view valid until the next group is assembled."""
        i = self._position
        if i >= len(self._axis) or float(k) != self._axis[i]:
            raise ValueError("The wavenumber does not match the next entry in the band.")
        if not isinstance(near, (bool, np.bool_)):
            raise ValueError("The near correction flag must be boolean.")
        if i == self._stop:
            stop = min(i + self.slots, len(self._axis))
            batch = self._work[:, :, :stop - i]
            mode = self._native.fill(self._state, self._axis[i:stop], int(near),
                                     batch, self._threads)
            if not np.isfinite(batch).all():
                raise FloatingPointError("Band assembly produced a nonfinite boundary matrix.")
            self.used[mode] += 1
            self._start, self._stop, self._near = i, stop, near
        if near != self._near:
            raise ValueError("Integration rule changed inside a group of matrices.")
        view = self._work[:, :, i - self._start]
        view.flags.writeable = False
        self._position += 1
        return view
