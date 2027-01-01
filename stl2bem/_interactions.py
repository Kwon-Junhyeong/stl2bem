"""Rectangular rigid CHIEF blocks on the CPU, one geometry per sweep."""
import copy
import numpy as np

from .kernels import _NearCorrection, _fill_rows, _dynamic_numpy


def _sources(el, part):
    e = copy.copy(el)
    for name in ("v0", "v1", "v2", "n2", "normals", "centroids", "areas"):
        setattr(e, name, getattr(el, name)[part])
    e.qp = el.qp[:, part]
    e.n = len(e.areas)
    e._near_self, e._near_extra, e._boundary_geometry = None, [], None
    for name in ("_cpu_geometry", "_cpu_qp_bounds"):
        e.__dict__.pop(name, None)
    return e


class _Rectangle:
    def __init__(self, x, el, n_self, cache_geometry, tile_bytes):
        self.x, self.el = x, el
        self.tile = max(1, tile_bytes // (320 * el.n))
        self.near = _NearCorrection(x, el, n_self)
        self.cache = np.empty((3, len(x), el.n)) if cache_geometry else None
        self.ready = False

    def assemble(self, k):
        x, el = self.x, self.el
        a = np.empty((len(x), el.n), dtype=np.complex128)
        for i in range(0, len(x), self.tile):
            j = min(i + self.tile, len(x))
            cache = None if self.cache is None else self.cache[:, i:j]
            if self.ready:
                angle, radius, coeff = cache
                dynamic, _ = _dynamic_numpy(float(k), radius)
                np.multiply(dynamic, coeff, out=a[i:j])
                a[i:j].real += angle
            else:
                _fill_rows(k, x, el, a, i, j, np.complex128, "analytic", cache, False)
                if cache is not None:
                    angle, radius, coeff = cache
                    angle /= 2 * np.pi
                    coeff /= np.where(radius > 0., radius, 1.)
                    coeff *= el.areas
        self.ready = self.cache is not None
        if k:
            self.near.add(a, k)
        return a


class CrossBlocks:
    """Factor-independent geometry for contiguous [fixed, moving] panel order.

    matrix(k) returns B, C, D from [[A, B], [C, D]]. The lower block rows
    are moving panel equations followed by unweighted interior equations.
    """
    def __init__(self, el, interior, n, budget_mb):
        if (el.bk.gpu or el.real_dtype != np.float64 or el.qw != [1.]
                or not 0 < n < el.n):
            raise ValueError("expected CPU double, one quadrature point and two panel groups")
        x = el.centroids[n:]
        if interior is not None:
            x = np.vstack((x, np.asarray(interior, dtype=np.float64)))
        self.m, self.lower = el.n - n, len(x)
        pairs = len(x) * el.n + n * self.m
        budget = int(budget_mb * 2**20)
        cache = 24 * pairs <= budget // 4
        tile_bytes = budget - (24 * pairs if cache else 0)
        self.fixed = _Rectangle(x, _sources(el, slice(n)), 0, cache, tile_bytes)
        self.moving = _Rectangle(np.vstack((x, el.centroids[:n])),
                                 _sources(el, slice(n, None)), self.m, cache, tile_bytes)

    def matrix(self, k):
        c = self.fixed.assemble(k)
        right = self.moving.assemble(k)
        np.fill_diagonal(right[:self.m], .5)
        return right[self.lower:], c, right[:self.lower]
