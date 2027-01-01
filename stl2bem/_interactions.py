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


def _geometry(n, m, lower, budget, retain):
    """Allocate angle rows first, then radii and normal projections where they fit."""
    lengths = (lower, lower + n)
    widths = (n, m)
    pairs = sum(rows * cols for rows, cols in zip(lengths, widths))
    if 24 * pairs <= budget // 4:
        return (3, lower), (3, lower + n), budget - 24 * pairs
    if not retain:
        return (0, 0), (0, 0), budget
    # Reserve a quarter of the workspace and at least two rows for assembly.
    available = budget - max(budget // 4, 2 * 320 * max(n, m))
    rows = []
    for length, width in zip(lengths, widths):
        count = max(0, min(length, available // (8 * width)))
        rows.append(count)
        available -= 8 * count * width
        budget -= 8 * count * width
    fields = [1, 1]
    for i, width in enumerate(widths):
        extra = 16 * rows[i] * width
        if extra <= available:
            fields[i] = 3
            available -= extra
            budget -= extra
    return (fields[0], rows[0]), (fields[1], rows[1]), budget


class _Rectangle:
    def __init__(self, x, el, n_self, storage, tile_bytes):
        self.x, self.el = x, el
        self.tile = max(1, tile_bytes // (320 * el.n))
        self.near = _NearCorrection(x, el, n_self)
        fields, self.rows = storage
        self.cache = np.empty((fields, self.rows, el.n)) if self.rows else None
        self.ready = False

    def assemble(self, k):
        x, el = self.x, self.el
        a = np.empty((len(x), el.n), dtype=np.complex128)
        for i in range(0, self.rows, self.tile):
            j = min(i + self.tile, self.rows)
            cache = self.cache[:, i:j]
            angle = cache[0]
            if self.ready:
                if len(cache) == 3:
                    radius, coeff = cache[1:]
                else:
                    delta = x[i:j, None, :] - el.qp[0]
                    radius = np.sqrt(np.einsum("ijk,ijk->ij", delta, delta))
                    coeff = np.einsum("ijk,jk->ij", delta, el.normals)
                    del delta
                    coeff /= np.where(radius > 0., radius, 1.)
                    coeff *= el.areas
                dynamic, _ = _dynamic_numpy(float(k), radius)
                np.multiply(dynamic, coeff, out=a[i:j])
                a[i:j].real += angle
            else:
                work = cache if len(cache) == 3 else np.empty((3, j - i, el.n))
                _fill_rows(k, x, el, a, i, j, np.complex128, "analytic", work, False)
                np.divide(work[0], 2 * np.pi, out=angle)
                if len(cache) == 3:
                    radius, coeff = cache[1:]
                    coeff /= np.where(radius > 0., radius, 1.)
                    coeff *= el.areas
        for i in range(self.rows, len(x), self.tile):
            j = min(i + self.tile, len(x))
            _fill_rows(k, x, el, a, i, j, np.complex128, "analytic")
        self.ready = self.cache is not None
        if k:
            self.near.add(a, k)
        return a


class CrossBlocks:
    """Factor-independent geometry for contiguous [fixed, moving] panel order.

    matrix(k) returns B, C, D from [[A, B], [C, D]]. The lower block rows
    are moving panel equations followed by unweighted interior equations.
    """
    def __init__(self, el, interior, n, budget_mb, *, retain_blocks=False):
        if (el.bk.gpu or el.real_dtype != np.float64 or el.qw != [1.]
                or not 0 < n < el.n):
            raise ValueError("expected CPU double, one quadrature point and two panel groups")
        x = el.centroids[n:]
        if interior is not None:
            x = np.vstack((x, np.asarray(interior, dtype=np.float64)))
        self.m, self.lower = el.n - n, len(x)
        budget = int(budget_mb * 2**20)
        keep_left, keep_right, tile_bytes = _geometry(n, self.m, self.lower, budget, retain_blocks)
        self.fixed = _Rectangle(x, _sources(el, slice(n)), 0, keep_left, tile_bytes)
        self.moving = _Rectangle(np.vstack((x, el.centroids[:n])),
                                 _sources(el, slice(n, None)), self.m, keep_right, tile_bytes)

    def matrix(self, k):
        c = self.fixed.assemble(k)
        right = self.moving.assemble(k)
        np.fill_diagonal(right[:self.m], .5)
        return right[self.lower:], c, right[:self.lower]
