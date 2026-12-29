"""Half the solid angle when a triangle edge nearly subtends a straight angle."""


def _dot(a, b):
    return (a * b).sum(axis=-1)


def _product(a, b):
    # Split each double into nonoverlapping parts to recover rounding in a*b.
    sa, sb = 134217729. * a, 134217729. * b
    x, y = sa - (sa - a), sb - (sb - b)
    h, k = a - x, b - y
    p = a * b
    return p, (((x * y - p) + x * k) + y * h) + h * k


def _pair(xp, a, da, b, db, length):
    # Compensate both the cross product and the vertex minus target difference.
    j, k = [1, 2, 0], [2, 0, 1]
    p, dp = _product(a[:, j], b[:, k])
    q, dq = _product(a[:, k], b[:, j])
    cross = (p - q) + (dp - dq)
    cross += xp.cross(da, b) + xp.cross(a, db)
    cross /= length[:, None]
    cosine = _dot(a, b) / length
    # For an obtuse angle, compute 1 + cos via sin^2 / (1 - cos).
    scale = xp.where(cosine < 0, 1 - cosine, 1.)
    return cross, xp.where(cosine < 0, _dot(cross, cross) / scale, 1 + cosine)


def _half_angle(xp, vertices, targets):
    v = vertices.astype(xp.float64, copy=False)
    x = targets[:, None, :].astype(xp.float64, copy=False)
    delta = v - x
    part = delta - v
    low = (v - (delta - part)) - (x + part)
    length = xp.sqrt(_dot(delta, delta))
    unit = delta / length[:, :, None]
    # Cyclically permute the vertices, keeping the closest two rays together.
    i = _dot(unit, unit.sum(axis=1, keepdims=True)).argmin(axis=1)
    row = xp.arange(len(i))
    a = delta[row, i]
    da = low[row, i]
    la = length[row, i]

    def pair(j):
        return _pair(xp, a, da, delta[row, j], low[row, j], la * length[row, j])

    s, g = pair((i + 1) % 3)
    t, h = pair((i + 2) % 3)
    numerator = _dot(unit[row, i], xp.cross(s, t))
    denominator = _dot(s, t) + g * h
    return xp.arctan2(numerator + 0., denominator)


def correct(xp, angle, trip, den, la, lb, lc, targets, vertices, columns=None):
    """Recompute the angle only when both arguments of atan2 can lose precision."""
    small = (xp.abs(den) + xp.abs(trip)) < (1.e-4 * la) * (la + lb) * (la + lc)
    small &= (trip != 0) & (la != 0) & (lb != 0) & (lc != 0)
    ids = xp.nonzero(small)
    for first in range(0, len(ids[0]), 4096):
        key = tuple(a[first:first + 4096] for a in ids)
        points = targets[key[0]]
        j = key[-1] if columns is None else columns[key[0]]
        tri = xp.stack([v[j] for v in vertices], axis=1)
        angle[key] = _half_angle(xp, tri, points)
