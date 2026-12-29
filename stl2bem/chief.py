"""Select interior CHIEF points by ray casting and farthest-point sampling.

See the boundary integral equations in docs/method.md for the point count.
"""
from __future__ import annotations

import numpy as np

from ._inputs import axis_value, surface_vertices
from .backend import gpu_available

try:
    import cupy as cp
except Exception:
    cp = None


# Ray directions away from axes and diagonals.
_DIRS = np.array([[0.5121, 0.7043, 0.4919],
                  [-0.3131, 0.8090, 0.4988],
                  [0.7071, -0.1961, 0.6797]])
_DIRS /= np.linalg.norm(_DIRS, axis=1, keepdims=True)


def _chief_cutoff(verts, c):
    """Half the first Dirichlet frequency of the axis-aligned bounding box [Hz]."""
    span = np.ptp(np.asarray(verts, dtype=np.float64), axis=0)
    if span.shape != (3,) or not np.isfinite(span).all() or np.any(span <= 0):
        raise ValueError("chief_band requires a finite three-dimensional bounding box")
    return float(c) * 0.25 * np.linalg.norm(1.0 / span)


def _interior_bound(verts, c):
    """Lower bound on the first interior Dirichlet frequency for a closed body."""
    try:
        return 2 * _chief_cutoff(verts, c)
    except ValueError:
        return None


def _interior_notice(bound, freqs, *, rigid_plane=False):
    """Locate samples where the box bound cannot exclude an irregular frequency."""
    if bound is None or not np.isfinite(bound) or bound <= 0:
        return None
    exposed = freqs[freqs >= bound]
    if not len(exposed):
        return None
    advice = ("Check sharp peaks with interior CHIEF points." if rigid_plane else
              "Check sharp peaks with CHIEF points or the Burton-Miller formulation.")
    return (f"No CHIEF points. From {axis_value(exposed.min())} Hz in this sweep, the box bound "
            f"({bound:.6g} Hz) cannot rule out interior resonances. {advice}")


def _chief_weights(freqs, cutoff):
    """Raise the row weight smoothly from zero at cutoff to one at 1.5 cutoff."""
    weights = np.zeros(len(freqs), dtype=np.float64)
    full = freqs >= 1.5 * cutoff
    middle = (freqs > cutoff) & ~full
    weights[full] = 1.
    weights[middle] = np.sin(np.pi * (freqs[middle] - cutoff) / cutoff) ** 2
    return weights


def _hit_count(origins, d, v0, e1, e2, xp):
    """Count ray crossings, returning -1 for a ray that meets an edge or vertex."""
    pv = xp.cross(xp.broadcast_to(d, e2.shape), e2)
    det = xp.einsum("tk,tk->t", e1, pv)
    scale = xp.linalg.norm(e1, axis=1) * xp.linalg.norm(e2, axis=1)
    ok = xp.abs(det) > 16 * np.finfo(np.float64).eps * scale
    inv = xp.where(ok, 1.0 / xp.where(ok, det, 1.0), 0.0)

    cnt = xp.zeros(len(origins), dtype=xp.int32)
    edge_tol = np.sqrt(np.finfo(np.float64).eps)  # dimensionless barycentric distance
    step = max(1, int(2e6 // max(len(v0), 1)))  # origins per chunk: about 150 MB of temporaries
    for i in range(0, len(origins), step):
        tv = origins[i:i + step, None, :] - v0[None, :, :]
        u = xp.einsum("ptk,tk->pt", tv, pv) * inv
        qv = xp.cross(tv, xp.broadcast_to(e1, tv.shape))
        w = (qv @ d) * inv
        t = xp.einsum("ptk,tk->pt", qv, e2) * inv
        del tv, qv
        forward = ok[None, :] & (t > 0)
        margin = xp.minimum(xp.minimum(u, w), 1 - (u + w))
        ambiguous = (forward & (xp.abs(margin) <= edge_tol)).any(axis=1)
        hits = (forward & (margin > 0)).sum(axis=1)
        cnt[i:i + step] = xp.where(ambiguous, -1, hits)
    return cnt


def points_inside(pts, verts, tris, use_gpu: bool = True):
    """Test which points lie inside a closed triangle surface.

    Three rays vote on the parity of the number of crossings. Rays that meet edges or
    vertices abstain. A tie uses the parity of the winding number of the closed shells.
    The test is undefined for points on the surface.

    Parameters
    ----------
    pts : array_like, shape (P, 3)
        Points to test.
    verts : ndarray, shape (V, 3)
        Vertices of the surface, in the units of ``pts``.
    tris : ndarray of int, shape (N, 3)
        Vertex indices of the triangles.
    use_gpu : bool
        Cast the rays on the GPU when one is available.

    Returns
    -------
    inside : ndarray of bool, shape (P,)
    """
    xp = cp if (use_gpu and gpu_available()[0]) else np
    v = xp.asarray(verts[tris], dtype=xp.float64)
    v0, e1, e2 = v[:, 0], v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]
    P = xp.asarray(pts, dtype=xp.float64)
    votes = xp.zeros(len(pts), dtype=xp.int32)
    for d in _DIRS:
        counts = _hit_count(P, xp.asarray(d), v0, e1, e2, xp)
        votes += xp.where(counts < 0, 0, 2 * (counts % 2) - 1)
    if xp is not np:
        votes = cp.asnumpy(votes)
    inside = votes > 0
    tied = np.flatnonzero(votes == 0)
    if tied.size:
        from .panels import solid_angle

        a, b, c = (v if xp is np else cp.asnumpy(v)).transpose(1, 0, 2)
        points = P[tied] if xp is np else cp.asnumpy(P[tied])
        for index, point in zip(tied, points):
            winding = solid_angle(point, a, b, c).sum() / (4 * np.pi)
            inside[index] = round(winding) % 2
    return inside


def _nearest_surface_dist(pts, centroids):
    """Distance from each point to the nearest element centroid."""
    try:
        from scipy.spatial import cKDTree
        return cKDTree(centroids).query(pts)[0]
    except ImportError:
        out = np.empty(len(pts))
        for i in range(0, len(pts), 256):
            d = np.linalg.norm(pts[i:i + 256, None, :] - centroids[None, :, :], axis=2)
            out[i:i + 256] = d.min(axis=1)
        return out


def _clear_candidates(mesh, points, depth, clearance):
    """Distance to a centroid can reject a point but cannot certify clearance."""
    from ._field import _near_surface

    keep = depth >= clearance
    if keep.any() and clearance > 0:
        keep[keep] = ~_near_surface(points[keep], mesh.verts[mesh.tris], 0., clearance)
    return keep


def _fps(pts, n, rng):
    """Farthest-point sampling of n points."""
    idx = [int(rng.integers(len(pts)))]
    d = np.linalg.norm(pts - pts[idx[0]], axis=1)
    for _ in range(n - 1):
        i = int(np.argmax(d))
        idx.append(i)
        d = np.minimum(d, np.linalg.norm(pts - pts[i], axis=1))
    return pts[idx]


# CHIEF points per unit of (k_max x depth of the body)^2, see chief_points(k_max=...)
PER_KR2 = 0.25


def _candidate_boxes(mesh, volume):
    """Separate widely spaced shells without changing the sampling of a single body."""
    if mesh.info.get("shell_count", 2) < 2:
        return None
    from .stl_io import _edge_report
    _, _, labels = _edge_report(mesh.tris)
    if labels is None or labels.max() == 0:
        return None
    lower = np.full((labels.max() + 1, 3), np.inf)
    upper = np.full_like(lower, -np.inf)
    for vertex in mesh.tris.T:
        np.minimum.at(lower, labels, mesh.verts[vertex])
        np.maximum.at(upper, labels, mesh.verts[vertex])
    sizes = np.prod(upper - lower, axis=1)
    if 0 < sizes.sum() < .5 * volume:
        return lower, upper, sizes
    return None


def _sample_boxes(boxes, count, rng):
    """Sample at uniform density, counting an overlap only in its first box."""
    lower, upper, sizes = boxes
    choice = rng.choice(len(sizes), size=count, p=sizes / sizes.sum())
    points = rng.uniform(lower[choice], upper[choice])
    keep = np.ones(count, dtype=bool)
    for i in np.unique(choice):
        if not i:
            continue
        overlap = ((lower[:i] < upper[i]) & (upper[:i] > lower[i])).all(axis=1)
        if overlap.any():
            mask = choice == i
            for j in np.flatnonzero(overlap):
                keep[mask] &= ~((points[mask] >= lower[j]) & (points[mask] <= upper[j])).all(1)
    return points[keep]


def chief_points(mesh, n: int = 20, seed: int = 0, oversample: int = 60,
                 clear_frac: float = 0.35, min_clearance: float | None = None, use_gpu: bool = True,
                 verbose: bool = True, k_max: float | None = None, rule: str = "depth"):
    """Place CHIEF points inside a closed body.

    Candidates closer than `min_clearance` to the mesh surface are rejected. The
    distance to the nearest centroid estimates the depth used to rank the remaining
    candidates. If no candidate meets the clearance, the solver uses the CBIE alone.

    Parameters
    ----------
    mesh : Mesh
        Closed surface, coordinates in metres.
    n : int
        Requested minimum, subject to available candidates. Set to zero to omit CHIEF points.
    seed : int
        Seed of the random candidates.
    oversample : int
        Candidates drawn per point.
    clear_frac : float
        The pool of candidates is those at least ``clear_frac`` times the depth of the body from
        the surface, or half a wavelength ``pi / k_max`` when that is less.
    min_clearance : float, optional
        Minimum distance from the triangle surface [m]. The default is 0.75 times
        the mean edge length.
    use_gpu : bool
        Cast the rays of the inside test on the GPU when one is available.
    verbose : bool
        Print the point count and the distance to the closest element centroid.
    k_max : float, optional
        Largest wavenumber of the sweep, ``2 pi f_max / c`` [rad/m]. The default rule
        requests ``max(n, ceil(PER_KR2 (k_max R)^2))`` points. R is the largest
        distance to the nearest element centroid among the initial interior candidates.
    rule : {"depth", "parts"}
        ``"depth"`` counts the points from the depth of the deepest part of the body. ``"parts"``
        splits the body into its thick parts and counts each part by its own depth and volume, for
        bodies with several thick parts such as a head on a torso.

    Returns
    -------
    points : ndarray, shape (m, 3)
        Interior points [m]. Empty when no candidate is admissible. With ``rule="parts"`` there
        can be fewer than ``n`` points when a part has too few admissible candidates.

    Notes
    -----
    The reasons for the clearance, the count and the parts rule are given in docs/method.md,
    "Boundary integral equations", and the tests of both rules in docs/validation.md, "CHIEF
    points".
    """
    if n <= 0:
        return np.zeros((0, 3))
    if rule not in ("depth", "parts"):
        raise ValueError(f"unknown CHIEF rule {rule!r} (depth or parts)")
    rng = np.random.default_rng(seed)
    used = surface_vertices(mesh.verts, mesh.tris)
    lo, hi = used.min(0), used.max(0)
    if min_clearance is None:
        min_clearance = 0.75 * mesh.info.get("edge_mean_m", 0.0)

    value = np.asarray(min_clearance)
    if value.ndim or value.dtype.kind not in "iuf" or not np.isfinite(value) or value < 0:
        raise ValueError("min_clearance must be a finite nonnegative distance")
    min_clearance = float(value)
    volume = float(np.prod(hi - lo))
    boxes = _candidate_boxes(mesh, volume)
    if boxes is not None:
        volume = float(boxes[2].sum())

    def candidates(count):
        c = (rng.uniform(lo, hi, size=(count, 3)) if boxes is None
             else _sample_boxes(boxes, count, rng))
        c = c[points_inside(c, mesh.verts, mesh.tris, use_gpu=use_gpu)]
        return c, (_nearest_surface_dist(c, mesh.centroids) if len(c) else np.zeros(0))

    if rule == "parts":
        return _chief_points_parts(mesh, n, rng, candidates, volume, oversample,
                                   clear_frac, min_clearance, verbose, k_max)
    n_draw = max(n * oversample, 200)
    cand, clear = candidates(n_draw)
    if k_max is not None and len(clear):
        n_k = int(np.ceil(PER_KR2 * (float(k_max) * clear.max()) ** 2))
        if n_k > n:  # more points: more candidates in proportion
            if n_k * oversample > n_draw:
                extra, extra_clear = candidates(n_k * oversample - n_draw)
                cand, clear = np.vstack([cand, extra]), np.concatenate([clear, extra_clear])
                n_draw = n_k * oversample
            n = n_k
    ok = _clear_candidates(mesh, cand, clear, min_clearance)
    if ok.sum() == 0:
        if verbose:
            print(f"  chief    : no candidate at least {min_clearance * 1000:.1f} mm "
                  "from the surface, CBIE only")
        return np.zeros((0, 3))
    cand, clear = cand[ok], clear[ok]
    depth = clear_frac * clear.max()
    if k_max is not None and k_max > 0:
        # modes of high order are confined to within about a wavelength of the surface
        depth = min(depth, np.pi / float(k_max))
    keep = clear >= depth
    pool = cand[keep] if keep.sum() >= n else cand[np.argsort(-clear)[:max(n, 10)]]
    pts = _fps(pool, min(n, len(pool)), rng)
    if verbose:
        cl = _nearest_surface_dist(pts, mesh.centroids)
        print(f"  chief    : {len(pts)} points ({len(cand)}/{n_draw} candidates deep enough), "
              f"closest element centroid {cl.min() * 1000:.1f} mm away")
    return pts


def local_depth(cand, clear, chunk: int = 256):
    """Depth and thick part of every candidate point, for ``chief_points(rule="parts")``.

    Each candidate is assigned to the deepest candidate ball (centre ``cand[j]``, radius
    ``clear[j]``) that contains it; its own ball counts. Following these assignments ends at a ball
    contained in no deeper one, the root of the candidate's part.

    Parameters
    ----------
    cand : ndarray, shape (P, 3)
        Candidate points inside the body.
    clear : ndarray, shape (P,)
        Their distances to the surface.
    chunk : int
        Candidates processed at once.

    Returns
    -------
    R : ndarray, shape (P,)
        Radius of the deepest ball that contains each candidate (``R >= clear``).
    root : ndarray of int, shape (P,)
        Index of the candidate at the centre of each candidate's part.
    """
    P = len(cand)
    R = np.empty(P)
    parent = np.empty(P, dtype=np.int64)
    for i in range(0, P, chunk):
        d = np.linalg.norm(cand[i:i + chunk, None, :] - cand[None, :, :], axis=2)
        cov = np.where(d <= clear[None, :], clear[None, :], -1.0)
        parent[i:i + chunk] = np.argmax(cov, axis=1)
        R[i:i + chunk] = cov[np.arange(len(d)), parent[i:i + chunk]]
    root = parent.copy()
    while True:
        nxt = parent[root]
        if np.array_equal(nxt, root):
            return R, root
        root = nxt


def _chief_points_parts(mesh, n, rng, candidates, v_box, oversample, clear_frac, min_clearance,
                        verbose, k_max):
    """Points of ``chief_points(rule="parts")``.

    The count follows the integral of 1 / R(x) over the body, R(x) being the depth of the part
    that holds x, and is shared among the parts in proportion to their terms.
    """
    def allocate(cand, clear, n_draw):
        R, root = local_depth(cand, clear)
        Rr = clear[root]  # depth of each candidate's part
        w = 1.0 / np.maximum(Rr, 1e-12)
        if k_max is not None:
            # parts too thin for an eigenvalue below k_max get no points
            w = np.where(float(k_max) * Rr >= np.pi / 2, w, 0.0)
        parts, inv = np.unique(root, return_inverse=True)
        wsum = np.bincount(inv, weights=w, minlength=len(parts))
        total = 0.0
        if k_max is not None:
            total = PER_KR2 * 3.0 / (4.0 * np.pi) * float(k_max) ** 2 * v_box / n_draw * wsum.sum()
        N = max(n, int(np.ceil(total)))
        if wsum.sum() <= 0:
            return N, parts, inv, np.zeros(len(parts), dtype=np.int64), clear[parts]
        share = N * wsum / wsum.sum()  # largest-remainder rounding to N points in all
        m = np.floor(share).astype(np.int64)
        m[np.argsort(-(share - m))[:N - m.sum()]] += 1
        return N, parts, inv, m, clear[parts]

    n_draw = max(n * oversample, 200)
    cand, clear = candidates(n_draw)
    if len(cand) == 0:
        if verbose:
            print("  chief    : no interior candidate found: CBIE only")
        return np.zeros((0, 3))
    N, parts, inv, m, Rp = allocate(cand, clear, n_draw)
    if N * oversample > n_draw:  # more points: more candidates, and one recount
        extra, extra_clear = candidates(N * oversample - n_draw)
        cand, clear = np.vstack([cand, extra]), np.concatenate([clear, extra_clear])
        n_draw = N * oversample
        N, parts, inv, m, Rp = allocate(cand, clear, n_draw)
    ok = _clear_candidates(mesh, cand, clear, min_clearance)
    if ok.sum() == 0:
        if verbose:
            print(f"  chief    : no candidate at least {min_clearance * 1000:.1f} mm "
                  "from the surface, CBIE only")
        return np.zeros((0, 3))
    out = []
    for p in np.nonzero(m > 0)[0]:
        sel = ok & (inv == p)
        if not sel.any():
            continue
        c, cl = cand[sel], clear[sel]
        depth = clear_frac * Rp[p]
        if k_max is not None and k_max > 0:
            depth = min(depth, np.pi / float(k_max))
        keep = cl >= depth
        pool = c[keep] if keep.sum() >= m[p] else c[np.argsort(-cl)[:max(int(m[p]), 10)]]
        out.append(_fps(pool, min(int(m[p]), len(pool)), rng))
    pts = np.vstack(out) if out else np.zeros((0, 3))
    if verbose and len(pts):
        cl = _nearest_surface_dist(pts, mesh.centroids)
        big = np.argsort(-m)[:4]
        print(f"  chief    : {len(pts)} points (rule parts: {int((m > 0).sum())} parts, largest "
              + ", ".join(f"{int(m[p])} at depth {Rp[p] * 1000:.0f} mm" for p in big if m[p] > 0)
              + f"; {int(ok.sum())}/{n_draw} candidates), closest element centroid "
                f"{cl.min() * 1000:.1f} mm away")
    elif verbose:
        print("  chief    : " + ("no admissible interior point in the parts that need points"
                                 if m.any() else "every part is too thin for an interior "
                                                 "resonance below the highest frequency")
              + ": CBIE only")
    return pts
