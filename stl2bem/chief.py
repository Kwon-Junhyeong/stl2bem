"""CHIEF interior points for an arbitrary closed surface (ray casting + farthest-point sampling).

The CBIE of the exterior Neumann problem is not unique at the interior Dirichlet eigenfrequencies of the body
(irregular frequencies). CHIEF (Schenck 1968) adds the interior condition at points inside the body; the augmented
system is solved in the least-squares sense. Points are drawn at random in the bounding box, kept if inside
(majority vote of three rays), preferred far from the surface, and spread by farthest-point sampling.
"""
from __future__ import annotations

import numpy as np

from .backend import gpu_available

try:
    import cupy as cp
except Exception:
    cp = None


# three ray directions away from axes and diagonals (majority vote guards against hits on edges)
_DIRS = np.array([[0.5121, 0.7043, 0.4919],
                  [-0.3131, 0.8090, 0.4988],
                  [0.7071, -0.1961, 0.6797]])
_DIRS /= np.linalg.norm(_DIRS, axis=1, keepdims=True)


def _hit_count(origins, d, v0, e1, e2, xp):
    """Moeller-Trumbore: number of triangles crossed by the ray from each origin along d."""
    pv = xp.cross(xp.broadcast_to(d, e2.shape), e2)
    det = xp.einsum("tk,tk->t", e1, pv)
    ok = xp.abs(det) > 1e-16
    inv = xp.where(ok, 1.0 / xp.where(ok, det, 1.0), 0.0)

    cnt = xp.zeros(len(origins), dtype=xp.int32)
    step = max(1, int(2e6 // max(len(v0), 1)))       # about 150 MB of temporaries per chunk
    for i in range(0, len(origins), step):
        tv = origins[i:i + step, None, :] - v0[None, :, :]
        u = xp.einsum("ptk,tk->pt", tv, pv) * inv
        qv = xp.cross(tv, xp.broadcast_to(e1, tv.shape))
        w = (qv @ d) * inv
        t = xp.einsum("ptk,tk->pt", qv, e2) * inv
        hit = ok[None, :] & (u >= 0) & (w >= 0) & (u + w <= 1) & (t > 1e-9)
        cnt[i:i + step] = hit.sum(axis=1)
    return cnt


def points_inside(pts, verts, tris, use_gpu: bool = True):
    """(P,) bool: inside the closed triangle surface (majority of three rays with an odd hit count)."""
    xp = cp if (use_gpu and gpu_available()[0]) else np
    v = xp.asarray(verts[tris])
    v0, e1, e2 = v[:, 0], v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]
    P = xp.asarray(pts)
    odd = xp.zeros(len(pts), dtype=xp.int32)
    for d in _DIRS:
        odd += _hit_count(P, xp.asarray(d), v0, e1, e2, xp) % 2
    out = odd >= 2
    return cp.asnumpy(out) if xp is not np else out


def _nearest_surface_dist(pts, centroids):
    try:
        from scipy.spatial import cKDTree
        return cKDTree(centroids).query(pts)[0]
    except ImportError:
        out = np.empty(len(pts))
        for i in range(0, len(pts), 256):
            d = np.linalg.norm(pts[i:i + 256, None, :] - centroids[None, :, :], axis=2)
            out[i:i + 256] = d.min(axis=1)
        return out


def _fps(pts, n, rng):
    """Farthest-point sampling of n points."""
    idx = [int(rng.integers(len(pts)))]
    d = np.linalg.norm(pts - pts[idx[0]], axis=1)
    for _ in range(n - 1):
        i = int(np.argmax(d))
        idx.append(i)
        d = np.minimum(d, np.linalg.norm(pts - pts[i], axis=1))
    return pts[idx]


PER_KR2 = 0.25        # CHIEF points per unit of (k x depth of the body)^2, see chief_points(k_max=...)


def chief_points(mesh, n: int = 20, seed: int = 0, oversample: int = 60,
                 clear_frac: float = 0.35, min_clearance: float | None = None, use_gpu: bool = True,
                 verbose: bool = True, k_max: float | None = None, rule: str = "depth"):
    """(m, 3) CHIEF points inside the body (m <= n): farthest-point sampling among candidates far from the surface.

    A CHIEF row is the boundary-integral representation evaluated inside the material. Constant elements make
    that representation inaccurate within about one element of the surface, and inaccurate CHIEF rows pull the
    least-squares solution away from the correct one (seen at the Helmholtz resonance of a thin-walled bottle).
    Points closer than `min_clearance` (default 0.75 x the mean element edge) to the nearest element centroid are
    therefore rejected; this distance stands in for the distance to the surface. Thin-walled
    bodies may have no admissible point; they also do not need any, because the irregular frequencies of a wall
    of thickness t start near c / (2 t), far above the band a mesh resolves. An empty array then means CBIE only.
    n <= 0 returns an empty array.

    Number of points. Each CHIEF row removes at most one direction of the null space of the CBIE, so an interior
    eigenvalue of multiplicity g needs at least g points that see its modes. A sphere of radius a has eigenvalues of
    multiplicity 2l + 1 at the zeros of j_l, and l < ka there, so up to about 2 ka; generic bodies have simple but
    increasingly dense eigenvalues. With `k_max` (the largest wavenumber that will be solved, 2 pi f_max / c) the
    count is raised to max(n, ceil(PER_KR2 x (k_max R)^2)), R = the largest clearance found (the depth of the body;
    the radius for a sphere): the eigenvalues near a given k grow in number like (kR)^2 (Weyl), and 0.25 (kR)^2
    covered the sphere tests with about 1.5 times the count that just worked. The pool reaches down to min(clear_frac x R, half a wavelength pi / k_max) from
    the surface, because modes of high order are confined to within about a wavelength of it (j_l(kr) is small for
    kr < l). Without k_max, or up to k_max R = 8.9, the points are those of the fixed rule. On a sphere, 5 and 10
    points failed at the 7- to 11-fold eigenvalues below ka = 10, 20 points at the 19- to 27-fold ones at
    ka = 14-18 (also from a wider pool), 40 points from the deep pool gave 3.8 % there and 80 points 0.85 %
    (docs/validation.md).

    rule="parts" (optional; the default "depth" is the rule above). The count above follows the depth of the
    deepest part only, so a body with several thick parts (two blocks joined by a bar, a head on a torso) gets the
    points of one part, spread over all of them. "parts" splits the body into thick parts and counts each by its
    volume: every candidate x is moved to the deepest candidate ball (centre y, radius = clearance of y) that
    contains it, and again, until a ball is contained in no deeper one; that ball's centre is the deepest point of
    x's part and its radius the part's depth R_p. Part p gets PER_KR2 (k_max R_p)^2 x V_p / (4/3 pi R_p^3) points
    (V_p its volume, Monte Carlo over the candidates): the rule above for a ball of radius R_p, times the number of
    such balls the part's volume holds. For a ball this is the rule above; for two equal blocks twice what one
    block gets alone, for a head on a torso the sum of what each would get alone. The count is proportional to the
    Weyl number of interior eigenvalues, V k^2 / (2 pi^2) per unit of k, in a window of width proportional to
    1 / R_p. Parts with k_max R_p < pi / 2 have no interior eigenvalue below k_max and get none; at least n points in
    all, shared in the same proportions. Each part's points are placed by farthest-point sampling within the part,
    from the pool deeper than min(clear_frac x R_p, pi / k_max). Without k_max the n points are shared out in the
    same proportions. See docs/method.md."""
    if n <= 0:
        return np.zeros((0, 3))
    if rule not in ("depth", "parts"):
        raise ValueError(f"unknown CHIEF rule {rule!r} (depth or parts)")
    rng = np.random.default_rng(seed)
    lo, hi = mesh.verts.min(0), mesh.verts.max(0)
    if min_clearance is None:
        min_clearance = 0.75 * mesh.info.get("edge_mean_m", 0.0)

    def candidates(count):
        c = rng.uniform(lo, hi, size=(count, 3))
        c = c[points_inside(c, mesh.verts, mesh.tris, use_gpu=use_gpu)]
        return c, (_nearest_surface_dist(c, mesh.centroids) if len(c) else np.zeros(0))

    if rule == "parts":
        return _chief_points_parts(mesh, n, rng, candidates, float(np.prod(hi - lo)), oversample, clear_frac,
                                   min_clearance, verbose, k_max)
    n_draw = max(n * oversample, 200)
    cand, clear = candidates(n_draw)
    if k_max is not None and len(clear):
        n_k = int(np.ceil(PER_KR2 * (float(k_max) * clear.max()) ** 2))
        if n_k > n:                                   # more points: more candidates in proportion
            if n_k * oversample > n_draw:
                extra, extra_clear = candidates(n_k * oversample - n_draw)
                cand, clear = np.vstack([cand, extra]), np.concatenate([clear, extra_clear])
                n_draw = n_k * oversample
            n = n_k
    ok = clear >= min_clearance
    if ok.sum() == 0:
        if verbose:
            print(f"  chief    : no interior point at least {min_clearance * 1000:.1f} mm from the element centroids "
                  f"(thin-walled body; deepest {clear.max() * 1000 if len(clear) else 0:.1f} mm): CBIE only")
        return np.zeros((0, 3))
    cand, clear = cand[ok], clear[ok]
    depth = clear_frac * clear.max()
    if k_max is not None and k_max > 0:               # high-order modes live within a wavelength of the surface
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
    """Local depth and part of every candidate point (rule="parts" of chief_points).

    R[i] = the clearance of the deepest candidate ball (centre cand[j], radius clear[j]) that contains cand[i]
    (cand[i]'s own ball counts, so R >= clear); parent[i] = that j. Following parents ends at a ball contained in no
    deeper one: its index is the part (root) of i. Returns (R, root)."""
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


def _chief_points_parts(mesh, n, rng, candidates, v_box, oversample, clear_frac, min_clearance, verbose, k_max):
    """chief_points(rule="parts"): count from the integral of 1 / R(x), shared out over the parts (see there)."""
    def allocate(cand, clear, n_draw):
        R, root = local_depth(cand, clear)
        Rr = clear[root]                                               # depth of each candidate's part
        w = 1.0 / np.maximum(Rr, 1e-12)
        if k_max is not None:
            w = np.where(float(k_max) * Rr >= np.pi / 2, w, 0.0)     # parts too thin for an eigenvalue below k_max
        parts, inv = np.unique(root, return_inverse=True)
        wsum = np.bincount(inv, weights=w, minlength=len(parts))
        total = 0.0
        if k_max is not None:
            total = PER_KR2 * 3.0 / (4.0 * np.pi) * float(k_max) ** 2 * v_box / n_draw * wsum.sum()
        N = max(n, int(np.ceil(total)))
        if wsum.sum() <= 0:
            return N, parts, inv, np.zeros(len(parts), dtype=np.int64), clear[parts]
        share = N * wsum / wsum.sum()                                  # largest-remainder rounding to N in all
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
    if N * oversample > n_draw:                                        # more points: more candidates, recount once
        extra, extra_clear = candidates(N * oversample - n_draw)
        cand, clear = np.vstack([cand, extra]), np.concatenate([clear, extra_clear])
        n_draw = N * oversample
        N, parts, inv, m, Rp = allocate(cand, clear, n_draw)
    ok = clear >= min_clearance
    if ok.sum() == 0:
        if verbose:
            print(f"  chief    : no interior point at least {min_clearance * 1000:.1f} mm from the element centroids "
                  f"(thin-walled body; deepest {clear.max() * 1000:.1f} mm): CBIE only")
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
              + f"; {int(ok.sum())}/{n_draw} candidates), closest element centroid {cl.min() * 1000:.1f} mm away")
    return pts
