"""Boundary operators and CPU solves."""
import numpy as np
import pytest

from stl2bem import chief_points, mesh_from_arrays, project_to_surface, rigid_sphere, solve_table
from stl2bem.analysis import load_table
from stl2bem.backend import Backend
from stl2bem.kernels import Elements, _dynamic_factor, double_layer
from stl2bem.shapes import box, icosphere


BK = Backend("numpy")


def _elements(mesh, dyn_quad=1):
    return Elements(BK, mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                    dyn_quad=dyn_quad, real_dtype=np.float64)


@pytest.mark.parametrize("dtype, tiny", [(np.float32, 1e-21), (np.float64, 1e-160)])
@pytest.mark.parametrize("k", [0., 10.])
def test_dynamic_factor_at_small_radii(dtype, tiny, k):
    cdtype = np.result_type(dtype, np.complex64)
    r = np.array([0., tiny, 1e-10, 0.0099, 0.0101, 0.1], dtype=dtype)
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        factor, safe = _dynamic_factor(np, k, r, cdtype)
    assert factor.dtype == cdtype
    np.testing.assert_array_equal(safe, np.where(r > 0, r, 1))
    limit = -(k ** 2) / (8 * np.pi)
    np.testing.assert_allclose(factor[:3], limit, rtol=2e-7)
    x = k * r[3:].astype(np.float64)
    expected = (1 - np.cos(x) - x * np.sin(x) + 1j * (np.sin(x) - x * np.cos(x)))
    expected /= 4 * np.pi * r[3:].astype(np.float64) ** 2
    # The first omitted series term relative to the leading term is (kr)^5 / 420.
    np.testing.assert_allclose(factor[3:], expected, rtol=3e-5 if dtype == np.float32 else 3e-8)


def test_nearly_coincident_quadrature_point():
    # All three vertices of each bottom triangle have z = 0, regardless of rounding.
    mesh = mesh_from_arrays(*box(0.1, 0.1, 0.1, 1, center=(0., 0., 0.05)))
    el = Elements(BK, mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas)
    points = el.qp[0, el.qp[0, :, 2] == 0].copy()
    assert len(points) == 2
    points[:, 2] = -1e-21
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        matrix = double_layer(10., points, el, np.complex64, threads=1)
    assert np.isfinite(matrix).all()


def test_single_precision_collapsed_wall():
    mesh = mesh_from_arrays(*box(.1, .1, 1e-5, 1, center=(0., 0., 256.)))
    with pytest.raises(ValueError, match="single precision"):
        Elements(BK, mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas)
    el = _elements(mesh)
    m = double_layer(5., mesh.centroids, el, np.complex128, "near", exclude_self=True)
    assert np.isfinite(m).all()


def test_near_blocks_across_frequencies(monkeypatch):
    from stl2bem import kernels

    el = _elements(mesh_from_arrays(*box(.2, .1, .02, 2)))
    interior = np.array([[0., 0., 0.]])
    exterior = np.array([[0., .01, .015], [.01, .01, .015]])
    build = kernels._near_matrix
    calls = []

    def record(x, el, n_self):
        calls.append(len(x))
        return build(x, el, n_self)

    monkeypatch.setattr(kernels, "_near_matrix", record)
    for k in (3., 6., 9.):
        double_layer(k, el.centroids, el, np.complex128, "near", exclude_self=True)
        double_layer(k, interior, el, np.complex128, "near")
        double_layer(k, exterior, el, np.complex128, "near")
    assert calls == [el.n, 1, 2]
    exterior[0, 1] = 0.
    double_layer(9., exterior, el, np.complex128, "near")
    assert calls == [el.n, 1, 2, 2]


@pytest.mark.parametrize("height", [-0.1, 0.1])
def test_near_triangle_against_surface_integral(height):
    from scipy.integrate import dblquad

    v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    el = Elements(BK, v, [[0, 1, 2]], v.mean(0)[None], [[0., 0., 1.]], [.5],
                  dyn_quad=3, real_dtype=np.float64)
    x = np.array([[1 / 3, 1 / 3, height]])
    k = 0.15

    def kernel(t, s):
        r = np.sqrt((t - x[0, 0]) ** 2 + (s - x[0, 1]) ** 2 + height ** 2)
        return -height * (1 + 1j * k * r) * np.exp(-1j * k * r) / (4 * np.pi * r ** 3)

    ref = dblquad(lambda t, s: kernel(t, s).real, 0., 1., 0., lambda s: 1 - s)[0]
    ref += 1j * dblquad(lambda t, s: kernel(t, s).imag, 0., 1., 0., lambda s: 1 - s)[0]
    plain = double_layer(k, x, el, np.complex128)
    corrected = double_layer(k, x, el, np.complex128, "near")
    assert abs(corrected[0, 0] - ref) < 1e-7
    assert abs(corrected[0, 0] - ref) < 0.001 * abs(plain[0, 0] - ref)


def test_near_radius_and_static_limit():
    el = _elements(mesh_from_arrays(*box(.2, .1, .02, 2)))
    x = el.centroids + .001 * el.normals
    for k, points in [(0., x), (5., x + 2)]:
        np.testing.assert_array_equal(double_layer(k, points, el, np.complex128),
                                      double_layer(k, points, el, np.complex128, "near"))
    for k in (1., 3.):
        got = double_layer(k, x, el, np.complex128, "near")
        correction = (got - double_layer(k, x, el, np.complex128)) / k ** 2
        if k == 1.:
            ref = correction
            assert abs(ref).max() > 1e-7
        else:
            np.testing.assert_allclose(correction, ref, atol=1.e-15)


@pytest.mark.parametrize("shape", ["sphere", "box"])
def test_static_identities(shape):
    """k -> 0: (I/2 + M) rows sum to 1 on the surface; M rows sum to 1 inside and 0 outside (Gauss).
    """
    v, t = icosphere(0.1, 2) if shape == "sphere" else box(0.2, 0.1, 0.06, 5)
    m = mesh_from_arrays(v, t)
    el = _elements(m)
    k = 1e-7
    A = double_layer(k, m.centroids, el, np.complex128, "analytic", exclude_self=True)
    assert np.allclose(A.sum(1).real + 0.5, 1.0, atol=1e-9)
    inside = np.array([[0.0, 0.0, 0.0], [0.02, -0.01, 0.01]])
    outside = np.array([[0.5, 0.0, 0.0], [0.0, 0.0, m.verts[:, 2].max() + 1e-6]])
    assert np.allclose(double_layer(k, inside, el, np.complex128, "analytic").sum(1).real, 1.0,
                       atol=1e-9)
    assert np.allclose(double_layer(k, outside, el, np.complex128, "analytic").sum(1).real, 0.0,
                       atol=1e-9)


def test_centroid_rule_matches_original_formula():
    """Centroid quadrature uses G (-jk - 1/r) (R.n) / r A and a zero diagonal.
    """
    v, t = icosphere(0.1, 1)
    m = mesh_from_arrays(v, t)
    k = 2 * np.pi * 1000 / 343
    M = double_layer(k, m.centroids, _elements(m), np.complex128, "centroid", exclude_self=True)
    R = m.centroids[:, None] - m.centroids[None]
    r = np.linalg.norm(R, axis=2)
    np.fill_diagonal(r, 1.0)
    G = np.exp(-1j * k * r) / (4 * np.pi * r)
    ref = G * (-1j * k - 1 / r) * np.einsum("ijk,jk->ij", R, m.normals) / r * m.areas[None]
    np.fill_diagonal(ref, 0)
    assert np.allclose(M, ref, rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize("mode,tol", [("surface", 0.008), ("representation", 0.03)])
def test_rigid_sphere_receivers(tmp_path, mode, tol):
    """Random points of the exact sphere on a 1280-element mesh against the series solution. The
    corrected surface evaluation is second-order accurate (< 0.8 %); the plain representation keeps
    a first-order term (< 3 %).
    """
    a = 0.1
    v, t = icosphere(a, 3)
    m = mesh_from_arrays(v, t)
    rng = np.random.default_rng(0)
    mics = rng.normal(size=(6, 3))
    mics = a * mics / np.linalg.norm(mics, axis=1, keepdims=True)
    doa = np.array([[1.0, 0, 0], [0, 0, 1.0], [0.6, 0.8, 0]])
    freqs = np.array([500.0, 1500.0])
    rec, elem, _ = project_to_surface(mics, m, verbose=False)
    pts = chief_points(m, n=12, seed=0, use_gpu=False, verbose=False)
    fn = tmp_path / "t.h5"
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, freqs, doa, str(fn),
                receivers=rec, receiver_elements=elem if mode == "surface" else None,
                chief_points=pts, backend="numpy", precision="double", verbose=False)
    tab = load_table(fn)
    for fi, f in enumerate(freqs):
        ref = rigid_sphere(2 * np.pi * f / 343, a, mics, doa)
        err = np.abs(tab.p[:, :, fi] - ref).mean() / np.abs(ref).mean()
        assert err < tol, (f, err)


def test_point_sources_rigid_sphere(tmp_path):
    """Near-field (point) sources at 2 and 3 radii from a rigid sphere against the exact series
    solution, surface receivers; the table keeps the source positions and its free field matches the
    solver's normalization.
    """
    from stl2bem import rigid_sphere_point, surface_receivers
    from stl2bem.analysis import free_field
    a = 0.1
    m = mesh_from_arrays(*icosphere(a, 3))
    rng = np.random.default_rng(0)
    mics = rng.normal(size=(6, 3))
    mics = a * mics / np.linalg.norm(mics, axis=1, keepdims=True)
    dirs = np.array([[1.0, 0, 0], [0, 0, 1.0], [0.6, 0.8, 0]])
    sources = np.concatenate([2 * a * dirs, 3 * a * dirs])
    freqs = np.array([200.0, 1500.0])
    rec, elem, _ = surface_receivers(mics, m, verbose=False)
    fn = tmp_path / "ps.h5"
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, freqs, None, str(fn),
                sources=sources, receivers=rec, receiver_elements=elem,
                chief_points=chief_points(m, n=12, seed=0, use_gpu=False, verbose=False),
                backend="numpy", precision="double", verbose=False)
    tab = load_table(fn)
    assert tab.sources is not None and np.allclose(tab.sources, sources)
    for fi, f in enumerate(freqs):
        ref = rigid_sphere_point(2 * np.pi * f / 343, a, mics, sources)
        err = np.abs(tab.p[:, :, fi] - ref).mean() / np.abs(ref).mean()
        assert err < 0.01, (f, err)
    ff = free_field(tab)
    r = np.linalg.norm(tab.positions[:, None] - sources[None], axis=2)
    r0 = np.linalg.norm(sources, axis=1)[None]
    k = 2 * np.pi * freqs[1] / 343
    assert np.allclose(ff.p[:, :, 1], r0 / r * np.exp(-1j * k * (r - r0)), atol=1e-6)


def test_rigid_sphere_series_at_low_ka():
    """The exact series at small ka (sources and receivers far from the sphere make the term count
    large while h_n'(ka) overflows from n ~ 100 on): finite, the point-source series tends to the
    plane-wave series like 1 / r_s, the plane-wave series matches the low-frequency limit on the
    surface and tends to the incident wave far away.
    """
    from stl2bem import rigid_sphere_point
    a = 0.0928
    rng = np.random.default_rng(0)
    d = rng.normal(size=(40, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    pts = np.array([[0.0, a, 0.0], [0.0, -a, 0.0], [0.3, 0.0, 0.0]])
    for ka in (0.005, 0.05, 0.2):
        k = ka / a
        pw = rigid_sphere(k, a, pts, d)
        for rs in (100.0, 1e4):
            p = rigid_sphere_point(k, a, pts, rs * d)
            assert np.isfinite(p).all()
            assert np.abs(p - pw).max() < 2 * 0.3 / rs  # near-field correction ~ r / r_s
        far = np.array([[100.0, 0.0, 0.0], [0.0, -1000.0, 0.0]])
        q = rigid_sphere(k, a, far, d)
        assert np.isfinite(q).all()
        assert np.abs(q - np.exp(1j * k * far @ d.T)).max() < 1e-4
    # low-frequency limit on the surface: p = 1 + (3/2) j ka (d . r_hat) + O(ka^2) (package
    # convention)
    ka = 1e-3
    p = rigid_sphere(ka / a, a, np.array([[a, 0.0, 0.0]]),
                     np.array([[1.0, 0, 0], [0, 1.0, 0], [-1.0, 0, 0]]))
    assert np.allclose(p[0], [1 + 1.5j * ka, 1, 1 - 1.5j * ka], atol=5 * ka ** 2)
    # head-sized sphere, sources at 1.7 m, 200 Hz: as the series written out with few terms
    k = 2 * np.pi * 200 / 343
    src = 1.7 * d
    ears = np.array([[0.0, a, 0.0], [0.0, -a, 0.0]])
    p = rigid_sphere_point(k, a, ears, src)
    from scipy.special import eval_legendre, spherical_jn, spherical_yn
    n = np.arange(30)
    hp = spherical_jn(n, k * a, True) + 1j * spherical_yn(n, k * a, True)
    hs = spherical_jn(n[:, None], k * 1.7) + 1j * spherical_yn(n[:, None], k * 1.7)
    cg = (ears / a) @ d.T
    ref = sum((2 * m + 1) * 1j / (k * a) ** 2 / hp[m] * hs[m] * eval_legendre(m, cg) for m in n)
    ref = np.conj(1j * k / (4 * np.pi) * ref / (np.exp(1j * k * 1.7) / (4 * np.pi * 1.7)))
    assert np.abs(p - ref).max() < 1e-12


def test_far_point_source_is_a_plane_wave(tmp_path):
    """A point source far away gives the plane-wave table (difference falls like size / distance).
    """
    m = mesh_from_arrays(*box(0.2, 0.1, 0.06, 5))
    rec = np.array([[0.15, 0.0, 0.0], [0.0, 0.12, 0.05]])
    d = np.array([[0.6, 0.0, 0.8]])
    common = dict(receivers=rec,
                  chief_points=chief_points(m, n=8, seed=0, use_gpu=False, verbose=False),
                  backend="numpy", precision="double", verbose=False)
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [800.0], d,
                str(tmp_path / "pw.h5"), **common)
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [800.0], None,
                str(tmp_path / "far.h5"), sources=200.0 * d, **common)
    pw, far = load_table(tmp_path / "pw.h5").p, load_table(tmp_path / "far.h5").p
    assert np.abs(far - pw).max() < 2e-3


def test_point_source_inside_the_body_is_rejected(tmp_path):
    m = mesh_from_arrays(*box(0.2, 0.1, 0.06, 4))
    with pytest.raises(ValueError, match="inside the body"):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0], None,
                    str(tmp_path / "x.h5"), sources=[[0.01, 0.0, 0.0]], receivers=[[0.3, 0, 0]],
                    use_chief=False, backend="numpy", verbose=False)


def test_irregular_frequency_chief_and_burton_miller(tmp_path):
    """At the first irregular frequency of a rigid sphere (ka = pi) the CBIE alone fails;
    CBIE + CHIEF and Burton-Miller both stay close to the exact solution, also for point sources.
    """
    from stl2bem import rigid_sphere_point, surface_receivers
    a = 0.1
    m = mesh_from_arrays(*icosphere(a, 3))
    rng = np.random.default_rng(0)
    mics = rng.normal(size=(12, 3))
    mics = a * mics / np.linalg.norm(mics, axis=1, keepdims=True)
    rec, elem, _ = surface_receivers(mics, m, verbose=False)
    f = 343 / (2 * a)  # ka = pi
    k = 2 * np.pi * f / 343
    doa = np.array([[1.0, 0, 0], [0, 0.6, 0.8]])
    ref = rigid_sphere(k, a, mics, doa)
    err = {}
    for name, kw in (("cbie", dict(use_chief=False)), ("chief", {}),
                     ("bm", dict(formulation="burton-miller"))):
        fn = tmp_path / f"{name}.h5"
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [f], doa, str(fn),
                    receivers=rec, receiver_elements=elem, backend="numpy", precision="double",
                    verbose=False, **kw)
        err[name] = np.abs(load_table(fn).p[:, :, 0] - ref).mean() / np.abs(ref).mean()
    assert err["cbie"] > 0.03, err
    assert err["chief"] < 0.01 and err["bm"] < 0.01, err
    src = 0.25 * doa
    fn = tmp_path / "bm_point.h5"
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [f], None, str(fn), sources=src,
                receivers=rec, receiver_elements=elem, backend="numpy", precision="double",
                verbose=False, formulation="burton-miller")
    ref = rigid_sphere_point(k, a, mics, src)
    assert np.abs(load_table(fn).p[:, :, 0] - ref).mean() / np.abs(ref).mean() < 0.01


def test_hypersingular_with_sliver_triangles_single_precision():
    """CAD exports contain slivers; the Burton-Miller operator must stay finite in single precision.
    One edge of a sphere mesh is split 1e-4 of its length from a vertex, which leaves two slivers.
    """
    from stl2bem.kernels import hypersingular
    v, t = icosphere(0.1, 3)
    v, t = np.asarray(v, float), np.asarray(t)
    a, b = t[0, 0], t[0, 1]
    other = [i for i in range(1, len(t)) if a in t[i] and b in t[i]][0]
    p = len(v)
    v = np.vstack([v, v[a] + 1e-4 * (v[b] - v[a])])
    tri = [list(x) for x in t]
    c = [x for x in t[0] if x not in (a, b)][0]
    d = [x for x in t[other] if x not in (a, b)][0]
    tri[0] = [a, p, c]
    tri.append([p, b, c])
    ia, ib = list(t[other]).index(a), list(t[other]).index(b)
    o = list(t[other])
    o[ib] = p  # (.., b, a, ..) -> (.., p, a, ..) keeps the orientation
    tri[other] = o
    o2 = list(t[other])
    o2[ia] = p  # (.., b, p, ..)
    tri.append(o2)
    m = mesh_from_arrays(v, np.array(tri))
    assert m.info["open_edges"] == 0 and m.info["winding_consistent"]
    el = Elements(BK, m.verts, m.tris, m.centroids, m.normals, m.areas, real_dtype=np.float32)
    H = hypersingular(2 * np.pi * 3000 / 343, el, np.complex64)
    assert np.isfinite(H).all()


def test_spherical_grid_direction_order():
    from stl2bem import spherical_doa_grid

    grid, azimuth, elevation = spherical_doa_grid(12, 7)
    np.testing.assert_allclose(azimuth, np.arange(0, 360, 30))
    np.testing.assert_allclose(elevation, np.arange(-90, 91, 30))
    axes = [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]]
    by_angle = grid.reshape(len(azimuth), len(elevation), 3)
    np.testing.assert_allclose(by_angle[::3, 3], axes, atol=1e-7)
    np.testing.assert_allclose(by_angle[:, 0, 2], -1)
    np.testing.assert_allclose(by_angle[:, -1, 2], 1)


def test_field_receivers_far_away(tmp_path):
    """Far from a small sphere the total field tends to the incident field."""
    v, t = icosphere(0.02, 2)
    m = mesh_from_arrays(v, t)
    pts = chief_points(m, n=8, seed=0, use_gpu=False, verbose=False)
    far = np.array([[3.0, 0.0, 0.0], [0.0, -3.0, 1.0]])
    doa = np.array([[0.0, 1.0, 0.0]])
    fn = tmp_path / "f.h5"
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [300.0], doa, str(fn),
                receivers=far, chief_points=pts, backend="numpy", precision="double", verbose=False)
    tab = load_table(fn)
    inc = np.exp(1j * 2 * np.pi * 300 / 343 * (far @ doa.T))
    assert np.abs(tab.p[:, :, 0] - inc).max() < 1e-3


@pytest.mark.parametrize("case", ["surface", "burton-miller", "cbie", "field", "element",
                                  "point sources"])
def test_solve_per_receiver_matches_per_direction(tmp_path, case):
    """The transposed solve (one per receiver, W = t A^+) gives the table of one solve per
    direction, for every receiver mode, both formulations, the CBIE alone and point sources; "auto"
    picks it when there are fewer receivers than directions.
    """
    import h5py
    from stl2bem import spherical_doa_grid, surface_receivers
    m = mesh_from_arrays(*box(0.2, 0.1, 0.05, 4))
    rec, w, _ = surface_receivers(m.verts[[0, 7, 30, 55]] * 1.0, m, verbose=False)
    doa = spherical_doa_grid(12, 5)[0]
    kw = {"surface": dict(receivers=rec, receiver_elements=w),
          "burton-miller": dict(receivers=rec, receiver_elements=w, formulation="burton-miller"),
          "cbie": dict(receivers=rec, receiver_elements=w, use_chief=False),
          "field": dict(receivers=np.array([[0.2, 0.05, 0.0], [0.0, 0.0, 0.15]])),
          "element": dict(panel_indices=np.array([0, 25, 90])),
          "point sources": dict(receivers=rec, receiver_elements=w, sources=doa[:20] * 0.4)}[case]
    d = None if case == "point sources" else doa
    common = dict(backend="numpy", precision="double", verbose=False, **kw)
    if case not in ("cbie", "burton-miller"):
        points = chief_points(m, n=8, min_clearance=.020, use_gpu=False, verbose=False)
        assert len(points) == 8
        common["chief_points"] = points
    p = {}
    for adj in ("auto", False):
        fn = tmp_path / f"{adj}.h5"
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [600.0, 1400.0], d, str(fn),
                    adjoint=adj, **common)
        with h5py.File(fn) as f:
            assert bool(f.attrs["adjoint"]) == (adj == "auto")
            assert bool(f.attrs["use_chief"]) == (case not in ("cbie", "burton-miller"))
        p[adj] = load_table(fn).p
    assert np.abs(p["auto"] - p[False]).max() < 1e-9 * np.abs(p[False]).max()


def test_doa_chunk_must_be_positive(tmp_path):
    m = mesh_from_arrays(*icosphere(0.05, 1))
    for chunk in (0, -1):
        with pytest.raises(ValueError, match="doa_chunk"):
            solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0],
                        np.array([[1.0, 0, 0]]), str(tmp_path / "t.h5"),
                        receivers=np.array([[0.1, 0.0, 0.0]]), use_chief=False, backend="numpy",
                        verbose=False, doa_chunk=chunk)


def test_real_system_with_complex_right_hand_sides():
    """CPU least squares of a real matrix keeps the imaginary part of complex right-hand sides and
    rows.
    """
    rng = np.random.default_rng(2)
    a = rng.standard_normal((30, 20))
    b = rng.standard_normal((30, 3)) + 1j * rng.standard_normal((30, 3))
    t = rng.standard_normal((2, 20)) + 1j * rng.standard_normal((2, 20))
    fac = BK.lstsq_factor(a)
    x = BK.lstsq_solve(fac, b)
    assert np.allclose(x, np.linalg.lstsq(a, b, rcond=None)[0])
    assert np.allclose(BK.lstsq_adjoint(fac, t) @ b, t @ x)
    cfac = BK.lstsq_factor(a.astype(np.complex128))  # complex system, real right-hand side
    assert np.iscomplexobj(BK.lstsq_solve(cfac, b.real))


def test_double_layer_rejects_targets_that_are_not_points():
    m = mesh_from_arrays(*icosphere(0.05, 1))
    with pytest.raises(ValueError, match="targets"):
        double_layer(1.0, np.zeros((4, 2)), _elements(m), np.complex128, "analytic")


def test_refinement_singular_single_precision():
    a = np.array([[1, 1], [1, 1 + 1e-8]], dtype=complex, order="F")
    t = np.eye(2, dtype=complex)
    original = a.copy()
    w, _, _ = BK._refine_adjoint(a, t)
    assert w is None
    np.testing.assert_array_equal(a, original)
    np.testing.assert_allclose(BK.lu_adjoint(BK.lu_factor(a), t) @ original, t, atol=1e-7)


@pytest.mark.parametrize("adjoint, sources", [(True, False), (False, False), (True, True)])
def test_mixed_precision_chief_band(tmp_path, adjoint, sources):
    import h5py
    m = mesh_from_arrays(*icosphere(.125, 1))
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [0, 500, 1280], np.eye(3))
    options = dict(panel_indices=[2, 19], c=320., backend="numpy", adjoint=adjoint,
                   chief_band=True, chief_points=np.array([[.01, .02, .03]]), verbose=False)
    if sources:
        options["sources"] = 2 * np.eye(3)
    path = tmp_path / "mixed.h5"
    ref = tmp_path / "double.h5"
    solve_table(*args, ref, precision="double", **options)
    solve_table(*args, path, precision="mixed", **options)
    with h5py.File(path) as f:
        method = b"refined" if adjoint else b"double"
        assert list(f["direct_method"]) == [method if sources else b"dc", method, b"double"]
        assert np.array_equal(f["chief_weight"][:] > 0, [False, False, True])
        assert f["refinement_steps"][2] == -1
        if adjoint:
            assert 0 <= f["refinement_residual"][1] <= 1e-11
            assert f.attrs["refinement_tol"] == 1e-11
            assert f.attrs["refinement_limit"] == 6
            assert 0 < f["refinement_steps"][1] <= f.attrs["refinement_limit"]
    with h5py.File(ref) as f:
        assert "direct_method" not in f
    np.testing.assert_allclose(load_table(path).p, load_table(ref).p, rtol=1e-6, atol=1e-7)


def test_mixed_precision_retry(tmp_path, monkeypatch):
    import h5py
    m = mesh_from_arrays(*icosphere(.1, 1))
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [600], np.eye(3))
    options = dict(panel_indices=[2, 19], backend="numpy", adjoint=True,
                   use_chief=False, verbose=False)
    path = tmp_path / "mixed.h5"
    ref = tmp_path / "double.h5"
    solve_table(*args, ref, precision="double", **options)
    monkeypatch.setattr(Backend, "_refine_adjoint", lambda self, a, t: (None, 1, np.inf))
    solve_table(*args, path, precision="mixed", **options)
    with h5py.File(path) as f:
        assert f["direct_method"][0] == b"fallback"
        assert f["refinement_steps"][0] == 1
    np.testing.assert_array_equal(load_table(path).p, load_table(ref).p)


@pytest.mark.parametrize("options", [{"solver": "iterative", "krylov": "lsqr"},
                                     {"formulation": "burton-miller"},
                                     {"normalized_admittance": .3}])
def test_mixed_precision_unsupported(tmp_path, options):
    m = mesh_from_arrays(*icosphere(.1, 1))
    path = tmp_path / "mixed.h5"
    with pytest.raises(ValueError, match="precision"):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [700], np.eye(3), path,
                    panel_indices=[2], backend="numpy", precision="mixed", **options)
    assert not path.exists()
