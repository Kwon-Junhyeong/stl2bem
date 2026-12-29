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


@pytest.mark.parametrize("name", ["centroids", "normals", "areas"])
@pytest.mark.parametrize("length", [1, -1])
def test_element_count_mismatch(tmp_path, name, length):
    m = mesh_from_arrays(*icosphere(.1, 1))
    arrays = {key: getattr(m, key) for key in ("verts", "tris", "centroids", "normals", "areas")}
    arrays[name] = arrays[name][:length]
    path = tmp_path / "table.h5"
    with pytest.raises(ValueError, match=name):
        Elements(BK, **arrays)
    with pytest.raises(ValueError, match=name):
        solve_table(**arrays, freqs=[100], doa_grid=[[1, 0, 0]], panel_indices=[79],
                    out_h5_path=path, backend="numpy")
    assert not path.exists()


def test_centroid_table_without_triangles(tmp_path):
    from stl2bem import compute_p_total_panel_major

    m = mesh_from_arrays(*icosphere(.1, 1))
    args = ([500], [[1, 0, 0]], m.centroids, m.normals, m.areas, [0, 14])
    opts = dict(verbose=False, backend="numpy")
    a, b = tmp_path / "centroids.h5", tmp_path / "mesh.h5"
    with pytest.raises(ValueError, match="CHIEF requires"):
        compute_p_total_panel_major(*args, a, **opts, chief_points=[[0., 0., 0.]])
    compute_p_total_panel_major(*args, a, **opts)
    compute_p_total_panel_major(*args, b, **opts, verts=m.verts, tris=m.tris,
                                integration="centroid", use_chief=False)
    np.testing.assert_array_equal(load_table(a).p, load_table(b).p)


def test_coplanar_slivers():
    from stl2bem import cpu_kernels
    from stl2bem.iterative import pair_entries

    verts, tris = box(.015625, .125, .015625, (1, 1, 2), center=(-.0234375, 0., 0.))
    verts[verts[:, 2] == 0, 2] = verts[:, 2].min() + 5e-11
    el = _elements(mesh_from_arrays(verts, tris))
    rows, cols = np.array([4, 5]), np.array([5, 4])
    for k in (0., 10.):
        matrix = double_layer(k, el.centroids, el, np.complex128, exclude_self=True, fused=False)
        np.testing.assert_array_equal(matrix[rows, cols], 0.)
        np.testing.assert_array_equal(pair_entries(k, el, rows, cols, np.complex128), 0.)
        if not k:
            aspect_ratio = .125 / 5e-11
            np.testing.assert_allclose(matrix.sum(axis=1), .5,
                                       atol=aspect_ratio * np.finfo(float).eps, rtol=0.)
        if cpu_kernels.available():
            out = np.empty_like(matrix, order="F")
            cpu_kernels.boundary_columns(k, el, out)
            np.testing.assert_array_equal(out[rows, cols], 0.)


def test_interior_point_close_to_oblique_triangle():
    v = np.array([[1., 1, -2], [-2, 1, 1], [1, -2, 1], [-1, -1, -1]]) / 32
    t = np.array([[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]])
    m = mesh_from_arrays(v, t)
    el = Elements(BK, m.verts, m.tris, m.centroids, m.normals, m.areas)
    point = np.full((1, 3), -1e-9)
    matrix = double_layer(0., point, el, np.complex64)
    np.testing.assert_allclose(matrix.sum(), 1., atol=2e-7)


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


def test_unused_vertex_near_panel_edge():
    from stl2bem import surface_receivers

    verts, tris = box(.1, .1, .1, 1)
    point = [[.05, .04995, .02]]
    a = mesh_from_arrays(verts, tris)
    b = mesh_from_arrays(np.vstack([verts, [1000., 700., 250.]]), tris)
    _, (ia, wa), _ = surface_receivers(point, a, verbose=False)
    _, (ib, wb), _ = surface_receivers(point, b, verbose=False)
    assert ia.size == 1
    np.testing.assert_array_equal(ib, ia)
    np.testing.assert_array_equal(wb, wa)


def test_distant_component_near_panel_edge():
    from stl2bem import surface_receivers

    v, t = box(.1, .1, .1, 1)
    dx = np.array([10., 0., 0.])
    m = mesh_from_arrays(np.vstack([v - dx, v + dx]), np.vstack([t, t + len(v)]))
    points = np.array([[.05, .05 - 1e-6, .02], [.05, .05, .02]]) - dx
    _, (_, weights), _ = surface_receivers(points, m, verbose=False)
    np.testing.assert_allclose(weights.sum(axis=1), [1., 1/3])


def test_single_precision_collapsed_wall():
    mesh = mesh_from_arrays(*box(.1, .1, 1e-5, 1, center=(0., 0., 256.)))
    with pytest.raises(ValueError, match="single precision"):
        Elements(BK, mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas)
    el = _elements(mesh)
    m = double_layer(5., mesh.centroids, el, np.complex128, "near", exclude_self=True)
    assert np.isfinite(m).all()


def test_near_correction_in_large_field():
    from stl2bem.kernels import _near_matrix, count_correction_pairs

    mesh = mesh_from_arrays(*icosphere(.1, 1))
    el = _elements(mesh)
    near = 1.1 * mesh.centroids[[1, 3, 5, 61]]
    ids = np.array([2, 993, 3031, 4999])
    field = np.full((5000, 3), 1.)
    field[ids] = near
    ref, _ = _near_matrix(near, el, 0)
    actual, _ = _near_matrix(field, el, 0)
    assert actual.nnz == ref.nnz > 0
    np.testing.assert_allclose(actual.tocsr()[ids].toarray(), ref.toarray())
    assert count_correction_pairs(mesh, field) == count_correction_pairs(mesh, near)


def test_empty_near_correction(monkeypatch):
    from stl2bem.iterative import double_layer_apply
    from stl2bem.kernels import _NearCorrection

    def empty(*args):
        pytest.fail("unexpected product with an empty correction")

    el = _elements(mesh_from_arrays(*icosphere(.1, 0)))
    monkeypatch.setattr(_NearCorrection, "apply", empty)
    points = np.full((4200, 3), 2.)
    for adjoint in (False, True):
        x = np.ones((len(points) if adjoint else el.n, 3), dtype=np.complex128)
        args = (17., points, el, x, np.complex128)
        actual = double_layer_apply(*args, "near", adjoint=adjoint)
        expected = double_layer_apply(*args, "analytic", adjoint=adjoint)
        np.testing.assert_array_equal(actual, expected)


def test_near_blocks_across_frequencies(monkeypatch):
    from stl2bem import kernels

    el = _elements(mesh_from_arrays(*box(.2, .1, .02, 2)))
    interior = np.array([[0., 0., 0.]])
    exterior = np.array([[0., .01, .015], [.01, .01, .015]])
    build = kernels._near_matrix
    calls = []

    def record(x, el, n_self, derivative=False):
        calls.append(len(x))
        return build(x, el, n_self, derivative)

    monkeypatch.setattr(kernels, "_near_matrix", record)
    for k in (3., 6., 9.):
        double_layer(k, el.centroids, el, np.complex128, "near", exclude_self=True)
        double_layer(k, interior, el, np.complex128, "near")
        double_layer(k, exterior, el, np.complex128, "near")
    assert calls == [el.n, 1, 2]
    exterior[0, 1] = 0.
    double_layer(9., exterior, el, np.complex128, "near")
    assert calls == [el.n, 1, 2, 2]


def test_near_normal_derivative():
    from stl2bem.kernels import _correct_burton_miller, hypersingular

    mesh = mesh_from_arrays(*box(.16, .12, .014, (3, 2, 1)))
    el = _elements(mesh, 7)
    x, n = el.centroids, el.normals
    # A central difference of the corrected double layer independently
    # tests the sign on adjacent, opposite and coplanar triangles.
    r = np.linalg.norm(mesh.verts[mesh.tris] - x[:, None], axis=2).max(axis=1)
    pairs = np.linalg.norm(x[:, None] - x, axis=2) < 2.9 * r
    np.fill_diagonal(pairs, False)
    step = 1e-7
    for k in (2., 24.):
        def layer(shift):
            return double_layer(k, x + shift * n, el, np.complex128, "near")

        reference = (layer(step) - layer(-step)) / (2 * step)
        h = hypersingular(k, el, np.complex128)
        matrix = h.copy()
        extra = np.zeros_like(matrix)
        _correct_burton_miller(extra, k, el, -1j / k)
        matrix += -k * extra.imag
        assert np.all(extra.diagonal() == 0.)
        np.testing.assert_allclose(matrix[pairs], reference[pairs], rtol=1e-6, atol=1e-8)
        assert abs(matrix[pairs] - h[pairs]).max() > 1e-5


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
    freqs = np.array([0., 200.0, 1500.0])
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


def test_rigid_sphere_static_pressure():
    from stl2bem import rigid_sphere_point

    a = .1
    points = np.vstack((a * np.eye(3), [.24, -.05, .01], [-.15, 0, 0]))
    sources = .2 * np.eye(3)
    np.testing.assert_array_equal(rigid_sphere(0., a, points, np.eye(3)), np.ones((5, 3)))
    p = rigid_sphere_point(0., a, points, sources)
    np.testing.assert_allclose(p[0, 0], 4 - 2 * np.log(2), atol=1e-14, rtol=0)
    # Each static incident mode r**n needs an exterior mode proportional
    # to r**(-n-1) to cancel its normal derivative on the sphere.
    n = np.arange(64)
    for i, x in enumerate(points):
        r = np.linalg.norm(x)
        incident = .2 / np.linalg.norm(x - sources, axis=1)
        weights = a / r * n / (n + 1) * (a**2 / (r * .2))**n
        expected = incident + np.polynomial.legendre.legval(x / r, weights)
        np.testing.assert_allclose(p[i], expected, atol=1e-14, rtol=0)
    np.testing.assert_allclose(rigid_sphere_point(1e-9, a, points, sources), p, atol=5e-10,
                               rtol=0)


@pytest.mark.parametrize("k", [0., 2.1, 120.])
def test_sphere_source_receiver_reciprocity(k):
    from stl2bem import rigid_sphere_point

    x = np.array([[.102, 0, 0], [0, .22, 0], [-.7, .2, .12]])
    y = np.array([[0, 0, .11], [-.22, 0, 0]])

    def pressure(points, sources):
        r = np.linalg.norm(sources, axis=1)
        return rigid_sphere_point(k, .1, points, sources) * np.exp(-1j * k * r) / r

    np.testing.assert_allclose(pressure(x, y), pressure(y, x).T, rtol=1e-12, atol=1e-12)


def test_point_source_inside_receiver_radius():
    from stl2bem import rigid_sphere_point

    # Direct Hankel and Bessel evaluation at 46 decimal digits, ka = 1.2,
    # receiver radius 5a, source radius 1.1a and angular separation 60 degrees.
    expected = -.20970805974907034 + .21232016465782047j
    with np.errstate(all="raise"):
        p = rigid_sphere_point(1.2, 1., [2.5, 2.5 * np.sqrt(3), 0], [1.1, 0, 0])
        np.testing.assert_allclose(p, expected, atol=1e-13, rtol=0)
        p = rigid_sphere_point(2., 1., [1, 0, 0], [[1.3, 0, 0], [1.8, 0, 0]])
        assert np.isfinite(p).all()


@pytest.mark.parametrize("k", [0., 15.])
def test_rigid_sphere_invalid_geometry(k):
    from stl2bem import rigid_sphere_point

    x = [.1, 0, 0]
    with pytest.raises(ValueError, match="outside"):
        rigid_sphere_point(k, .1, x, [-.1, 0, 0])
    with pytest.raises(ValueError, match="coincide"):
        rigid_sphere_point(k, .1, [.2, 0, 0], [.2, 0, 0])
    with pytest.raises(ValueError, match="inside"):
        rigid_sphere(k, .1, [.05, 0, 0], [1, 0, 0])
    with pytest.raises(ValueError, match="unit"):
        rigid_sphere(k, .1, x, [0, 0, 0])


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


def test_nearby_source_count():
    from stl2bem._inputs import check_source_distance

    points = np.array([[1., 0., 0.], [1., .001, 0.], [0., 1., 0.]])
    sources = np.array([[1., 0., .001], [0., 1., .1], [0., 1., .002], [2., 0., 0.]])
    distances = np.linalg.norm(sources[:, None] - points, axis=2)
    for radius in (.001, .01, 1., 2.):
        count = check_source_distance(sources, points, within=radius)
        assert count == np.count_nonzero(distances.min(axis=1) < radius)


@pytest.mark.parametrize("solver", ["direct", "iterative"])
def test_source_distinct_from_rounded_centroid(tmp_path, solver):
    m = mesh_from_arrays(*box(.1, .1, .1, 1))
    i = np.argmax(m.centroids[:, 0])
    source = m.centroids[i].astype(np.float32).astype(np.float64)
    assert source[0] > m.verts[:, 0].max()
    args = m.verts, m.tris, m.centroids, m.normals, m.areas, [0., 300.], None
    opts = dict(panel_indices=[(i + 1) % len(m.tris)], sources=[source], backend="numpy",
                solver=solver, krylov="lsqr", adjoint=False, chief_points=[[0., 0., 0.]],
                verbose=False)
    a, b = tmp_path / "single.h5", tmp_path / "double.h5"
    solve_table(*args, a, precision="single", **opts)
    solve_table(*args, b, precision="double", **opts)
    np.testing.assert_allclose(load_table(a).p, load_table(b).p, atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize("backend", ["numpy", "cupy"])
def test_point_source_close_to_surface_receiver(tmp_path, backend):
    from stl2bem import surface_receivers
    from stl2bem.backend import gpu_available

    if backend == "cupy" and not gpu_available()[0]:
        pytest.skip("no usable GPU")
    v, t = box(1.1, 1.1, 1.1, 2)
    m = mesh_from_arrays(v + [.91, 0., 0.], t)
    mic = np.array([1.46, .002, .003])
    rec, elem, _ = surface_receivers([mic], m, verbose=False)
    args = m.verts, m.tris, m.centroids, m.normals, m.areas, [0., 200.], None
    opts = dict(receivers=rec, receiver_elements=elem, sources=[mic + [1e-6, 0., 0.]],
                use_chief=False, adjoint=True, verbose=False)
    a, b = tmp_path / "single.h5", tmp_path / "double.h5"
    solve_table(*args, a, precision="single", backend=backend, **opts)
    solve_table(*args, b, precision="double", backend="numpy", **opts)
    np.testing.assert_allclose(load_table(a).p, load_table(b).p, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("formulation", ["chief", "burton-miller"])
@pytest.mark.parametrize("adjoint", [False, True])
def test_source_at_local_origin(tmp_path, formulation, adjoint):
    from stl2bem.analysis import load_table

    origin = np.array([10., 7., 2.5])
    v, t = box(.1, .1, .1, 1)
    dx = np.array([1., 0., 0.])
    m = mesh_from_arrays(np.vstack((v - dx, v + dx)) + origin, np.vstack((t, t + len(v))))
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [0., 1300.], None)
    kw = dict(panel_indices=[0, 1, 14], sources=[origin, origin + [0., 0., .23]],
              use_chief=False, formulation=formulation, adjoint=adjoint,
              verbose=False, backend="numpy")
    a, b = tmp_path / "single.h5", tmp_path / "double.h5"
    solve_table(*args, a, precision="single", **kw)
    solve_table(*args, b, precision="double", **kw)
    np.testing.assert_allclose(load_table(a).p, load_table(b).p, atol=1e-5, rtol=1e-3)


def test_point_source_inside_the_body_is_rejected(tmp_path):
    m = mesh_from_arrays(*box(0.2, 0.1, 0.06, 4))
    with pytest.raises(ValueError, match="inside the body"):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0], None,
                    str(tmp_path / "x.h5"), sources=[[0.01, 0.0, 0.0]], receivers=[[0.3, 0, 0]],
                    use_chief=False, backend="numpy", verbose=False)


@pytest.mark.parametrize("backend", ["numpy", "cupy"])
@pytest.mark.parametrize("real, dtype", [(np.float32, np.complex64),
                                         (np.float64, np.complex64),
                                         (np.float64, np.complex128)])
def test_burton_miller_incident_fields(backend, real, dtype):
    from stl2bem.backend import gpu_available
    from stl2bem.kernels import plane_waves, plane_waves_dn, point_sources, point_sources_dn

    if backend == "cupy" and not gpu_available()[0]:
        pytest.skip("no usable GPU")
    bk = Backend(backend)
    mesh = mesh_from_arrays(*icosphere(.1, 1))
    x, n = mesh.centroids, mesh.normals
    points, normals = (bk.asarray(a, dtype=real) for a in (x, n))
    doa = np.vstack([np.eye(3), -np.eye(3), -n[0]])
    for field, dn, src, coord in [(plane_waves, plane_waves_dn, doa, real),
                                  (point_sources, point_sources_dn, .24 * doa, np.float64)]:
        for k in (0., 2 * np.pi * np.float64(1300.) / 343.):
            expected = field(k, src, x, np.complex128, np)
            if k:
                expected += (-1j / k) * dn(k, src, x, n, np.complex128, np)
            result = field(k, bk.asarray(src, dtype=coord), points, dtype, bk.xp,
                           bm_normals=normals)
            assert result.dtype == dtype
            tol = 3e-6 if dtype == np.complex64 else 1e-12
            np.testing.assert_allclose(bk.asnumpy(result), expected, atol=tol, rtol=tol)


@pytest.mark.parametrize("backend", ["numpy", "cupy"])
def test_burton_miller_low_frequency(tmp_path, backend):
    from stl2bem.backend import gpu_available

    if backend == "cupy" and not gpu_available()[0]:
        pytest.skip("no usable GPU")
    a = .001
    m = mesh_from_arrays(*icosphere(a, 2))
    args = m.verts, m.tris, m.centroids, m.normals, m.areas, [0., 1.]
    ids = np.arange(0, len(m.tris), 16)
    opts = dict(panel_indices=ids, backend=backend, formulation="burton-miller",
                adjoint=True, verbose=False)
    plane, point = tmp_path / "plane.h5", tmp_path / "point.h5"
    solve_table(*args, np.eye(3), plane, precision="single", **opts)
    x = m.centroids[ids]
    surface = a * x / np.linalg.norm(x, axis=1)[:, None]
    expected = rigid_sphere(2 * np.pi / 343., a, surface, np.eye(3))
    np.testing.assert_allclose(load_table(plane).p[..., 1], expected, atol=1e-5, rtol=1e-5)
    solve_table(*args, None, point, sources=2 * a * np.eye(3), precision="double", **opts)
    p = load_table(point).p
    np.testing.assert_allclose(p[..., 1], p[..., 0], atol=1e-4, rtol=0)


def test_burton_miller_unshared_vertices(tmp_path):
    m = mesh_from_arrays(*icosphere(.1, 1))
    v = m.verts[m.tris].reshape(-1, 3)
    t = np.arange(len(v)).reshape(-1, 3)
    args = m.centroids, m.normals, m.areas, [100., 1000.], np.eye(3)
    opts = dict(panel_indices=[1, 7], backend="numpy", formulation="burton-miller",
                precision="double", verbose=False)
    a, b = tmp_path / "shared.h5", tmp_path / "separate.h5"
    solve_table(m.verts, m.tris, *args, a, **opts)
    solve_table(v, t, *args, b, **opts)
    np.testing.assert_array_equal(load_table(a).p, load_table(b).p)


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


@pytest.mark.parametrize("real, complex_type", [(np.float32, np.complex64),
                                                (np.float64, np.complex128)])
def test_burton_miller_row_tiles(real, complex_type):
    """Accumulating H preserves the diagonal jump and the rows on each flat face."""
    from stl2bem.kernels import _assemble_hypersingular, hypersingular

    m = mesh_from_arrays(*box(.2, .1, .02, (1, 2, 3)))
    el = Elements(BK, m.verts, m.tris, m.centroids, m.normals, m.areas, real_dtype=real)
    k = 2 * np.pi * 1500 / 343
    alpha = -1j / k
    a = np.asfortranarray(double_layer(k, el.centroids, el, complex_type, exclude_self=True))
    np.fill_diagonal(a, .5)
    h = hypersingular(k, el, complex_type, tile=el.n, threads=1)
    h *= alpha
    expected = a + h
    _assemble_hypersingular(a, k, el, alpha, tile=7, threads=2)
    assert np.isfinite(a).all()
    np.testing.assert_array_equal(a, expected)


@pytest.mark.parametrize("k, quad", [(0., 1), (12.5, 3), (110., 7)])
def test_cpu_boundary_columns(k, quad, monkeypatch):
    pytest.importorskip("numba")
    from stl2bem import kernels

    m = mesh_from_arrays(*box(.2, .1, .002, (2, 3, 2)))
    el = _elements(m, quad)
    n = el.n
    args = (k, el.centroids, el, np.complex128, "near")
    expected = double_layer(*args, exclude_self=True, fused=False)
    out = np.full((n + 4, n), 2j, dtype=complex, order="F")
    monkeypatch.setattr(kernels, "_compiled_columns", lambda *args: True)
    double_layer(*args, exclude_self=True, out=out[:n])
    np.testing.assert_allclose(out[:n], expected, rtol=2e-12, atol=1e-13)
    np.testing.assert_array_equal(out[n:], 2j)
    alpha = -.1j
    expected += alpha * kernels.hypersingular(k, el, np.complex128, threads=1)
    kernels._assemble_hypersingular(out[:n], k, el, alpha)
    np.testing.assert_allclose(out[:n], expected, rtol=2e-12, atol=2e-12)
    np.testing.assert_array_equal(out[n:], 2j)


def test_cpu_column_assembly_limits(monkeypatch):
    pytest.importorskip("numba")
    from stl2bem import cpu_kernels, kernels

    el = _elements(mesh_from_arrays(*icosphere(.1, 3)))
    out = BK.matrix(el.n, el.n, np.complex128)
    assert kernels._compiled_columns(el, out, 256.)
    assert not kernels._compiled_columns(el, out.T, 256.)
    assert not kernels._compiled_columns(el, out, .001)
    assert not kernels._compiled_columns(el, out, .05)
    monkeypatch.setattr(cpu_kernels, "available", lambda: False)
    assert not kernels._compiled_columns(el, out, 256.)


@pytest.mark.parametrize("k, quad", [(0., 1), (12.5, 3), (110., 7)])
def test_single_precision_columns(k, quad, monkeypatch):
    pytest.importorskip("numba")
    from stl2bem import kernels

    m = mesh_from_arrays(*box(.2, .1, .002, (2, 3, 2)))
    el = Elements(BK, m.verts, m.tris, m.centroids, m.normals, m.areas,
                  dyn_quad=quad, real_dtype=np.float32)
    args = (k, el.centroids, el, np.complex64, "near")
    expected = double_layer(*args, exclude_self=True, fused=False)
    out = np.full((el.n + 3, el.n), 2j, dtype=np.complex64, order="F")
    monkeypatch.setattr(kernels, "_compiled_columns", lambda *args: True)
    double_layer(*args, exclude_self=True, out=out[:el.n])
    np.testing.assert_allclose(out[:el.n], expected, rtol=2e-5, atol=2e-7)
    np.testing.assert_array_equal(out[el.n:], 2j)


def test_single_precision_column_limits():
    pytest.importorskip("numba")
    from stl2bem import kernels

    m = mesh_from_arrays(*icosphere(.1, 3))
    el = Elements(BK, m.verts, m.tris, m.centroids, m.normals, m.areas, real_dtype=np.float32)
    out = BK.matrix(el.n, el.n, np.complex64)
    assert kernels._compiled_columns(el, out, 256.)
    assert not kernels._compiled_columns(el, out, 256., hyper=True)
    assert not kernels._compiled_columns(_elements(m), out, 256.)
    assert not kernels._compiled_columns(el, out, .05)


def test_single_precision_assembly_workload():
    from stl2bem.bem_core import _single_columns

    assert not _single_columns(1280, 1, np.arange(1, 33), "plane")
    assert _single_columns(1280, 1, np.arange(1, 97), "plane")
    assert _single_columns(1280, 7, np.arange(1, 41), "plane")
    assert not _single_columns(5120, 1, np.arange(5), "plane")
    assert _single_columns(5120, 1, np.arange(5), "point")


def test_quadrature_weights_rounded_after_multiplication():
    pytest.importorskip("numba")
    from stl2bem import cpu_kernels

    m = mesh_from_arrays(*icosphere(.1, 2))
    el = Elements(BK, m.verts, m.tris, m.centroids, m.normals, m.areas,
                  dyn_quad=7, real_dtype=np.float32)
    expected = (np.asarray(el.qw)[:, None] * el.areas).astype(np.float32)
    np.testing.assert_array_equal(cpu_kernels._geometry(el)[-1], expected)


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


@pytest.mark.parametrize("dtype", [float, complex])
def test_lstsq_column_pivoting(dtype):
    u = np.array([[1, 1], [2, -4], [-2, 7], [9, 2], [0, 1]], dtype=dtype)
    a = np.column_stack([u, 100 * u.sum(axis=1)])
    with pytest.raises(np.linalg.LinAlgError, match="rank deficient"):
        BK.lstsq_factor(a)
    a[-1, -1] += .01
    b = np.arange(5.) + 2j
    t = np.array([1., 3j, 4.])
    factors = BK.lstsq_factor(a)
    inverse = np.linalg.pinv(a)
    np.testing.assert_allclose(BK.lstsq_solve(factors, b), inverse @ b, rtol=1e-6)
    np.testing.assert_allclose(BK.lstsq_adjoint(factors, t), t @ inverse, rtol=1e-6)


@pytest.mark.parametrize("scale", [1., 1e-6])
def test_lstsq_vector_and_row(scale):
    a = np.array([[1, 0], [0, 1j*scale], [0, 0]], complex, order="F")
    b, t = np.arange(1., 4.), np.array([3., 4.])
    original = a.copy()
    factors = BK.lstsq_factor(a)
    np.testing.assert_array_equal(a, original)
    np.testing.assert_allclose(BK.lstsq_solve(factors, b), np.linalg.pinv(a) @ b)
    np.testing.assert_allclose(BK.lstsq_adjoint(factors, t), t @ np.linalg.pinv(a))


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_lstsq_adjoint_keeps_receiver_rows(dtype):
    a = np.array([[2, 1], [0, 3], [1, 1]], float, order="F")
    t = np.eye(2, dtype=dtype)
    if dtype == np.complex128:
        t += .2j
    original = t.copy()
    w = BK.lstsq_adjoint(BK.lstsq_factor(a), t)
    np.testing.assert_array_equal(t, original)
    np.testing.assert_allclose(w, original @ np.linalg.pinv(a))


def test_double_layer_rejects_targets_that_are_not_points():
    m = mesh_from_arrays(*icosphere(0.05, 1))
    with pytest.raises(ValueError, match="targets"):
        double_layer(1.0, np.zeros((4, 2)), _elements(m), np.complex128, "analytic")


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_cpu_lu_uses_system_storage(dtype):
    a = BK.matrix(7, 7, dtype)
    a[:] = np.eye(7) + 0.1j
    original = a.copy()
    lu = BK.lu_factor(a)
    assert np.shares_memory(lu[0], a)
    t = np.eye(2, 7, dtype=dtype)
    np.testing.assert_allclose(BK.lu_adjoint(lu, t) @ original, t, atol=1e-6)


def test_field_rows_released_between_frequencies(tmp_path, monkeypatch):
    import weakref
    from stl2bem import bem_core

    mesh = mesh_from_arrays(*icosphere(.05, 0))
    receivers = np.array([[.12, 0., 0.], [0., 0., .2]])
    rows = []
    assemble = bem_core.double_layer

    def track(k, targets, *args, **kwargs):
        if kwargs.get("exclude_self") and rows:
            assert rows[-1]() is None
        matrix = assemble(k, targets, *args, **kwargs)
        if len(targets) == len(receivers):
            rows.append(weakref.ref(matrix))
        return matrix

    monkeypatch.setattr(bem_core, "double_layer", track)
    solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                [300., 600.], np.eye(3), tmp_path / "field.h5", receivers=receivers,
                adjoint=False, doa_chunk=1, backend="numpy", precision="double",
                use_chief=False, verbose=False)
    assert len(rows) == 2


def test_chief_receiver_rows():
    rng = np.random.default_rng(38)
    n = 40
    a = rng.normal(size=(n + 5, n)) + 1j * rng.normal(size=(n + 5, n))
    a[:n] += 2 * np.sqrt(n) * np.eye(n)
    t = a[[0, 7, 13]].copy()

    def assemble(b, d):
        b[:] = a[:n]
        d[:] = a[n:]

    w = BK._chief_adjoint(n, 5, assemble, t)
    expected = np.linalg.lstsq(a.conj().T, t.conj().T, rcond=None)[0].conj().T
    np.testing.assert_allclose(w, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize("strength", [0., 1e-12, .001])
def test_chief_receiver_rows_retry(strength):
    def assemble(b, d):
        b[:] = np.eye(8)
        b[-1, -1] = strength
        d[:] = np.eye(8)[-1]

    assert BK._chief_adjoint(8, 1, assemble, np.eye(8)[:2]) is None


def test_chief_as_extra_rows():
    rng = np.random.default_rng(20)
    n = 512
    a = rng.normal(size=(n + 5, n, 2)).view(complex)[..., 0]
    a[:n] += 2 * np.sqrt(n) * np.eye(n)
    a[n:] *= .37
    b = rng.normal(size=(n + 5, 3, 2)).view(complex)[..., 0]
    t = rng.normal(size=(2, n, 2)).view(complex)[..., 0]
    original = a.copy()
    factors = BK.lstsq_factor(a)
    assert factors[0] == "chief"
    x = BK.lstsq_solve(factors, b)
    w = BK.lstsq_adjoint(factors, t)
    np.testing.assert_array_equal(a, original)
    np.testing.assert_allclose(x, np.linalg.lstsq(a, b, rcond=None)[0], atol=1e-12)
    np.testing.assert_allclose(w @ a, t, atol=1e-12)
    np.testing.assert_allclose(w @ b, t @ x, atol=1e-12)
    np.testing.assert_allclose(BK.lstsq_solve(factors, b[:, 1]), x[:, 1], atol=1e-12)


@pytest.mark.parametrize("diagonal", [0., 2e-8, .0001])
def test_chief_restores_a_weak_boundary_equation(diagonal):
    # The last row determines the first unknown even if the first row vanishes.
    a = np.eye(513, 512, dtype=complex, order="F")
    a[0, 0], a[-1, 0] = diagonal, .82 + .14j
    factors = BK.lstsq_factor(a)
    assert factors[0] != "chief"
    expected = a[:, 0].conj() / np.vdot(a[:, 0], a[:, 0])
    np.testing.assert_allclose(BK.lstsq_adjoint(factors, np.eye(1, 512))[0], expected)
    np.testing.assert_allclose(BK.lstsq_solve(factors, np.ones(513))[0], expected.sum())


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("singular", [False, True])
def test_chief_in_place_factorization(dtype, singular):
    # An odd number of columns leaves a partial block during promotion.
    n = 513
    diagonal = np.linspace(1, 2, n, dtype=dtype) + dtype(.3j)
    if singular:
        diagonal[-1] = 0
    matrices = []

    def assemble(b, extra):
        assert b.dtype == extra.dtype == dtype
        matrices.append(b)
        b.fill(0)
        np.fill_diagonal(b, diagonal)
        extra.fill(0)
        extra[0, -1] = .6 - .2j

    fac = BK._factor_chief(n, 1, dtype, assemble)
    assert fac[0] == ("qr_pivoted" if singular else "chief")
    assert len(matrices) == (2 if singular else 1)
    assert np.shares_memory(fac[1], matrices[-1])
    b = np.arange(1, n + 2, dtype=dtype) * dtype(.01 - .5j)
    x = BK.lstsq_solve(fac, b)
    assert x.dtype == dtype
    last = np.array([diagonal[-1], dtype(.6 - .2j)], complex)
    expected = np.vdot(last, b[-2:]) / np.vdot(last, last)
    np.testing.assert_allclose(x[:-1], b[:-2] / diagonal[:-1], rtol=3e-7)
    np.testing.assert_allclose(x[-1], expected, rtol=1e-7)


def test_cpu_chief_reuses_double_precision_matrix():
    a = BK.matrix(9, 7, np.complex128)
    a[:] = np.eye(9, 7) + 0.2j
    original = a.copy()
    fac = BK.lstsq_factor(a)
    assert np.shares_memory(fac[1], a)
    np.testing.assert_array_equal(a, original)
    t = np.eye(2, 7)
    np.testing.assert_allclose(BK.lstsq_adjoint(fac, t), t @ np.linalg.pinv(a), atol=1e-14)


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


@pytest.mark.parametrize("limit", [0, -1, 1.9, True, np.bool_(True), "100"])
def test_invalid_iteration_limit(tmp_path, limit):
    mesh = mesh_from_arrays(*icosphere(.1, 0))
    out = tmp_path / "table.h5"
    with pytest.raises(ValueError, match="maxiter"):
        solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                    [550], [[1, 0, 0]], out, panel_indices=[1], backend="numpy",
                    solver="iterative", maxiter=limit)
    assert not out.exists()


def test_integer_rhs_preserves_fractional_solution():
    a = np.array([[2.], [0.]])
    np.testing.assert_allclose(BK.lstsq_solve(BK.lstsq_factor(a), np.array([1, 0])), [.5])


def test_sphere_zeros_above_twenty():
    from stl2bem.analytic import interior_dirichlet_ka

    roots = interior_dirichlet_ka(n_max=2, count=9)
    assert len(roots) == 27
    np.testing.assert_allclose([x for x, n in roots if n == 0], np.pi * np.arange(1, 10))


@pytest.mark.parametrize("rule", ["analytic", "near"])
@pytest.mark.parametrize("quad", [1, 3, 7])
def test_boundary_geometry_reuse(rule, quad):
    mesh = mesh_from_arrays(*icosphere(.07, 1))
    reference = _elements(mesh, quad)
    el = _elements(mesh, quad)
    el._cache_boundary = True
    for i, k in enumerate((0.2, 18., 40.5)):
        opts = dict(integration=rule, exclude_self=True, threads=2, tile=13 + i, fused=False)
        actual = double_layer(k, el.centroids, el, np.complex128, **opts)
        expected = double_layer(k, reference.centroids, reference, np.complex128, **opts)
        np.testing.assert_array_equal(actual, expected)
        assert el._boundary_geometry.shape == (1 + 2 * quad, el.n, el.n)
    off_surface = mesh.centroids * 1.01
    np.testing.assert_array_equal(double_layer(40., off_surface, el, np.complex128),
                                  double_layer(40., off_surface, reference, np.complex128))


@pytest.mark.parametrize("k", [0., 1., 440.])
def test_dynamic_factor_across_tiles(k):
    radii = np.geomspace(1e-200, 12., 8192)
    radii[:4] = [0., np.nextafter(.1, 0.), .1, np.nextafter(.1, 1.)]
    with np.errstate(invalid="raise", divide="raise", over="raise"):
        actual, safe = _dynamic_factor(np, k, radii, np.complex128)
        pieces = [_dynamic_factor(np, k, r, np.complex128)[0]
                  for r in np.array_split(radii, 8)]
    np.testing.assert_array_equal(safe, np.where(radii > 0., radii, 1.))
    np.testing.assert_allclose(actual, np.concatenate(pieces), atol=0, rtol=1e-13)


def test_boundary_geometry_budget():
    el = _elements(mesh_from_arrays(*icosphere(.07, 1)))
    el._cache_boundary = True
    double_layer(2., el.centroids, el, np.complex128, exclude_self=True, budget_mb=.1)
    assert el._boundary_geometry is None


@pytest.mark.parametrize("dtype", [np.int8, np.uint8])
def test_sphere_roots_at_integer_limit(dtype):
    from stl2bem.analytic import interior_dirichlet_ka

    last = np.iinfo(dtype).max
    roots = interior_dirichlet_ka(dtype(last), dtype(2))
    orders = np.bincount([n for _, n in roots])
    np.testing.assert_array_equal(orders, np.full(last + 1, 2))


@pytest.mark.parametrize("bad", [-1, 1.5, True, np.bool_(False)])
def test_sphere_root_counts(bad):
    from stl2bem.analytic import interior_dirichlet_ka

    with pytest.raises(ValueError, match="n_max"):
        interior_dirichlet_ka(bad, 1)
    with pytest.raises(ValueError, match="count"):
        interior_dirichlet_ka(1, bad)


def test_solid_angle_of_narrow_rectangle():
    # A rectangle with half-sides a, b subtends 4 atan(ab / (h r)) on its axis.
    a, b, h = .15, 5.e-7, 7.6e-7
    v = np.array([[-a, -b, 0.], [a, -b, 0.], [a, b, 0.], [-a, b, 0.]])
    t = np.array([[0, 1, 2], [2, 3, 0]])
    el = Elements(BK, v, t, v[t].mean(1), np.array([[0., 0., 1.]] * 2),
                  np.full(2, 2 * a * b), 1, np.float64)
    targets = np.array([[0., 0., -h], [0., 0., h]])
    result = double_layer(0., targets, el, np.complex128, "analytic")
    angle = np.arctan2(a * b, h * np.sqrt(a * a + b * b + h * h)) / np.pi
    np.testing.assert_allclose(result.sum(1), [angle, -angle], atol=1.e-13, rtol=0.)


def test_centroid_over_edge_of_another_body():
    from scipy.spatial.transform import Rotation
    from stl2bem.kernels import double_layer

    lower = np.array([[0., 0., 0.], [.08, 0., 0.], [0., .08, 0.], [0., 0., -.06]])
    upper = np.array([[-.01, -.012, 0.], [.01, -.01, 0.], [0., .022, 0.], [0., 0., .033]])
    upper += [.033, .047, 1e-9]
    tris = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]])
    vertices = Rotation.from_rotvec([.41, -.53, .89]).apply(np.vstack((lower, upper)))
    el = _elements(mesh_from_arrays(vertices, np.vstack((tris, 4 + tris[:, ::-1]))))
    a = double_layer(0., el.centroids, el, np.complex128, exclude_self=True)
    # The total solid angle of a closed body vanishes at exterior points.
    np.testing.assert_allclose(a[4:, :4].sum(axis=1), 0., atol=1e-13)
    np.testing.assert_allclose(a[:4, 4:].sum(axis=1), 0., atol=1e-13)


def test_slender_triangle_uses_double_coordinates():
    from stl2bem._inputs import operator_frame

    mesh = mesh_from_arrays(*box(.3, 1.e-4, .15, 1))
    _, wide, _ = operator_frame(mesh.verts, mesh.tris, mesh.centroids, mesh.areas, 1.)
    assert wide


def test_slender_box_static_operator():
    from stl2bem.iterative import double_layer_apply, pair_entries

    mesh = mesh_from_arrays(*box(.3, 1.e-6, .76e-6, 1))
    el = Elements(BK, mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                  1, np.float64)
    rows, cols = np.where(~np.eye(el.n, dtype=bool))
    pairs = pair_entries(0., el, rows, cols, np.complex128)
    total = np.bincount(rows, weights=pairs.real)
    np.testing.assert_allclose(total, .5, atol=1.e-12, rtol=0.)
    x = np.ones((el.n, 1), np.complex128)
    y = double_layer_apply(0., el.centroids, el, x, np.complex128, n_self=el.n, diag=.5)
    np.testing.assert_allclose(y, x, atol=1.e-12, rtol=0.)
