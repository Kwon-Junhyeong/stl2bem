"""Fast CPU tests (NumPy backend). Run: python -m pytest -q"""
import numpy as np
import pytest

from stl2bem import mesh_from_arrays, chief_points, solve_table, rigid_sphere, project_to_surface
from stl2bem.analysis import load_table
from stl2bem.backend import Backend
from stl2bem.kernels import Elements, _dynamic_factor, double_layer
from stl2bem.panels import closest_points_on_triangles
from stl2bem.shapes import box, cylinder, icosphere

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


@pytest.mark.parametrize("shape", ["sphere", "box", "cylinder"])
def test_closed_shapes(shape):
    v, t = {"sphere": lambda: icosphere(0.1, 2), "box": lambda: box(0.2, 0.1, 0.05, 6),
            "cylinder": lambda: cylinder(0.05, 0.1, 0.02)}[shape]()
    m = mesh_from_arrays(v, t)
    assert m.info["open_edges"] == 0
    assert m.info["winding_consistent"]
    assert m.info["volume_m3"] > 0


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
    """integration='centroid' is the original one-point kernel G (-jk - 1/r) (R.n) / r A with a zero
    diagonal.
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


def test_closest_point_on_triangle():
    a, b, c = np.array([[0.0, 0, 0]]), np.array([[1.0, 0, 0]]), np.array([[0.0, 1, 0]])
    for p, q in [((0.2, 0.2, 1.0), (0.2, 0.2, 0)), ((-1.0, -1.0, 0.0), (0, 0, 0)),
                 ((2.0, 0.0, 0.5), (1, 0, 0)), ((0.5, -1.0, 0.0), (0.5, 0, 0)),
                 ((1.0, 1.0, 0.0), (0.5, 0.5, 0))]:
        assert np.allclose(closest_points_on_triangles(np.array(p), a, b, c)[0], q)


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


def test_receivers_on_vertices_and_edges(tmp_path):
    """Microphones exactly on mesh vertices and edge midpoints: the shared-jump correction keeps
    them as accurate as points inside elements.
    """
    from stl2bem import surface_receivers
    a = 0.1
    v, t = icosphere(a, 3)
    m = mesh_from_arrays(v, t)
    on_vertex = m.verts[[0, 5, 17, 40]]
    e = m.verts[m.tris[[3, 50, 200]]]
    on_edge = 0.5 * (e[:, 0] + e[:, 1])
    mics = np.concatenate([on_vertex, on_edge])
    rec, elem, _ = surface_receivers(mics, m, verbose=False)
    assert elem[0].shape[1] >= 5                                    # vertices touch 5-6 elements
    exact_pts = a * mics / np.linalg.norm(mics, axis=1, keepdims=True)
    doa = np.array([[1.0, 0, 0], [0, 0, 1.0], [0.6, 0.8, 0]])
    pts = chief_points(m, n=12, seed=0, use_gpu=False, verbose=False)
    fn = tmp_path / "v.h5"
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [1500.0], doa, str(fn),
                receivers=rec, receiver_elements=elem, chief_points=pts, backend="numpy",
                precision="double", verbose=False)
    ref = rigid_sphere(2 * np.pi * 1500 / 343, a, exact_pts, doa)
    err = np.abs(load_table(fn).p[:, :, 0] - ref).mean() / np.abs(ref).mean()
    assert err < 0.008, err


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
    for ka in (0.005, 0.05, 0.2):  # 18, 175 and 700 Hz for this radius; 0.05 and 0.2 failed before
        k = ka / a
        pw = rigid_sphere(k, a, pts, d)
        for rs in (100.0, 1e4):
            p = rigid_sphere_point(k, a, pts, rs * d)
            assert np.isfinite(p).all()
            assert np.abs(p - pw).max() < 2 * 0.3 / rs          # near-field correction ~ r / r_s
        far = np.array([[100.0, 0.0, 0.0], [0.0, -1000.0, 0.0]])
        q = rigid_sphere(k, a, far, d)                           # failed before (NaN)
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
    f = 343 / (2 * a)                                                  # ka = pi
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
    o2[ia] = p                                    # and (.., b, p, ..)
    tri.append(o2)
    m = mesh_from_arrays(v, np.array(tri))
    assert m.info["open_edges"] == 0 and m.info["winding_consistent"]
    el = Elements(BK, m.verts, m.tris, m.centroids, m.normals, m.areas, real_dtype=np.float32)
    H = hypersingular(2 * np.pi * 3000 / 343, el, np.complex64)
    assert np.isfinite(H).all()


def test_chief_points_are_chosen_automatically(tmp_path):
    """Without chief_points, solve_table picks the same interior points as chief_points(mesh) (thick
    body) and falls back to the CBIE alone for a thin wall, without errors.
    """
    from stl2bem.shapes import plate
    m = mesh_from_arrays(*icosphere(0.05, 2))
    rec, doa = np.array([[0.1, 0.0, 0.0]]), np.array([[1.0, 0, 0]])
    kw = dict(receivers=rec, backend="numpy", precision="double", verbose=False)
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [1000.0], doa,
                str(tmp_path / "a.h5"), **kw)
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [1000.0], doa,
                str(tmp_path / "b.h5"),
                chief_points=chief_points(m, n=20, seed=0, use_gpu=False, verbose=False), **kw)
    assert np.allclose(load_table(tmp_path / "a.h5").p, load_table(tmp_path / "b.h5").p)
    thin = mesh_from_arrays(*plate(0.1, 0.1, 0.004, 0.006))
    solve_table(thin.verts, thin.tris, thin.centroids, thin.normals, thin.areas, [1000.0], doa,
                str(tmp_path / "c.h5"), **kw)
    import h5py
    with h5py.File(tmp_path / "c.h5") as f:
        assert not f.attrs["use_chief"]


def test_chief_points_keep_clear_of_the_surface():
    """CHIEF points closer than 0.75 element edges to the surface are rejected; a thin wall gets
    none (CBIE only).
    """
    from stl2bem.chief import _nearest_surface_dist
    from stl2bem.shapes import plate
    thick = mesh_from_arrays(*box(0.1, 0.1, 0.1, 8))
    pts = chief_points(thick, n=10, seed=0, use_gpu=False, verbose=False)
    assert len(pts) == 10
    assert _nearest_surface_dist(pts, thick.centroids).min() >= 0.75 * thick.info["edge_mean_m"]
    thin = mesh_from_arrays(*plate(0.1, 0.1, 0.004, 0.006))
    assert len(chief_points(thin, n=10, seed=0, use_gpu=False, verbose=False)) == 0


def test_stl_round_trip_in_mm(tmp_path):
    """A mesh written as a binary STL in mm reads back in meters with the same closed, outward
    surface.
    """
    from stl2bem import build_mesh, write_stl
    v, t = cylinder(0.04, 0.1, 0.01)
    ref = mesh_from_arrays(v, t)
    fn = tmp_path / "c.stl"
    write_stl(fn, 1000 * v[t])
    m = build_mesh(fn, units="mm", recenter="none", verbose=False)
    assert len(m.tris) == len(t)
    assert m.info["open_edges"] == 0 and m.info["winding_consistent"]
    assert np.isclose(m.info["volume_m3"], ref.info["volume_m3"], rtol=1e-6)
    assert np.allclose(np.sort(m.centroids, axis=0), np.sort(ref.centroids, axis=0), atol=1e-7)


def test_frequency_limit_uses_the_longest_edge(capsys):
    from stl2bem.stl_io import print_report, valid_up_to_hz
    m = mesh_from_arrays(*box(0.2, 0.2, 0.2, (20, 20, 2)))  # 1 cm squares, sides 1 cm x 10 cm
    assert np.isclose(m.info["edge_max_m"], np.hypot(0.01, 0.1))
    assert np.isclose(valid_up_to_hz(m), 343.0 / (6 * m.info["edge_max_m"]))
    assert valid_up_to_hz(m, stat="mean") > 4 * valid_up_to_hz(m)
    # the mean passes, the long sides do not
    f_max = 0.5 * (valid_up_to_hz(m) + valid_up_to_hz(m, stat="mean"))
    print_report(m, f_max=f_max)
    out = capsys.readouterr().out
    assert "[WARN]" in out and f"320 of {len(m.tris)} elements" in out
    print_report(m, f_max=0.9 * valid_up_to_hz(m))
    assert "[OK]" in capsys.readouterr().out


def test_open_mesh_is_refused_unless_allowed(tmp_path):
    from stl2bem import build_mesh, write_stl
    v, t = icosphere(0.05, 2)
    fn = tmp_path / "open.stl"
    write_stl(fn, 1000 * v[t[1:]])                                    # one triangle missing: a hole
    with pytest.raises(ValueError, match="not closed"):
        build_mesh(fn, units="mm", verbose=False)
    assert build_mesh(fn, units="mm", verbose=False, allow_open=True).info["open_edges"] > 0
    with pytest.raises(ValueError, match="closed shells"):
        build_mesh(fn, units="mm", verbose=False, exterior_only=True)


@pytest.mark.parametrize("reverse", [False, True])
def test_sealed_cavity_exterior(tmp_path, capsys, reverse):
    from stl2bem import build_mesh, write_stl

    v, t = icosphere(.1, 1)
    u, r = icosphere(.03, 1, center=(.01, .02, 0.))
    path = tmp_path / "sealed.stl"
    write_stl(path, np.vstack((v[t], u[r[:, ::-1] if reverse else r])))
    raw = build_mesh(path, units="m")
    assert raw.info["nested_shells"] == 1 and len(raw.tris) == len(t) + len(r)
    assert "enclosed shells" in capsys.readouterr().out
    outer = build_mesh(path, units="m", exterior_only=True, recenter="centroid", verbose=False)
    assert outer.info["removed_shells"] == 1 and outer.info["removed_triangles"] == len(r)
    assert len(outer.verts) == len(v)
    ref = mesh_from_arrays(v.astype(np.float32), t, recenter="centroid")
    np.testing.assert_allclose(outer.centroids, ref.centroids, atol=1e-15)
    np.testing.assert_allclose(outer.normals, ref.normals, atol=1e-14)


def test_unrepaired_winding_is_reported_and_rejected(tmp_path, capsys):
    from stl2bem.stl_io import build_mesh, print_report, write_stl

    v, t = box(.1, .1, .1, 1)
    t[0] = t[0, ::-1]
    print_report(mesh_from_arrays(v, t))
    report = capsys.readouterr().out
    assert "inconsistent winding" in report and "corrected" not in report
    assert "mesh valid up to" not in report
    path = tmp_path / "box.stl"
    write_stl(path, v[t])
    with pytest.raises(ValueError, match="inconsistent winding"):
        build_mesh(path, units="m", verbose=False)


def test_mesh_requires_finite_vertices_and_usable_triangles():
    v, t = box(.1, .1, .1, 1)
    with np.errstate(all="raise"):
        with pytest.raises(ValueError, match="no nondegenerate triangles"):
            mesh_from_arrays(v, [[0, 0, 1]], file_normals=np.zeros((1, 3)))
        with pytest.raises(ValueError, match="no triangles"):
            mesh_from_arrays([], [])
        v[0, 1] = np.nan
        with pytest.raises(ValueError, match="finite"):
            mesh_from_arrays(v, t)


def test_exterior_rechecks_winding_after_normal_repair():
    v, t = box(.048, .048, .048, 1)
    verts = np.vstack((v, v * .8))
    faces = np.vstack((t, t[:, ::-1] + len(v)))
    normals = mesh_from_arrays(verts, faces).normals
    faces[0] = faces[0, ::-1]
    with pytest.raises(ValueError, match="consistent winding"):
        mesh_from_arrays(verts, faces, exterior_only=True)
    repaired = mesh_from_arrays(verts, faces, file_normals=normals)
    assert repaired.info["winding_consistent"] and repaired.info["nested_shells"] == 1
    outer = mesh_from_arrays(verts, faces, file_normals=normals, exterior_only=True)
    assert outer.info["removed_shells"] == 1
    np.testing.assert_array_equal(outer.tris, t)
    np.testing.assert_array_equal(outer.source_triangle_indices, np.arange(len(t)))


def test_exterior_keeps_separate_bodies_inside_the_bounding_box():
    v, t = icosphere(.1, 1)
    u, r = icosphere(.005, 1, center=(.08, .08, 0.))
    mesh = mesh_from_arrays(np.vstack((v, u)), np.vstack((t, r[:, ::-1] + len(v))),
                            exterior_only=True)
    assert len(mesh.tris) == len(t) + len(r) and mesh.info["removed_shells"] == 0
    offset = mesh.centroids[len(t):] - [.08, .08, 0.]
    assert (np.sum(offset * mesh.normals[len(t):], axis=1) > 0).all()


def test_exterior_preserves_input_material_indices(tmp_path):
    from stl2bem import build_mesh, write_stl

    v, t = box(.1, .1, .1, 2)
    outer = v[t]
    facets = np.empty((2 * len(t) + 1, 3, 3))
    facets[0] = 0.
    facets[1::2] = .8 * outer[:, ::-1]
    facets[2::2] = outer
    path = tmp_path / "housing.stl"
    write_stl(path, facets)
    raw = build_mesh(path, units="m", verbose=False)
    mesh = build_mesh(path, units="m", exterior_only=True, verbose=False)
    np.testing.assert_array_equal(raw.source_triangle_indices, np.arange(1, len(facets)))
    np.testing.assert_array_equal(mesh.source_triangle_indices, np.arange(2, len(facets), 2))
    labels = np.arange(len(facets)) % 3
    np.testing.assert_array_equal(labels[mesh.source_triangle_indices], labels[2::2])
    np.testing.assert_allclose(mesh.centroids, outer.mean(1), atol=1e-8)


def _square_walls(rings, through=False):
    corners = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
    v = np.vstack([np.column_stack((r * corners, np.full(4, z))) for r, z in rings])
    end = len(v) - 4
    faces = [] if through else [(0, 2, 1), (0, 3, 2), (end, end+1, end+2), (end, end+2, end+3)]
    for base in range(0, len(v) if through else end, 4):
        for i in range(4):
            a, b = base + i, base + (i + 1) % 4
            c, d = (b + 4) % len(v), (a + 4) % len(v)
            faces.extend([(a, b, c), (a, c, d)])
    return v, np.array(faces)


@pytest.mark.parametrize("width, thickness", [(4, 2), (8, 4), (12, 8)])
def test_straight_passage_in_rotated_housing(width, thickness):
    from scipy.spatial.transform import Rotation
    from stl2bem._passages import locate

    z = 48 - thickness
    r = 24 - thickness
    v, t = _square_walls([(24, 0), (24, 48), (width / 2, 48), (width / 2, z),
                          (r, z), (r, thickness)])
    rotation = Rotation.from_rotvec([.7, .4, -.3])
    offset = [70, 20, -3]
    xyz = (rotation.apply(v) + offset).astype(np.float32)
    rims, passages = locate(mesh_from_arrays(xyz.astype(float) * .001, t))
    assert len(rims) == 2 and len(passages) == 1
    p = passages[0]
    assert p.width * 1000 == pytest.approx(width, abs=1e-5)
    assert p.depth * 1000 == pytest.approx(thickness, abs=1e-5)
    expected = rotation.apply([0, 0, 48 - thickness / 2]) + offset
    np.testing.assert_allclose(500 * (p.a.center + p.b.center), expected, atol=1e-5)


@pytest.mark.parametrize("case", ["blind", "tilt", "bend", "neck"])
def test_report_omits_unsupported_passages(case):
    from stl2bem._passages import locate

    rings = [(24, 0), (24, 48), (4, 48)]
    if case == "blind":
        rings.append((4, 45))
    else:
        rings += [(3 if case == "neck" else 4, 46), (4, 44), (20, 44), (20, 4)]
    v, t = _square_walls(rings)
    if case == "tilt":
        v[16:24, 2] += .02 * v[16:24, 0]
    if case == "bend":
        v[12:16, 0] += 1
    rims, passages = locate(mesh_from_arrays(v * .001, t))
    assert len(rims) == (1 if case == "blind" else 2)
    assert not passages


def test_passage_report_preserves_refinement(tmp_path, capsys):
    from stl2bem import write_stl
    from stl2bem.prep import main

    v, t = _square_walls([(24, 0), (24, 48), (4, 48), (4, 44), (20, 44), (20, 4)])
    src, out = tmp_path / "port.stl", tmp_path / "refined.stl"
    write_stl(src, v[t])
    args = [str(src), "--units", "mm"]
    flag = ["--report_passages"]
    assert main(args + flag) == 0
    assert "minimum rim width 8, depth 4" in capsys.readouterr().out
    assert not out.exists()
    for invalid in [args, args + flag + ["--max_edge", "10"], args + [str(src)] + flag,
                    args + flag + ["--air_point", "0", "0", "46"]]:
        with pytest.raises(SystemExit):
            main(invalid)
    manual = ["--max_edge", "12", "--refine_at", "24", "0", "24", "--radius", "7",
              "--local_edge", "2", "--out", str(out)]
    assert main(args + manual) == 0
    expected = out.read_bytes()
    assert main(args + manual + flag) == 0
    assert out.read_bytes() == expected


def test_axial_paths_crossing_or_inside_a_solid():
    from stl2bem._passages import _clear_paths

    v, t = box(2., 2., 2., 1)
    xy = np.array([[.1, .2], [1.1, .1]])
    for low, high in [(-2., 2.), (-.5, .5), (-2., .5), (0., 2.)]:
        np.testing.assert_array_equal(_clear_paths(v[t], xy, low, high), [False, True])
    for low, high in [(-3., -2.), (2., 3.)]:
        assert _clear_paths(v[t], xy, low, high).all()


def test_passage_report_in_a_blind_recess(tmp_path, capsys):
    from stl2bem import write_stl
    from stl2bem.prep import main

    v, t = _square_walls([(24, 0), (24, 48), (4, 48), (4, 45)])
    src = tmp_path / "blind.stl"
    write_stl(src, v[t])
    assert main([str(src), "--units", "mm", "--report_passages"]) == 0
    text = capsys.readouterr().out
    assert "inner rims 1, straight passage candidates 0" in text
    assert "may still be open" in text


def test_passage_report_after_voxelization(tmp_path, capsys):
    pytest.importorskip("skimage")
    from stl2bem import write_stl
    from stl2bem.prep import main

    v, t = _square_walls([(24, 0), (24, 48), (4, 48), (4, 44), (20, 44), (20, 4)])
    src, out = tmp_path / "port.stl", tmp_path / "merged.stl"
    write_stl(src, v[t])
    args = [str(src), "--units", "mm", "--out", str(out)]
    assert main(args + ["--pitch", "4"]) == 0
    expected = out.read_bytes()
    args.append("--report_passages")
    assert main(args + ["--pitch", "4"]) == 0
    assert "Some axial paths are blocked" in capsys.readouterr().out
    assert out.read_bytes() == expected
    with pytest.raises(SystemExit, match="air point 1"):
        main(args + ["--pitch", "8", "--air_point", "0", "0", "24"])
    assert "No sampled axial path remains" in capsys.readouterr().out
    assert out.read_bytes() == expected


def test_exterior_keeps_a_cup_and_an_object_in_its_open_cavity():
    v, faces = _square_walls([(1., -1.), (1., 1.), (.8, 1.), (.8, -.8)])
    u, r = icosphere(.2, 1)
    t = np.vstack((faces, r + len(v)))
    m = mesh_from_arrays(np.vstack((v, u)), t, exterior_only=True)
    np.testing.assert_array_equal(m.tris, t)
    assert m.info["removed_shells"] == 0


@pytest.mark.parametrize("width, thickness", [(4, 1), (8, 4), (12, 8)])
def test_gap_and_wall_samples(width, thickness):
    from scipy.spatial.transform import Rotation
    from stl2bem.prep import find_close_surfaces

    r = 24 - thickness
    v, t = _square_walls([(24, 0), (24, 48), (width/2, 48), (width/2, 48-thickness),
                          (r, 48-thickness), (r, thickness)])
    v = Rotation.from_rotvec([.2, -.6, .4]).apply(v) + [73, 87, -42]
    mesh = mesh_from_arrays(v.astype(np.float32).astype(float) / 1000, t)
    gaps, walls = find_close_surfaces(mesh, max_gap=.013, max_wall=.009)
    assert gaps.shape == (8, 2, 3) and len(walls) >= 32
    for samples, expected in ((gaps, width), (walls, thickness)):
        spans = np.linalg.norm(samples[:, 0] - samples[:, 1], axis=1)
        np.testing.assert_allclose(spans, expected / 1000, atol=2e-8)
    gaps, walls = find_close_surfaces(mesh, max_gap=(width - .1) / 1000)
    assert gaps.shape == walls.shape == (0, 2, 3)


def test_gap_search_stops_at_a_slanted_surface():
    from scipy.spatial.transform import Rotation
    from stl2bem.prep import find_close_surfaces

    v, f = box(.002, .002, .002, 1)
    u, t = box(.010, .010, .001, 1)
    u = Rotation.from_euler("x", 45, degrees=True).apply(u) + [0, 0, .006]
    pair = np.vstack((v, v + [0, 0, .012]))
    faces = np.vstack((f, f + len(v)))
    clear = mesh_from_arrays(pair, faces)
    gaps, _ = find_close_surfaces(clear, max_gap=.010)
    assert len(gaps) == 4
    blocked = mesh_from_arrays(np.vstack((pair, u)), np.vstack((faces, t + len(pair))))
    gaps, _ = find_close_surfaces(blocked, max_gap=.010)
    assert not len(gaps)
    reversed_body = mesh_from_arrays(pair, np.vstack((f, f[:, ::-1] + len(v))))
    with pytest.raises(ValueError, match="outward"):
        find_close_surfaces(reversed_body, max_gap=.010)


def test_gap_search_invalid_inputs():
    from stl2bem.prep import find_close_surfaces

    v, t = box(1., 1., 1., 1)
    mesh = mesh_from_arrays(v, t)
    for options in ({}, dict(max_gap=0), dict(max_wall=np.nan), dict(max_gap=np.inf)):
        with pytest.raises(ValueError, match="positive finite"):
            find_close_surfaces(mesh, **options)
    nested = mesh_from_arrays(np.vstack((v, v/2)), np.vstack((t, t + len(v))))
    for invalid in (nested, mesh_from_arrays(v, t[:-1])):
        with pytest.raises(ValueError, match="outer shells"):
            find_close_surfaces(invalid, max_wall=.1)


def test_gap_refinement_cli(tmp_path, capsys):
    from stl2bem import build_mesh, write_stl
    from stl2bem.prep import main

    v, t = _square_walls([(24, 0), (24, 48), (4, 48), (4, 44), (20, 44), (20, 4)])
    path, output = tmp_path / "housing.stl", tmp_path / "fine.stl"
    write_stl(path, v[t])
    args = [str(path), "--units", "mm", "--out", str(output)]
    settings = ["--max_edge", "9", "--local_edge", "1.5", "--radius", "2"]
    assert main(args + settings + ["--max_gap", "8", "--max_wall", "3"]) == 0
    report = capsys.readouterr().out
    assert "8 samples, minimum 8" in report and "No wall samples" in report
    mesh = build_mesh(output, units="mm", recenter="none", verbose=False)
    assert mesh.info["volume_m3"] == pytest.approx(46336e-9)
    faces = mesh.verts[mesh.tris]
    in_port = (np.abs(faces[:, :, :2]) <= .004001).all(axis=(1, 2))
    assert in_port.sum() > 8
    assert main(args + settings + ["--max_wall", "4", "--refine_at", "0", "0", "0"]) == 0
    assert "36 samples, minimum 4" in capsys.readouterr().out
    previous = output.read_bytes()
    for options in (settings + ["--max_gap", "7"], ["--max_edge", "9", "--max_gap", "8"],
                    ["--pitch", "2", "--max_wall", "4"]):
        with pytest.raises(SystemExit):
            main(args + options)
        assert output.read_bytes() == previous


def test_local_refinement_preserves_port_and_materials():
    from stl2bem import points_inside
    from stl2bem.prep import refine_mesh

    v, f = _square_walls([(24, 0), (24, 48), (4, 48), (4, 44), (20, 44), (20, 4)])
    raw = mesh_from_arrays(v * .001, np.vstack(([0, 0, 0], f)))
    coarse = refine_mesh(raw, .018)
    centers = np.array([[0., 0., .046], [.024, .01, .025]])
    local = refine_mesh(coarse, .018, centers=centers, local_edge=.002, radius=.006)
    assert len(raw.tris) < len(coarse.tris) < len(local.tris)
    assert local.info["open_edges"] == 0 and local.info["winding_consistent"]
    assert local.info["volume_m3"] == pytest.approx(raw.info["volume_m3"], rel=1e-12)
    air = np.array([[0., 0., .024], [.003, 0., .046], [.005, 0., .046]])
    inside = points_inside(air, local.verts, local.tris, use_gpu=False)
    np.testing.assert_array_equal(inside, [False, False, True])
    source = local.source_triangle_indices - 1
    np.testing.assert_allclose(local.normals, raw.normals[source], atol=1e-13)
    np.testing.assert_allclose(np.bincount(source, weights=local.areas), raw.areas, rtol=1e-12)
    faces = local.verts[local.tris]
    other = np.roll(faces, 1, axis=1)
    lengths = np.linalg.norm(faces - other, axis=2)
    assert lengths.max() <= .018 + 1e-12
    for point in centers:
        dist = np.linalg.norm(.5 * (faces + other) - point, axis=2)
        assert lengths[dist <= .006].max() <= .002 + 1e-12


def test_frequency_and_span_limits():
    from stl2bem.prep import find_close_surfaces, refine_mesh

    v, t = _square_walls([(24, 0), (24, 48), (4, 48), (4, 44), (20, 44), (20, 4)])
    mesh = mesh_from_arrays(v * .001, t)
    gaps, _ = find_close_surfaces(mesh, max_gap=.009)
    auto = refine_mesh(mesh, f_max=6000., c=324., spans=gaps, edges_per_span=4)
    manual = refine_mesh(mesh, .009, centers=gaps.reshape(-1, 3), local_edge=.002, radius=.002)
    capped = refine_mesh(mesh, .009, f_max=650., spans=gaps, edges_per_span=4)
    for result in (auto, capped):
        np.testing.assert_array_equal(result.tris, manual.tris)
        np.testing.assert_array_equal(result.verts, manual.verts)
        np.testing.assert_array_equal(result.source_triangle_indices,
                                      manual.source_triangle_indices)
    wave = refine_mesh(mesh, .02, f_max=8000.)
    assert wave.info["edge_max_m"] <= 343 / 48000
    assert wave.info["edge_max_m"] > .004


def test_overlapping_span_limits():
    from stl2bem.prep import _mark_spans
    from scipy.spatial import cKDTree

    # The nearest centre allows a longer edge than the one farther away.
    points = np.array([[0., 0., 0.], [.001, 0., 0.]])
    sizes = np.array([.004, .001])
    marked = np.array([False])
    _mark_spans(marked, points[:1], np.array([.002]), cKDTree(points), sizes, sizes)
    assert marked[0]
    rng = np.random.default_rng(87)
    points = rng.random((53, 3))
    mid = rng.random((1000, 3))
    length = rng.random(len(mid)) * .25
    sizes = rng.uniform(.02, .2, len(points))
    radii = rng.uniform(0., .2, len(points))
    marked = length > .22
    _mark_spans(marked, mid, length, cKDTree(points), sizes, radii)
    d = np.linalg.norm(mid[:, None] - points, axis=2)
    limit = sizes + .7 * np.maximum(d - radii, 0.)
    np.testing.assert_array_equal(marked, length > np.minimum(.22, limit.min(1)))


def test_span_search_on_offset_plates():
    from stl2bem.prep import find_close_surfaces, refine_mesh

    v, t = box(.04, .02, .004, 1)
    pair = mesh_from_arrays(np.vstack((v, v + [.036, 0, .010])), np.vstack((t, t + len(v))))
    gaps, _ = find_close_surfaces(pair, max_gap=.007)
    assert not len(gaps)
    gaps, _ = find_close_surfaces(refine_mesh(pair, .006), max_gap=.007)
    assert len(gaps)
    np.testing.assert_allclose(np.linalg.norm(gaps[:, 1] - gaps[:, 0], axis=1), .006)


def test_span_sizing_cli(tmp_path):
    from stl2bem import build_mesh, write_stl
    from stl2bem.prep import main

    v, t = _square_walls([(24, 0), (24, 48), (4, 48), (4, 44), (20, 44), (20, 4)])
    path, out = tmp_path / "input.stl", tmp_path / "output.stl"
    write_stl(path, v[t])
    args = [str(path), "--units", "mm", "--out", str(out)]
    settings = ["--f_max", "6000", "--c_sound", "324", "--max_gap", "9", "--edges_per_span", "4"]
    assert main(args + settings) == 0
    expected = out.read_bytes()
    assert build_mesh(out, units="mm", verbose=False).info["edge_max_m"] <= .009001
    assert main(args + ["--max_edge", "9", "--f_max", "650", "--max_gap", "9",
                        "--local_edge", "2", "--radius", "2"]) == 0
    assert out.read_bytes() == expected
    for invalid in (["--f_max", "0"], ["--f_max", "nan"], ["--max_edge", "8", "--c_sound", "320"],
                    ["--pitch", "2", "--f_max", "6000"],
                    ["--f_max", "6000", "--edges_per_span", "5"],
                    settings + ["--refine_at", "0", "0", "0"], settings + ["--local_edge", "2"],
                    settings + ["--max_triangles", "200"]):
        with pytest.raises(SystemExit):
            main(args + invalid)
        assert out.read_bytes() == expected


def test_refinement_keeps_the_coordinate_frame(tmp_path):
    from stl2bem import build_mesh, write_stl
    from stl2bem.prep import refine_mesh

    v, t = box(32, 24, 16, 1, center=(10., 20., 30.))
    path = tmp_path / "box.stl"
    write_stl(path, v[t])
    mesh = build_mesh(path, units="mm", verbose=False)
    result = refine_mesh(mesh, .01)
    np.testing.assert_array_equal(result.info["origin_shift"], mesh.info["origin_shift"])
    assert result.info["scale_to_m"] == .001
    assert result.info["edge_max_m"] <= .01 + 1e-12
    unchanged = refine_mesh(result, .01)
    np.testing.assert_array_equal(unchanged.tris, result.tris)
    np.testing.assert_array_equal(unchanged.source_triangle_indices, result.source_triangle_indices)


def test_refinement_cli(tmp_path, capsys):
    from stl2bem import build_mesh, write_stl
    from stl2bem.prep import main

    v, t = box(20, 20, 20, 1, center=(60., 0., 0.))
    path, output = tmp_path / "box.stl", tmp_path / "refined.stl"
    write_stl(path, v[t])
    args = [str(path), "--units", "mm", "--out", str(output)]
    options = ["--max_edge", "10", "--local_edge", "2", "--radius", "4",
               "--refine_at", "70", "0", "0", "--refine_at", "90", "0", "0"]
    assert main(args + options + ["--air_point", "71", "0", "0"]) == 0
    assert "Region 2 contains no edge midpoint" in capsys.readouterr().out
    result = build_mesh(output, units="mm", recenter="none", verbose=False)
    np.testing.assert_allclose(result.info["bbox_min"], [.05, -.01, -.01])
    assert result.info["edge_max_m"] <= .01 + 1e-12
    previous = output.read_bytes()
    for invalid in (options + ["--max_triangles", "24"], options + ["--air_point", "60", "0", "0"],
                    options + ["--keep_all"], ["--pitch", "1", "--local_edge", "1"],
                    ["--max_edge", "3", "--refine_at", "0", "0", "0"]):
        with pytest.raises(SystemExit):
            main(args + invalid)
        assert output.read_bytes() == previous


def test_refinement_requires_closed_mesh_and_valid_limits():
    from stl2bem.prep import refine_mesh

    v, t = box(.02, .02, .02, 1)
    with pytest.raises(ValueError, match="closed"):
        refine_mesh(mesh_from_arrays(v, t[:-1]), .01)
    m = mesh_from_arrays(v, t)
    for h in [0., -1., np.nan, np.inf]:
        with pytest.raises(ValueError, match="max_edge"):
            refine_mesh(m, h)
    for options in (dict(local_edge=.001), dict(radius=-1.), dict(max_triangles=-1),
                    dict(centers=[[0., 0., np.nan]], local_edge=.001),
                    dict(spans=[], edges_per_span=6), dict(edges_per_span=4),
                    dict(f_max=np.inf), dict(f_max=600., c=0.),
                    dict(spans=[[[0., 0., 0.], [0., 0., 0.]]], edges_per_span=4),
                    dict(spans=[[[0., 0., 0.], [0., 0., .002]]], edges_per_span=0),
                    dict(centers=[[0., 0., 0.]], local_edge=.02)):
        with pytest.raises(ValueError):
            refine_mesh(m, .01, **options)


@pytest.mark.parametrize("blind", [False, True])
def test_refinement_air_point_requires_exterior_air(tmp_path, blind):
    from stl2bem import write_stl
    from stl2bem.prep import main

    # Both openings are 8 mm wide. The blind recess leaves a 1 mm partition.
    rings = [(24, 0), (24, 48), (4, 48)]
    if blind:
        v, f = _square_walls(rings + [(4, 45)])
        u, t = box(40, 40, 40, 1, center=(0., 0., 24.))
        facets = np.vstack((v[f], u[t[:, ::-1]]))
    else:
        v, f = _square_walls(rings + [(4, 44), (20, 44), (20, 4)])
        facets = v[f]
    path, out = tmp_path / "housing.stl", tmp_path / "refined.stl"
    write_stl(path, facets)
    args = [str(path), "--units", "mm", "--max_edge", "12", "--out", str(out),
            "--air_point", "0", "0", "46"]
    assert main(args) == 0
    saved = out.read_bytes()
    args += ["--air_point", "0", "0", "24"]
    if blind:
        with pytest.raises(SystemExit, match="air point 2.*enclosed"):
            main(args)
        assert out.read_bytes() == saved
    else:
        assert main(args) == 0


def test_prep_warns_when_a_port_closes(tmp_path, capsys):
    pytest.importorskip("skimage")
    from stl2bem import write_stl
    from stl2bem.prep import main

    v, f = _square_walls([(24, 0), (24, 48), (2, 48), (2, 44), (20, 44), (20, 4)])
    path = tmp_path / "port.stl"
    out = tmp_path / "prepared.stl"
    write_stl(path, v[f])
    args = [str(path), "--units", "mm", "--out", str(out)]
    assert main(args + ["--pitch", "4"]) == 0
    assert "filled air" in capsys.readouterr().out
    probes = ["--air_point", "0", "0", "60", "--air_point", "0", "0", "24"]
    assert main(args + ["--pitch", "2"] + probes) == 0
    assert "2 points outside" in capsys.readouterr().out
    saved = out.read_bytes()
    with pytest.raises(SystemExit, match="air point 2"):
        main(args + ["--pitch", "4"] + probes)
    assert out.read_bytes() == saved


def test_voxel_union_checks_both_chambers():
    pytest.importorskip("skimage")
    from pathlib import Path
    from stl2bem import read_stl
    from stl2bem.prep import voxel_union

    path = Path(__file__).resolve().parents[1] / "examples" / "devices" / "coupled.stl"
    if not path.exists():
        pytest.skip("coupled cavity example not installed")
    triangles, _ = read_stl(path)
    # The inlet reaches the upper chamber even when the connecting bore closes.
    points = [[0., 0., 50.], [0., 0., 17.]]
    _, _, info = voxel_union([triangles], 2., air_points=points)
    assert len(info["air_clearance"]) == 2 and min(info["air_clearance"]) > 0
    with pytest.raises(ValueError, match="air point 2"):
        voxel_union([triangles], 4., air_points=points)


def test_prep_through_hole_and_air_clearance(capsys):
    pytest.importorskip("skimage")
    from stl2bem.prep import prep_report, voxel_union

    v, f = _square_walls([(12, 0), (12, 24), (2, 24), (2, 0)], through=True)
    body = v[f]
    fine = voxel_union([body], 1., air_points=[[0., 0., 12.]])
    assert fine[2]["air_clearance"][0] > 0
    assert fine[2]["input_handles"] == fine[2]["output_handles"] == 1
    coarse = voxel_union([body], 4.)
    prep_report(*coarse)
    assert "Through holes changed from 1 to 0" in capsys.readouterr().out
    with pytest.raises(ValueError, match="on or inside"):
        voxel_union([body], 4., air_points=[coarse[0][0]])


def test_prep_separate_parts_and_invalid_inputs(capsys):
    pytest.importorskip("skimage")
    from stl2bem.prep import prep_report, voxel_union

    v, f = box(6, 6, 6, 1)
    parts = [v[f], v[f] + [20, 0, 0]]
    result = voxel_union(parts, 1., keep_largest=False)
    assert result[2]["n_bodies"] == 2 and result[2]["input_handles"] is None
    prep_report(*result)
    assert "only the largest" not in capsys.readouterr().out
    with pytest.raises(ValueError, match="air point 1"):
        voxel_union(parts, 1., keep_largest=False, air_points=[[20, 0, 0]])
    for pitch in [0, -1, np.inf, np.nan]:
        with pytest.raises(ValueError, match="pitch"):
            voxel_union(parts, pitch)
    for points in [[], [1., 2., 3.], [[0, 0, np.nan]]]:
        with pytest.raises(ValueError, match="air_points"):
            voxel_union(parts, 1., air_points=points)


@pytest.mark.parametrize("offset", [.07, .09])
def test_exterior_rejects_touching_and_crossing_shells(offset):
    v, t = icosphere(.1, 1)
    u, r = icosphere(.03, 1, center=(offset, 0., 0.))
    with pytest.raises(ValueError, match="touch or cross"):
        mesh_from_arrays(np.vstack((v, u)), np.vstack((t, r + len(v))), exterior_only=True)


def test_exterior_cli(tmp_path, capsys):
    from stl2bem import write_stl
    from stl2bem.run import main

    v, t = box(.1, .1, .1, 2)
    path = tmp_path / "walls.stl"
    write_stl(path, np.vstack((v[t], .8 * v[t[:, ::-1]])))
    args = ["--stl", str(path), "--units", "m", "--exterior_only", "--dry_run",
            "--n_receivers", "2", "--no_chief", "--backend", "numpy", "--out", str(tmp_path)]
    assert main(args) == 0
    assert "enclosed shells removed: 1" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(args + ["--allow_open_mesh"])


def test_resume_refuses_other_settings(tmp_path):
    m = mesh_from_arrays(*icosphere(0.05, 1))
    kw = dict(receivers=np.array([[0.1, 0.0, 0.0]]), use_chief=False, backend="numpy",
              verbose=False)
    doa = np.array([[1.0, 0, 0]])
    fn = str(tmp_path / "r.h5")
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0, 600.0], doa, fn, **kw)
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0, 600.0], doa, fn,
                resume=True, **kw)
    with pytest.raises(ValueError, match="freqs"):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0, 700.0], doa, fn,
                    resume=True, **kw)
    with pytest.raises(ValueError, match="formulation"):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0, 600.0], doa, fn,
                    resume=True, formulation="burton-miller", **kw)
    # same shapes, other problem: speed of sound, a moved mesh, the integration rule order
    with pytest.raises(ValueError, match="speed of sound"):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0, 600.0], doa, fn,
                    resume=True, c=340.0, **kw)
    with pytest.raises(ValueError, match="mesh"):
        solve_table(m.verts * 1.01, m.tris, m.centroids * 1.01, m.normals, m.areas * 1.0201,
                    [500.0, 600.0], doa, fn, resume=True, **kw)
    with pytest.raises(ValueError, match="dyn_quad"):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0, 600.0], doa, fn,
                    resume=True, dyn_quad=3, **kw)
    import h5py
    with h5py.File(fn, "a") as f:  # a table written before the fingerprint existed
        del f.attrs["setup_sha256"]
    with pytest.raises(ValueError, match="fingerprint"):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0, 600.0], doa, fn,
                    resume=True, **kw)


def test_no_chief_points_when_none_are_asked_for():
    m = mesh_from_arrays(*icosphere(0.05, 2))
    assert chief_points(m, n=0, use_gpu=False, verbose=False).shape == (0, 3)
    assert chief_points(m, n=-1, use_gpu=False, verbose=False).shape == (0, 3)


def test_chief_point_count_grows_with_ka():
    """k_max raises the number of points to 0.25 (k R)^2 (R = depth of the body) and leaves the
    points unchanged where that is below n.
    """
    from stl2bem.chief import PER_KR2, _nearest_surface_dist
    m = mesh_from_arrays(*icosphere(0.1, 3))
    base = chief_points(m, n=20, seed=0, use_gpu=False, verbose=False)
    assert np.array_equal(base, chief_points(m, n=20, seed=0, use_gpu=False, verbose=False,
                                             k_max=10.0))
    k = 200.0                                                        # ka = 20
    pts = chief_points(m, n=20, seed=0, use_gpu=False, verbose=False, k_max=k)
    depth = _nearest_surface_dist(np.zeros((1, 3)), m.centroids)[0]  # about the radius
    # deepest candidate is random
    assert PER_KR2 * (k * 0.8 * depth) ** 2 <= len(pts) <= PER_KR2 * (k * depth) ** 2 + 1
    assert _nearest_surface_dist(pts, m.centroids).min() >= 0.75 * m.info["edge_mean_m"]


def test_chief_needs_as_many_points_as_the_multiplicity(tmp_path):
    """At the 5-fold irregular frequency of a sphere (first zero of j_2, ka = 5.7635) three CHIEF
    points cannot remove the non-uniqueness (each row removes one direction of the null space); the
    automatic count can.
    """
    from stl2bem import surface_receivers
    a = 0.1
    m = mesh_from_arrays(*icosphere(a, 3))
    mics = np.random.default_rng(0).normal(size=(24, 3))
    mics = a * mics / np.linalg.norm(mics, axis=1, keepdims=True)
    rec, elem, _ = surface_receivers(mics, m, verbose=False)
    doa = np.array([[1.0, 0, 0], [0, 0.6, 0.8], [0.3, -0.5, 0.81]])
    ka = 5.7635 + np.arange(0.0, 0.0601, 0.006)  # the discrete dip lies a little above
    freqs = ka * 343 / (2 * np.pi * a)
    k_max = 2 * np.pi * freqs.max() / 343
    err = {}
    for name, pts in (("3", chief_points(m, n=3, seed=0, use_gpu=False, verbose=False)),
                      ("auto", chief_points(m, n=20, seed=0, use_gpu=False, verbose=False,
                                            k_max=k_max))):
        fn = tmp_path / f"{name}.h5"
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, freqs, doa, str(fn),
                    receivers=rec, receiver_elements=elem, chief_points=pts, backend="numpy",
                    precision="double", verbose=False)
        p = load_table(fn).p
        ref = np.stack([rigid_sphere(2 * np.pi * f / 343, a, mics, doa) for f in freqs], axis=-1)
        err[name] = float((np.linalg.norm(p - ref, axis=(0, 1))
                           / np.linalg.norm(ref, axis=(0, 1))).max())
    assert err["3"] > 0.05 and err["auto"] < 0.02, err



def _two_spheres(a, gap, sub):
    v, t = icosphere(a, sub)
    return mesh_from_arrays(np.vstack([v, v + [2 * a + gap, 0, 0]]), np.vstack([t, t + len(v)]))


def test_chief_parts_rule_counts_every_thick_part(tmp_path):
    """rule="parts" counts the points per thick part: one sphere gets the count of the default rule
    up to the sampled depth, two spheres about twice that, half in each; the default rule is
    unchanged; a thin wall gets none; solve_table(chief_rule="parts") places the same points.
    """
    import h5py
    from stl2bem.shapes import plate
    k = 100.0                                                        # ka = 10
    one, two = mesh_from_arrays(*icosphere(0.1, 3)), _two_spheres(0.1, 0.05, 3)
    d1 = chief_points(one, n=20, seed=0, use_gpu=False, verbose=False, k_max=k)
    assert np.array_equal(d1, chief_points(one, n=20, seed=0, use_gpu=False, verbose=False,
                                           k_max=k, rule="depth"))
    p1 = chief_points(one, n=20, seed=0, use_gpu=False, verbose=False, k_max=k, rule="parts")
    p2 = chief_points(two, n=20, seed=0, use_gpu=False, verbose=False, k_max=k, rule="parts")
    assert len(d1) <= len(p1) <= 2 * len(d1)
    assert 1.6 * len(p1) <= len(p2) <= 2.4 * len(p1)
    left = int((p2[:, 0] < 0.125).sum())
    assert abs(left - len(p2) / 2) <= 0.15 * len(p2)
    assert len(chief_points(two, n=20, seed=0, use_gpu=False, verbose=False, k_max=k)) == len(d1)
    thin = mesh_from_arrays(*plate(0.1, 0.1, 0.004, 0.006))
    assert len(chief_points(thin, n=10, seed=0, use_gpu=False, verbose=False, k_max=k,
                            rule="parts")) == 0
    with pytest.raises(ValueError):
        chief_points(one, rule="volume", use_gpu=False, verbose=False)
    rec, doa = np.array([[0.4, 0.0, 0.0]]), np.array([[1.0, 0, 0]])
    f = [k * 343 / (2 * np.pi)]
    solve_table(two.verts, two.tris, two.centroids, two.normals, two.areas, f, doa,
                str(tmp_path / "a.h5"), receivers=rec, backend="numpy", precision="double",
                verbose=False, chief_rule="parts")
    with h5py.File(tmp_path / "a.h5") as fh:
        assert np.allclose(fh["chief_points"][:], p2, atol=1e-6)


def test_chief_parts_rule_reports_no_points(capsys):
    """rule="parts" says why when every part is too thin to get CHIEF points."""
    from stl2bem.shapes import plate
    thin = mesh_from_arrays(*plate(0.1, 0.1, 0.004, 0.006))
    pts = chief_points(thin, n=10, seed=0, min_clearance=0.0, use_gpu=False, k_max=100.0,
                       rule="parts")
    assert len(pts) == 0
    assert "every part is too thin" in capsys.readouterr().out


def test_chief_parts_rule_removes_coinciding_eigenvalues(tmp_path):
    """Two equal spheres have every interior eigenvalue twice: at the 5-fold one of j_2
    (ka = 5.7635) the default rule with n = 5 places 5 points (2-3 per sphere) and fails (33 %),
    rule="parts" counts each sphere (20 points, 10 per sphere) and removes it (1.5 %; reference:
    Burton-Miller on the same mesh).
    """
    from stl2bem import surface_receivers
    a = 0.1
    m = _two_spheres(a, 0.05, 3)
    rng = np.random.default_rng(0)
    mics = rng.normal(size=(24, 3))
    mics = a * mics / np.linalg.norm(mics, axis=1, keepdims=True)
    mics[12:, 0] += 2 * a + 0.05
    rec, elem, _ = surface_receivers(mics, m, verbose=False)
    doa = np.array([[1.0, 0, 0], [0, 0.6, 0.8], [0.3, -0.5, 0.81]])
    freqs = (5.7635 + np.arange(0.0, 0.0601, 0.012)) * 343 / (2 * np.pi * a)
    k_max = 2 * np.pi * freqs.max() / 343
    kw = dict(receivers=rec, receiver_elements=elem, backend="numpy", precision="double",
              verbose=False)
    p = {}
    for name, extra in (("bm", dict(formulation="burton-miller")),
                        ("depth", dict(chief_points=chief_points(m, n=5, seed=0, use_gpu=False,
                                                                 verbose=False, k_max=k_max))),
                        ("parts", dict(chief_points=chief_points(m, n=5, seed=0, use_gpu=False,
                                                                 verbose=False, k_max=k_max,
                                                                 rule="parts")))):
        fn = tmp_path / f"{name}.h5"
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, freqs, doa, str(fn),
                    **kw, **extra)
        p[name] = load_table(fn).p
    err = {n: float((np.linalg.norm(p[n] - p["bm"], axis=(0, 1))
                     / np.linalg.norm(p["bm"], axis=(0, 1))).max())
           for n in ("depth", "parts")}
    assert err["depth"] > 0.05 and err["parts"] < 0.03, err

def test_estimate_cost_picks_the_solve_like_solve_table():
    from stl2bem import estimate_cost
    # 8 receivers, 6,840 directions: per receiver; 8 x 10,800 rows over a 0.5 MB budget, or more
    # receivers than directions: per direction
    assert estimate_cost(10800, 20, 6840, 2, 8, 4096, gpu=True)["adjoint"]
    assert not estimate_cost(10800, 20, 6840, 2, 8, 4096, gpu=True, budget_mb=0.5)["adjoint"]
    assert not estimate_cost(10800, 20, 6840, 2, 7000, 4096, gpu=True)["adjoint"]
    # blocks of 256 directions: the matrix phase sets the peak for both formulations
    chief = estimate_cost(10800, 20, 6840, 2, 8, 256, gpu=True)["memory_gb"]
    bm = estimate_cost(10800, 20, 6840, 2, 8, 256, gpu=True,
                       formulation="burton-miller")["memory_gb"]
    N = 10800  # Burton-Miller: + 8 N^2 (hypersingular matrix), no CHIEF rows, no QR workspace
    assert np.isclose(bm - chief, (8 * N * N - 8 * 20 * N - 4096 * (N + 20)) / 1e9)


def test_estimate_cost_per_receiver_is_the_larger_phase():
    """Per receiver, solve_table frees the factorized matrix before it evaluates the directions, so
    the memory estimate is the larger of the two phases, not their sum: at 24,000 elements and point
    sources in blocks of 256 or 1,024 the matrix phase (the same for both blocks), at 15,000
    elements and blocks of 4,096 point sources the direction phase (POINT_FIELD_BYTES per entry).
    Per direction both stay allocated together.
    """
    from stl2bem import estimate_cost
    from stl2bem.bem_core import POINT_FIELD_BYTES
    kw = dict(n_chief=20, n_doa=11950, n_freq=1, n_panel=2, gpu=True, adjoint=True,
              incidence="point")
    N, M = 24000, 24020
    a, b = (estimate_cost(N, doa_chunk=c, **kw)["memory_gb"] for c in (256, 1024))
    assert a == b == pytest.approx(0.7 + (8 * M * N + 4096 * M + 16 * 2 * N) / 1e9)
    N, M = 15000, 15020
    c = estimate_cost(N, doa_chunk=4096, **kw)["memory_gb"]
    assert c == pytest.approx(0.7 + (8 * 2 * M + POINT_FIELD_BYTES * N * 4096) / 1e9)
    per_dir = estimate_cost(N, doa_chunk=4096, **{**kw, "adjoint": False})["memory_gb"]
    assert per_dir > c + 8 * M * N / 1e9
    # CPU: the factorization (single-precision matrix, its double-precision copy and Gram matrix) or
    # the directions
    cpu = estimate_cost(N, doa_chunk=4096, **{**kw, "gpu": False})["memory_gb"]
    assert cpu == pytest.approx(0.5 + (8 * M * N + 32 * N * N + 16 * 2 * N + 8 * 2 * 11950) / 1e9)


def test_estimate_and_solve_table_agree_at_the_budget_boundary(tmp_path):
    """Per receiver while the R x N rows fit budget_mb, per direction just below it: estimate_cost
    and solve_table make the same choice.
    """
    import h5py
    from stl2bem import estimate_cost
    m = mesh_from_arrays(*icosphere(0.05, 1))
    rec = np.array([[0.1, 0.0, 0.0], [0.0, 0.1, 0.0]])
    doa = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    need_mb = len(rec) * len(m.tris) * 8 / 2 ** 20
    for budget, expect in ((need_mb, True), (need_mb * (1 - 1e-6), False)):
        fn = tmp_path / f"b{expect}.h5"
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0], doa, str(fn),
                    receivers=rec, use_chief=False, backend="numpy", verbose=False,
                    budget_mb=budget)
        with h5py.File(fn) as f:
            assert bool(f.attrs["adjoint"]) == expect
        assert estimate_cost(len(m.tris), 0, len(doa), 1, len(rec), 4096, gpu=False,
                             budget_mb=budget)["adjoint"] == expect


def test_load_checks_only_selected_frequencies(tmp_path):
    import h5py

    path = tmp_path / "partial.h5"
    with h5py.File(path, "w") as f:
        f["p"] = np.ones((1, 1, 3), np.complex64)
        f["positions"] = np.zeros((1, 3))
        f["doa_grid"] = [[1., 0., 0.]]
        f["freqs"] = [0., 500., 1000.]
    assert load_table(path).p.shape == (1, 1, 3)
    with h5py.File(path, "r+") as f:
        f["freq_done"] = [1, 1, 0]
    assert load_table(path, band=(0., 500.)).p.shape == (1, 1, 2)
    with pytest.raises(ValueError, match="incomplete.*1000"):
        load_table(path)
    with h5py.File(path, "r+") as f:
        f["freq_done"][2] = 1
        f["p"][0, 0, 2] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        load_table(path)
    assert load_table(path, band=(500., 500.)).p.shape == (1, 1, 1)


def test_sofa_rejects_incomplete_table(tmp_path):
    import h5py
    pytest.importorskip("sofar")
    from stl2bem.sofa import main

    path = tmp_path / "incomplete.h5"
    with h5py.File(path, "w") as f:
        f["p"] = np.zeros((1, 1, 1), np.complex64)
        f["positions"] = np.zeros((1, 3))
        f["doa_grid"] = [[1., 0., 0.]]
        f["freqs"] = [500.]
        f["freq_done"] = [0]
    with pytest.raises(SystemExit, match="incomplete.*500"):
        main([str(path)])
    assert not path.with_suffix(".sofa").exists()


def test_resume_continues_an_interrupted_table(tmp_path):
    """A table cut off after its first frequency is completed by resume and equals the uninterrupted
    one; a change of the frequencies inside the old comparison tolerance is refused; extra_metadata
    cannot replace the fingerprint.
    """
    import h5py
    m = mesh_from_arrays(*icosphere(0.05, 1))
    kw = dict(receivers=np.array([[0.1, 0.0, 0.0], [0.0, 0.0, 0.1]]), use_chief=False,
              backend="numpy", verbose=False, extra_metadata={"setup_sha256": "not the solver's"})
    doa = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    freqs = [300.0, 500.0, 700.0]
    full, cut = str(tmp_path / "full.h5"), str(tmp_path / "cut.h5")
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, freqs, doa, full, **kw)
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, freqs, doa, cut, **kw)
    with h5py.File(cut, "a") as f:                      # as if stopped after the first frequency
        assert f.attrs["setup_sha256"] != "not the solver's"
        f["p"][:, :, 1:] = 0
        f["freq_done"][1:] = 0
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, freqs, doa, cut,
                resume=True, **kw)
    assert np.array_equal(load_table(cut).p, load_table(full).p)
    with pytest.raises(ValueError, match="frequencies"):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas,
                    [300.0, 500.0, 700.0 * (1 + 1e-7)], doa, cut, resume=True, **kw)


def test_command_line_without_chief_points(tmp_path):
    """--n_chief 0 solves with the CBIE alone: no CHIEF points in the table."""
    import h5py
    from stl2bem import write_stl
    from stl2bem.run import main
    v, t = icosphere(0.05, 2)
    stl, mics = tmp_path / "s.stl", tmp_path / "mics.csv"
    write_stl(stl, 1000 * v[t])
    np.savetxt(mics, [[50.0, 0, 0], [0, 50.0, 0]], delimiter=",")
    main(["--stl", str(stl), "--mics", str(mics), "--units", "mm", "--out", str(tmp_path / "out"),
          "--backend", "numpy", "--n_chief", "0", "--fs", "2000", "--nfft", "4", "--n_az", "8",
          "--n_el", "3"])
    tables = list((tmp_path / "out").glob("*.h5"))
    assert len(tables) == 1 and "_cbie_" in tables[0].name
    with h5py.File(tables[0]) as f:
        assert not bool(f.attrs["use_chief"]) and "chief_points" not in f


def test_command_line_needs_units(tmp_path):
    from stl2bem.run import main
    with pytest.raises(SystemExit):
        main(["--stl", str(tmp_path / "x.stl"), "--out", str(tmp_path)])


def test_frequency_chunks_resume(tmp_path):
    """A large direction grid can be read by receiver and resumed by frequency."""
    import h5py
    from stl2bem import spherical_doa_grid

    mesh = mesh_from_arrays(*icosphere(0.05, 0))
    grid, _, _ = spherical_doa_grid(512, 4)
    path = tmp_path / "chunked.h5"
    args = (mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
            [0., 400., 800.], grid, path)
    opts = dict(panel_indices=[0, 1], backend="numpy", use_chief=False, verbose=False)
    solve_table(*args, **opts)
    with h5py.File(path, "r+") as f:
        assert f["p"].chunks[-1] == 1
        expected = f["p"][:]
        f["freq_done"][1] = 0
        f["p"][:, :, 1] = np.nan
    solve_table(*args, resume=True, **opts)
    np.testing.assert_array_equal(load_table(path).p, expected)


def test_command_line(tmp_path):
    """The stl2bem command: dry run, then a small solve that writes a readable table."""
    from stl2bem import write_stl
    from stl2bem.run import main
    v, t = icosphere(0.05, 2)
    stl, mics = tmp_path / "s.stl", tmp_path / "mics.csv"
    write_stl(stl, 1000 * v[t])
    np.savetxt(mics, [[50.0, 0, 0], [0, 50.0, 0], [0, 0, -50.0]], delimiter=",")
    common = ["--stl", str(stl), "--mics", str(mics), "--units", "mm", "--out",
              str(tmp_path / "out"), "--backend", "numpy", "--n_chief", "8", "--fs", "2000",
              "--nfft", "4", "--n_az", "8", "--n_el", "3"]
    main(common + ["--dry_run"])
    main(common + (["--free_field", "--sofa"] if _has("sofar") else []))
    tables = sorted((tmp_path / "out").glob("*.h5"))
    assert tables
    tab = load_table([t for t in tables if "free_field" not in t.name][0])
    assert tab.p.shape[0] == 3 and np.isfinite(tab.p).all()
    if _has("sofar"):
        assert len(list((tmp_path / "out").glob("*.sofa"))) == 2
    main(common + ["--source_distance", "0.3", "--free_field"])  # near-field sources
    near = [t for t in (tmp_path / "out").glob("*_r0.3m_*.h5") if "free_field" not in t.name]
    assert len(near) == 1
    tn = load_table(near[0])
    assert tn.sources is not None and np.allclose(np.linalg.norm(tn.sources, axis=1), 0.3)
    with pytest.raises(SystemExit):
        main(common + ["--source_distance", "0.01", "--dry_run"])  # inside the sphere


def _has(module):
    import importlib.util
    return importlib.util.find_spec(module) is not None


def test_sofa_export(tmp_path):
    """A table written as SOFA (GeneralTF) reads back with the same values, directions and
    receivers.
    """
    sf = pytest.importorskip("sofar")
    from stl2bem.analysis import Table
    from stl2bem.sofa import write_sofa
    rng = np.random.default_rng(1)
    doa = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [-0.6, 0, 0.8]])
    pos = rng.normal(size=(3, 3)) * 0.05
    freqs = np.array([0.0, 500.0, 1000.0])
    p = rng.normal(size=(3, 4, 3)) + 1j * rng.normal(size=(3, 4, 3))
    fn = write_sofa(Table(p, doa, freqs, pos, {"body_id": "test"}), tmp_path / "t.sofa")
    s = sf.read_sofa(str(fn))
    assert s.GLOBAL_SOFAConventions == "GeneralTF"
    assert np.allclose(s.Data_Real + 1j * s.Data_Imag, p.transpose(1, 0, 2))
    assert np.allclose(s.N, freqs) and np.allclose(s.ReceiverPosition, pos)
    az, el = np.radians(s.SourcePosition[:, 0]), np.radians(s.SourcePosition[:, 1])
    assert np.allclose(np.column_stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az),
                                        np.sin(el)]), doa)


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
    common = dict(chief_points=chief_points(m, n=8, seed=0, use_gpu=False, verbose=False),
                  backend="numpy", precision="double", verbose=False, **kw)
    if case == "cbie":
        common.pop("chief_points")
    p = {}
    for adj in ("auto", False):
        fn = tmp_path / f"{adj}.h5"
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [600.0, 1400.0], d, str(fn),
                    adjoint=adj, **common)
        with h5py.File(fn) as f:
            assert bool(f.attrs["adjoint"]) == (adj == "auto")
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


def test_command_line_frequencies_are_the_fft_bins_also_for_odd_nfft(tmp_path):
    from stl2bem import write_stl
    from stl2bem.run import main
    v, t = icosphere(0.05, 1)
    stl, mics = tmp_path / "s.stl", tmp_path / "mics.csv"
    write_stl(stl, 1000 * v[t])
    np.savetxt(mics, [[50.0, 0, 0], [0, 50.0, 0]], delimiter=",")
    main(["--stl", str(stl), "--mics", str(mics), "--units", "mm", "--out", str(tmp_path / "out"),
          "--backend", "numpy", "--no_chief", "--fs", "2000", "--nfft", "5", "--n_az", "4",
          "--n_el", "3"])
    tab = load_table(next((tmp_path / "out").glob("*.h5")))
    assert np.allclose(tab.freqs, [0.0, 400.0, 800.0])
    with pytest.raises(SystemExit):
        main(["--stl", str(stl), "--mics", str(mics), "--units", "mm", "--out",
              str(tmp_path / "out"), "--doa_chunk", "0", "--dry_run"])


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


@pytest.mark.parametrize("adjoint", [True, False])
def test_surface_receivers_do_not_depend_on_the_evaluation_height(tmp_path, adjoint):
    """The corrected surface value holds at zero height and its error grows linearly with the
    height. With the receiver rows from double-precision coordinates a nanometre works in single
    precision too: the table no longer depends on the height, solved per receiver or per direction.
    """
    from stl2bem import spherical_doa_grid, surface_receivers
    a = 0.1
    m = mesh_from_arrays(*icosphere(a, 2))
    mics = np.random.default_rng(0).normal(size=(4, 3))
    mics = a * mics / np.linalg.norm(mics, axis=1, keepdims=True)
    doa = spherical_doa_grid(12, 5)[0]
    pts = chief_points(m, n=8, seed=0, use_gpu=False, verbose=False)
    p = {}
    for precision, offset in (("double", 1e-11), ("double", 1e-9), ("single", 1e-9),
                              ("double", 1e-6)):
        rec, w, _ = surface_receivers(mics, m, offset=offset, verbose=False)
        fn = tmp_path / f"{precision}{offset}.h5"
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [3000.0], doa, str(fn),
                    receivers=rec, receiver_elements=w, chief_points=pts, backend="numpy",
                    precision=precision, verbose=False, adjoint=adjoint)
        p[precision, offset] = load_table(fn).p
    ref = p["double", 1e-11]
    scale = np.abs(ref).max()
    assert np.abs(p["double", 1e-9] - ref).max() < 1e-5 * scale  # linear in the height: 1.6e-6 here
    assert np.abs(p["single", 1e-9] - ref).max() < 3e-5 * scale  # single precision, same height
    assert np.abs(p["double", 1e-6] - ref).max() > 1e-4 * scale  # the height of 0.2.1: visibly off


def test_default_surface_height_is_one_nanometre():
    import inspect
    from stl2bem import project_to_surface, surface_receivers
    from stl2bem.run import build_parser
    assert inspect.signature(surface_receivers).parameters["offset"].default == 1e-9
    assert inspect.signature(project_to_surface).parameters["offset"].default == 1e-9
    args = build_parser().parse_args(["--stl", "x.stl", "--units", "mm"])
    assert args.surface_offset == 1e-9


def _box_edge_points():
    """A face point, a point on an edge between two elements of one face, a point on an edge of the
    body and a vertex of the body, on a 0.2 x 0.1 x 0.05 m box with 4 divisions per side (centred at
    the origin).
    """
    return np.array([[0.0213, 0.0117, 0.025], [0.0, 0.0117, 0.025], [0.0213, -0.05, 0.025],
                     [0.1, -0.05, 0.025]])


def test_surface_receiver_weights_on_faces_edges_and_vertices():
    """Solid-angle fractions S of the elements under a surface point: 1/2 inside a face (also on an
    edge between two elements of a flat face), 1/4 on a 90-degree edge, 1/8 at a box vertex; weights
    s_j / (1 - S), so that the corrected value (1 + sum w) rep - sum w p_j is 2 rep - p_j inside an
    element. The limits agree with the solid angles at the evaluation point 1 nm above.
    """
    from stl2bem import surface_receivers
    from stl2bem.panels import solid_angle, tangent_solid_angle_fraction
    m = mesh_from_arrays(*box(0.2, 0.1, 0.05, 4))
    rec, (idx, w), _ = surface_receivers(_box_edge_points(), m, verbose=False)
    S = 1 - 1 / (1 + w.sum(axis=1))
    assert np.allclose(S, [0.5, 0.5, 0.25, 0.125], atol=1e-12)
    # inside an element: exactly 2 rep - p_j
    assert w[0].tolist()[:1] == [1.0] and np.all(w[0, 1:] == 0)
    v = m.verts[m.tris]
    tol = 1e-7 * float(np.linalg.norm(m.verts.max(0) - m.verts.min(0)))
    for r in range(len(rec)):
        j = np.unique(idx[r])
        u = m.normals[idx[r, 0]]
        q = rec[r] - 1e-9 * u
        lim = [tangent_solid_angle_fraction(q, u, v[t], m.normals[t], tol) for t in j]
        at_x = -solid_angle(rec[r], v[j, 0], v[j, 1], v[j, 2]) / (4 * np.pi)
        assert np.allclose(lim, at_x, atol=1e-6)


@pytest.mark.parametrize("adjoint", [True, False])
@pytest.mark.parametrize("coated_top", [False, True])
def test_corrected_value_on_an_edge_and_a_vertex_is_the_general_form(tmp_path, adjoint, coated_top):
    """On an edge or a vertex of the body the corrected value is (rep - sum_j s_j p_j) / (1 - S):
    rebuilt here from the plain representation at the same evaluation points and the element values
    of the touching elements.
    """
    from stl2bem import surface_receivers
    m = mesh_from_arrays(*box(0.2, 0.1, 0.05, 4))
    rec, (idx, w), _ = surface_receivers(_box_edge_points(), m, verbose=False)
    materials = {}
    if coated_top:
        materials = dict(rho=1.2, impedance=600 - 150j,
                         material_ids=(m.normals[:, 2] > 0).astype(int))
    doa = np.array([[0.48, -0.62, 0.62], [-0.3, 0.2, -0.93]])
    doa /= np.linalg.norm(doa, axis=1, keepdims=True)
    pts = chief_points(m, n=8, seed=0, use_gpu=False, verbose=False)

    def table(name, **kw):
        fn = tmp_path / f"{name}.h5"
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [1500.0], doa, str(fn),
                    chief_points=pts, backend="numpy", precision="double", verbose=False,
                    adjoint=adjoint, **materials, **kw)
        return load_table(fn).p[:, :, 0].astype(np.complex128)
    corr = table("corr", receivers=rec, receiver_elements=(idx, w))
    rep = table("rep", receivers=rec)
    pj = table("pj", panel_indices=idx.ravel()).reshape(*idx.shape, len(doa))
    scale = 1 + w.sum(axis=1)
    general = scale[:, None] * rep - np.einsum("rk,rkd->rd", w, pj)
    assert np.abs(corr - general).max() < 1e-6 * np.abs(corr).max()
    assert np.allclose(scale, [2.0, 2.0, 4 / 3, 8 / 7])


def _l_block(n=4):
    """L-shaped block: 0.2 x 0.2 x 0.12 m minus the quadrant x > 0, y > 0 (a concave edge along z
    at x = y = 0), n squares per 0.1 m and 5 along z, each split into two triangles.
    Returns (verts, tris).
    """
    xb, zb = np.array([-0.1, 0.0, 0.1]), np.array([-0.06, 0.06])
    cells = {(0, 0), (1, 0), (0, 1)}
    nodes = [np.concatenate([np.linspace(xb[i], xb[i + 1], n + 1)]) for i in range(2)]
    zn = np.linspace(zb[0], zb[1], 6)
    V, T = [], []

    def quad_grid(P, flip):
        base = sum(len(x) for x in V)
        nu, nw = P.shape[:2]
        V.append(P.reshape(-1, 3))
        idx = base + np.arange(nu * nw).reshape(nu, nw)
        a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
        t = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3),
                            np.stack([a, c, d], -1).reshape(-1, 3)])
        T.append(t[:, ::-1] if flip else t)
    for (i, j) in cells:
        X, Y = np.meshgrid(nodes[i], nodes[j], indexing="ij")
        for z, flip in ((zb[0], True), (zb[1], False)):                         # bottom and top
            quad_grid(np.stack([X, Y, np.full_like(X, z)], -1), flip)
        for ax, side in ((0, 0), (0, 1), (1, 0), (1, 1)):  # side faces not shared with a cell
            nb = (i + (2 * side - 1), j) if ax == 0 else (i, j + (2 * side - 1))
            if nb in cells:
                continue
            u = nodes[j] if ax == 0 else nodes[i]
            U, Z = np.meshgrid(u, zn, indexing="ij")
            c0 = np.full_like(U, xb[i + side] if ax == 0 else xb[j + side])
            P = np.stack([c0, U, Z], -1) if ax == 0 else np.stack([U, c0, Z], -1)
            quad_grid(P, (ax == 0) == (side == 0))
    V = np.concatenate(V)
    key = np.round(V / 1e-10).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return V[first], inv.ravel()[np.concatenate(T)]


def test_surface_receivers_on_a_concave_edge_and_vertex():
    """On a concave edge the evaluation point along the normal of one face would lie on the other
    face; it moves along the bisector of the open side instead, and S is the interior solid-angle
    fraction of the tangent cone: 3/4 on the 90-degree concave edge, 3/8 where it meets the top face
    (two convex edges and the concave one), 1/4 and 1/8 at the convex edge and vertex. The
    evaluation points lie outside the body, the corrected value on the concave edge agrees with the
    value 1 mm beside it (up to 0.2.2 it was off by more than the value itself).
    """
    from stl2bem import surface_receivers
    from stl2bem.chief import points_inside
    m = mesh_from_arrays(*_l_block())
    assert m.info["open_edges"] == 0 and m.info["winding_consistent"]
    pts = np.array([[0.0, 0.0, 0.0123], [0.0, 0.0, 0.06], [-0.1, -0.1, 0.0071], [-0.1, -0.1, 0.06],
                    [0.0, 0.001, 0.0123], [0.001, 0.0, 0.0123]])
    rec, (idx, w), _ = surface_receivers(pts, m, verbose=False)
    S = 1 - 1 / (1 + w.sum(axis=1))
    assert np.allclose(S[:4], [0.75, 0.375, 0.25, 0.125], atol=1e-12)
    assert not points_inside(rec, m.verts, m.tris, use_gpu=False).any()
    d = np.linalg.norm(closest_points_on_triangles(rec[0],
                                                   *(m.verts[m.tris[:, k]] for k in range(3)))
                       - rec[0], axis=1)
    assert np.isclose(d.min(), 1e-9, rtol=1e-3)  # 1 nm from the surface, not on a face
    doa = np.array([[0.6, 0.48, -0.64]])
    doa /= np.linalg.norm(doa)
    fn = "concave.h5"
    import os
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        fn = os.path.join(tmp, fn)
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [700.0], doa, fn,
                    chief_points=chief_points(m, n=8, seed=0, use_gpu=False, verbose=False),
                    receivers=rec, receiver_elements=(idx, w), backend="numpy", precision="double",
                    verbose=False)
        p = load_table(fn).p[:, 0, 0].astype(np.complex128)
    assert abs(p[0] - p[4]) < 0.05 * abs(p[4]) and abs(p[0] - p[5]) < 0.05 * abs(p[5])
