"""Uniform and mixed boundaries in the CPU solvers and command line."""
import h5py
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import roots_legendre, spherical_jn, spherical_yn

from stl2bem import (Backend, build_mesh, mesh_from_arrays, rigid_sphere, solve_table,
                     surface_receivers, write_stl)
from stl2bem.analytic import impedance_sphere
from stl2bem.iterative import (IterativeSystem, NearFieldILU, _SingleLayer, mean_edge,
                               nearfield_pairs)
from stl2bem.kernels import Elements, add_single_layer, double_layer
from stl2bem.run import main
from stl2bem.shapes import box, icosphere


DOA = np.vstack((np.eye(3), -np.eye(3)))
POINTS = 0.15 * np.eye(3)
CHIEF = np.vstack((np.zeros(3), 0.03 * np.eye(3)))
BETA = 0.6 + 0.2j


@pytest.fixture
def cli_body(tmp_path):
    path = tmp_path / "body.stl"
    v, t = icosphere(0.1, 1)
    write_stl(path, v[t])
    args = ["--stl", str(path), "--units", "m", "--n_receivers", "2", "--no_chief",
            "--nfft", "4", "--fs", "2000", "--n_az", "4", "--n_el", "3",
            "--out", str(tmp_path)]
    return args, build_mesh(path, units="m")


def test_cli_materials(tmp_path, cli_body):
    args, mesh = cli_body
    assert main(args + ["--backend", "numpy"]) == 0
    rigid = next(tmp_path.glob("*.h5"))
    with h5py.File(rigid) as f:
        assert f.attrs["precision"] == "single"
        ref = f["p"][:]
    args += ["--rho", "1.2", "--resolve_seams"]
    assert main(args + ["--impedance", "600-150j"]) == 0
    path = next(tmp_path.glob("*_impedance_*.h5"))
    with h5py.File(path) as f:
        assert f.attrs["precision"] == "double" and f.attrs["backend"] == "numpy"
        np.testing.assert_array_equal(f["impedance"][:], 600 - 150j)
        assert not np.allclose(ref, f["p"][:])
    ids = (mesh.centroids[:, 0] > 0).astype(int)
    archive = tmp_path / "pad.npz"
    np.savez(archive, freqs=[0, 500, 1000], impedance=[700, 600-150j, 450+80j],
             material_ids=ids, centroids=mesh.centroids)
    args += ["--materials", str(archive), "--out", str(tmp_path / "pad.h5")]
    assert main(args) == 0
    with h5py.File(tmp_path / "pad.h5") as f:
        np.testing.assert_array_equal(f["material_ids"][:], ids)
        assert f.attrs["rho"] == 1.2 and np.isfinite(f["p"][:]).all()


def test_cli_material_checks(tmp_path, cli_body):
    args, mesh = cli_body
    args += ["--dry_run"]
    with pytest.raises(SystemExit, match="rho"):
        main(args + ["--impedance", "600"])
    args += ["--rho", "1.2"]
    with pytest.raises(SystemExit, match="single precision"):
        main(args + ["--impedance", "600", "--dtype", "c64"])
    with pytest.raises(SystemExit, match="nonzero"):
        main(args + ["--impedance", "0"])
    path = tmp_path / "bad.npz"
    args += ["--materials", str(path)]
    data = dict(freqs=[0, 500, 1000], impedance=[600]*3)
    assert not list(tmp_path.glob("*.h5"))
    for patch, message in [
        (dict(freqs=[0, 250, 500]), "FFT bins"),
        (dict(material_ids=np.ones(len(mesh.tris), int)), "centroids"),
        (dict(material_ids=np.ones(len(mesh.tris), int), centroids=mesh.centroids[::-1]),
         "triangle order"),
        (dict(impedance=np.array([None], dtype=object)), "allow_pickle"),
    ]:
        np.savez(path, **(data | patch))
        with pytest.raises(SystemExit, match=message):
            main(args)
    np.savez(path, **data)
    assert main(args) == 0
    assert not list(tmp_path.glob("*.h5"))


def _solve(path, level, k, **kwargs):
    m = mesh_from_arrays(*icosphere(0.1, level))
    opts = dict(receivers=POINTS, chief_points=CHIEF, precision="double", backend="numpy",
                verbose=False, dyn_quad=7)
    opts.update(kwargs)
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas,
                np.asarray(k) * 343 / (2 * np.pi), DOA, path, **opts)
    with h5py.File(path) as f:
        return f["p"][:], f.attrs["setup_sha256"]


def test_sphere_series():
    points = np.vstack((0.1 * np.eye(3), POINTS))
    for k in (0.1, 20, 10 * np.pi, 100):
        np.testing.assert_allclose(impedance_sphere(k, 0.1, points, DOA, 0),
                                   rigid_sphere(k, 0.1, points, DOA), atol=1e-12, rtol=1e-12)
    # One-sided derivative at the boundary, with the normal pointing into air.
    h = 1e-6
    p = [impedance_sphere(20, 0.1, (0.1 + i * h) * np.eye(3), DOA, BETA)
         for i in range(3)]
    dn = (-3 * p[0] + 4 * p[1] - p[2]) / (2 * h)
    np.testing.assert_allclose(dn, 20j * BETA * p[0], rtol=1e-7, atol=1e-7)


def test_element_receivers_and_point_source_dc(tmp_path):
    path = tmp_path / "point.h5"
    kw = dict(sources=0.5 * DOA, receivers=None, panel_indices=[0, 1, 20])
    rigid, _ = _solve(path, 1, [0, 20], **kw)
    p, _ = _solve(path, 1, [0, 20], adjoint=False, normalized_admittance=0.6, **kw)
    q, _ = _solve(path, 1, [0, 20], adjoint=True, normalized_admittance=0.6, **kw)
    np.testing.assert_allclose(p, q, atol=1e-6)
    np.testing.assert_allclose(p[:, :, 0], rigid[:, :, 0], atol=1e-6)
    assert not np.allclose(p[:, :, 0], 1)
    assert not np.allclose(p[:, :, 1], rigid[:, :, 1])


def _fan_integral(v, point, k):
    """Split at the projection onto the triangle and integrate the radial variable exactly."""
    h = point[2]
    total = 0j
    for a, b in zip(v, np.roll(v, -1, axis=0)):
        u, w = a[:2] - point[:2], b[:2] - point[:2]
        jac = abs(u[0] * w[1] - u[1] * w[0])
        if jac == 0:
            continue

        def integrand(t):
            d = (1 - t) * u + t * w
            length = np.sqrt(d @ d + h * h) + h
            if k == 0:
                return jac / length
            delta = (d @ d) / length
            return jac * np.exp(-1j * k * h) * np.expm1(-1j * k * delta) / (-1j * k * (d @ d))

        for scale, part in ((1, np.real), (1j, np.imag)):
            total += scale * quad(lambda t: part(integrand(t)), 0, 1,
                                  epsabs=1e-14, epsrel=1e-13)[0]
    return total / (4 * np.pi)


def test_single_layer_cache_at_cutoff():
    # The cutoff is sqrt(3), whose square rounds below 3.
    v = np.array([[-1., 0., 0.], [0., -1., -1.], [1., 1., 1.]]) / 8
    normal = np.cross(v[1] - v[0], v[2] - v[0])
    length = np.linalg.norm(normal)
    el = Elements(Backend("numpy"), v, [[0, 1, 2]], v.mean(0)[None], [normal / length],
                  [length / 2], real_dtype=np.float64)
    points = np.array([[1., 1., -1.], [1., 1., -np.nextafter(1., 0.)]])
    expected = np.zeros((len(points), 1), complex)
    add_single_layer(expected, 2., points, el, 1., 1.)
    layer = _SingleLayer(2., points, el, 1.)
    np.testing.assert_allclose(layer.near.toarray(), expected, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("k,order,limit", [(0, 7, 1e-12), (20, 1, .021), (20, 7, .0016)])
def test_single_layer_near_surface(k, order, limit):
    errors = []
    for side in (.04, .02, .01):
        v = side * np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        el = Elements(Backend("numpy"), v, [[0, 1, 2]], v.mean(0)[None], [[0., 0., 1.]],
                      [side**2 / 2], order, np.float64)
        points = [[x * side, y * side, h] for x, y in [(1 / 3, 1 / 3), (0, 0), (.5, 0)]
                  for h in (0., 1e-9, 1e-5, .001)]
        if not k:
            points.append([.2 * side, .1 * side, 2 * side])
        points = np.array(points)
        got = np.zeros((len(points), 1), complex)
        add_single_layer(got, k, points, el, 1, 1)
        ref = np.array([_fan_integral(v, p, k) for p in points])
        errors.append(np.max(abs(got[:, 0] / ref - 1)))
    assert max(errors) < limit
    if k:
        assert errors[2] < errors[0] / 15


def test_single_layer_self_and_far_field():
    """The centroid rule uses the finite remainder at r=0 and the full kernel far away."""
    v = np.array([[-1., -1., 0.], [1., -1., 0.], [0., 2., 0.]])
    el = Elements(Backend("numpy"), v, [[0, 1, 2]], [[0., 0., 0.]], [[0., 0., 1.]],
                  [3.], 1, np.float64)
    x = np.array([[0., 0., 0.], [0., 0., -100.]])
    k = 2.3
    static = np.zeros((2, 1), complex)
    add_single_layer(static, 0, x, el, 1, 1)
    got = np.zeros_like(static)
    add_single_layer(got, k, x, el, 1, 1)
    np.testing.assert_allclose(got[0, 0], static[0, 0] - 1j * k * 3 / (4 * np.pi))
    np.testing.assert_allclose(got[1, 0], 3 * np.exp(-100j * k) / (400 * np.pi))


@pytest.mark.parametrize("quad_order", [1, 7])
def test_sphere_convergence(tmp_path, quad_order):
    k = [20., 9.9 * np.pi, 10 * np.pi, 10.1 * np.pi]
    ref = np.stack([impedance_sphere(t, .1, POINTS, DOA, BETA) for t in k], axis=-1)
    errors = []
    for level in (1, 2):
        p, _ = _solve(tmp_path / "sphere.h5", level, k, normalized_admittance=BETA,
                      dyn_quad=quad_order)
        errors.append(np.linalg.norm(p - ref, axis=(0, 1)) / np.linalg.norm(ref, axis=(0, 1)))
    assert np.all(errors[1] < errors[0] / 3)
    assert errors[1].max() < 0.02


@pytest.mark.parametrize("chief", [True, False])
def test_adjoint_and_resume(tmp_path, chief):
    path = tmp_path / "test.h5"
    k = [0., 20.]
    kw = dict(use_chief=chief, normalized_admittance=BETA)
    direct, _ = _solve(path, 1, k, adjoint=False, budget_mb=0.001, **kw)
    adjoint, _ = _solve(path, 1, k, adjoint=True, **kw)
    np.testing.assert_array_equal(direct[:, :, 0], 1)
    np.testing.assert_allclose(direct, adjoint, atol=1e-6)
    with h5py.File(path) as f:
        assert f.attrs["normalized_admittance"] == BETA
    with pytest.raises(ValueError, match="resume"):
        _solve(path, 1, k, resume=True, adjoint=True, use_chief=chief,
               normalized_admittance=0.3)
    rigid, sha = _solve(path, 1, k)
    zero, sha_zero = _solve(path, 1, k, normalized_admittance=0, resume=True)
    assert sha == sha_zero
    np.testing.assert_array_equal(rigid, zero)


@pytest.mark.parametrize("opts", [dict(backend="invalid"),
                                  dict(formulation="burton-miller"), dict(precision="single"),
                                  dict(integration="centroid"),
                                  dict(normalized_admittance=-1),
                                  dict(normalized_admittance=np.nan)])
def test_invalid_options(tmp_path, opts):
    path = tmp_path / "test.h5"
    opts.setdefault("normalized_admittance", BETA)
    with pytest.raises(ValueError, match="normalized_admittance"):
        _solve(path, 1, [20.], **opts)
    assert not path.exists()


def _hemisphere_mesh(level):
    """Split triangles crossing the equator, projecting new vertices onto the sphere."""
    v, faces = icosphere(0.1, level)
    vertices, triangles, midpoints = list(v), [], {}
    for face in faces:
        heights = v[face, 2]
        if not heights.min() < 0 < heights.max():
            triangles.append(face)
            continue
        a, b, c = np.roll(face, -np.flatnonzero(heights == 0)[0])
        edge = tuple(sorted((b, c)))
        if edge not in midpoints:
            w = v[b] + v[c]
            assert w[2] == 0
            midpoints[edge] = len(vertices)
            vertices.append(0.1 * w / np.linalg.norm(w))
        d = midpoints[edge]
        triangles.extend([[a, b, d], [a, d, c]])
    mesh = mesh_from_arrays(vertices, triangles)
    assert not mesh.info["open_edges"] and mesh.info["winding_consistent"]
    return mesh


def _polar_series(ka, north, south, degree, surface_mu=None):
    """Pressure for incidence from +z at r/a = 1.5 or at specified surface cosines."""
    from numpy.polynomial.legendre import legvander

    n = np.arange(degree + 1)
    q, w = roots_legendre(degree + 2)
    p = legvander((q + 1) / 2, degree)
    gram = (p.T * (w / 2)) @ p
    parity = (-1.) ** (n[:, None] + n)
    coupling = ((2 * n[:, None] + 1) / 2) * gram * (north + south * parity)

    def h(z):
        return spherical_jn(n, z) - 1j * spherical_yn(n, z)

    incident = (2 * n + 1) * 1j ** n
    u = incident * spherical_jn(n, ka)
    rhs = 1j * coupling @ u - incident * spherical_jn(n, ka, True)
    # h_(n-1)/h_n stays finite at the high degrees needed at a material interface.
    ratio = np.empty(len(n), complex)
    ratio[0] = -1j
    for order in n[1:]:
        ratio[order] = 1 / ((2 * order - 1) / ka - ratio[order - 1])
    derivative = ratio - (n + 1) / ka
    scattered = np.linalg.solve(np.diag(derivative) - 1j * coupling, rhs)
    if surface_mu is not None:
        return legvander(surface_mu, degree) @ (scattered + u)
    mu = np.array([0., 0., 1., -1.])
    kr = 1.5 * ka
    return np.exp(1j * kr * mu) + legvander(mu, degree) @ (scattered * h(kr) / h(ka))


@pytest.mark.parametrize("coated_south", [False, True])
def test_mixed_sphere_convergence(tmp_path, coated_south):
    path = tmp_path / "mixed.h5"
    points = np.vstack((POINTS, -POINTS[2]))
    k = np.array([20., 15.])
    north = [BETA, .3 - .2j]
    south = [.2 - .3j, .2 + .4j] if coated_south else [0, 0]
    z = 1.2 * 343 / np.array([north, south] if coated_south else [north])
    ref = np.column_stack([_polar_series(.1 * t, a, b, 128) for t, a, b in zip(k, north, south)])
    if not coated_south:
        np.testing.assert_allclose(ref[:, 0], _polar_series(2, BETA, 0, 96), atol=4e-6, rtol=0)
        exact = impedance_sphere(20, .1, points, DOA[2:3], BETA)[:, 0]
        np.testing.assert_allclose(_polar_series(2, BETA, BETA, 32), exact, atol=1e-12, rtol=0)
    errors = []
    for level in (1, 2):
        m = _hemisphere_mesh(level)
        ids = np.where(m.centroids[:, 2] > 0, 1, 2 if coated_south else 0)
        assert np.isclose(m.areas[ids == 1].sum(), m.areas.sum() / 2)
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, k * 343 / (2 * np.pi),
                    DOA[2:3], path, receivers=points, chief_points=CHIEF, precision="double",
                    verbose=False, dyn_quad=7, rho=1.2, impedance=z, material_ids=ids)
        with h5py.File(path) as f:
            p = f["p"][:, 0, :]
        errors.append(np.linalg.norm(p - ref, axis=0) / np.linalg.norm(ref, axis=0))
    assert np.all(errors[1] < errors[0] / 3)
    assert np.all(errors[1] < .01)


def test_uniform_frequency_response(tmp_path):
    path = tmp_path / "response.h5"
    k = [0, 22, 18]
    z = np.array([450., 500 - 170j, 100j])
    p, _ = _solve(path, 1, k, impedance=z, rho=1.25, c=340)
    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["freqs"][:], np.array(k) * 343 / (2 * np.pi))
    for i, value in enumerate(z):
        q, _ = _solve(path, 1, [k[i]], normalized_admittance=1.25 * 340 / value, c=340)
        np.testing.assert_allclose(p[:, :, i], q[:, :, 0], atol=1e-6)
    constant, _ = _solve(path, 1, k, impedance=450., rho=1.25)
    repeated, _ = _solve(path, 1, k, impedance=[450.] * len(k), rho=1.25, resume=True)
    np.testing.assert_array_equal(constant, repeated)


@pytest.mark.parametrize("point", [False, True])
def test_material_assignment_and_resume(tmp_path, point):
    path = tmp_path / "materials.h5"
    k = [0., 20., 24.]
    ids = np.arange(80) % 3
    z = np.array([[400, 600 + 100j, 200j], [800, 300, 400 - 80j]])
    opts = dict(material_ids=ids, impedance=z, rho=1.2, use_chief=not point,
                sources=0.5 * DOA if point else None)
    p, _ = _solve(path, 1, k, adjoint=False, budget_mb=.001, **opts)
    q, _ = _solve(path, 1, k, adjoint=True, **opts)
    np.testing.assert_allclose(p, q, atol=1e-6)
    with h5py.File(path, "r+") as f:
        np.testing.assert_array_equal(f["impedance"][:], z)
        np.testing.assert_array_equal(f["material_ids"][:], ids)
        assert f.attrs["rho"] == 1.2
        f["freq_done"][2] = 0
        f["p"][:, :, 2] = 0
    for changed in (dict(rho=1.21), dict(impedance=z[:, ::-1]),
                    dict(material_ids=np.roll(ids, 1))):
        with pytest.raises(ValueError, match="resume"):
            _solve(path, 1, k, resume=True, adjoint=True, **{**opts, **changed})
    resumed, _ = _solve(path, 1, k, resume=True, adjoint=True, **opts)
    np.testing.assert_array_equal(q, resumed)
    opts.update(material_ids=np.choose(ids, [0, 2, 1]), impedance=z[::-1])
    swapped, _ = _solve(path, 1, k, **opts)
    np.testing.assert_allclose(p, swapped, atol=1e-6)


@pytest.mark.parametrize("change", [
    dict(rho=None), dict(rho=0), dict(rho=np.inf), dict(c=-343), dict(impedance=None),
    dict(impedance=0), dict(impedance=np.inf), dict(impedance=-1j - 1), dict(impedance=[1]),
    dict(impedance=np.ones((2, 2))), dict(normalized_admittance=.1), dict(precision="single"),
    dict(material_ids=[1]), dict(material_ids=np.ones(80)), dict(material_ids=[-1] * 80),
    dict(material_ids=[2] * 80), dict(material_ids=[0] * 80),
])
def test_invalid_materials(tmp_path, change):
    path = tmp_path / "invalid.h5"
    opts = dict(impedance=400, rho=1.2)
    opts.update(change)
    with pytest.raises(ValueError):
        _solve(path, 1, [0, 20], **opts)
    assert not path.exists()


@pytest.mark.parametrize("k", [[-1], [np.nan], [np.inf], [1j], [], [[20]]])
def test_invalid_material_frequencies(tmp_path, k):
    path = tmp_path / "invalid.h5"
    with pytest.raises(ValueError, match="frequencies"):
        _solve(path, 1, k, impedance=400, rho=1.2)
    assert not path.exists()


def _surface_points(m):
    """Faces, edges and vertices on either side, plus an equatorial edge and vertex."""
    edges = np.vstack([m.tris[:, [i, j]] for i, j in [(0, 1), (1, 2), (2, 0)]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    points = []
    for group in (m.centroids, m.verts[edges].mean(axis=1), m.verts):
        for z in (.055, -.055, 0):
            if z == 0 and group is m.centroids:
                continue
            candidates = group if z else group[group[:, 2] == 0]
            d = np.linalg.norm(candidates - [.083, 0, z], axis=1)
            points.append(candidates[d.argmin()])
    return np.array(points)


def _surface_table(path, m, points, *, offset=1e-9, **kwargs):
    rec, weights, dist = surface_receivers(points, m, offset=offset, verbose=False)
    assert dist.max() < 1e-12
    doa = None if "sources" in kwargs else DOA[2:3]
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [20 * 343 / (2 * np.pi)],
                doa, path, receivers=rec, receiver_elements=weights, chief_points=CHIEF,
                precision="double", verbose=False, dyn_quad=7, **kwargs)
    with h5py.File(path) as f:
        assert f.attrs["receiver_mode"] == "surface"
        return f["p"][:, :, 0]


@pytest.mark.parametrize("mixed", [False, True])
def test_surface_sphere_convergence(tmp_path, mixed):
    errors = []
    for level in (1, 2):
        m = _hemisphere_mesh(level)
        points = _surface_points(m)
        direction = points / np.linalg.norm(points, axis=1)[:, None]
        mu = direction[:, 2]
        if mixed:
            opts = dict(rho=1.2, impedance=1.2 * 343 / BETA,
                        material_ids=(m.centroids[:, 2] > 0).astype(int))
            ref = _polar_series(2, BETA, 0, 256, mu)
            np.testing.assert_allclose(ref, _polar_series(2, BETA, 0, 512, mu),
                                       atol=2e-5, rtol=0)
        else:
            opts = dict(normalized_admittance=BETA)
            ref = impedance_sphere(20, .1, .1 * direction, DOA[2:3], BETA)[:, 0]
        p = _surface_table(tmp_path / "surface.h5", m, points, adjoint=True, **opts)[:, 0]
        errors.append(np.linalg.norm(p - ref) / np.linalg.norm(ref))
        if level == 2:
            assert np.max(abs(p - ref)) < .016
    assert errors[1] < errors[0] / 3


@pytest.mark.parametrize("point", [False, True])
def test_mixed_surface_adjoint(tmp_path, point):
    m = _hemisphere_mesh(1)
    pts = _surface_points(m)
    path = tmp_path / "surface.h5"
    opts = dict(impedance=1.2 * 343 / BETA, material_ids=(m.centroids[:, 2] > 0).astype(int),
                rho=1.2, use_chief=not point)
    if point:
        opts["sources"] = .5 * DOA
    direct = _surface_table(path, m, pts, adjoint=False, budget_mb=.003, **opts)
    adjoint = _surface_table(path, m, pts, adjoint=True, **opts)
    np.testing.assert_allclose(direct, adjoint, rtol=1e-6, atol=1e-6)
    closer = _surface_table(path, m, pts, offset=1e-10, adjoint=True, **opts)
    np.testing.assert_allclose(closer, adjoint, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("indices", [[-1, 1, 2], [0, 1, 80], [0, 1., 2.5], [1], 1])
def test_bad_surface_indices(tmp_path, indices):
    with pytest.raises(ValueError, match="receiver_elements"):
        _solve(tmp_path / "bad.h5", 1, [20], receiver_elements=indices,
               normalized_admittance=BETA)


def test_flat_material_seam(tmp_path):
    """Moving across a flat interface must not switch the jump abruptly at the tolerance."""
    m = mesh_from_arrays(*box(.2, .1, .05, 4))
    dx = np.arange(-100, 101) * 1e-9
    points = np.array([[x, .0117, .025] for x in dx])
    rec, (idx, w), _ = surface_receivers(points, m, resolve_seams=True, verbose=False)
    np.testing.assert_allclose(rec[:, 0], dx, atol=1e-15)
    ids = (m.centroids[:, 0] > 0).astype(int)
    np.testing.assert_allclose(w.sum(axis=1), 1)
    # A half plane at lateral distance x from the vertical axis.
    expected = .5 + np.arctan(dx / 1e-9) / np.pi
    np.testing.assert_allclose((w * ids[idx]).sum(axis=1), expected, atol=1e-7)
    path = tmp_path / "seam.h5"
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [20 * 343 / (2 * np.pi)],
                [[.6, 0., .8]], path, receivers=rec, receiver_elements=(idx, w), use_chief=False,
                precision="double", verbose=False, dyn_quad=7, rho=1.2, impedance=1.2 * 343 / BETA,
                material_ids=ids, adjoint=False)
    with h5py.File(path) as f:
        p = f["p"][:, 0, 0]
    assert abs(p - p[100]).max() < 1e-5
    assert abs(np.diff(p)).max() < 1e-6


def test_rotated_flat_seam():
    from scipy.spatial.transform import Rotation

    rotation = Rotation.from_rotvec([.618, .212, .114]).as_matrix()
    shift = np.array([1e6, 7e5, 2.5e5])
    verts, tris = box(.2, .1, .05, 4)
    m = mesh_from_arrays(verts @ rotation + shift, tris)
    points = np.array([[x, .0117, .025] for x in (-1e-6, 0., 1e-6)]) @ rotation + shift
    _, (_, weights), _ = surface_receivers(points, m, verbose=False)
    assert np.all(np.count_nonzero(weights, axis=1) == 2)
    np.testing.assert_allclose(weights.sum(axis=1), 1., atol=1e-12)
    _, (_, touching), _ = surface_receivers(points, m, resolve_seams=False, verbose=False)
    assert np.all(np.count_nonzero(touching[[0, 2]], axis=1) == 1)


@pytest.mark.parametrize("y", [.0117, .05 - 3e-6])
def test_rounded_seam_near_a_side_wall(y):
    from scipy.spatial.transform import Rotation

    rotation = Rotation.from_rotvec([.618, .212, .114]).as_matrix()
    v, t = box(.2, .1, .05, 4)
    m = mesh_from_arrays((v @ rotation * 1000).astype(np.float32).astype(float) / 1000, t)
    points = np.array([[x, y, .025] for x in (-4e-9, 4e-9)]) @ rotation
    _, (idx, w), _ = surface_receivers(points, m, verbose=False)
    assert np.all(np.count_nonzero(w, axis=1) >= 2)
    np.testing.assert_allclose(w.sum(axis=1), 1.)
    assert np.all(m.normals[idx] @ rotation[2] > .9999)


def test_seam_option_preserves_corner_weights():
    m = mesh_from_arrays(*box(.2, .1, .05, 4))
    pts = [[.0213, -.05, .025], [.1, -.05, .025]]
    _, (_, w), _ = surface_receivers(pts, m, resolve_seams=True, verbose=False)
    np.testing.assert_allclose(1 + w.sum(axis=1), [4 / 3, 8 / 7])
    with pytest.raises(ValueError, match="offset"):
        surface_receivers(pts, m, offset=0, resolve_seams=True)


@pytest.mark.parametrize("order", [1, 3, 7])
@pytest.mark.parametrize("compiled", [False, True])
def test_impedance_products(monkeypatch, order, compiled):
    from stl2bem import cpu_kernels
    if not compiled:
        monkeypatch.setattr(cpu_kernels, "nb", None)
    m = mesh_from_arrays(*icosphere(.1, 2))
    el = Elements(Backend("numpy"), m.verts, m.tris, m.centroids, m.normals, m.areas,
                  order, np.float64)
    n = el.n
    k = 20.
    rng = np.random.default_rng(42)
    targets = np.vstack((m.centroids, CHIEF))
    d = 1j * k * np.choose(np.arange(n) % 3, [BETA, 0, .3 - .5j])
    a = double_layer(k, targets, el, np.complex128)
    np.fill_diagonal(a, .5)
    add_single_layer(a, k, targets, el, d, 16)
    system = IterativeSystem(k, el, CHIEF, np.complex128, coefficient=d, budget_mb=.5)
    x = rng.normal(size=(n, 3)) + 1j * rng.normal(size=(n, 3))
    y = rng.normal(size=(len(a), 3)) + 1j * rng.normal(size=(len(a), 3))
    ax, ahy = system.A(x), system.AH(y)
    for result, ref in ((ax, a @ x), (ahy, a.conj().T @ y),
                        (system.A_sq(x), a[:n] @ x), (system.AH_sq(y[:n]), a[:n].conj().T @ y[:n]),
                        (np.vdot(ax, y), np.vdot(x, ahy))):
        np.testing.assert_allclose(result, ref, atol=1e-12, rtol=1e-12)
    assert system.chief_residual(x, a @ x) < 1e-12
    pairs = nearfield_pairs(m.centroids, 2 * mean_edge(m.verts, m.tris))
    ilu = NearFieldILU(k, el, pairs, np.complex128, coefficient=d, drop_tol=0, fill_factor=50)
    near = np.diag(a.diagonal())
    near[pairs] = a[pairs]
    np.testing.assert_allclose(ilu.solve(near @ x), x, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(ilu.solve_h(near.conj().T @ x), x, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("krylov", ["lsqr", "gmres"])
@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("integration", ["analytic", "near"])
def test_iterative_impedance_table(tmp_path, krylov, adjoint, integration):
    path = tmp_path / "iter_impedance.h5"
    m = mesh_from_arrays(*icosphere(.1, 1))
    rec, weights, _ = surface_receivers(m.verts[:3], m, verbose=False)
    opts = dict(adjoint=adjoint, dyn_quad=1, use_chief=krylov == "lsqr", integration=integration,
                receivers=rec, receiver_elements=weights)
    if krylov == "gmres":
        opts.update(sources=.5 * DOA, normalized_admittance=BETA)
    else:
        opts.update(rho=1.2, impedance=[500., 450 - 80j, 620 + 110j],
                    material_ids=(m.centroids[:, 2] > 0).astype(int))
    k = [0., 20., 10 * np.pi]
    ref, _ = _solve(path, 1, k, **opts)
    got, _ = _solve(path, 1, k, solver="iterative", krylov=krylov, tol=1e-10, **opts)
    with h5py.File(path) as f:
        solved = f["solver_iterations"][:] >= 0
        assert solved.tolist() == [krylov == "gmres", True, True]
        assert np.all(f["solver_converged"][:][solved])
    np.testing.assert_allclose(got, ref, atol=1e-6, rtol=1e-6)


def test_iterative_thin_coated_box(tmp_path):
    """The GMRES probe must include the coating when checking the interior equations."""
    path = tmp_path / "thin.h5"
    m = mesh_from_arrays(*box(.2, .1, .003, (8, 4, 1)))
    rec, weights, _ = surface_receivers(m.verts[[1, 13, 20]], m, verbose=False)
    chief = np.array([[0., 0., 0.], [.021, .012, 0.], [-.017, .017, 0.]])

    def run(solver):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500., 2000.], DOA,
                    path, receivers=rec, receiver_elements=weights, chief_points=chief,
                    precision="double", solver=solver, tol=1e-9, rho=1.2, verbose=False,
                    impedance=1.2 * 343 / BETA, material_ids=(m.centroids[:, 2] > 0).astype(int))
        with h5py.File(path) as f:
            if solver == "iterative":
                assert f.attrs["thin_fraction"] > .7
                assert (f["solver_krylov"][:] == b"lsqr").all()
                assert f["solver_converged"][:].all()
                np.testing.assert_allclose(f["solver_chief_residual"][:], [.02785232, .16480098],
                                           rtol=1e-4)
            return f["p"][:]

    np.testing.assert_allclose(run("iterative"), run("direct"), rtol=1e-6, atol=1e-6)
