"""Interior constraints and resonances."""
import numpy as np
import pytest

from stl2bem import chief_points, mesh_from_arrays, rigid_sphere, solve_table
from stl2bem.analysis import load_table
from stl2bem.shapes import box, icosphere


@pytest.mark.parametrize("solver", ["direct", "iterative"])
@pytest.mark.parametrize("offset", [0., .001])
def test_chief_points_must_be_interior(tmp_path, solver, offset):
    mesh = mesh_from_arrays(*icosphere(.1, 1))
    path = tmp_path / "pressure.h5"
    points = np.array([[0., 0., 0.], mesh.centroids[0] + offset * mesh.normals[0]])
    with pytest.raises(ValueError, match="CHIEF point 1"):
        solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                    [300.], [[1., 0., 0.]], path, panel_indices=[0], backend="numpy",
                    precision="double", chief_points=points, solver=solver, verbose=False)
    assert not path.exists()


@pytest.mark.parametrize("points", [[[1., 0.]], [[np.nan, 0., 0.]], np.empty((0, 2)), 0])
def test_invalid_chief_coordinates(tmp_path, points):
    m = mesh_from_arrays(*box(.1, .1, .1, 1))
    with pytest.raises(ValueError, match="CHIEF points"):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.], [[1., 0., 0.]],
                    tmp_path / "table.h5", panel_indices=[1], chief_points=points,
                    backend="numpy", verbose=False)


def test_chief_point_rounds_onto_face(tmp_path):
    m = mesh_from_arrays(*box(.1, .1, .1, 2))
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [500.], [[1., 0., 0.]])
    options = dict(panel_indices=[1], chief_points=[[.05 - 1e-10, 0., 0.]], backend="numpy",
                   verbose=False)
    path = tmp_path / "table.h5"
    with pytest.raises(ValueError, match="CHIEF point 0 lies on the mesh in single precision"):
        solve_table(*args, path, precision="single", **options)
    solve_table(*args, path, precision="double", **options)
    assert np.isfinite(load_table(path).p).all()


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


@pytest.mark.parametrize("rule", ["depth", "parts"])
def test_clearance_uses_triangle_surface(rule):
    mesh = mesh_from_arrays(*box(0.1, 0.1, 0.004, 2))
    # No point in a 4 mm plate can be 3 mm from both faces.
    points = chief_points(mesh, min_clearance=.003, use_gpu=False, rule=rule, verbose=False)
    assert points.shape == (0, 3)
    points = chief_points(mesh, min_clearance=.001, use_gpu=False, rule=rule, verbose=False)
    assert len(points)
    lower, upper = mesh.verts.min(axis=0), mesh.verts.max(axis=0)
    assert np.minimum(points - lower, upper - points).min() >= .001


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
    k = 200.0  # ka = 20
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
    doa /= np.linalg.norm(doa, axis=1, keepdims=True)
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


@pytest.mark.parametrize("rule", ["depth", "parts"])
def test_chief_points_across_a_large_gap(rule):
    from stl2bem.chief import points_inside

    counts = []
    for gap in (3., 300.):
        m = _two_spheres(.1, gap, 1)
        points = chief_points(m, n=20, k_max=60., seed=0, use_gpu=False,
                              verbose=False, rule=rule)
        assert len(points) >= 20
        assert points_inside(points, m.verts, m.tris, use_gpu=False).all()
        left = np.count_nonzero(points[:, 0] < .1)
        assert 0 < left < len(points)
        counts.append((left, len(points) - left))
    assert counts[0] == counts[1]


def test_overlapping_boxes_do_not_oversample_the_intersection():
    from stl2bem.chief import _sample_boxes

    lo = np.array([[0., 0., 0.], [.5, 0., 0.]])
    pts = _sample_boxes((lo, lo + 1, np.ones(2)), 20000, np.random.default_rng(42))
    # Three equal slabs. The duplicate half of the second box is discarded.
    counts, _ = np.histogram(pts[:, 0], bins=[0., .5, 1., 1.5])
    np.testing.assert_allclose(counts, 5000, rtol=.05)


def test_chief_parts_rule_counts_every_thick_part(tmp_path):
    """rule="parts" counts the points per thick part: one sphere gets the count of the default rule
    up to the sampled depth, two spheres about twice that, half in each; the default rule is
    unchanged; a thin wall gets none; solve_table(chief_rule="parts") places the same points.
    """
    import h5py
    from stl2bem.shapes import plate
    k = 100.0  # ka = 10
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
    doa /= np.linalg.norm(doa, axis=1, keepdims=True)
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


@pytest.fixture
def band_sphere():
    radius, c = .125, 320.
    mesh = mesh_from_arrays(*icosphere(radius, 1))
    first = c / (2 * radius)
    cutoff = c * np.sqrt(3) / (8 * radius)

    def solve(path, hz, **options):
        grid = None if "sources" in options else np.eye(3)
        solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                    hz, grid, path, panel_indices=[2, 19], c=c, backend="numpy",
                    precision="double", verbose=False, **options)
        return load_table(path).p

    return mesh, first, cutoff, solve


def _weighted_pressure(mesh, points, k, weight):
    """Plane waves along the three axes, with both sides of each interior equation scaled."""
    from stl2bem.backend import Backend
    from stl2bem.kernels import Elements, double_layer

    el = Elements(Backend("numpy"), mesh.verts, mesh.tris, mesh.centroids, mesh.normals,
                  mesh.areas, real_dtype=np.float64)
    surface = double_layer(k, mesh.centroids, el, np.complex128, exclude_self=True)
    interior = double_layer(k, points, el, np.complex128)
    matrix = np.vstack([surface + 0.5 * np.eye(el.n), weight * interior])
    rhs = np.vstack([np.exp(1j * k * mesh.centroids), weight * np.exp(1j * k * points)])
    return np.linalg.lstsq(matrix, rhs, rcond=None)[0][[2, 19]]


def test_chief_near_cube_resonance(tmp_path):
    # The boundary system is nearly singular at the middle frequency.
    mesh = mesh_from_arrays(*box(.2, .2, .2, 7))
    points = np.zeros((1, 3))
    hz = np.array([1480., 1485., 1490.])
    ref = np.stack([_weighted_pressure(mesh, points, k, 1.) for k in 2 * np.pi * hz / 343],
                   axis=-1)
    for adjoint in (False, True):
        path = tmp_path / f"cube-{adjoint}.h5"
        solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                    hz, np.eye(3), path, panel_indices=[2, 19], backend="numpy",
                    adjoint=adjoint, precision="double", chief_points=points, verbose=False)
        np.testing.assert_allclose(load_table(path).p, ref, rtol=1e-6, atol=1e-7)


def test_single_precision_chief_rebuild_and_resume(tmp_path, capsys):
    import csv
    import h5py
    from stl2bem import FrequencyLimitReached
    from stl2bem.run import main

    m = mesh_from_arrays(*box(.2, .2, .2, 7))
    path = tmp_path / "cube.h5"

    point = np.array([[.00123456712345, .00234567812345, 0.]])

    def solve(centers, points=point, **kw):
        solve_table(m.verts, m.tris, centers, m.normals, m.areas, [1485., 1480.],
                    np.eye(3), path, panel_indices=[2, 19], backend="numpy", adjoint=True,
                    precision="single", chief_points=points, verbose=False, **kw)

    with pytest.raises(FrequencyLimitReached):
        solve(m.centroids, max_frequencies=1)
    with h5py.File(path) as f:
        assert f["matrix_rebuilt"][0] == 1
        first = f["p"][:, :, 0]
        stored = f["chief_points"][:]
        np.testing.assert_array_equal(stored, point)
    changed = m.centroids.copy()
    changed[0, 0] = np.nextafter(changed[0, 0], 1.)
    np.testing.assert_array_equal(changed.astype("f"), m.centroids.astype("f"))
    with pytest.raises(ValueError, match="geometry for double precision QR"):
        solve(changed, resume=True)
    solve(m.centroids, stored, resume=True)
    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["matrix_rebuilt"][:], [1, 0])
        np.testing.assert_array_equal(f["p"][:, :, 0], first)
    out = tmp_path / "status.csv"
    main(["inspect", str(path), "--progress", "--csv", str(out)])
    assert "Rebuilt" in capsys.readouterr().out
    with out.open(encoding="utf-8-sig") as stream:
        assert [r["matrix_rebuilt"] for r in csv.DictReader(stream)] == ["1", "0"]


def test_resume_rounded_chief_points(tmp_path):
    import h5py

    m = mesh_from_arrays(*box(.2, .2, .2, 2))
    points = np.array([[.00123456712345, .00234567812345, 0.]])
    path = tmp_path / "old.h5"
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [310.], np.eye(3), path)
    opts = dict(precision="double", backend="numpy", chief_points=points, panel_indices=[2],
                verbose=False)
    solve_table(*args, **opts)
    with h5py.File(path, "r+") as f:
        del f["chief_points"]
        f["chief_points"] = points.astype(np.float32)
        first = f["frequency_seconds"][0]
    solve_table(*args, resume=True, **opts)
    with h5py.File(path, "r+") as f:
        assert f["frequency_seconds"][0] == first
        f["chief_points"][0, 0] += .001
    with pytest.raises(ValueError, match="stored chief_points"):
        solve_table(*args, resume=True, **opts)


@pytest.mark.parametrize("solver, krylov", [("direct", "auto"), ("iterative", "auto"),
                                            ("iterative", "lsqr")])
@pytest.mark.parametrize("adjoint", [False, True])
def test_chief_band_matches_separate_solves(tmp_path, band_sphere, solver, krylov, adjoint):
    """Check both ends of the transition and a weighted solve inside it."""
    import h5py

    mesh, first, cutoff, solve = band_sphere
    pts = chief_points(mesh, n=6, use_gpu=False, verbose=False)
    transition = 1.375 * cutoff
    weight = np.sin(3 * np.pi / 8) ** 2
    full = 1.5 * cutoff
    path = tmp_path / "mixed.h5"
    p = solve(path, [first, cutoff, transition, full, 0], chief_points=pts, chief_band=True,
              solver=solver, krylov=krylov, adjoint=adjoint, tol=1e-10,
              check_pressure=krylov == "lsqr")
    high_ref = solve(tmp_path / "chief.h5", [first, full], chief_points=pts)
    low_ref = solve(tmp_path / "cbie.h5", [cutoff], use_chief=False)
    mid_ref = _weighted_pressure(mesh, pts, 2 * np.pi * transition / 320., weight)
    np.testing.assert_allclose(p[:, :, [0, 3]], high_ref, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(p[:, :, 1:2], low_ref, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(p[:, :, 2], mid_ref, rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(p[:, :, 4], 1)
    with h5py.File(path) as f:
        assert f.attrs["chief_cutoff_hz"] == pytest.approx(cutoff)
        assert f["chief_active"].dtype == np.uint8
        assert f["chief_weight"].dtype == np.float64
        np.testing.assert_array_equal(f["chief_active"][:], [1, 0, 1, 1, 0])
        np.testing.assert_allclose(f["chief_weight"][:], [1, 0, weight, 1, 0])
        if solver == "iterative":
            low_method = b"gmres" if krylov == "auto" else b"lsqr"
            assert list(f["solver_krylov"][:4]) == [b"lsqr", low_method, b"lsqr", b"lsqr"]
            assert f["solver_iterations"][4] == -1


def test_chief_band_point_source_dc(tmp_path, band_sphere):
    """A static point source still needs the square system at zero frequency."""
    import h5py

    _, _, cutoff, solve = band_sphere
    path = tmp_path / "point.h5"
    hz = [0, cutoff / 2]
    sources = 0.5 * np.eye(3)
    p = solve(path, hz, sources=sources, chief_band=True)
    ref = solve(tmp_path / "cbie.h5", hz, sources=sources, use_chief=False)
    assert not np.allclose(p[:, :, 0], 1)
    np.testing.assert_array_equal(p, ref)
    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["chief_active"][:], [0, 0])
        assert "chief_points" not in f


def test_chief_band_gmres_probe(tmp_path, band_sphere):
    """GMRES uses the interior points as a check, with no extra equations in the solve."""
    import h5py

    _, first, cutoff, solve = band_sphere
    path = tmp_path / "probe.h5"
    full = tmp_path / "unweighted.h5"
    hz = [cutoff / 2, cutoff * 1.25, first]
    opts = dict(solver="iterative", krylov="gmres", check_pressure=True, tol=1e-10)
    p = solve(path, hz, chief_band=True, **opts)
    solve(full, hz[1:], **opts)
    ref = solve(tmp_path / "square.h5", hz, use_chief=False)
    np.testing.assert_allclose(p, ref, rtol=1e-6, atol=1e-7)
    with h5py.File(path) as f, h5py.File(full) as base:
        assert np.isnan(f["solver_chief_residual"][0])
        assert np.isfinite(f["solver_chief_residual"][1:]).all()
        np.testing.assert_allclose(f["solver_chief_residual"][1:], base["solver_chief_residual"][:])
        assert (f["solver_pressure_ratio"][:] <= 1).all()


def test_chief_band_requires_a_closed_rigid_body(tmp_path, band_sphere):
    mesh, _, cutoff, solve = band_sphere
    path = tmp_path / "invalid.h5"
    for settings in (dict(use_chief=False), dict(formulation="burton-miller"),
                     dict(normalized_admittance=0.1), dict(impedance=500., rho=1.2)):
        with pytest.raises(ValueError, match="chief_band"):
            solve(path, [cutoff], chief_band=True, **settings)
    with pytest.raises(ValueError, match="closed"):
        solve_table(mesh.verts, mesh.tris[:-1], mesh.centroids[:-1], mesh.normals[:-1],
                    mesh.areas[:-1], [cutoff], np.eye(3), path, panel_indices=[2],
                    chief_band=True, backend="numpy", verbose=False)
    assert not path.exists()


def test_simulate_chief_band(tmp_path, band_sphere):
    import h5py
    from stl2bem import simulate, write_stl

    mesh, first, cutoff, _ = band_sphere
    body = write_stl(tmp_path / "sphere.stl", mesh.verts[mesh.tris])
    path = tmp_path / "sphere.h5"
    table = simulate(body, mesh.centroids[:2], units="m", freqs=[cutoff / 2, first],
                     azimuths=[0, 90], c=320., backend="numpy", chief_band=True, out=path)
    assert table.attrs["chief_cutoff_hz"] == pytest.approx(cutoff)
    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["chief_active"][:], [0, 1])


def test_chief_band_resume(tmp_path, band_sphere):
    import h5py

    _, first, cutoff, solve = band_sphere
    path = tmp_path / "resume.h5"
    hz = [cutoff / 2, first]
    expected = solve(path, hz, chief_band=True)
    with h5py.File(path, "r+") as f:
        f["freq_done"][1] = 0
        f["p"][:, :, 1] = np.nan
    with pytest.raises(ValueError, match="cannot resume"):
        solve(path, hz, resume=True)
    resumed = solve(path, hz, chief_band=True, resume=True)
    np.testing.assert_array_equal(resumed, expected)
    with h5py.File(path, "r+") as f:
        f["chief_active"][0] = 1
    with pytest.raises(ValueError, match="cannot resume"):
        solve(path, hz, chief_band=True, resume=True)
    with h5py.File(path, "r+") as f:
        f["chief_active"][0] = 0
        f["chief_weight"][1] = 0.5
    with pytest.raises(ValueError, match="cannot resume"):
        solve(path, hz, chief_band=True, resume=True)
    with h5py.File(path, "r+") as f:
        f["chief_weight"][1] = 1
        f.attrs["chief_cutoff_hz"] = first
    with pytest.raises(ValueError, match="cannot resume"):
        solve(path, hz, chief_band=True, resume=True)


@pytest.fixture(params=[False, True], ids=["cpu", "gpu"])
def ray_gpu(request):
    from stl2bem import gpu_available

    if request.param and not gpu_available()[0]:
        pytest.skip("no usable GPU")
    return request.param


def test_rays_crossing_two_face_diagonals(ray_gpu, tmp_path):
    """Two of the three rays from the origin meet diagonals on the positive y face."""
    from stl2bem import points_inside

    mesh = mesh_from_arrays(*box(.10410652571660908, .10118196054374194, .1, 2))
    points = [[0., 0., 0.], [-1e-10, 0., 0.], [1e-10, 0., 0.], [.06, 0., 0.]]
    inside = points_inside(points, mesh.verts, mesh.tris, use_gpu=ray_gpu)
    np.testing.assert_array_equal(inside, [True, True, True, False])
    path = tmp_path / "interior.h5"
    with pytest.raises(ValueError, match="receiver 0 is inside"):
        solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                    [500.], [[1., 0., 0.]], path, receivers=points[:1], use_chief=False,
                    backend="cupy" if ray_gpu else "numpy", verbose=False)
    assert not path.exists()


def test_ambiguous_rays_on_nested_shells(ray_gpu, monkeypatch):
    """Axis rays from the centre meet grid vertices on all three faces."""
    from stl2bem import chief, points_inside

    monkeypatch.setattr(chief, "_DIRS", np.eye(3))
    v, t = box(.2, .2, .2, 2)
    points = [[0., 0., 0.], [.075, 0., 0.], [-.12, 0., 0.]]
    inside = points_inside(points, v, t, use_gpu=ray_gpu)
    np.testing.assert_array_equal(inside, [True, True, False])
    verts = np.vstack((v, v / 2))
    for inner in (t, t[:, ::-1]):
        tris = np.vstack((t, inner + len(v)))
        inside = points_inside(points, verts, tris, use_gpu=ray_gpu)
        np.testing.assert_array_equal(inside, [False, True, False])
