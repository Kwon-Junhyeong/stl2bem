"""Pressure agreement and near-field reuse in iterative solves."""
import h5py
import numpy as np
import pytest

from stl2bem import estimate_cost, evaluate_directions, mesh_from_arrays, solve_table, write_stl
from stl2bem.analysis import load_table
from stl2bem import bem_core, iterative
from stl2bem.run import main
from stl2bem.shapes import box, icosphere


@pytest.fixture
def mesh():
    return mesh_from_arrays(*box(.1, .09, .08, 1))


def solve(mesh, path, **options):
    kw = dict(backend="numpy", solver="iterative", precision="double", check_pressure=True,
              verbose=False, panel_indices=np.array([1, 3]), chief_points=np.zeros((1, 3)))
    kw.update(options)
    return solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                       [0., 1300., 1800.], np.eye(3), path, **kw)


@pytest.mark.parametrize("adjoint", [True, False])
@pytest.mark.parametrize("method", ["lsqr", "gmres"])
def test_checked_pressure(tmp_path, mesh, adjoint, method):
    path = tmp_path / "p.h5"
    options = dict(krylov=method, adjoint=adjoint, use_chief=method == "lsqr", doa_chunk=2)
    solve(mesh, path, **options)
    p = load_table(path).p
    with h5py.File(path) as f:
        assert f.attrs["forward_tol"] == 1e-10
        assert f.attrs["adjoint_tol"] == 1e-8
        assert (f["solver_pressure_ratio"][:] <= 1).all()
        assert f["solver_pressure_ratio"][0] == 0
    solve(mesh, path, solver="direct", check_pressure=False, **options)
    np.testing.assert_allclose(p, load_table(path).p, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("adjoint", [False, True])
def test_pressure_check_by_direction_block(tmp_path, mesh, monkeypatch, adjoint):
    path = tmp_path / "blocks.h5"
    compare = bem_core._pressure_ratio
    ratios = []

    def measure(forward, dual):
        assert forward.shape == dual.shape
        assert forward.shape[1] <= 2
        ratios.append(compare(forward, dual))
        return ratios[-1]

    monkeypatch.setattr(bem_core, "_pressure_ratio", measure)
    solve(mesh, path, adjoint=adjoint, doa_chunk=2, krylov="lsqr")
    assert len(ratios) == 4
    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["solver_pressure_ratio"][1:],
                                      np.max(np.reshape(ratios, (2, 2)), axis=1))


def test_pressure_mismatch(tmp_path, mesh, monkeypatch):
    path = tmp_path / "p.h5"
    with monkeypatch.context() as patch:
        values = iter([0., 2., 3.])
        patch.setattr(bem_core, "_pressure_ratio", lambda x, y: next(values))
        solve(mesh, path, krylov="lsqr")
    with h5py.File(path, "r+") as f:
        np.testing.assert_array_equal(f["solver_converged"][:], [0, 1, 1])
        np.testing.assert_array_equal(f["freq_done"][:], [1, 1, 0])
        np.testing.assert_allclose(f["solver_initial_pressure_ratio"][:], [np.nan, np.nan, 2.])
        assert f["solver_pressure_ratio"][2] == 3.
        f["freq_done"][2] = 1
        f["p"][0, 0, 1] = 123.
    with pytest.raises(ValueError, match="pressure check"):
        load_table(path)
    assert load_table(path, band=(0, 1300)).p[0, 0, 1] == 123.
    with pytest.raises(ValueError, match="cannot resume"):
        solve(mesh, path, resume=True, check_pressure=False)
    solve(mesh, path, resume=True, krylov="lsqr")
    assert load_table(path).p[0, 0, 1] == 123.
    with h5py.File(path) as f:
        assert f["solver_pressure_ratio"][2] <= 1
        assert np.isnan(f["solver_initial_pressure_ratio"][2])


def test_checked_thin_wall_against_direct_solve(tmp_path):
    m = _assembly()
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [3430 / (2 * np.pi)],
            [[1., 0., 0.], [0., 0., 1.]])
    options = dict(backend="numpy", precision="double", panel_indices=[0, 1, 16], verbose=False)
    path = tmp_path / "thin.h5"
    reference = tmp_path / "reference.h5"
    solve_table(*args, reference, **options)
    solve_table(*args, path, solver="iterative", check_pressure=True, save_adjoint=True,
                **options)
    p = load_table(path).p
    np.testing.assert_allclose(p, load_table(reference).p, atol=1e-5, rtol=1e-3)
    np.testing.assert_allclose(evaluate_directions(path, [0], [0, 90]).p, p, atol=1e-6)
    with h5py.File(path) as f:
        assert f["solver_iterations"][0] <= f.attrs["solver_maxiter"]
        assert f["solver_pressure_ratio"][0] <= 1
        assert f["solver_row_residual"][0] <= 1e-5
        if "solver_initial_pressure_ratio" in f:
            assert (f["solver_initial_pressure_ratio"][0] > 1
                    or f["solver_initial_row_residual"][0] > 1e-5)


def _plates():
    a, t = box(.2, .1, .01, (4, 4, 1), center=(0., 0., -.00505))
    b, u = box(.2, .1, .01, (4, 4, 1), center=(0., 0., .00505))
    return mesh_from_arrays(np.vstack([a, b]), np.vstack([t, u + len(a)]))


def _plate_solve(m, path, **extra):
    options = dict(backend="numpy", solver="iterative", precision="double", use_chief=False,
                   panel_indices=[60, 119], integration="near", dyn_quad=3, maxiter=160,
                   verbose=False)
    options.update(extra)
    angles = bem_core.direction_grid([300], [-35])
    return solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [0., 1715.], angles,
                       path, **options)


@pytest.mark.parametrize("adjoint", [False, True])
def test_square_lsqr_across_gap(tmp_path, adjoint):
    m = _plates()
    path, ref = tmp_path / "gap.h5", tmp_path / "direct.h5"
    _plate_solve(m, ref, solver="direct", maxiter=None)
    opts = dict(adjoint=adjoint, krylov="lsqr", save_adjoint=adjoint)
    _plate_solve(m, path, **opts)
    expected = load_table(ref).p
    np.testing.assert_allclose(load_table(path).p, expected, atol=1.e-5, rtol=1.e-3)
    with h5py.File(path, "r+") as f:
        assert f.attrs["lsqr_square"] and not f.attrs["use_chief"]
        assert f["solver_iterations"][1] < 100
        assert f["solver_ilu_gain"][1] > iterative.ILU_GAIN_LIMIT
        assert not f["solver_ilu_shifted"][1]
        assert f["solver_effective_tol"][1] <= 1.e-10
        assert f["solver_equation_residual"][1] <= (1.e-5 if adjoint else 1.e-8)
        del f.attrs["lsqr_square"]
        del f.attrs["lsqr_probe"]
        for name in ("ilu_gain", "ilu_shifted", "effective_tol", "equation_residual"):
            del f["solver_" + name]
        f["p"][:, :, 1] = 9.
    labels = _plate_solve(m, path, resume="check", **opts)
    np.testing.assert_array_equal(labels, ["complete", "recheck"])
    _plate_solve(m, path, resume=True, **opts)
    np.testing.assert_allclose(load_table(path).p, expected, atol=1.e-5, rtol=1.e-3)


@pytest.mark.parametrize("adjoint", [True, False])
def test_tight_square_lsqr(tmp_path, adjoint):
    m = _plates()
    path = tmp_path / "rows.h5"
    options = dict(krylov="lsqr", adjoint=adjoint, tol=1.e-7)
    _plate_solve(m, path, **options)
    with h5py.File(path, "r+") as table:
        key = "lsqr_row_tol" if adjoint else "lsqr_normal_tol"
        assert table["solver_equation_residual"][1] <= table.attrs[key] == 1.e-7
        del table.attrs[key]
    labels = _plate_solve(m, path, resume="check", **options)
    np.testing.assert_array_equal(labels, ["complete", "recheck"])


@pytest.mark.parametrize("band", [False, True])
def test_previous_square_lsqr(tmp_path, band):
    from stl2bem.report import _progress_rows

    m = mesh_from_arrays(*icosphere(.1, 1))
    path = tmp_path / "previous.h5"
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [700., 1200.], np.eye(3), path)
    opts = dict(solver="iterative", precision="single", backend="numpy", use_chief=band,
                chief_points=np.eye(3) * .01, panel_indices=[5], chief_band=band, krylov="lsqr",
                verbose=False, save_adjoint=True)
    solve_table(*args, **opts)
    expected = load_table(path).p
    with h5py.File(path, "r+") as f:
        assert not f.attrs["lsqr_square"]
        del f.attrs["lsqr_square"]
        assert [r["status"] for r in _progress_rows(f)] == [
            "unverified", "complete" if band else "unverified"]
    with pytest.warns(RuntimeWarning, match="no inverse gain check"):
        load_table(path, band=(700., 700.))
    with pytest.warns(RuntimeWarning, match="no inverse gain check"):
        evaluate_directions(path, [35.], band=(700., 700.))
    if band:
        load_table(path, band=(1200., 1200.))
    solve_table(*args, resume=True, **opts)
    np.testing.assert_array_equal(load_table(path).p, expected)


def test_checked_square_lsqr_limit(tmp_path):
    a, t = box(.19, .12, .007, (2, 2, 1), center=(0., 0., -.0035003))
    b, u = box(.17, .112, .007, (2, 2, 1), center=(.001, 0., .0035003))
    m = mesh_from_arrays(np.vstack([a, b]), np.vstack([t, u + len(a)]))
    grid = bem_core.direction_grid([49.], [35.])
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [350.], grid)
    opts = dict(backend="numpy", precision="double", use_chief=False,
                panel_indices=np.arange(0, 64, 10), integration="near", dyn_quad=3,
                adjoint=True, verbose=False)
    path, ref = tmp_path / "check.h5", tmp_path / "direct.h5"
    solve_table(*args, ref, **opts)
    solve_table(*args, path, solver="iterative", krylov="lsqr", check_pressure=True,
                maxiter=300, **opts)
    np.testing.assert_allclose(load_table(path).p, load_table(ref).p, atol=1.e-5, rtol=1.e-3)
    with h5py.File(path) as f:
        assert f["solver_row_residual"][0] < 1.e-5
        assert f["solver_residual"][0] <= 1.e-10


@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("angle,depth,z,n", [(44., .042, .0485, 1), (0., .041, .0365, 3)])
def test_lsqr_near_source_at_edge(tmp_path, adjoint, angle, depth, z, n):
    from stl2bem import surface_receivers

    a, t = box(.19, .12, depth, (2, 2, 1), center=(0., 0., -z))
    b, u = box(.17, .112, depth, (n, n, 1), center=(0., 0., z))
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    b[:, :2] = b[:, :2] @ np.array([[c, s], [-s, c]])
    b[:, 0] += .009
    m = mesh_from_arrays(np.vstack([a, b]), np.vstack([t, u + len(a)]))
    rec, ix, _ = surface_receivers(m.verts[[3]], m, verbose=False)
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [530.], None)
    opts = dict(backend="numpy", use_chief=False, integration="near", dyn_quad=3,
                sources=m.centroids[[23]] + 1.e-5 * m.normals[[23]], receivers=rec,
                receiver_elements=ix, verbose=False)
    path, ref = tmp_path / "near.h5", tmp_path / "direct.h5"
    solve_table(*args, ref, precision="double", adjoint=False, **opts)
    opts.update(solver="iterative", krylov="lsqr", adjoint=adjoint, precision="single")
    solve_table(*args, path, **opts)
    expected = load_table(ref).p
    np.testing.assert_allclose(load_table(path).p, expected, atol=1.e-5, rtol=1.e-3)
    with h5py.File(path, "r+") as f:
        assert f.attrs["precision"] == "single"
        assert f.attrs["solver_precision"] == "double"
        assert f["solver_residual"][0] <= 1.e-10
        del f.attrs["solver_precision"]
        del f.attrs["lsqr_tol"]
        f["p"][:] = 9.
    with pytest.warns(RuntimeWarning, match="near point sources"):
        load_table(path)
    np.testing.assert_array_equal(solve_table(*args, path, resume="check", **opts), ["recheck"])
    solve_table(*args, path, resume=True, **opts)
    np.testing.assert_allclose(load_table(path).p, expected, atol=1.e-5, rtol=1.e-3)


def test_square_lsqr_single_precision_gap(tmp_path):
    path = tmp_path / "gap.h5"
    with pytest.warns(RuntimeWarning, match="Single precision LSQR"):
        _plate_solve(_plates(), path, adjoint=True, krylov="lsqr", precision="single")
    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["freq_done"][:], [1, 0])
        assert not f["solver_iterations"][1]
    with pytest.raises(ValueError, match="Single precision LSQR"):
        load_table(path)


@pytest.mark.parametrize("adjoint,precision", [(False, "double"), (True, "mixed")])
def test_gmres_across_narrow_gap(tmp_path, adjoint, precision):
    m = _plates()
    path, ref = tmp_path / "gap.h5", tmp_path / "reference.h5"
    field = iterative.NearField(m)
    _plate_solve(m, ref, solver="direct", maxiter=None)
    opts = dict(precision=precision, nearfield=field, adjoint=adjoint, save_adjoint=adjoint)
    _plate_solve(m, path, **opts)
    np.testing.assert_allclose(load_table(path).p, load_table(ref).p, atol=1e-5, rtol=1e-3)
    with h5py.File(path, "r+") as f:
        assert f["solver_ilu_gain"][1] > iterative.ILU_GAIN_LIMIT
        target = 1e-8 if adjoint else 1e-10
        assert f["solver_residual"][1] <= f["solver_effective_tol"][1] <= target
        assert f["solver_ilu_cutoff"][1] == iterative.GAP_ILU_CUTOFF
        if precision == "mixed":
            assert not f["solver_single_products"][1]
        f["solver_effective_tol"][1] = f.attrs["solver_tol"]
        f["p"][:, :, 1] = 9.
    with pytest.raises(ValueError, match="converge|incomplete"):
        load_table(path)
    _plate_solve(m, path, resume=True, **opts)
    np.testing.assert_allclose(load_table(path).p, load_table(ref).p, atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize("precision,target", [("double", 1.e-7), ("mixed", 1.e-7),
                                              ("single", 1.e-6)])
def test_forward_gmres_pressure_minimum(tmp_path, precision, target):
    m = mesh_from_arrays(*icosphere(.1, 1))
    grid = bem_core.direction_grid([50], [-20])
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [0., 500., 2600.], grid)
    kw = dict(backend="numpy", adjoint=False, panel_indices=[46], use_chief=False, verbose=False)
    path, direct = tmp_path / "sphere.h5", tmp_path / "direct.h5"
    solve_table(*args, direct, precision="double", **kw)
    expected = load_table(direct).p
    kw.update(solver="iterative", precision=precision)
    solve_table(*args, path, **kw)
    np.testing.assert_allclose(load_table(path).p, expected, atol=1.e-5, rtol=1.e-3)
    with h5py.File(path, "r+") as f:
        assert not f.attrs["gmres_probe"]
        assert f.attrs["gmres_tol"] == target
        assert (f["solver_residual"][1:] <= target).all()
        steps = f["solver_products"][1]
        f["solver_residual"][2] = 4.e-6
        f["p"][:, :, 2] = 9.
    with pytest.raises(ValueError, match="converge|incomplete"):
        load_table(path)
    with h5py.File(path, "r+") as f:
        del f.attrs["gmres_tol"]
        if precision == "single":
            del f.attrs["gmres_correction_tol"]
            del f["solver_refined_columns"]
            del f["solver_correction_residual"]
    with pytest.warns(RuntimeWarning, match="Earlier GMRES"):
        load_table(path)
    if precision == "single":
        with pytest.warns(RuntimeWarning, match="Earlier GMRES"):
            load_table(path, band=(0., 500.))
    else:
        load_table(path, band=(0., 500.))
    before = path.read_bytes()
    status = solve_table(*args, path, resume="check", **kw)
    middle = "recheck" if precision == "single" else "complete"
    np.testing.assert_array_equal(status, ["complete", middle, "recheck"])
    assert before == path.read_bytes()
    solve_table(*args, path, resume=True, **kw)
    with h5py.File(path) as f:
        assert f["solver_products"][1] == steps
        assert f.attrs["gmres_tol"] == target
    np.testing.assert_allclose(load_table(path).p, expected, atol=1.e-5, rtol=1.e-3)


@pytest.mark.parametrize("precision", ["single", "double", "mixed"])
@pytest.mark.parametrize("radius,gap,panel", [(.005, 1.e-6, 70), (.00005, 1.e-10, 71)])
def test_forward_near_source(tmp_path, precision, radius, gap, panel):
    a, t = icosphere(.1, 1)
    b, u = icosphere(radius, 0, center=(.3, 0., 0.))
    m = mesh_from_arrays(np.vstack([a, b]), np.vstack([t, u + len(a)]))
    source = m.centroids[len(t)] + gap * m.normals[len(t)]
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [100.], None)
    opts = dict(backend="numpy", panel_indices=[panel], sources=source[None], adjoint=False,
                use_chief=False, verbose=False)
    path, direct = tmp_path / "point.h5", tmp_path / "direct.h5"
    solve_table(*args, direct, precision="double", **opts)
    solve_table(*args, path, solver="iterative", precision=precision, **opts)
    with h5py.File(path) as f:
        assert f["solver_residual"][0] <= 1.e-10
        if precision == "single":
            assert f["solver_refined_columns"][0] == 1
        else:
            assert f.attrs["gmres_tol"] <= 1.e-10
    np.testing.assert_allclose(load_table(path).p, load_table(direct).p, atol=1.e-5, rtol=1.e-3)


@pytest.mark.parametrize("adjoint,reuse", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("panel,beta,source,gap,start", [
    (39, 0., 18, .000836, 1400.), (17, 5., 23, .0001, 700.),
    (9, .1 + .8j, None, None, 2550.),
])
def test_lsqr_pressure_minima(tmp_path, adjoint, reuse, panel, beta, source, gap, start):
    from stl2bem import direction_grid
    from stl2bem.report import _progress_rows

    m = mesh_from_arrays(*icosphere(.1, 1))
    opts = dict(backend="numpy", precision="double", verbose=False, integration="analytic",
                normalized_admittance=beta, panel_indices=[panel], chief_points=np.eye(3) * .01)
    if source is None:
        hz = [start, start + 10.]
        grid = direction_grid([184.], [76.])
        limit = 1.e-7
    else:
        hz = np.arange(start, start + 60., 10.)
        grid = None
        opts["sources"] = m.centroids[[source]] + gap * m.normals[[source]]
        limit = 1.e-10
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, hz, grid)
    path, ref = tmp_path / "lsqr.h5", tmp_path / "direct.h5"
    solve_table(*args, ref, adjoint=False, **opts)
    solve_table(*args, path, solver="iterative", adjoint=adjoint, krylov="lsqr",
                reuse_adjoint=reuse, **opts)
    np.testing.assert_allclose(load_table(path).p, load_table(ref).p, atol=1.e-5, rtol=1.e-3)
    with h5py.File(path) as f:
        assert f["freq_done"][:].all()
        assert f.attrs["lsqr_tol"] == limit
        assert (f["solver_residual"][:] <= limit).all()
        assert all(row["effective_tol"] <= limit for row in _progress_rows(f))
        if reuse:
            assert f["solver_reused_receivers"][-1] == 1


def test_resume_previous_lsqr_limit(tmp_path, mesh, capsys):
    from stl2bem.report import _progress_rows

    path = tmp_path / "previous.h5"
    opts = dict(krylov="lsqr", adjoint=True, check_pressure=False, save_adjoint=True,
                normalized_admittance=.2j)
    solve(mesh, path, **opts)
    expected = load_table(path).p
    with h5py.File(path, "r+") as f:
        del f.attrs["lsqr_tol"]
        f["solver_residual"][1] = 1.e-6
        f["p"][:, :, 1] = 9.
        states = [r["status"] for r in _progress_rows(f)]
        assert states == ["complete", "unverified", "complete"]
    with pytest.warns(RuntimeWarning, match="Earlier LSQR"):
        load_table(path, band=(1300., 1300.))
    with pytest.warns(RuntimeWarning, match="Earlier LSQR"):
        evaluate_directions(path, [15.], band=(1300., 1300.))
    load_table(path, band=(1800., 1800.))
    assert main(["inspect", str(path), "--progress"]) == 0
    assert "unverified" in capsys.readouterr().out
    before = path.read_bytes()
    labels = solve(mesh, path, resume="check", **opts)
    np.testing.assert_array_equal(labels, ["complete", "recheck", "complete"])
    assert path.read_bytes() == before
    solve(mesh, path, resume=True, **opts)
    np.testing.assert_allclose(load_table(path).p, expected, atol=1.e-7)
    with h5py.File(path, "r+") as f:
        f.attrs["lsqr_tol"] = 1.e-4
    with pytest.raises(ValueError, match="LSQR tolerance"):
        load_table(path)


def test_forward_single_roundoff(tmp_path, monkeypatch):
    from stl2bem.report import _progress_rows

    m = mesh_from_arrays(*icosphere(.1, 1))
    path = tmp_path / "roundoff.h5"
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [1200.], np.eye(3), path)
    kw = dict(backend="numpy", panel_indices=[2], adjoint=False, solver="iterative",
              precision="single", verbose=False, use_chief=False)
    original = iterative.IterativeSystem.A_sq

    def rounded(system, x):
        value = original(system, x)
        # Keep the residual of the physical solution above the tolerance.
        if np.linalg.norm(x) > 5:
            value = np.round(value, decimals=4)
        return value

    with monkeypatch.context() as change:
        change.setattr(iterative.IterativeSystem, "A_sq", rounded)
        solve_table(*args, **kw)
    with h5py.File(path, "r+") as f:
        assert f["solver_iterations"][0] < 100
        row = list(_progress_rows(f))[0]
        assert row["status"] == "complete" and row["effective_tol"] == 1.e-6
        assert row["refined_columns"] == 3
        assert row["correction_residual"] <= 1.e-10
        f["solver_correction_residual"][0] = 1.e-7
    with pytest.raises(ValueError, match="correction residual"):
        load_table(path)
    solve_table(*args, **kw, resume=True)
    with h5py.File(path) as f:
        assert not f["solver_refined_columns"][0]
        assert np.isnan(f["solver_correction_residual"][0])
    load_table(path)


@pytest.mark.parametrize("offset,az,el", [(0., 11., 40.4), (100., 11., 40.4), (0., 11.5, 40.5)])
def test_forward_weak_direction(tmp_path, offset, az, el):
    v, t = box(.2, .14, .08, (4, 3, 2))
    m = mesh_from_arrays(v + offset, t)
    grid = bem_core.direction_grid([20., az, 230.], [el])
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [2600.], grid)
    opts = dict(backend="numpy", panel_indices=[20], adjoint=False, use_chief=False,
                verbose=False)
    direct, path = tmp_path / "direct.h5", tmp_path / "weak.h5"
    solve_table(*args, direct, precision="double", **opts)
    expected = load_table(direct).p
    assert np.count_nonzero(np.abs(expected) < .02) == 1
    opts.update(precision="single", solver="iterative", tol=1.e-6)
    solve_table(*args, path, maxiter=20, **opts)
    with h5py.File(path) as f:
        assert not f["freq_done"][0]
        assert f["solver_iterations"][0] <= 20
    for width in (1, 3):
        solve_table(*args, path, doa_chunk=width, resume=width == 1, **opts)
        with h5py.File(path) as f:
            assert f["solver_refined_columns"][0] == 1
            assert f["solver_correction_residual"][0] <= 1.e-10
        np.testing.assert_allclose(load_table(path).p, expected, atol=1.e-5, rtol=1.e-3)
    with h5py.File(path, "r+") as f:
        del f.attrs["gmres_tol"]
        del f.attrs["gmres_correction_tol"]
        del f["solver_refined_columns"]
        del f["solver_correction_residual"]
        f["solver_residual"][0] = 8.62e-7
        f["p"][:, 1, 0] = 1.
    np.testing.assert_array_equal(solve_table(*args, path, resume="check", **opts), ["recheck"])
    solve_table(*args, path, resume=True, **opts)
    np.testing.assert_allclose(load_table(path).p, expected, atol=1.e-5, rtol=1.e-3)


@pytest.mark.parametrize("mode", ["surface", "field"])
def test_forward_source_blocks(tmp_path, mode):
    from stl2bem import surface_receivers

    m = mesh_from_arrays(*icosphere(.1, 1))
    sources = np.array([[0., .4, .1], [.105, .0, .0], [.5, 0., .6]])
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [0., 800.], None)
    opts = dict(backend="numpy", adjoint=False, use_chief=False, verbose=False, sources=sources)
    if mode == "surface":
        rec, idx, _ = surface_receivers(m.verts[:2], m, verbose=False)
        opts.update(receivers=rec, receiver_elements=idx)
    else:
        opts.update(receivers=np.array([[.2, .3, .0], [.2, -.15, .0]]))
    direct, path = tmp_path / "direct.h5", tmp_path / "pressure.h5"
    solve_table(*args, direct, precision="double", **opts)
    for width in (1, 3):
        solve_table(*args, path, doa_chunk=width, precision="single", solver="iterative", **opts)
        with h5py.File(path) as f:
            np.testing.assert_array_equal(f["solver_refined_columns"][:], [1, 1])
        np.testing.assert_allclose(load_table(path).p, load_table(direct).p, atol=1.e-5, rtol=1.e-3)


def test_gmres_previous_table(tmp_path):
    from stl2bem.report import _progress_rows

    m, path = _plates(), tmp_path / "old.h5"
    _plate_solve(m, path)
    expected = load_table(path).p
    with h5py.File(path, "r+") as f:
        del f.attrs["gmres_probe"]
        del f.attrs["gmres_tight"]
        del f.attrs["gmres_tol"]
        for key in ("ilu_gain", "ilu_shifted", "effective_tol", "equation_residual"):
            del f["solver_" + key]
        f["p"][:, :, 1] = 9.
        f["solver_residual"][1] = 3.e-6
        del f["solver_ilu_cutoff"]
        assert list(_progress_rows(f))[1]["status"] == "unverified"
    with pytest.warns(RuntimeWarning, match="Earlier GMRES"):
        load_table(path)
    np.testing.assert_array_equal(load_table(path, band=(0, 0)).p, 1.)
    before = path.read_bytes()
    labels = _plate_solve(m, path, resume="check")
    np.testing.assert_array_equal(labels, ["complete", "recheck"])
    assert path.read_bytes() == before
    _plate_solve(m, path, resume=True)
    np.testing.assert_allclose(load_table(path).p, expected, atol=1e-6)


@pytest.mark.parametrize("level,hz,elevation", [(1, 120., 0.), (2, 350., 35.)])
def test_gmres_staggered_panels(tmp_path, level, hz, elevation):
    a, t = box(.2, .1, .05, 1, center=(0., 0., -.02505))
    b, u = box(.2, .1, .05, 1, center=(.05, 0., .02505))
    v, s = icosphere(.003, level, center=(.25, 0., 0.))
    m = mesh_from_arrays(np.vstack([a, b, v]), np.vstack([t, u + len(a), s + len(a) + len(b)]))
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [hz],
            bem_core.direction_grid([270], [elevation]))
    ref, path = tmp_path / "direct.h5", tmp_path / "gap.h5"
    kw = dict(backend="numpy", panel_indices=[12], dyn_quad=3, use_chief=False, verbose=False)
    solve_table(*args, ref, precision="double", **kw)
    expected = load_table(ref).p
    for precision in ("double", "mixed"):
        solve_table(*args, path, solver="iterative", precision=precision, **kw)
        np.testing.assert_allclose(load_table(path).p, expected, atol=1.e-5, rtol=1.e-3)
        with h5py.File(path) as f:
            assert f.attrs["gmres_tight"]
            assert f["solver_ilu_gain"][0] < iterative.ILU_GAIN_LIMIT
            assert f["solver_effective_tol"][0] == 1e-10
            assert "solver_ilu_cutoff" not in f
    with pytest.warns(RuntimeWarning, match="closely spaced"):
        solve_table(*args, path, solver="iterative", precision="single", **kw)
    with pytest.raises(ValueError, match="check_pressure"):
        load_table(path)


def test_gmres_filter_failure(tmp_path, monkeypatch):
    m, path = _plates(), tmp_path / "retry.h5"
    original = iterative.NearFieldILU
    attempts = []

    def factor(*args, **kw):
        attempts.append(kw.get("cutoff"))
        if kw.get("cutoff"):
            raise RuntimeError("singular preconditioner")
        return original(*args, **kw)

    monkeypatch.setattr(iterative, "NearFieldILU", factor)
    _plate_solve(m, path)
    assert attempts == [None, iterative.GAP_ILU_CUTOFF, None]
    with h5py.File(path) as f:
        assert "solver_ilu_cutoff" not in f
        assert f["freq_done"][1]
        assert f["solver_residual"][1] <= 1e-10


def test_gmres_single_precision_gap(tmp_path):
    from stl2bem.report import _progress_rows

    m, path = _plates(), tmp_path / "single.h5"
    with pytest.warns(RuntimeWarning, match="GMRES.*inverse gain.*check_pressure"):
        _plate_solve(m, path, precision="single")
    with h5py.File(path) as f:
        assert list(f["freq_done"][:]) == [1, 0]
        assert list(_progress_rows(f))[1]["status"] == "precision"
        assert np.isnan(f["p"][:, :, 1]).all()
    with pytest.raises(ValueError, match="inverse gain"):
        load_table(path)


def _assembly():
    v, t = box(.2, .2, .00055, 3)
    u, s = icosphere(.1, 1, center=(.27, 0., 0.))
    return mesh_from_arrays(np.vstack([v, u]), np.vstack([t, s + len(v)]))


@pytest.mark.parametrize("adjoint", [False, True])
def test_thin_plate_one_solve_direction(tmp_path, adjoint):
    m = mesh_from_arrays(*box(.19, .15, .00006, (4, 3, 1)))
    pts = [[0., 0., 0.], [.04, 0., 0.], [-.04, 0., 0.], [.025, .025, 0.], [-.025, -.025, 0.]]
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [6 * 343 / (2 * np.pi)],
            [[.48, .64, .6]])
    kw = dict(backend="numpy", precision="double", chief_points=pts, verbose=False,
              panel_indices=[13], adjoint=adjoint)
    path, ref = tmp_path / "lsqr.h5", tmp_path / "direct.h5"
    solve_table(*args, ref, **kw)
    solve_table(*args, path, solver="iterative", krylov="lsqr", **kw)
    np.testing.assert_allclose(load_table(path).p, load_table(ref).p, atol=1e-5, rtol=1e-3)
    with h5py.File(path, "r+") as f:
        assert f["solver_ilu_gain"][0] > 4.
        assert f["solver_effective_tol"][0] < f.attrs["solver_tol"]
        assert f["solver_equation_residual"][0] < 1e-5
        assert "solver_pressure_ratio" not in f
        f["solver_equation_residual"][0] = .1
        f["p"][:] = 9.
    solve_table(*args, path, resume=True, solver="iterative", krylov="lsqr", **kw)
    np.testing.assert_allclose(load_table(path).p, load_table(ref).p, atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize("adjoint", [False, True])
def test_single_precision_ilu_warning(tmp_path, adjoint):
    from stl2bem.report import _progress_rows

    m = _assembly()
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [3430 / (2 * np.pi)],
            [[0., 0., 1.]], tmp_path / "single.h5")
    with pytest.warns(RuntimeWarning, match="check_pressure"):
        solve_table(*args, solver="iterative", precision="single", krylov="lsqr",
                    panel_indices=[0, 1, 16], adjoint=adjoint, backend="numpy", verbose=False)
    with h5py.File(args[-1]) as f:
        assert not f["freq_done"][0]
        assert f["solver_ilu_gain"][0] > iterative.ILU_GAIN_LIMIT
        assert f["solver_iterations"][0] == f["solver_products"][0] == 0
        assert np.isnan(f["p"][:]).all()
        assert next(_progress_rows(f))["status"] == "precision"
    with pytest.raises(ValueError, match="check_pressure"):
        load_table(args[-1])


def test_thin_wall_saved_rows(tmp_path):
    v, t = box(.2, .2, .00096, 3)
    u, s = icosphere(.1, 1, center=(.27, 0., 0.))
    m = mesh_from_arrays(np.vstack([v, u]), np.vstack([t, s + len(v)]))
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [3430 / (2 * np.pi)],
            bem_core.direction_grid([220], [40]))
    kw = dict(backend="numpy", panel_indices=[0, 1, 16], adjoint=True, verbose=False)
    path, ref = tmp_path / "rows.h5", tmp_path / "ref.h5"
    with pytest.warns(RuntimeWarning, match="inverse gain"):
        solve_table(*args, path, solver="iterative", precision="single", save_adjoint=True,
                    **kw)
    with pytest.raises(ValueError, match="check_pressure"):
        evaluate_directions(path, [220], [40], precision="double")
    solve_table(*args, ref, solver="direct", precision="double", **kw)
    mixed = tmp_path / "mixed.h5"
    solve_table(*args, mixed, solver="iterative", precision="mixed", save_adjoint=True, **kw)
    np.testing.assert_allclose(evaluate_directions(mixed, [220], [40]).p, load_table(ref).p,
                               atol=1e-5, rtol=1e-3)


def test_single_precision_bands(tmp_path, mesh, monkeypatch):
    path = tmp_path / "bands.h5"
    kw = dict(precision="single", check_pressure=False, krylov="lsqr", adjoint=True,
              save_adjoint=True)
    gains = iter([6., 2.])
    monkeypatch.setattr(iterative.NearFieldILU, "inverse_gain", lambda self: next(gains))
    with pytest.warns(RuntimeWarning, match="1300 Hz"):
        solve(mesh, path, **kw)
    with h5py.File(path, "r+") as f:
        np.testing.assert_array_equal(f["freq_done"][:], [1, 0, 1])
        assert np.isnan(f["adjoint/rows"][1]).all()
        f["freq_done"][1] = f["solver_converged"][1] = 1
        f["solver_residual"][1] = 0.
        f["p"][:, :, 1] = 2.
        f["adjoint/rows"][1] = 2.
    assert np.isfinite(load_table(path, band=(1800, 1800)).p).all()
    with pytest.raises(ValueError, match="inverse gain"):
        load_table(path)
    gains = iter([6.])
    with pytest.warns(RuntimeWarning, match="1300 Hz"):
        solve(mesh, path, resume=True, **kw)
    with h5py.File(path, "r+") as f:
        assert np.isnan(f["p"][:, :, 1]).all()
        assert np.isnan(f["adjoint/rows"][1]).all()
        del f.attrs["lsqr_probe"]
    with pytest.warns(RuntimeWarning, match="no inverse gain check"):
        evaluate_directions(path, [0], [0], band=(1800, 1800))
    with pytest.warns(RuntimeWarning, match="no inverse gain check"):
        load_table(path, band=(1800, 1800))


def test_resume_previous_lsqr_without_probe(tmp_path, mesh):
    kw = dict(check_pressure=False, krylov="lsqr")
    path = tmp_path / "table.h5"
    solve(mesh, path, **kw)
    expected = load_table(path).p
    with h5py.File(path, "r+") as f:
        del f.attrs["lsqr_probe"]
        for key in ("ilu_gain", "ilu_shifted", "effective_tol", "equation_residual"):
            del f["solver_" + key]
        f["p"][:] = 9.
    before = path.read_bytes()
    labels = solve(mesh, path, **kw, resume="check", maxiter=2000)
    np.testing.assert_array_equal(labels, ["complete", "recheck", "recheck"])
    assert path.read_bytes() == before
    solve(mesh, path, **kw, resume=True)
    np.testing.assert_allclose(load_table(path).p, expected, atol=1e-6)


@pytest.mark.parametrize("key", ["solver_krylov", "solve_seconds", "near_setup_seconds"])
def test_resume_validates_records_before_changing_limit(tmp_path, mesh, key):
    path = tmp_path / "restart.h5"
    options = dict(krylov="lsqr", integration="near")
    with pytest.raises(bem_core.FrequencyLimitReached):
        solve(mesh, path, max_frequencies=1, **options)
    with h5py.File(path, "r+") as f:
        if key == "solve_seconds":
            f.attrs[key] = "unknown"
        else:
            del f[key]
            f[key] = np.zeros(3, dtype=int) if key == "solver_krylov" else np.zeros(1)
    before = path.read_bytes()
    for mode in ("check", True):
        with pytest.raises(ValueError, match=key):
            solve(mesh, path, maxiter=2000, resume=mode, **options)
        assert path.read_bytes() == before


@pytest.mark.parametrize("check", [True, False])
def test_previous_table_partly_rechecked(tmp_path, mesh, check):
    from stl2bem.report import _progress_rows

    path = tmp_path / "old.h5"
    kw = dict(check_pressure=check, krylov="lsqr")
    solve(mesh, path, **kw)
    with h5py.File(path, "r+") as f:
        if check:
            del f.attrs["row_tol"]
            del f["solver_row_residual"]
        else:
            del f.attrs["lsqr_probe"]
            for key in ("ilu_gain", "ilu_shifted", "effective_tol", "equation_residual"):
                del f["solver_" + key]
    with pytest.raises(bem_core.FrequencyLimitReached):
        solve(mesh, path, **kw, resume=True, max_frequencies=1)
    with h5py.File(path) as f:
        assert [r["status"] for r in _progress_rows(f)] == ["complete", "complete", "pending"]
    solve(mesh, path, **kw, resume=True)
    assert np.isfinite(load_table(path).p).all()


def test_unpreconditioned_receiver_row(tmp_path):
    m = _assembly()
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [3430 / (2 * np.pi)],
            bem_core.direction_grid([200], [0]))
    options = dict(backend="numpy", precision="double", panel_indices=[66], verbose=False)
    path = tmp_path / "row.h5"
    ref = tmp_path / "ref.h5"
    solve_table(*args, ref, **options)
    solve_table(*args, path, solver="iterative", check_pressure=True, save_adjoint=True,
                **options)
    with h5py.File(path) as f:
        assert f["solver_row_residual"][0] <= 1e-5
    np.testing.assert_allclose(load_table(path).p, load_table(ref).p, atol=1e-5, rtol=1e-3)


def test_recheck_unverified_rows_on_resume(tmp_path, mesh):
    path = tmp_path / "rows.h5"
    solve(mesh, path, krylov="lsqr")
    with h5py.File(path, "r+") as f:
        f["solver_row_residual"][1] = 1.
        f["p"][0, 0, 1] = 12.
    with pytest.raises(ValueError, match="pressure check"):
        load_table(path)
    solve(mesh, path, krylov="lsqr", resume=True)
    assert load_table(path).p[0, 0, 1] != 12.
    with h5py.File(path, "r+") as f:
        del f["solver_row_residual"]
        f["p"][0, 0, 2] = 17.
    with pytest.raises(ValueError, match="pressure check"):
        load_table(path)
    solve(mesh, path, krylov="lsqr", resume=True)
    assert load_table(path).p[0, 0, 2] != 17.


@pytest.mark.parametrize("requested", ["auto", "lsqr"])
def test_wrong_method_with_lsqr_residual(tmp_path, mesh, requested):
    path = tmp_path / "method.h5"
    solve(mesh, path, krylov="lsqr")
    with h5py.File(path, "r+") as table:
        table.attrs["krylov"] = requested
        table["solver_krylov"][1] = b"gmres"
        table["solver_row_residual"][1] = .5
    with pytest.raises(ValueError, match="pressure check"):
        load_table(path)


def test_auto_method_with_lsqr_residual(tmp_path, mesh):
    path = tmp_path / "auto.h5"
    solve(mesh, path, check_pressure=False, krylov="lsqr", tol=1e-7)
    with h5py.File(path, "r+") as table:
        table.attrs["krylov"] = "auto"
        table["solver_krylov"][1] = b"gmres"
        table["solver_equation_residual"][1] = .5
    with pytest.raises(ValueError, match="did not converge"):
        load_table(path)


@pytest.mark.parametrize("key", ["krylov", "chief_weight"])
def test_inconsistent_solver_settings(tmp_path, mesh, key):
    path = tmp_path / "inconsistent.h5"
    options = dict(check_pressure=False, krylov="lsqr", chief_band=True, tol=1e-7)
    solve(mesh, path, **options)
    with h5py.File(path, "r+") as table:
        if key == "krylov":
            table.attrs[key] = "gmres"
        else:
            table[key][-1] = 0 if table["chief_active"][-1] else 1
    with pytest.raises(ValueError):
        load_table(path)
    with pytest.raises(ValueError, match=key):
        solve(mesh, path, resume=True, **options)


def test_resume_pressure_checks_without_row_metadata(tmp_path, mesh):
    path = tmp_path / "old.h5"
    solve(mesh, path, krylov="lsqr")
    with h5py.File(path, "r+") as f:
        del f.attrs["row_tol"]
        del f["solver_row_residual"]
    from stl2bem.report import _progress_rows

    with pytest.warns(RuntimeWarning, match="lack receiver row residuals"):
        reference = load_table(path).p
    with h5py.File(path) as f:
        assert [r["status"] for r in _progress_rows(f)] == [
            "complete", "unverified", "unverified"]
    solve(mesh, path, krylov="lsqr", resume=True)
    np.testing.assert_allclose(load_table(path).p, reference)
    with h5py.File(path, "r+") as f:
        assert np.isfinite(f["solver_row_residual"][1:]).all()
        f["solver_krylov"][1] = b""
    with pytest.raises(ValueError, match="pressure check"):
        load_table(path)


def test_iteration_limit(tmp_path, mesh):
    path = tmp_path / "p.h5"
    solve(mesh, path, maxiter=1)
    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["freq_done"][:], [1, 0, 0])
    solve(mesh, path, resume=True, maxiter=100)
    assert np.isfinite(load_table(path).p).all()


def test_pressure_ratio():
    x = np.zeros((3, 1025), complex)
    y = x.copy()
    x[2, -1] = 1e-5j
    assert bem_core._pressure_ratio(x, y) == pytest.approx(1.)
    y[0, 0] = np.nan
    assert np.isinf(bem_core._pressure_ratio(x, y))


def test_nearfield(tmp_path, mesh, monkeypatch):
    path = tmp_path / "p.h5"
    solve(mesh, path)
    expected = load_table(path).p
    field = iterative.NearField(mesh)
    monkeypatch.setattr(iterative, "nearfield_pairs", lambda *args: pytest.fail("second search"))
    solve(mesh, path, nearfield=field)
    np.testing.assert_array_equal(load_table(path).p, expected)
    with h5py.File(path) as f:
        assert f.attrs["nearfield_nnz"] == field.nnz
    mesh.centroids[0, 0] += 1e-6
    with pytest.raises(ValueError, match="nearfield"):
        solve(mesh, path, nearfield=field)


def test_nearfield_preview(mesh, tmp_path, monkeypatch):
    path = tmp_path / "p.h5"
    solve(mesh, path)
    stored = iterative.NearField(mesh)
    with monkeypatch.context() as check:
        check.setattr(iterative, "nearfield_pairs", lambda *a: pytest.fail("stored pair list"))
        summary = iterative.NearField(mesh, store_pairs=False)
        assert summary.nnz == stored.nnz
        assert summary.thin_fraction == stored.thin_fraction
        solve(mesh, path, resume="check")
        solve(mesh, path, resume="check", nearfield=summary)
        solve(mesh, path, resume=True, nearfield=summary)
    new = tmp_path / "new.h5"
    solve(mesh, new, nearfield=summary)
    np.testing.assert_array_equal(load_table(path).p, load_table(new).p)


def test_nearfield_count_repeated_points():
    centers = np.array([[0., 0., 0.], [0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
    normals = np.array([[-1., 0., 0.], [0., 1., 0.], [1., 0., 0.], [1., 0., 0.]])
    for radius in (0., np.nextafter(1., 0.), 1., 2.):
        pairs = iterative.nearfield_pairs(centers, radius)
        nnz, thin = iterative._nearfield_stats(centers, normals, radius)
        assert nnz == len(centers) + len(pairs[0])
        assert thin == iterative.thin_fraction(normals, centers, pairs)


def test_estimate():
    args = (1000, 3, 32, 2, 4, 32)
    kw = dict(solver="iterative", itemsize=16)
    sparse = estimate_cost(*args, **kw, nearfield_nnz=20000)
    dense = estimate_cost(*args, **kw, nearfield_nnz=40000)
    assert dense["nearfield_gb"] == 2 * sparse["nearfield_gb"]
    assert dense["seconds"] > sparse["seconds"]
    assert estimate_cost(*args, **kw, check_pressure=True)["seconds"] > dense["seconds"]
    with pytest.raises(ValueError, match="nearfield_nnz"):
        estimate_cost(*args, **kw, nearfield_nnz=999)


def test_invalid_settings(tmp_path, mesh):
    for kw in [dict(precision="single"), dict(solver="direct")]:
        with pytest.raises(ValueError, match="check_pressure"):
            solve(mesh, tmp_path / "p.h5", **kw)


def test_gmres_gap_preview(tmp_path, capsys):
    m = _plates()
    stl, out = tmp_path / "plates.stl", tmp_path / "gap.h5"
    write_stl(stl, m.verts[m.tris])
    args = ["--stl", str(stl), "--units", "m", "--out", str(out), "--n_receivers", "1",
            "--backend", "numpy", "--solver", "iterative", "--no_chief", "--dry_run"]
    assert main(args + ["--precision", "single"]) == 0
    assert "Single precision GMRES will skip" in capsys.readouterr().out
    assert main(args + ["--precision", "mixed", "--integration", "analytic"]) == 0
    report = capsys.readouterr().out
    assert "GMRES and LSQR use double precision" in report
    assert "single precision GMRES products" not in report
    assert not out.exists()


def test_cli(tmp_path, mesh, monkeypatch, capsys):
    stl, out = tmp_path / "box.stl", tmp_path / "p.h5"
    write_stl(stl, mesh.verts[mesh.tris])
    args = ["--stl", str(stl), "--units", "m", "--out", str(out), "--n_receivers", "1",
            "--n_az", "4", "--n_el", "3", "--n_chief", "1", "--fs", "2600", "--nfft", "2",
            "--backend", "numpy", "--solver", "iterative", "--check_pressure"]
    assert main(args + ["--dry_run"]) == 0
    report = capsys.readouterr().out
    line, = (s for s in report.splitlines() if "preconditioner ~" in s)
    size, unit = line.split("preconditioner ~", 1)[1].strip().split(" ", 1)
    assert float(size) > 0 and unit == "MB of additional RAM"
    assert not out.exists()
    with monkeypatch.context() as patch:
        patch.setattr(bem_core, "_pressure_ratio", lambda x, y: 2.)
        with pytest.raises(SystemExit, match="Pressure check failed"):
            main(args + ["--free_field"])
    assert not (tmp_path / "p_free_field.h5").exists()
    assert main(args + ["--resume"]) == 0
    assert np.isfinite(load_table(out).p).all()


def test_thin_wall_blocks():
    rng = np.random.default_rng(62)
    centers = rng.normal(size=(2000, 3))
    normals = rng.normal(size=(2000, 3))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    rows, cols = iterative.nearfield_pairs(centers, .8)
    assert len(rows) > 65536
    opposite = (normals[rows] * normals[cols]).sum(1) < -.5
    behind = ((centers[cols] - centers[rows]) * normals[rows]).sum(1) < 0
    expected = len(np.unique(rows[opposite & behind])) / len(centers)
    assert iterative.thin_fraction(normals, centers, (rows, cols)) == expected
    assert iterative._nearfield_stats(centers, normals, .8) == (len(centers) + len(rows), expected)
