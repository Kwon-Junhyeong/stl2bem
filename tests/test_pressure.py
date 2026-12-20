"""Pressure agreement and near-field reuse in iterative solves."""
import h5py
import numpy as np
import pytest

from stl2bem import estimate_cost, mesh_from_arrays, solve_table, write_stl
from stl2bem.analysis import load_table
from stl2bem import bem_core, iterative
from stl2bem.run import main
from stl2bem.shapes import box


@pytest.fixture
def mesh():
    return mesh_from_arrays(*box(.1, .09, .08, 1))


def solve(mesh, path, **options):
    kw = dict(backend="numpy", solver="iterative", precision="double", check_pressure=True,
              verbose=False, panel_indices=np.array([1, 3]), chief_points=np.zeros((1, 3)))
    kw.update(options)
    solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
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


def test_pressure_mismatch(tmp_path, mesh, monkeypatch):
    path = tmp_path / "p.h5"
    with monkeypatch.context() as patch:
        values = iter([0., 2.])
        patch.setattr(bem_core, "_pressure_ratio", lambda x, y: next(values))
        solve(mesh, path)
    with h5py.File(path, "r+") as f:
        np.testing.assert_array_equal(f["solver_converged"][:], [0, 1, 1])
        np.testing.assert_array_equal(f["freq_done"][:], [1, 1, 0])
        f["freq_done"][2] = 1
        f["p"][0, 0, 1] = 123.
    with pytest.raises(ValueError, match="pressure check"):
        load_table(path)
    assert load_table(path, band=(0, 1300)).p[0, 0, 1] == 123.
    with pytest.raises(ValueError, match="cannot resume"):
        solve(mesh, path, resume=True, check_pressure=False)
    solve(mesh, path, resume=True)
    assert load_table(path).p[0, 0, 1] == 123.
    with h5py.File(path) as f:
        assert f["solver_pressure_ratio"][2] <= 1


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


def test_cli(tmp_path, mesh, monkeypatch, capsys):
    stl, out = tmp_path / "box.stl", tmp_path / "p.h5"
    write_stl(stl, mesh.verts[mesh.tris])
    args = ["--stl", str(stl), "--units", "m", "--out", str(out), "--n_receivers", "1",
            "--n_az", "4", "--n_el", "3", "--n_chief", "1", "--fs", "2600", "--nfft", "2",
            "--backend", "numpy", "--solver", "iterative", "--check_pressure"]
    assert main(args + ["--dry_run"]) == 0
    assert " MB of RAM" in capsys.readouterr().out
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
