"""Frequency sweeps with receiver solutions as initial guesses."""
import h5py
import numpy as np
import pytest

import stl2bem as bem
from stl2bem.iterative import _AdjointHistory
from stl2bem.report import _progress_rows
from stl2bem.run import main
from stl2bem.shapes import box, icosphere


@pytest.fixture
def mesh():
    return bem.mesh_from_arrays(*icosphere(.1, 1))


def solve(m, path, hz, **opts):
    setup = dict(precision="double", backend="numpy", solver="iterative", verbose=False,
                 reuse_adjoint=True, panel_indices=[3, 8, 9, 17], use_chief=False)
    setup.update(opts)
    grid = None if "sources" in setup else bem.direction_grid(np.arange(0, 360, 10), [0.])
    return bem.solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, hz, grid,
                           path, **setup)


def test_resume_adjoint_precision(mesh, tmp_path):
    path = tmp_path / "resume.h5"
    hz = [500., 510., 520.]
    solve(mesh, path, hz, save_adjoint=True, krylov="gmres")
    with pytest.raises(ValueError, match="precision"):
        solve(mesh, path, hz, resume="check", save_adjoint=True, krylov="gmres",
              precision="single", reuse_adjoint=False)


@pytest.mark.parametrize("precision,check", [("double", False), ("double", True),
                                             ("mixed", False)])
def test_receiver_sweep(mesh, tmp_path, precision, check):
    hz = np.arange(900, 980, 10)
    path, cold, ref = [tmp_path / name for name in ("history.h5", "cold.h5", "direct.h5")]
    opts = dict(precision=precision, check_pressure=check, save_adjoint=True)
    solve(mesh, ref, hz, solver="direct", adjoint=False, reuse_adjoint=False)
    solve(mesh, cold, hz, reuse_adjoint=False, **opts)
    solve(mesh, path, hz, **opts)
    np.testing.assert_allclose(bem.load_table(path).p, bem.load_table(ref).p,
                               atol=1.e-5, rtol=1.e-3)
    for f in (cold, path):
        p = bem.evaluate_directions(f, np.arange(0, 360, 10)).p
        np.testing.assert_allclose(p, bem.load_table(f).p, atol=1.e-6, rtol=1.e-5)
    with h5py.File(path) as a, h5py.File(cold) as b:
        assert "solver_history_size" not in b
        assert "reuse_adjoint" not in b.attrs
        np.testing.assert_array_equal(a["solver_history_size"][:], [0, 1, 2, 3, 3, 3, 3, 3])
        np.testing.assert_array_equal(a["solver_reused_receivers"][:], [0] + [4] * 7)
        assert a["solver_products"][:].sum() < b["solver_products"][:].sum()
        assert a["solver_products"][0] == b["solver_products"][0]
        assert a["freq_done"][:].all()
        if check:
            assert (a["solver_pressure_ratio"][:] <= 1).all()
        assert list(_progress_rows(a))[-1]["reused_receivers"] == 4


@pytest.mark.parametrize("check", [False, True])
def test_lsqr_minimum_norm_rows(mesh, tmp_path, check):
    hz = np.arange(1685., 1760., 10.)
    path, cold, ref = [tmp_path / name for name in ("history.h5", "cold.h5", "direct.h5")]
    opts = dict(save_adjoint=True, use_chief=True, chief_points=np.eye(3) * .01)
    solve(mesh, ref, hz, solver="direct", adjoint=True, reuse_adjoint=False, **opts)
    opts.update(krylov="lsqr", tol=1.e-7, check_pressure=check)
    solve(mesh, cold, hz, reuse_adjoint=False, **opts)
    solve(mesh, path, hz, **opts)
    with h5py.File(path) as a, h5py.File(ref) as b, h5py.File(cold) as c:
        expected = b["adjoint/rows"][:]
        diff = np.linalg.norm(a["adjoint/rows"][:] - expected, axis=-1)
        assert np.max(diff / np.linalg.norm(expected, axis=-1)) < 1.e-6
        np.testing.assert_array_equal(a["solver_history_size"][:], [0, 1, 2, 3, 3, 3, 3, 3])
        np.testing.assert_array_equal(a["solver_reused_receivers"][:], [0] + [4] * 7)
        assert a["solver_products"][:].sum() < c["solver_products"][:].sum()
        assert a["freq_done"][:].all()
        if check:
            assert (a["solver_pressure_ratio"][:] <= 1.).all()
    angles = [2.1, 13.7, 22., 315.]
    np.testing.assert_allclose(bem.evaluate_directions(path, angles).p,
                               bem.evaluate_directions(ref, angles).p, atol=1.e-5, rtol=1.e-3)
    np.testing.assert_array_equal(solve(mesh, path, hz, resume="check", **opts), "complete")


@pytest.mark.parametrize("budget,capacity", [(8.5, 0), (9.5, 1), (11., 3)])
def test_lsqr_history_workspace(mesh, tmp_path, budget, capacity):
    n = len(mesh.tris)
    size = 16 * (n + 3) * 4
    mb = budget * size / 2**20
    args = (n, 3, 36, 6, 4, 36)
    opts = dict(itemsize=16, solver="iterative", krylov="lsqr", budget_mb=mb, adjoint=True)
    cost = bem.estimate_cost(*args, reuse_adjoint=True, **opts)
    cold = bem.estimate_cost(*args, **opts)
    assert cost["history_capacity"] == capacity
    assert cost["history_bytes"] == (size * (8 + capacity) if capacity else 0)
    assert (cost["memory_gb"] - cold["memory_gb"]) * 1.e9 == pytest.approx(cost["history_bytes"])
    path = tmp_path / "workspace.h5"
    solve(mesh, path, np.arange(900, 960, 10), budget_mb=mb, use_chief=True,
          chief_points=np.eye(3) * .01, krylov="lsqr")
    with h5py.File(path) as f:
        assert f["freq_done"][:].all()
        assert f["solver_history_size"][:].max() == capacity


def test_resume_discards_history(mesh, tmp_path):
    path, full = tmp_path / "partial.h5", tmp_path / "full.h5"
    hz = np.arange(700, 780, 10)
    opts = dict(save_adjoint=True)
    solve(mesh, full, hz, **opts)
    with pytest.raises(bem.FrequencyLimitReached):
        solve(mesh, path, hz, max_frequencies=3, **opts)
    with h5py.File(path) as f:
        rows = f["adjoint/rows"][:3]
        original = f["p"][:, :, :3]
        elapsed = f["frequency_seconds"][:3]
    before = path.read_bytes()
    status = solve(mesh, path, hz, resume="check", **opts)
    assert status.tolist() == ["complete"] * 3 + ["pending"] * 5
    with pytest.raises(ValueError, match="reuse_adjoint"):
        solve(mesh, path, hz, resume=True, reuse_adjoint=False, **opts)
    assert path.read_bytes() == before
    solve(mesh, path, hz, resume=True, **opts)
    with h5py.File(path, "r+") as f:
        np.testing.assert_array_equal(f["adjoint/rows"][:3], rows)
        np.testing.assert_array_equal(f["p"][:, :, :3], original)
        np.testing.assert_array_equal(f["frequency_seconds"][:3], elapsed)
        np.testing.assert_array_equal(f["solver_history_size"][:], [0, 1, 2, 0, 1, 2, 3, 3])
        f["freq_done"][[1, 2, 4, 7]] = 0
    solve(mesh, path, hz, resume=True, **opts)
    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["solver_history_size"][:], [0, 0, 1, 0, 0, 2, 3, 0])
    np.testing.assert_allclose(bem.load_table(path).p, bem.load_table(full).p,
                               atol=1.e-5, rtol=1.e-3)


@pytest.mark.parametrize("method", ["gmres", "lsqr"])
def test_rejected_rows(mesh, tmp_path, monkeypatch, method):
    path = tmp_path / "rejected.h5"
    hz = np.arange(900, 950, 10)
    original = _AdjointHistory.guess

    def damaged(self, block, n):
        guess = original(self, block, n).copy()
        guess[:, 0] = np.nan
        guess[:, 2] *= .2
        return guess

    monkeypatch.setattr(_AdjointHistory, "guess", damaged)
    opts = dict(krylov=method, use_chief=True, chief_points=np.eye(3) * .01)
    solve(mesh, path, hz, **opts)
    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["solver_history_size"][:], [0, 1, 0, 0, 0])
        np.testing.assert_array_equal(f["solver_reused_receivers"][:], [0, 2, 0, 0, 0])
        assert f["freq_done"][:].all()
    cold = tmp_path / "independent.h5"
    solve(mesh, cold, hz, reuse_adjoint=False, **opts)
    np.testing.assert_allclose(bem.load_table(path).p, bem.load_table(cold).p,
                               atol=1.e-5, rtol=1.e-3)


@pytest.mark.parametrize("precision,hz,limit,n,panel", [
    ("double", [2300., 2700.], 11, 2, 2), ("mixed", [2100., 2500.], 12, 2, 2),
    ("double", [2540., 2780.], 14, 3, 5), ("mixed", [2240., 2480.], 10, 2, 6)])
def test_limited_iterations(tmp_path, precision, hz, limit, n, panel):
    mesh = bem.mesh_from_arrays(*box(.2, .14, .08, (n, 2, 1)))
    path, cold = tmp_path / "limited.h5", tmp_path / "independent.h5"
    opts = dict(integration="analytic", precision=precision, panel_indices=[panel], maxiter=limit)
    solve(mesh, cold, hz, reuse_adjoint=False, **opts)
    solve(mesh, path, hz, **opts)
    with h5py.File(path) as f:
        assert f["freq_done"][:].all()
        assert f["solver_iterations"][:].max() <= limit
        np.testing.assert_array_equal(f["solver_history_size"][:], [0, 0])
        np.testing.assert_array_equal(f["solver_reused_receivers"][:], 0)
    np.testing.assert_allclose(bem.load_table(path).p, bem.load_table(cold).p,
                               atol=1.e-5, rtol=1.e-3)


def test_short_solve_skips_prediction(tmp_path):
    mesh = bem.mesh_from_arrays(*icosphere(.1, 0))
    path = tmp_path / "short.h5"
    solve(mesh, path, np.arange(100., 6000., 1100.), panel_indices=[2], integration="centroid")
    with h5py.File(path) as f:
        assert f["freq_done"][:].all()
        np.testing.assert_array_equal(f["solver_history_size"][:], 0)
        np.testing.assert_array_equal(f["solver_products"][:], 3)


def test_material_and_spacing_changes(mesh, tmp_path):
    hz = [940., 930., 920., 900., 880., 860., 840., 820.]
    path = tmp_path / "materials.h5"
    z = np.full((2, len(hz)), 4100. - 140j)
    z[1, 5:] += 850.j
    opts = dict(impedance=z, material_ids=np.arange(len(mesh.tris)) % 3, rho=1.2)
    solve(mesh, path, hz, **opts)
    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["solver_history_size"][:], [0, 1, 2, 0, 1, 0, 1, 2])
        assert f["freq_done"][:].all()
    ref = tmp_path / "direct.h5"
    solve(mesh, ref, hz, solver="direct", reuse_adjoint=False, adjoint=False, **opts)
    with h5py.File(ref) as f, h5py.File(path) as g:
        np.testing.assert_allclose(g["p"][:], f["p"][:], atol=1.e-5, rtol=1.e-3)


def test_failed_pressure_check(mesh, tmp_path, monkeypatch):
    from stl2bem import bem_core

    hz = [900., 910., 920., 930.]
    path = tmp_path / "mismatch.h5"
    values = iter([0., 2., 0., 0.])
    with monkeypatch.context() as patch:
        patch.setattr(bem_core, "_pressure_ratio", lambda x, y: next(values))
        solve(mesh, path, hz, check_pressure=True)
    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["freq_done"][:], [1, 0, 1, 1])
        np.testing.assert_array_equal(f["solver_history_size"][:], [0, 1, 0, 1])
    with pytest.raises(ValueError, match="pressure check"):
        bem.load_table(path)
    solve(mesh, path, hz, check_pressure=True, resume=True)
    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["solver_history_size"][:], [0, 0, 0, 1])
        assert f["freq_done"][:].all()


def test_chief_switch(mesh, tmp_path):
    path = tmp_path / "chief.h5"
    hz = [720., 730., 740., 750., 760., 750., 740., 730.]
    opts = dict(use_chief=True, chief_band=True, chief_points=np.eye(3) * .01)
    solve(mesh, path, hz, **opts)
    with h5py.File(path) as f:
        assert 740. < f.attrs["chief_cutoff_hz"] < 750.
        assert f["solver_krylov"][:].tolist() == [b"gmres"] * 3 + [b"lsqr"] * 3 + [b"gmres"] * 2
        np.testing.assert_array_equal(f["solver_history_size"][:], [0, 1, 2, 0, 0, 0, 0, 1])
        assert f["freq_done"][:].all()
    solve(mesh, path, hz, krylov="gmres", **opts)
    with h5py.File(path) as f:
        assert (f["solver_krylov"][:] == b"gmres").all()
        np.testing.assert_array_equal(f["solver_history_size"][:], [0, 1, 2, 0, 0, 0, 0, 1])


@pytest.mark.parametrize("method,budget", [("lsqr", ".034"), ("auto", ".004")])
def test_history_below_chief_band(mesh, tmp_path, capsys, method, budget):
    model, out = tmp_path / "sphere.stl", tmp_path / "band.h5"
    bem.write_stl(model, mesh.verts[mesh.tris])
    cmd = ["--stl", str(model), "--units", "m", "--out", str(out), "--frequencies",
           "700", "710", "720", "1200", "--azimuths", "0", "--n_receivers", "3",
           "--backend", "numpy", "--chief_band", "--solver", "iterative", "--reuse_adjoint",
           "--receivers", "snap", "--krylov", method, "--budget_mb", budget]
    assert main(cmd + ["--dry_run"]) == 0
    assert "up to 1 previous" in capsys.readouterr().out
    assert main(cmd) == 0
    with h5py.File(out) as f:
        np.testing.assert_array_equal(f["solver_history_size"][:], [0, 1, 1, 0])
        assert f["freq_done"][:].all()


def test_no_lsqr_tracking_across_bands(mesh, tmp_path, monkeypatch):
    from stl2bem import iterative

    lsqr = iterative.lsqr

    def check(*args, **kwargs):
        assert kwargs.get("preimage") is None
        return lsqr(*args, **kwargs)

    monkeypatch.setattr(iterative, "lsqr", check)
    path = tmp_path / "bands.h5"
    solve(mesh, path, [700., 750., 760., 1200.], chief_band=True, use_chief=True,
          chief_points=np.eye(3) * .01, krylov="lsqr")
    with h5py.File(path) as f:
        assert f["freq_done"][:].all()


def test_point_source_and_dc(mesh, tmp_path):
    hz = [0., 700., 710., 720.]
    opts = dict(sources=np.eye(3))
    path, ref = tmp_path / "point.h5", tmp_path / "point-ref.h5"
    solve(mesh, path, hz, **opts)
    solve(mesh, ref, hz, solver="direct", reuse_adjoint=False, adjoint=False, **opts)
    with h5py.File(path) as f:
        assert f.attrs["adjoint"]
        np.testing.assert_array_equal(f["solver_history_size"][:], [0, 0, 1, 2])
    np.testing.assert_allclose(bem.load_table(path).p, bem.load_table(ref).p,
                               atol=1.e-5, rtol=1.e-3)


@pytest.mark.parametrize("capacity", [0, 1, 2, 3])
def test_history_capacity_within_workspace(mesh, tmp_path, capacity):
    n = len(mesh.tris)
    budget = (capacity + .125) * 16 * n * 4 / 2**20
    opts = dict(itemsize=16, gpu=False, solver="iterative", adjoint=True,
                krylov="gmres", budget_mb=budget)
    args = (n, 0, 36, 5, 4, 36)
    cost = bem.estimate_cost(*args, reuse_adjoint=True, **opts)
    cold = bem.estimate_cost(*args, **opts)
    assert cost["history_capacity"] == capacity
    assert cost["history_bytes"] == (16 * n * (4 * capacity + 2) if capacity else 0)
    assert (cost["memory_gb"] - cold["memory_gb"]) * 1e9 == pytest.approx(
        cost["history_bytes"])
    path = tmp_path / "limit.h5"
    solve(mesh, path, np.arange(900, 950, 10), budget_mb=budget)
    with h5py.File(path) as f:
        assert f["solver_history_size"][:].max() == capacity
        assert f["solver_reused_receivers"][:].max() == (4 if capacity else 0)


@pytest.mark.parametrize("opts", [dict(reuse_adjoint=1), dict(solver="direct"),
                                  dict(precision="single"), dict(adjoint=False)])
def test_incompatible_options(mesh, tmp_path, opts):
    path = tmp_path / "untouched.h5"
    with pytest.raises(ValueError, match="reuse_adjoint"):
        solve(mesh, path, [900., 910.], **opts)
    assert not path.exists()


@pytest.mark.parametrize("gpu", [False, True])
def test_history_during_pressure_check(gpu):
    args = (500000, 0, 4, 7, 2, 256)
    opts = dict(itemsize=16, solver="iterative", krylov="gmres", gpu=gpu, budget_mb=1024,
                adjoint=True, check_pressure=True)
    base = bem.estimate_cost(*args, **opts)
    peak = bem.estimate_cost(*args, reuse_adjoint=True, **opts)
    rows = 16 * 3 * 500000 * 2
    assert peak["history_bytes"] == rows + 32 * 500000 * 2
    assert (peak["memory_gb"] - base["memory_gb"]) * 1e9 == pytest.approx(rows)
    if gpu:
        assert (peak["gpu_gb"] - base["gpu_gb"]) * 1e9 == pytest.approx(rows)


def test_reuse_progress_on_command_line(mesh, tmp_path, capsys):
    model, out = tmp_path / "sphere.stl", tmp_path / "sweep.h5"
    bem.write_stl(model, mesh.verts[mesh.tris])
    cmd = ["--stl", str(model), "--units", "m", "--out", str(out), "--frequencies",
           "900", "910", "920", "930", "--azimuths", "0", "--n_receivers", "3",
           "--backend", "numpy", "--no_chief", "--solver", "iterative", "--reuse_adjoint"]
    with pytest.raises(SystemExit, match="--reuse_adjoint"):
        main(cmd + ["--solve_per", "direction"])
    assert main(cmd + ["--dry_run"]) == 0 and not out.exists()
    assert "up to 3 previous" in capsys.readouterr().out
    assert main(cmd) == 0
    with h5py.File(out) as f:
        assert f.attrs["reuse_adjoint"] and f.attrs["adjoint"]
        assert f.attrs["precision"] == "double"
        assert f["solver_history_size"][-1] == 3
    assert main(["inspect", str(out), "--progress"]) == 0
    output = capsys.readouterr().out
    assert "History" in output and "Reused" in output


def test_reuse_below_chief_cutoff(mesh, tmp_path):
    model, out = tmp_path / "sphere.stl", tmp_path / "sweep.h5"
    bem.write_stl(model, mesh.verts[mesh.tris])
    result = bem.simulate(model, mesh.verts[:3], units="m", freqs=[100., 110., 120.],
                          azimuths=[30.], backend="numpy", solver="iterative",
                          reuse_adjoint=True, chief_band=True, out=out)
    assert result.p.shape == (3, 1, 3)
    with h5py.File(out) as f:
        np.testing.assert_array_equal(f["solver_history_size"][:], [0, 1, 2])
