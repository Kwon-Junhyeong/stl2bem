"""Plane-wave evaluation from receiver rows at additional angles."""

import csv

import h5py
import numpy as np
import pytest

import stl2bem as bem
from stl2bem.run import main
from stl2bem.shapes import icosphere


@pytest.fixture
def mesh():
    return bem.mesh_from_arrays(*icosphere(.1, 1))


def system(mesh, freqs=(0, 600, 1715)):
    return mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas, freqs


def receivers(mesh, kind):
    if kind == "element":
        return dict(panel_indices=[2, 5])
    if kind == "field":
        return dict(receivers=.22 * np.eye(3))
    edge = mesh.verts[mesh.tris[3, :2]].mean(axis=0)
    mics = np.vstack((mesh.verts[1], edge, mesh.centroids[12]))
    pos, elements, _ = bem.surface_receivers(mics, mesh, verbose=False)
    return dict(receivers=pos, receiver_elements=elements)


@pytest.mark.parametrize("kind", ["element", "field", "surface"])
@pytest.mark.parametrize("options", [
    dict(precision="single", use_chief=False),
    dict(precision="double", chief_points=np.zeros((1, 3))),
    dict(precision="mixed", use_chief=False),
    dict(precision="double", normalized_admittance=.25, use_chief=False),
    dict(precision="double", formulation="burton-miller", use_chief=False),
    dict(precision="mixed", solver="iterative", use_chief=False),
    dict(precision="double", solver="iterative", chief_points=np.zeros((1, 3)),
         krylov="lsqr"),
])
def test_evaluate_directions(mesh, tmp_path, options, kind):
    a, b = tmp_path / "one.h5", tmp_path / "more.h5"
    az, el = [31., 70., 135., 260.], [-30., 0., 75.]
    cfg = dict(**receivers(mesh, kind), **options, backend="numpy", tol=1e-8, verbose=False)
    bem.solve_table(*system(mesh), np.eye(3)[:1], a, save_adjoint=True, **cfg)
    bem.solve_table(*system(mesh), bem.direction_grid(az, el), b, adjoint=True, **cfg)
    expected = bem.load_table(b)
    result = bem.evaluate_directions(a, az, el, doa_chunk=5)
    np.testing.assert_allclose(result.doa, expected.doa, atol=1e-7)
    np.testing.assert_array_equal(result.positions, expected.positions)
    np.testing.assert_array_equal(result.freqs, expected.freqs)
    atol = 3e-6 if options["precision"] == "single" else 2e-7
    np.testing.assert_allclose(result.p, expected.p, atol=atol, rtol=0)
    np.testing.assert_array_equal(result.p[:, :, 0], 1)
    with h5py.File(b) as f:
        assert "adjoint" not in f and "save_adjoint" not in f.attrs
    with pytest.raises(ValueError, match="save_adjoint"):
        bem.evaluate_directions(b, az)


@pytest.mark.parametrize("n, chief, bm", [(16383, 0, True), (16384, 0, False),
                                         (16384, 1, False), (17134, 20, False)])
@pytest.mark.parametrize("single", [False, True])
def test_adjoint_storage(n, chief, bm, single, tmp_path):
    from stl2bem.adjoint import _prepare_rows, _storage_bytes, _store_rows

    real, dtype = (np.float32, np.complex64) if single else (np.float64, np.complex128)
    xyz = np.zeros((n, 3), real)
    interior = np.zeros((chief, 3), real) if chief else None
    with h5py.File(tmp_path / "storage.h5", "w") as f:
        f["freqs"] = [0., 500., 1000.]
        ds = _prepare_rows(f, True, xyz, xyz if bm else None, interior, xyz[:2],
                           np.ones(2, real), real, dtype)
        for index in [1, 2]:
            _store_rows(ds, index, np.ones((2, n + chief), dtype), n, 1.)
        f.flush()
        used = sum(v.id.get_storage_size() for v in f["adjoint"].values())
        assert used == _storage_bytes(n, chief, 2, 2, single, bm)
        assert used < 1.01 * (2 * ds[1].nbytes + xyz.nbytes * (1 + int(bm)))


@pytest.mark.parametrize("options", [
    dict(precision="single", chief_points=np.zeros((1, 3))),
    dict(precision="single", formulation="burton-miller", use_chief=False),
    dict(precision="mixed", use_chief=False),
    dict(precision="double", use_chief=False),
])
def test_evaluation_precision(mesh, tmp_path, options):
    path = tmp_path / "rows.h5"
    bem.solve_table(*system(mesh), np.eye(3), path, backend="numpy", save_adjoint=True,
                    **receivers(mesh, "surface"), **options, verbose=False)
    az, el = [15, 91, 207], [-15, 45]
    grid = bem.direction_grid(az, el)
    stored = bem.evaluate_directions(path, az, el)
    out = bem.evaluate_directions(path, az, el, precision="double", doa_chunk=2)
    assert stored.p.dtype == np.complex64
    assert out.p.dtype == np.complex128
    assert out.attrs["solver_precision"] == options["precision"]
    assert out.attrs["evaluation_precision"] == "double"
    arithmetic = "single" if options["precision"] == "single" else "double"
    assert stored.attrs["evaluation_precision"] == arithmetic
    np.testing.assert_array_equal(out.p[:, :, 0], 1.)
    with h5py.File(path) as f:
        g = f["adjoint"]
        centers = g["points"][:].astype(float)
        rec = g["receivers"][:].astype(float)
        weights = g["scale"][:].astype(float)
        for j, hz in enumerate(out.freqs[1:], 1):
            k = 2 * np.pi * hz / f.attrs["c_sound"]
            wave = np.exp(1j * k * (centers @ grid.T))
            if "normals" in g:
                wave *= 1 + g["normals"][:].astype(float) @ grid.T
            expected = g["rows"][j].astype(complex) @ wave
            expected += weights[:, None] * np.exp(1j * k * (rec @ grid.T))
            np.testing.assert_allclose(out.p[:, :, j], expected, atol=1e-12, rtol=0)
    for precision in ("single", "mixed", None, 0):
        with pytest.raises(ValueError, match="precision"):
            bem.evaluate_directions(path, az, precision=precision)


def test_cancellation_in_saved_rows(mesh, tmp_path):
    path = tmp_path / "rows.h5"
    bem.solve_table(*system(mesh, (600,)), np.eye(3), path, backend="numpy", save_adjoint=True,
                    panel_indices=[0], precision="single", use_chief=False, verbose=False)
    with h5py.File(path, "r+") as f:
        g = f["adjoint"]
        k = 2 * np.pi * 600 / f.attrs["c_sound"]
        # Two large contributions with nearly opposite phases at azimuth zero.
        phase = np.exp(1j * k * g["points"][:2, 0].astype(float))
        row = np.zeros(len(mesh.tris), np.complex64)
        row[:2] = [1.e5, -1.e5 * phase[0] / phase[1]]
        g["rows"][0, 0] = row
    result = bem.evaluate_directions(path, 0, precision="double")
    assert result.p.dtype == np.complex128
    expected = row[0] * phase[0] + row[1] * phase[1]
    assert abs(expected) < .01
    np.testing.assert_allclose(result.p, expected, atol=5.e-10, rtol=0)


@pytest.mark.parametrize("precision", ["stored", "double"])
def test_evaluate_csv(mesh, tmp_path, precision):
    path, out = tmp_path / "rows.h5", tmp_path / "extra.csv"
    with pytest.raises(bem.FrequencyLimitReached):
        bem.solve_table(*system(mesh), np.eye(3), path, save_adjoint=True, panel_indices=[0, 3],
                        backend="numpy", precision="double", verbose=False, use_chief=False,
                        max_frequencies=1)
    original = path.read_bytes()
    args = ["evaluate", str(path), "--azimuths", "5", "45", "--elevations", "-30", "15",
            "--doa_chunk", "3", "--csv", str(out)]
    if precision == "double":
        args.extend(["--precision", "double"])
    with pytest.raises(SystemExit, match="incomplete"):
        main(args)
    assert not out.exists()
    args.extend(["--band", "600", "600"])
    assert main(args) == 0
    with out.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    expected = bem.evaluate_directions(path, [5, 45], [-30, 15], band=(600, 600),
                                       precision=precision, doa_chunk=3)
    assert len(rows) == 8
    assert all(float(row["frequency_hz"]) == 600 for row in rows)
    angles = [(float(row["azimuth_deg"]), float(row["elevation_deg"])) for row in rows]
    np.testing.assert_allclose(angles, [(a, e) for a in [5, 45] for e in [-30, 15] for _ in (0, 1)])
    values = [complex(float(row["real"]), float(row["imag"])) for row in rows]
    np.testing.assert_array_equal(values, expected.p[:, :, 0].T.ravel())
    assert path.read_bytes() == original
    with pytest.raises(SystemExit, match="already exists"):
        main(args)


def test_evaluate_csv_frequency_order(mesh, tmp_path):
    file = tmp_path / "rows.h5"
    expected = tmp_path / "full.csv"
    out = tmp_path / "extra.csv"
    order = [1715, 600, 0, 600]
    bem.solve_table(*system(mesh, order), np.eye(3), file, save_adjoint=True, panel_indices=[0, 3],
                    backend="numpy", precision="double", verbose=False, use_chief=False)
    args = ["evaluate", str(file), "--azimuths", "10", "45", "--csv", str(out)]
    full = bem.evaluate_directions(file, [10, 45])
    np.testing.assert_array_equal(full.freqs, order)
    assert bem.write_csv(full, expected) == 12
    assert main(args) == 0
    assert out.read_bytes() == expected.read_bytes()
    with expected.open(newline="", encoding="utf-8") as stream:
        hz = [float(row["frequency_hz"]) for row in csv.DictReader(stream)]
    np.testing.assert_array_equal(hz, np.repeat([0, 600, 1715], 4))

    with h5py.File(file, "r+") as f:
        f["adjoint/rows"][3, 0, 0] += 1
    bad = tmp_path / "failed.csv"
    args[-1] = str(bad)
    with pytest.raises(SystemExit, match="duplicate frequency"):
        main(args)
    with h5py.File(file, "r+") as f:
        f["adjoint/rows"][3] = f["adjoint/rows"][1]
        f["adjoint/rows"][0, 0, 0] = complex(np.nan)
    with pytest.raises(SystemExit, match="1715 Hz"):
        main(args)
    assert set(tmp_path.iterdir()) == {file, expected, out}


def test_inconsistent_geometry(mesh, tmp_path):
    file = tmp_path / "rows.h5"
    bem.solve_table(*system(mesh), np.eye(3), file, save_adjoint=True, panel_indices=[0, 3],
                    backend="numpy", precision="double", verbose=False,
                    chief_points=np.zeros((1, 3)))
    with h5py.File(file, "r+") as f:
        f["chief_points"][0, 0] = .01
    with pytest.raises(ValueError, match="geometry"):
        bem.evaluate_directions(file, 45)
    with h5py.File(file, "r+") as f:
        f["chief_points"][0, 0] = 0
        del f.attrs["formulation"]
    with pytest.raises(ValueError, match="formulation"):
        bem.evaluate_directions(file, 45)
    with h5py.File(file, "r+") as f:
        f.attrs["formulation"] = "chief"
        del f.attrs["c_sound"]
    with pytest.raises(ValueError, match="metadata"):
        bem.evaluate_directions(file, 45)


def test_evaluate_unrelated_file(tmp_path):
    file, out = tmp_path / "other.h5", tmp_path / "extra.csv"
    with h5py.File(file, "w") as f:
        f["values"] = [0, 1]
    with pytest.raises(SystemExit, match="pressure table"):
        main(["evaluate", str(file), "--azimuths", "0", "--csv", str(out)])
    assert not out.exists()


def test_adjoint_resume(mesh, tmp_path):
    file = tmp_path / "partial.h5"
    args = (*system(mesh), np.eye(3), file)
    cfg = dict(panel_indices=[0, 3], backend="numpy", precision="double", verbose=False,
               use_chief=False)
    with pytest.raises(bem.FrequencyLimitReached):
        bem.solve_table(*args, save_adjoint=True, max_frequencies=1, **cfg)
    with pytest.raises(ValueError, match="incomplete"):
        bem.evaluate_directions(file, 60)
    seen = bem.evaluate_directions(file, [5, 45], band=(600, 600))
    with pytest.raises(ValueError, match="save_adjoint"):
        bem.solve_table(*args, resume=True, **cfg)
    with h5py.File(file, "r+") as f:
        saved = f["adjoint/rows"][1]
    bem.solve_table(*args, resume=True, save_adjoint=True, **cfg)
    out = bem.evaluate_directions(file, [5, 45])
    np.testing.assert_array_equal(out.p[..., 1:2], seen.p)
    with h5py.File(file, "r+") as f:
        np.testing.assert_array_equal(f["adjoint/rows"][1], saved)
        f["adjoint/rows"][1, 0, 0] = complex(np.nan)
    with pytest.raises(ValueError, match="invalid adjoint rows"):
        bem.evaluate_directions(file, 0)
    bem.solve_table(*args, resume=True, save_adjoint=True, **cfg)
    np.testing.assert_array_equal(bem.evaluate_directions(file, [5, 45]).p, out.p)
    with h5py.File(file, "r+") as f:
        f["adjoint/points"][1, 1] = .2
    with pytest.raises(ValueError, match="adjoint points"):
        bem.solve_table(*args, resume=True, save_adjoint=True, **cfg)


def test_adjoint_chief_weights(mesh, tmp_path):
    a, b = tmp_path / "saved.h5", tmp_path / "direct.h5"
    from stl2bem.chief import _chief_cutoff

    cutoff = _chief_cutoff(mesh.verts, 343.)
    args = system(mesh, freqs=cutoff * np.array([.8, 1., 1.25, 1.5]))
    cfg = dict(panel_indices=[0], backend="numpy", precision="double", verbose=False,
               chief_band=True, chief_points=np.array([[.003, .02, .001]]))
    bem.solve_table(*args, np.eye(3)[:1], a, save_adjoint=True, **cfg)
    with h5py.File(a) as f:
        weights = f["chief_weight"][:]
        assert weights[0] == 0 and np.any((weights > 0) & (weights < 1))
        np.testing.assert_array_equal(f["adjoint/rows"][0, :, -1], 0)
    bem.solve_table(*args, bem.direction_grid([45, 90], 20), b, adjoint=False, **cfg)
    output = bem.evaluate_directions(a, [45, 90], 20)
    np.testing.assert_allclose(output.p, bem.load_table(b).p, atol=1e-7)


def test_simulate_adjoint(mesh, tmp_path, capsys):
    model, file = tmp_path / "body.stl", tmp_path / "saved.h5"
    bem.write_stl(model, mesh.verts[mesh.tris])
    args = (model, mesh.verts[:4])
    cfg = dict(units="m", freqs=[0., 500., 800.], azimuths=[30.], backend="numpy")
    with pytest.raises(ValueError, match="output path"):
        bem.simulate(*args, save_adjoint=True, **cfg)
    with pytest.raises(ValueError, match="plane waves"):
        bem.simulate(*args, save_adjoint=True, source_distance=.5, out=file, **cfg)
    seen = bem.simulate(*args, save_adjoint=True, out=file, **cfg)
    out = bem.evaluate_directions(file, 30)
    np.testing.assert_array_equal(seen.p, out.p)
    assert main(["inspect", str(file)]) == 0
    assert "Adjoint rows saved" in capsys.readouterr().out
    with pytest.raises(ValueError, match="no frequencies"):
        bem.evaluate_directions(file, 20, band=(10, 20))
    with pytest.raises(ValueError, match="doa_chunk"):
        bem.evaluate_directions(file, 20, doa_chunk=0)


def test_adjoint_command(mesh, tmp_path, capsys):
    model, file = tmp_path / "body.stl", tmp_path / "cli.h5"
    bem.write_stl(model, mesh.verts[mesh.tris])
    cmd = ["--stl", str(model), "--units", "m", "--out", str(file), "--frequencies",
           "500", "--save_adjoint", "--azimuths", "0", "--n_receivers", "3", "--backend", "numpy"]
    with pytest.raises(SystemExit, match="--save_adjoint"):
        main(cmd + ["--solve_per", "direction"])
    assert main(cmd + ["--dry_run"]) == 0 and not file.exists()
    assert "additional data" in capsys.readouterr().out
    assert main(cmd) == 0
    assert bem.evaluate_directions(file, [0, 30]).p.shape == (3, 2, 1)
