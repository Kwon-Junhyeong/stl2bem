"""Pressure tables from microphone coordinates in the CAD frame."""
from pathlib import Path

import h5py
import numpy as np
import pytest

import stl2bem as bem
from stl2bem.run import main
from stl2bem.shapes import box


@pytest.fixture
def device(tmp_path):
    v, t = box(72, 44, 20, 1, center=(0, 0, 10))
    body = bem.write_stl(tmp_path / "body.stl", v[t])
    mics = tmp_path / "mics.csv"
    mics.write_text("x,y,z\n-23,-11,20\n23,-11,20\n", encoding="utf8")
    return body, mics


@pytest.mark.parametrize("origin", ["bbox", "none", "centroid"])
def test_subdivide_stl(device, tmp_path, origin):
    body, mics = device
    path = tmp_path / "fine.h5"
    opts = dict(units="mm", freqs=550, azimuths=[0, 30], backend="numpy", recenter=origin)
    coarse = bem.simulate(body, mics, **opts)
    fine = bem.simulate(body, mics, max_edge=21, max_triangles=500, **opts)
    assert fine.attrs["mesh_type"] == "stl"
    assert fine.attrs["n_input_triangles"] == coarse.attrs["n_full_mesh"]
    assert 12 < fine.attrs["n_full_mesh"] <= 500
    assert fine.attrs["edge_limit_m"] == pytest.approx(.021)
    assert fine.attrs["edge_max_m"] <= .021 * (1 + 1e-12)
    np.testing.assert_allclose(fine.positions, coarse.positions, atol=1e-10)
    main(["--stl", str(body), "--units", "mm", "--mics", str(mics), "--backend", "numpy",
          "--recenter", origin, "--max_edge", "21", "--max_triangles", "500", "--precision",
          "double", "--frequencies", "550", "--azimuths", "0", "30", "--out", str(path)])
    np.testing.assert_array_equal(bem.load_table(path).p, fine.p)
    with pytest.raises(ValueError, match="resume"):
        bem.simulate(body, mics, out=path, max_edge=16, resume=True, **opts)
    np.testing.assert_array_equal(bem.load_table(path).p, fine.p)


@pytest.mark.parametrize("edge, cap, message", [
    (None, 10, "max_triangles"), (15, 30, "max_triangles"),
    (0, 100, "max_edge"), (1, False, "max_triangles"),
])
def test_stl_limits_before_output(device, tmp_path, edge, cap, message):
    body, mics = device
    path = tmp_path / "limited.h5"
    with pytest.raises(ValueError, match=message):
        bem.simulate(body, mics, units="mm", freqs=1000, azimuths=0, backend="numpy",
                     max_edge=edge, max_triangles=cap, out=path)
    assert not path.exists()


def test_preview_in_cad_frame(device, tmp_path, capsys):
    body, mics = device
    mics.write_text("-23,-11,22\n23,-11,20\n", encoding="utf8")
    folder = tmp_path / "empty"
    main(["--stl", str(body), "--units", "mm", "--mics", str(mics), "--backend", "numpy",
          "--frequencies", "2000", "--azimuths", "0", "--out", str(folder), "--dry_run"])
    output = capsys.readouterr().out
    assert "1 -23 -11 20 2.000000" in " ".join(output.split())
    assert "Mic 1: input outside" in output
    assert "Mic 2: input" not in output
    assert not folder.exists()


def test_preview_between_two_surfaces(device, tmp_path, capsys):
    body, mics = device
    mics.write_text("0,0,10\n", encoding="utf8")
    main(["--stl", str(body), "--units", "mm", "--mics", str(mics), "--backend", "numpy",
          "--frequencies", "500", "--azimuths", "0", "--out", str(tmp_path), "--dry_run"])
    output = capsys.readouterr().out
    assert "Mic 1: input inside" in output
    assert "equally close" in output
    assert not list(tmp_path.glob("*.h5"))


def test_selected_frequencies_and_angles(device, tmp_path):
    body, mics = device
    cli = tmp_path / "grid.h5"
    main(["--stl", str(body), "--units", "mm", "--mics", str(mics), "--backend", "numpy",
          "--frequencies", "475", "1620", "--azimuths", "0", "270", "--elevations", "-30", "0",
          "--precision", "double", "--out", str(cli), "--free_field"])
    from_cli = bem.load_table(cli)
    assert from_cli.p.shape == (2, 4, 2)
    assert "fs" not in from_cli.attrs and "nfft" not in from_cli.attrs
    np.testing.assert_array_equal(from_cli.freqs, [475, 1620])
    np.testing.assert_allclose(from_cli.az_el, [[0, 0, 270, 270], [-30, 0, -30, 0]])
    assert bem.load_table(tmp_path / "grid_free_field.h5").attrs["mesh_type"] == "free_field"
    mic_m = [[-0.023, -0.011, 0.020], [0.023, -0.011, 0.020]]
    table = bem.simulate(body, mic_m, mic_units="m", units="mm", freqs=[475, 1620],
                         azimuths=[0, 270], elevations=[-30, 0], backend="numpy")
    np.testing.assert_allclose(table.p, from_cli.p, atol=1e-6)
    np.testing.assert_allclose(table.response(1620, -90), from_cli.p[:, 3, 1], atol=1e-6)
    np.testing.assert_allclose(table.positions[:, 2], .010000001)


def test_one_point_source_with_impedance(device, tmp_path):
    body, mics = device
    path = tmp_path / "near.h5"
    args = dict(units="mm", freqs=1000, azimuths=90, source_distance=0.5, out=path,
                backend="numpy", impedance=600-150j, rho=1.2)
    table = bem.simulate(body, mics, **args)
    np.testing.assert_allclose(table.sources, [[0, 0.5, 0]], atol=1e-15)
    with pytest.raises(FileExistsError):
        bem.simulate(body, mics, **args)
    np.testing.assert_array_equal(table.p, bem.load_table(path).p)
    assert bem.write_csv(table, tmp_path / "memory.csv") == len(table.positions)
    assert bem.write_csv(path, tmp_path / "file.csv") == len(table.positions)
    assert (tmp_path / "memory.csv").read_bytes() == (tmp_path / "file.csv").read_bytes()


def test_near_integration_and_resume(device, tmp_path):
    body, mics = device
    path = tmp_path / "table.h5"
    args = ["--stl", str(body), "--units", "mm", "--mics", str(mics), "--backend", "numpy",
            "--frequencies", "550", "1200", "--azimuths", "0", "90", "--out", str(path),
            "--integration", "near", "--dyn_quad", "3", "--precision", "double"]
    main(args)
    table = bem.load_table(path)
    assert table.attrs["integration"] == "near" and table.attrs["dyn_quad"] == 3
    opts = dict(units="mm", freqs=[550, 1200], azimuths=[0, 90], backend="numpy",
                out=path, resume=True, integration="near")
    xyz = [[-23, -11, 20], [23, -11, 20]]
    got = bem.simulate(body, xyz, dyn_quad=3, **opts)
    np.testing.assert_array_equal(got.p, table.p)
    with pytest.raises(ValueError, match="dyn_quad"):
        bem.simulate(body, xyz, dyn_quad=7, **opts)
    np.testing.assert_array_equal(bem.load_table(path).p, table.p)
    with h5py.File(path, "r+") as f:
        f.attrs["dyn_quad"] = 7
    with pytest.raises(ValueError, match="dyn_quad"):
        bem.simulate(body, xyz, dyn_quad=3, **opts)


def test_resume_header(device, tmp_path):
    body, mics = device
    path = tmp_path / "grid.h5"
    args = ["--stl", str(body), "--units", "mm", "--mics", str(mics), "--backend", "numpy",
            "--frequencies", "500", "--azimuths", "0", "--out", str(path)]
    main(args)
    with h5py.File(path, "r+") as f:
        f.attrs["c_sound"] = 340.
    with pytest.raises(SystemExit, match="c_sound"):
        main(args + ["--resume"])
    with h5py.File(path, "r+") as f:
        assert f.attrs["c_sound"] == 340.
        del f["freq_done"]
    with pytest.raises(ValueError, match="freq_done"):
        bem.load_table(path)


def test_nonuniform_grid_and_free_field(tmp_path):
    path = tmp_path / "wave.h5"
    xyz = [[0, 0, .1]]
    grid = bem.direction_grid([0, 30, 40], [.0151234, 20])
    with pytest.raises(ValueError, match="freq_chunk"):
        bem.write_free_field(xyz, grid, [500], path, freq_chunk=-1, verbose=False)
    assert not path.exists()
    bem.write_free_field(xyz, grid, [500], path, verbose=False)
    subset = bem.load_table(path, elevations=0.)
    np.testing.assert_allclose(subset.az_el[1], .0151234)
    np.testing.assert_array_equal(bem.spherical_doa_grid(4, 1)[0],
                                  bem.direction_grid([0, 90, 180, 270]))


def test_step_command(tmp_path):
    pytest.importorskip("gmsh")
    model = Path(__file__).parents[1] / "examples" / "array" / "housing.step"
    path = tmp_path / "cad.h5"
    opts = dict(units="mm", freqs=0, azimuths=0, backend="numpy", out=path, target_edge=5)
    with pytest.raises(ValueError, match="max_triangles"):
        bem.simulate(model, model.with_name("mics.csv"), max_triangles=10, **opts)
    with pytest.raises(ValueError, match="max_edge"):
        bem.simulate(model, model.with_name("mics.csv"), max_edge=2, **opts)
    assert not path.exists()
    main(["--step", str(model), "--units", "mm", "--mics", str(model.with_name("mics.csv")),
          "--target_edge", "5", "--frequencies", "0", "--azimuths", "0", "--backend", "numpy",
          "--min_circle_segments", "32", "--out", str(path)])
    table = bem.load_table(path)
    assert table.attrs["min_circle_segments"] == 32
    assert table.attrs["n_circles"] == 2
    assert table.attrs["mesh_type"] == "step"
    assert table.attrs["step_file"] == "housing.step"
    np.testing.assert_allclose(table.positions[:, 2], .010000001)
    np.testing.assert_array_equal(table.p, 1)


@pytest.mark.parametrize("solver", ["direct", "iterative"])
def test_limit_new_frequencies(tmp_path, device, solver):
    body, mics = device
    path = tmp_path / "partial.h5"
    options = dict(units="mm", backend="numpy", solver=solver, freqs=[0, 400, 700, 900],
                   azimuths=[0, 90], integration="near", dyn_quad=3)
    ref = bem.simulate(body, mics, **options)
    for step, hz in enumerate([700, 900]):
        with pytest.raises(bem.FrequencyLimitReached) as paused:
            bem.simulate(body, mics, out=path, max_frequencies=1, resume=bool(step), **options)
        state = paused.value
        assert (state.completed, state.reused, state.failed) == (step + 2, 2 * step, 0)
        assert state.pending == 2 - step and state.next_frequency == hz
        with h5py.File(path) as f:
            assert f["freq_done"][:].sum() == step + 2
            assert f["freqs"][:].tolist() == options["freqs"]
            assert f["near_setup_seconds"][step + 1] > 0
            if not step:
                first = f["frequency_seconds"][1]
            assert f["frequency_seconds"][1] == first
    got = bem.simulate(body, mics, out=path, max_frequencies=1, resume=True, **options)
    np.testing.assert_array_equal(got.p, ref.p)


def test_frequency_limit_point_source(tmp_path, device):
    body, mics = device
    options = dict(units="mm", freqs=[0, 500], azimuths=[0, 90], source_distance=1.,
                   backend="numpy")
    with pytest.raises(ValueError, match="output path"):
        bem.simulate(body, mics, max_frequencies=1, **options)
    path = tmp_path / "point.h5"
    for cap in (0, 1.5, True):
        with pytest.raises(ValueError, match="max_frequencies"):
            bem.simulate(body, mics, max_frequencies=cap, out=path, **options)
    assert not path.exists()
    with pytest.raises(bem.FrequencyLimitReached) as paused:
        bem.simulate(body, mics, max_frequencies=1, out=path, **options)
    assert paused.value.next_frequency == 500
    assert paused.value.completed == 1


def test_frequency_limit_exports(tmp_path, device):
    body, mics = device
    path = tmp_path / "mic.h5"
    free = tmp_path / "mic_free_field.h5"
    args = ["--stl", str(body), "--units", "mm", "--mics", str(mics), "--backend", "numpy",
            "--frequencies", "0", "200", "300", "--azimuths", "0", "--free_field",
            "--out", str(path)]
    with pytest.raises(SystemExit, match="Paused before 300 Hz"):
        main(args + ["--max_frequencies", "1"])
    assert not free.exists()
    assert main(args + ["--resume"]) == 0
    np.testing.assert_array_equal(bem.load_table(free).freqs, [0, 200, 300])


@pytest.mark.parametrize("solver", ["direct", "iterative"])
def test_sweep_time_limit(monkeypatch, tmp_path, device, solver):
    from stl2bem import bem_core

    body, mics = device
    path = tmp_path / "timed.h5"
    args = dict(units="mm", freqs=[0, 1000, 2000], azimuths=[0, 90, 180, 270],
                backend="numpy", solver=solver, out=path)
    written = []
    save = bem_core.write_frequency

    def record(f, index, p, stats):
        save(f, index, p, stats)
        written.append(index)

    monkeypatch.setattr(bem_core, "write_frequency", record)
    monkeypatch.setattr(bem_core._SolveBudget, "expired", lambda self: len(written) == 2)
    with pytest.raises(bem.TimeLimitReached) as paused:
        bem.simulate(body, mics, **args, time_limit=1)
    state = paused.value
    assert (state.completed, state.failed, state.pending, state.next_frequency) == (2, 0, 1, 2000)
    assert written == [0, 1]
    assert bem.load_table(path, band=(0, 1000)).p.shape == (2, 4, 2)
    with pytest.raises(ValueError, match="incomplete"):
        bem.load_table(path)
    with h5py.File(path, "r") as f:
        seconds = f.attrs["solve_seconds"]
    resumed = bem.simulate(body, mics, **args, resume=True)
    assert resumed.attrs["solve_seconds"] >= seconds
    assert written == [0, 1, 2]
    args.pop("out")
    np.testing.assert_array_equal(resumed.p, bem.simulate(body, mics, **args).p)


def test_cli_timeout_before_first_solve(device, tmp_path):
    body, mics = device
    target = tmp_path / "limited.h5"
    args = ["--stl", str(body), "--units", "mm", "--mics", str(mics), "--backend", "numpy",
            "--frequencies", "1000", "2000", "--azimuths", "0", "--out", str(target),
            "--time_limit", "1e-12", "--free_field"]
    with pytest.raises(SystemExit, match="Preparation.*--resume"):
        main(args)
    assert not list(tmp_path.glob("*.h5"))


def test_output_keeps_an_existing_file(device, tmp_path, monkeypatch):
    from stl2bem import simulation

    body, mics = device
    output = tmp_path / "saved.h5"
    solve = simulation.solve_table

    def concurrent_write(*args, **kwargs):
        solve(*args, **kwargs)
        output.write_bytes(b"another calculation")

    monkeypatch.setattr(simulation, "solve_table", concurrent_write)
    with pytest.raises(FileExistsError):
        bem.simulate(body, mics, units="mm", freqs=0, azimuths=0, out=output, backend="numpy")
    assert output.read_bytes() == b"another calculation"
