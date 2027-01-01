"""Command-line summaries and microphone response exports."""
import csv
from pathlib import Path

import h5py
import numpy as np
import pytest

from stl2bem import (direction_grid, load_table, mesh_from_arrays, solve_table, write_csv,
                      write_free_field)
from stl2bem.run import main
from stl2bem.shapes import box


@pytest.fixture
def table(tmp_path):
    path = tmp_path / "array.h5"
    grid = direction_grid([0, 90, 180, 270], [0, 30])
    write_free_field([[.1, 0, 0], [0, .1, 0]], grid, [500, 2000], path, verbose=False)
    with h5py.File(path, "r+") as f:
        f["freq_done"][0] = 0
        f["p"][:, 3, 1] = [3 + 4j, 0j]
    return ["inspect", str(path)]


def test_free_field_reference_at_receiver(tmp_path, capsys):
    path = tmp_path / "point.h5"
    out = tmp_path / "ratio.csv"
    write_free_field([[.075, 0, 0]], None, [2000], path, sources=[[.15, 0, 0]], verbose=False)
    with h5py.File(path, "r+") as f:
        f["p"][...] = f["p"][:] * .5j
    args = ["inspect", str(path), "--relative-to-free-field"]
    with pytest.raises(SystemExit):
        main(args)
    main(args + ["--frequency", "2000", "--csv", str(out)])
    assert "free field at each microphone" in capsys.readouterr().out
    with out.open() as stream:
        row, = csv.DictReader(stream)
    assert float(row["relative_level_db"]) == pytest.approx(20 * np.log10(.5))
    assert float(row["relative_phase_deg"]) == pytest.approx(90)


def test_pending_frequency_next_to_completed_sample(table, tmp_path, capsys):
    with h5py.File(table[1], "r+") as f:
        f["freqs"][:] = [1371, 1371.00002]
        f["freq_done"][:] = [1, 0]
    assert main(table) == 0
    text = capsys.readouterr().out
    assert "1371 to 1371.00002 Hz" in text
    assert "First incomplete: 1371.00002 Hz" in text
    assert load_table(table[1], band=(1371, 1371)).freqs.tolist() == [1371]
    message = r"incomplete table at 1371\.00002 Hz"
    with pytest.raises(ValueError, match=message):
        load_table(table[1], band=(1371.00002, 1371.00002))
    output = tmp_path / "pending.csv"
    with pytest.raises(ValueError, match=message):
        write_csv(table[1], output, azimuth=0)
    assert not output.exists()


@pytest.mark.parametrize("upper", [1371.00002, np.nextafter(1371., np.inf)])
def test_frequency_columns_match_csv(table, tmp_path, capsys, upper):
    with h5py.File(table[1], "r+") as f:
        f["freqs"][:] = [1371, upper]
        f["freq_done"][:] = [1, 0]
    for option in (["--progress"], ["--spectrum", "1"]):
        if option[0] == "--spectrum":
            with h5py.File(table[1], "r+") as f:
                f["freq_done"][1] = 1
        path = tmp_path / (option[0] + ".csv")
        assert main(table + option + ["--csv", str(path)]) == 0
        lines = capsys.readouterr().out.splitlines()
        start = next(i for i, line in enumerate(lines) if line.split()[:1] == ["Hz"])
        rows = [line.split() for line in lines[start + 1:start + 3]]
        with path.open(newline="") as stream:
            saved = list(csv.DictReader(stream))
        assert [float(row["frequency_hz"]) for row in saved] == [1371, upper]
        assert sorted(float(row[0]) for row in rows) == [1371, upper]
        if option[0] == "--progress":
            assert [(float(r[0]), r[1]) for r in rows] == [(upper, "pending"), (1371, "complete")]


def test_summary_and_frequency_slice(table, monkeypatch, capsys):
    reads = []
    read = h5py.Dataset.__getitem__

    def record(dataset, key):
        result = read(dataset, key)
        if dataset.name == "/p":
            reads.append(result.size)
        return result

    monkeypatch.setattr(h5py.Dataset, "__getitem__", record)
    assert main(table) == 0
    text = capsys.readouterr().out
    assert not reads and table[1] not in text
    assert f"File size: {Path(table[1]).stat().st_size / 1024:.1f} KiB" in text
    assert "Solve time" not in text and "First on resume" not in text
    assert "2 microphones" in text and "8 source directions" in text
    assert "500 to 2000 Hz" in text and "1/2 complete" in text
    assert "0 to 270 deg" in text and "0 to 30 deg" in text
    assert main(table + ["--frequency", "2000"]) == 0
    assert sum(reads) == 16
    assert "of 16 rows" in capsys.readouterr().out


@pytest.mark.parametrize("legacy", [True, False])
def test_resume_solve_times(tmp_path, legacy, capsys):
    path = tmp_path / "sweep.h5"
    mesh = mesh_from_arrays(*box(.1, .1, .1, 1))
    args = (mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
            [0, 1000, 500], np.eye(3), path)
    options = dict(receivers=[[.1, 0, 0]], use_chief=False, backend="numpy", verbose=False)
    solve_table(*args, **options)
    with h5py.File(path, "r+") as f:
        times = f["frequency_seconds"][:]
        assert np.isnan(times[0]) and (times[1:] > 0).all()
        f["freq_done"][2] = 0
        if legacy:
            del f["frequency_seconds"]
        else:
            f["frequency_seconds"][2] = np.nan
    assert main(["inspect", str(path)]) == 0
    text = capsys.readouterr().out
    assert "Pending: 1. First on resume: 500 Hz" in text
    assert ("Solve time" in text) != legacy
    assert "Estimated remaining" not in text
    solve_table(*args, resume=True, **options)
    with h5py.File(path) as f:
        resumed = f["frequency_seconds"][:]
        assert np.isnan(resumed[0]) and resumed[2] > 0
        assert np.isnan(resumed[1]) if legacy else resumed[1] == times[1]


def test_remaining_time_with_near_correction(tmp_path, capsys):
    mesh = mesh_from_arrays(*box(.1, .1, .1, 1))
    path = tmp_path / "close.h5"
    solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                np.arange(0., 1100., 100.), np.eye(3), path, panel_indices=[1],
                backend="numpy", precision="double", integration="near",
                use_chief=False, verbose=False)
    with h5py.File(path, "r+") as f:
        t = f["near_setup_seconds"][:]
        assert t[0] == 0 and t[1] > 0 and not t[2:].any()
        f["freq_done"][8:] = 0
        f["near_setup_seconds"][1] = 4.
        f["frequency_seconds"][1:] = 1.
        f["frequency_seconds"][1] = 5.
    command = ["inspect", str(path)]
    assert main(command) == 0
    text = capsys.readouterr().out
    assert "Estimated remaining solve time: 7 s including near corrections" in text
    with h5py.File(path, "r+") as f:
        del f["near_setup_seconds"]
    assert main(command) == 0
    assert "Estimated remaining" not in capsys.readouterr().out


@pytest.mark.parametrize("point, expected", [(False, 10), (True, 12)])
def test_remaining_time_across_chief_band(tmp_path, capsys, point, expected):
    path = tmp_path / "sweep.h5"
    mesh = mesh_from_arrays(*box(.1, .1, .1, 1))
    freqs = [0, 200, 400, 600, 800, 1000, 1200, 1600, 1800, 2000, 2200, 2400, 2600, 2800]
    args = (mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
            freqs, None if point else np.eye(3), path)
    options = dict(panel_indices=[1], chief_points=np.array([[.01, .02, .03]]),
                   chief_band=True, sources=np.eye(3) if point else None,
                   adjoint=True, precision="mixed", backend="numpy", verbose=False)
    solve_table(*args, **options)
    command = ["inspect", str(path)]
    with h5py.File(path, "r+") as f:
        f["frequency_seconds"][:] = np.where(f["chief_weight"][:] > 0, 4., 2.)
        f["freq_done"][[0, 2, 9, 13]] = 0
        f["frequency_seconds"][[0, 2, 9, 13]] = np.nan
    assert main(command) == 0
    assert f"Estimated remaining solve time: {expected} s" in capsys.readouterr().out
    assert main(command + ["--frequency", "200"]) == 0
    assert "Estimated remaining" not in capsys.readouterr().out
    with h5py.File(path, "r+") as f:
        f["freq_done"][7:] = 0
    assert main(command) == 0
    assert "Estimated remaining" not in capsys.readouterr().out
    solve_table(*args, resume=True, **options)
    assert main(command) == 0
    assert "Estimated remaining" not in capsys.readouterr().out


def test_remaining_time_excludes_unstable_runs(tmp_path, capsys):
    path = tmp_path / "mixed.h5"
    mesh = mesh_from_arrays(*box(.1, .1, .1, 1))
    solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                np.arange(100, 1200, 100), np.eye(3), path, panel_indices=[1], use_chief=False,
                backend="numpy", adjoint=True, precision="mixed", verbose=False)
    command = ["inspect", str(path)]
    with h5py.File(path, "r+") as f:
        f["frequency_seconds"][:] = 2
        f["freq_done"][-1] = 0
        f["direct_method"][0] = b"fallback"
        f["refinement_residual"][0] = 1.e-9
    assert main(command) == 0
    assert "Estimated remaining solve time: 2 s" in capsys.readouterr().out
    with h5py.File(path, "r+") as f:
        f["frequency_seconds"][1:4] = 6
    assert main(command) == 0
    assert "Estimated remaining" not in capsys.readouterr().out
    with h5py.File(path, "r+") as f:
        f["frequency_seconds"][:] = 2
        f["direct_method"][1] = b"fallback"
        f["refinement_residual"][1] = 1.e-9
    assert main(command) == 0
    assert "Estimated remaining" not in capsys.readouterr().out


def test_remaining_time_excludes_changes_in_method_or_backend(tmp_path, capsys):
    mesh = mesh_from_arrays(*box(.1, .1, .1, 1))
    path = tmp_path / "sweep.h5"
    solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                np.arange(100, 800, 100), np.eye(3), path, panel_indices=[1],
                chief_points=np.array([[.01, .02, .03]]), adjoint=True,
                backend="numpy", precision="mixed", verbose=False)
    command = ["inspect", str(path)]
    with h5py.File(path, "r+") as f:
        f["frequency_seconds"][:] = 1
        f["freq_done"][-1] = 0
        f.attrs["backend"] = "numpy+cupy"
    assert main(command) == 0
    assert "Estimated remaining" not in capsys.readouterr().out
    with h5py.File(path, "r+") as f:
        f.attrs["backend"] = "cupy"
        f["direct_method"][0] = b"qr"
        f["refinement_steps"][0] = 1
        f["refinement_residual"][0] = 1.e-13
    assert main(command) == 0
    text = capsys.readouterr().out
    assert "1 refined QR" in text and "Estimated remaining" not in text


def test_failed_and_pending_frequencies(tmp_path, capsys):
    path = tmp_path / "iterative.h5"
    mesh = mesh_from_arrays(*box(.1, .1, .1, 1))
    args = (mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
            [0, 1500, 500, 700, 1000], np.eye(3), path)
    options = dict(receivers=[[.1, 0, 0]], use_chief=False, solver="iterative",
                   backend="numpy", verbose=False)
    solve_table(*args, **options)
    with h5py.File(path, "r+") as f:
        f["frequency_seconds"][:] = [np.nan, 30, np.nan, 2, 4]
        f["solver_converged"][1:3] = 0
        f["solver_iterations"][2] = -1
        f["freq_done"][1:3] = 0
    command = ["inspect", str(path)]
    assert main(command) == 0
    text = capsys.readouterr().out
    assert "Failed solves or pressure checks: 1" in text
    assert "Pending: 1. First on resume: 1500 Hz (retry)" in text
    progress = tmp_path / "progress.csv"
    assert main(command + ["--progress", "--csv", str(progress)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].split()[:2] == ["1500", "solver"]
    assert lines[2].split()[:2] == ["500", "pending"]
    with progress.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [float(row["frequency_hz"]) for row in rows] == args[5]
    assert rows[0]["seconds"] == rows[0]["iterations"] == ""
    assert float(rows[1]["seconds"]) == 30
    assert rows[2]["residual"] == rows[2]["krylov"] == ""
    assert rows[3]["krylov"] == "gmres"
    assert "Solve times (2 frequencies): median 3 s, slowest 1000 Hz (4 s)" in text
    assert main(command + ["--frequency", "700"]) == 0
    assert "Solve time: 2 s at 700 Hz" in capsys.readouterr().out
    solve_table(*args, resume=True, **options)
    with h5py.File(path) as f:
        assert f["freq_done"][:].all()
        times = f["frequency_seconds"][:]
        assert times[1] != 30 and times[2] > 0
        np.testing.assert_array_equal(times[3:], [2, 4])


def test_progress_on_partial_table(table, tmp_path, monkeypatch, capsys):
    output = tmp_path / "progress.csv"
    read = h5py.Dataset.__getitem__

    def check(dataset, key):
        assert dataset.name != "/p"
        return read(dataset, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", check)
    args = table + ["--progress", "--csv", str(output)]
    assert main(args) == 0
    with output.open(newline="") as stream:
        first, last = csv.DictReader(stream)
    assert first["status"] == "pending" and last["status"] == "complete"
    assert first["seconds"] == last["krylov"] == ""
    assert "Saved 2 rows" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="already exists"):
        main(args)
    for flag in ("--azimuth", "--frequency"):
        with pytest.raises(SystemExit):
            main(table + ["--progress", flag, "0"])
    for flag in ("--elevation", "--distance"):
        with pytest.raises(SystemExit):
            main(table + ["--progress", flag, "1", "--csv", str(output)])
        assert "--progress reports all directions together" in capsys.readouterr().err


def test_progress_pressure_failures(tmp_path, capsys):
    path = tmp_path / "checks.h5"
    grid = direction_grid([0, 90])
    write_free_field([[.05, 0, 0]], grid, [100, 200, 300, 400], path, verbose=False)
    with h5py.File(path, "r+") as f:
        f.attrs.update(solver="iterative", solver_tol=1e-4, check_pressure=True)
        f["solver_iterations"] = [2, 4, 4, -1]
        f["solver_residual"] = [1e-6, 1e-6, .1, np.nan]
        f["solver_converged"] = [1, 1, 0, 0]
        f["solver_pressure_ratio"] = [1., 1.1, 2., np.nan]
        f["freq_done"][:] = [1, 0, 0, 0]
    output = tmp_path / "checks.csv"
    assert main(["inspect", str(path), "--progress", "--csv", str(output)]) == 0
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["status"] for r in rows] == ["complete", "pressure", "solver+pressure", "pending"]
    assert float(rows[1]["pressure_ratio"]) == 1.1 and rows[3]["pressure_ratio"] == ""
    assert "initial_pressure_ratio" not in rows[0]
    with h5py.File(path, "r+") as f:
        f["solver_initial_pressure_ratio"] = [4.2, np.nan, 6.8, np.nan]
    output = tmp_path / "retry.csv"
    assert main(["inspect", str(path), "--progress", "--csv", str(output)]) == 0
    text = capsys.readouterr().out
    assert "First ratio" in text and "Final ratio" in text
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[1]["initial_pressure_ratio"] == ""
    assert float(rows[0]["initial_pressure_ratio"]) == 4.2
    assert float(rows[0]["pressure_ratio"]) == 1.


def test_export_rounded_direction(tmp_path):
    path = tmp_path / "directions.h5"
    write_free_field([[.1, .1, .1]], [[.707107, .707107, 0]], [500, 2000], path, verbose=False)
    table = load_table(path)
    expected = [table.response(f, 45)[0] for f in table.freqs]
    for name, source in (("file", path), ("memory", table), ("command", None)):
        output = tmp_path / (name + ".csv")
        if source is None:
            assert main(["inspect", str(path), "--azimuth", "45", "--csv", str(output)]) == 0
        else:
            assert write_csv(source, output, azimuth=45) == 2
        with output.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert [float(r["frequency_hz"]) for r in rows] == [500, 2000]
        assert [complex(float(r["real"]), float(r["imag"])) for r in rows] == expected


def test_export_direction_and_preserve_existing_file(table, tmp_path, capsys):
    output = tmp_path / "array.csv"
    args = table + ["--frequency", "2000", "--azimuth", "90", "--elevation", "30",
                    "--csv", str(output)]
    assert main(args) == 0
    assert str(tmp_path) not in capsys.readouterr().out
    with output.open(newline="") as f:
        first, second = csv.DictReader(f)
    assert first["microphone"] == "1" and second["microphone"] == "2"
    assert first["distance_m"] == "" and float(first["frequency_hz"]) == 2000
    assert float(first["azimuth_deg"]) == 90 and float(first["elevation_deg"]) == 30
    assert float(first["real"]) == 3 and float(first["imag"]) == 4
    assert float(first["magnitude"]) == 5
    assert float(first["phase_deg"]) == pytest.approx(np.degrees(np.arctan2(4, 3)))
    assert float(first["level_db"]) == pytest.approx(20 * np.log10(5))
    assert second["level_db"] == "-inf" and second["phase_deg"] == ""
    saved = output.read_bytes()
    with pytest.raises(SystemExit, match="already exists") as error:
        main(args)
    assert output.read_bytes() == saved and str(tmp_path) not in str(error.value)


def test_export_all_directions(table, tmp_path, capsys):
    with h5py.File(table[1], "r+") as f:
        f["doa_grid"][:2] = direction_grid(360, [0, 30])
    output = tmp_path / "all.csv"
    assert main(table) == 0
    assert "0 to 270 deg" in capsys.readouterr().out
    assert main(table + ["--frequency", "2000", "--csv", str(output)]) == 0
    with output.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 16 and float(rows[0]["azimuth_deg"]) == 0
    assert [int(row["microphone"]) for row in rows] == [1, 2] * 8


def test_original_microphone_column(table, tmp_path):
    with h5py.File(table[1], "r+") as f:
        f["freq_done"][:] = 1
    for i, source in enumerate((table[1], load_table(table[1], receivers=[1, 0, 1]))):
        plain, numbered = tmp_path / f"{i}.csv", tmp_path / f"{i}-numbered.csv"
        count = write_csv(source, plain, elevation=0)
        assert count == write_csv(source, numbered, original_microphones=True)
        with plain.open(newline="") as f, numbered.open(newline="") as g:
            old, new = list(csv.reader(f)), list(csv.reader(g))
        assert len(old[0]) == 10
        assert [row[:-1] for row in new] == old
        assert new[0][-1] == "original_microphone"
        assert [int(row[-1]) for row in new[1:]] == ([1, 2] if i == 0 else [2, 1, 2]) * 16


@pytest.mark.parametrize("hz, count", [(None, 48), (2000, 16)])
def test_export_elevation(tmp_path, hz, count):
    path = tmp_path / "sphere.h5"
    grid = direction_grid([-90, 0, 90, 180], [-90, 0, 90])
    write_free_field(np.zeros((4, 3)), grid, [0, 500, 2000], path, verbose=False)
    full, ring = tmp_path / "all.csv", tmp_path / "ring.csv"
    args = ["inspect", str(path)]
    assert main(args + ["--csv", str(full)]) == 0
    if hz is not None:
        args += ["--frequency", str(hz)]
    with pytest.raises(SystemExit, match="absent"):
        main(args + ["--elevation", "1", "--csv", str(ring)])
    assert not ring.exists()
    assert main(args + ["--elevation", "0", "--csv", str(ring)]) == 0
    with full.open(newline="") as f, ring.open(newline="") as g:
        rows = list(csv.DictReader(f))
        picked = list(csv.DictReader(g))
    assert len(rows) == 144 and len(picked) == count
    assert picked == [r for r in rows if float(r["elevation_deg"]) == 0
                      and (hz is None or float(r["frequency_hz"]) == hz)]


def test_ring_ignores_missing_data_at_other_elevations(table, tmp_path):
    output = tmp_path / "horizontal.csv"
    with h5py.File(table[1], "r+") as f:
        f["p"][0, 1, 1] = np.nan
    args = table + ["--frequency", "2000", "--csv", str(output)]
    with pytest.raises(SystemExit, match="non-finite"):
        main(args + ["--elevation", "30"])
    assert not output.exists()
    assert main(args + ["--elevation", "0"]) == 0
    with output.open(newline="") as f:
        assert len(list(csv.DictReader(f))) == 8


def test_export_ring_at_distance(tmp_path):
    path, output = tmp_path / "point.h5", tmp_path / "point.csv"
    sources = [[1, 0, 0], [2, 0, 0], [0, 2, 0]]
    write_free_field([[.2, 0, 0]], None, [500], path, sources=sources, verbose=False)
    args = ["inspect", str(path), "--elevation", "0", "--csv", str(output)]
    with pytest.raises(SystemExit, match="Specify distance"):
        main(args)
    assert not output.exists()
    assert main(args + ["--distance", "2"]) == 0
    with output.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [float(r["distance_m"]) for r in rows] == [2., 2.]
    assert [float(r["azimuth_deg"]) for r in rows] == [0., 90.]


def test_point_source_distances(tmp_path, capsys):
    path, output = tmp_path / "near.h5", tmp_path / "near.csv"
    sources = [[1, 0, 0], [2, 0, 0], [0, 3, 0]]
    write_free_field([[.2, 0, 0]], None, [500, 1000], path, sources=sources, verbose=False)
    args = ["inspect", str(path)]
    assert main(args) == 0
    assert "1 to 3 m" in capsys.readouterr().out
    args += ["--frequency", "500", "--csv", str(output)]
    with pytest.raises(SystemExit, match="Specify distance"):
        main(args + ["--azimuth", "0"])
    assert not output.exists()
    assert main(args + ["--azimuth", "0", "--distance", "2"]) == 0
    with output.open(newline="") as f:
        row, = csv.DictReader(f)
    assert float(row["distance_m"]) == 2
    assert float(row["magnitude"]) == pytest.approx(2 / 1.8)
    sweep = tmp_path / "sweep.csv"
    assert main(["inspect", str(path), "--azimuth", "0", "--distance", "2",
                 "--csv", str(sweep)]) == 0
    with sweep.open(newline="") as f:
        first, second = csv.DictReader(f)
    assert first == row and float(second["frequency_hz"]) == 1000
    assert float(second["distance_m"]) == 2


@pytest.mark.parametrize("selection, size", [([], 32), (["--azimuth", "90"], 4)])
def test_export_spectrum_by_frequency(table, tmp_path, selection, size, monkeypatch):
    output = tmp_path / "sweep.csv"
    args = table + selection + ["--csv", str(output)]
    with pytest.raises(SystemExit, match="incomplete.*500 Hz.*--frequency"):
        main(args)
    assert not output.exists()
    with h5py.File(table[1], "r+") as f:
        f["freq_done"][:] = 1
        f["freqs"][:] = [2000, 500]
        f["p"][:, 2, 1] = [1 + 2j, 3 + 4j]
    read = h5py.Dataset.__getitem__
    sizes = []

    def record(dataset, key):
        result = read(dataset, key)
        if dataset.name == "/p":
            sizes.append(result.size)
        return result

    monkeypatch.setattr(h5py.Dataset, "__getitem__", record)
    assert main(args) == 0 and sizes == [16, 16]
    with output.open(newline="") as f:
        rows = list(csv.DictReader(f))
    expected = [500] * (size // 2) + [2000] * (size // 2)
    assert [float(r["frequency_hz"]) for r in rows] == expected
    assert [int(r["microphone"]) for r in rows] == [1, 2] * (size // 2)
    if selection:
        assert [float(r["imag"]) for r in rows[:2]] == [2, 4]
        assert all(float(r["azimuth_deg"]) == 90 for r in rows)


def test_interrupted_export_keeps_no_partial_csv(table, tmp_path, monkeypatch):
    from stl2bem import report

    with h5py.File(table[1], "r+") as f:
        f["freq_done"][:] = 1
    output = tmp_path / "sweep.csv"
    rows = report._rows

    def interrupt(current, args):
        if current.freqs[0] == 2000:
            assert not output.exists()
            raise KeyboardInterrupt
        yield from rows(current, args)

    monkeypatch.setattr(report, "_rows", interrupt)
    with pytest.raises(KeyboardInterrupt):
        main(table + ["--csv", str(output)])
    assert list(tmp_path.iterdir()) == [tmp_path / "array.h5"]


def test_destination_created_during_export(tmp_path):
    from stl2bem.report import _csv_output

    path = tmp_path / "taken.csv"
    with pytest.raises(FileExistsError):
        with _csv_output(path) as writer:
            writer.writerow([1, 500])
            path.write_text("existing data")
    assert path.read_text() == "existing data"


def test_spectrum_rejects_duplicate_conflicts_and_nonfinite_pressure(table, tmp_path):
    output = tmp_path / "sweep.csv"
    with h5py.File(table[1], "r+") as f:
        f["freq_done"][:] = 1
        f["freqs"][:] = 500
    with pytest.raises(SystemExit, match="duplicate"):
        main(table + ["--csv", str(output)])
    with h5py.File(table[1], "r+") as f:
        f["freqs"][1] = 2000
        f["p"][0, 0, 1] = complex(np.nan)
    with pytest.raises(SystemExit, match="non-finite.*2000 Hz"):
        main(table + ["--csv", str(output)])
    assert not output.exists()


@pytest.mark.parametrize("options", [
    ["--frequency", "500"], ["--frequency", "nan"], ["--frequency", "1000"],
    ["--frequency", "2000", "--azimuth", "11"], ["--frequency", "2000", "--elevation", "1"],
])
def test_invalid_selection_never_creates_a_file(table, tmp_path, options):
    output = tmp_path / "unavailable.csv"
    with pytest.raises(SystemExit):
        main(table + options + ["--csv", str(output)])
    assert not output.exists()


def test_spectrum_uses_one_microphone_and_elevation(table, tmp_path, capsys, monkeypatch):
    output = tmp_path / "spectrum.csv"
    args = table + ["--spectrum", "2", "--elevation", "30", "--csv", str(output)]
    with pytest.raises(SystemExit, match="incomplete table at 500"):
        main(args)
    assert not output.exists()
    with h5py.File(table[1], "r+") as f:
        f["freq_done"][:] = 1
        f["freqs"][:] = [2000, 500]
        f["p"][1, 1::2, 0] = [3, -3, 4j, -4j]
        f["p"][1, 1::2, 1] = 0
    a = load_table(table[1])
    np.testing.assert_allclose(a.azimuth_rms(30)[1], [np.sqrt(12.5), 0])
    read = h5py.Dataset.__getitem__
    sizes = []

    def record(dataset, key):
        result = read(dataset, key)
        if dataset.name == "/p":
            sizes.append(result.size)
        return result

    monkeypatch.setattr(h5py.Dataset, "__getitem__", record)
    assert main(args) == 0 and sum(sizes) == 8
    assert "3.53553 at 2000 Hz" in capsys.readouterr().out
    with output.open(newline="") as f:
        low, high = csv.DictReader(f)
    assert int(low["microphone"]) == 2 and int(low["directions"]) == 4
    assert float(low["frequency_hz"]) == 500 and float(low["level_db"]) == -np.inf
    assert float(high["rms_magnitude"]) == pytest.approx(np.sqrt(12.5))
    assert float(high["level_db"]) == pytest.approx(10 * np.log10(12.5))
    with pytest.raises(SystemExit, match="already exists"):
        main(args)


def test_spectrum_point_source_distances(tmp_path):
    path = tmp_path / "sources.h5"
    sources = [[1, 0, 0], [2, 0, 0], [0, 2, 0]]
    write_free_field([[.1, 0, 0]], None, [500, 2000], path, sources=sources, verbose=False)
    a = load_table(path)
    with pytest.raises(ValueError, match="multiple ranges"):
        a.azimuth_rms()
    expected = np.sqrt(((2 / 1.9)**2 + 4 / 4.01) / 2)
    np.testing.assert_allclose(a.azimuth_rms(distance=2), expected)
    args = ["inspect", str(path), "--spectrum", "1"]
    with pytest.raises(SystemExit, match="multiple ranges"):
        main(args)
    assert main(args + ["--distance", "2"]) == 0


@pytest.mark.parametrize("selection", [
    ["0"], ["3"], ["1", "--azimuth", "0"], ["1", "--frequency", "500"],
    ["1", "--elevation", "0.5"], ["1", "--distance", "1"], ["1", "--progress"]])
def test_spectrum_rejects_unavailable_selection(table, tmp_path, selection):
    output = tmp_path / "missing.csv"
    with h5py.File(table[1], "r+") as f:
        f["freq_done"][:] = 1
    with pytest.raises(SystemExit):
        main(table + ["--spectrum", *selection, "--csv", str(output)])
    assert not output.exists()


def test_spectrum_rejects_duplicate_frequencies_and_invalid_pressures(table):
    args = table + ["--spectrum", "1"]
    with h5py.File(table[1], "r+") as f:
        f["freq_done"][:] = 1
        f["freqs"][:] = [500, 500]
    with pytest.raises(SystemExit, match="unique frequencies"):
        main(args)
    with h5py.File(table[1], "r+") as f:
        f["freqs"][:] = [500, 1000]
        f["p"][0, 0, 1] = np.nan
    with pytest.raises(SystemExit, match="non-finite"):
        main(args)


@pytest.mark.parametrize("key, value", [("refinement_residual", 1.), ("refinement_steps", 99),
                                        ("direct_method", b"double")])
def test_mixed_progress_and_resume(tmp_path, key, value, capsys):
    mesh = mesh_from_arrays(*box(.1, .1, .1, 1))
    path = tmp_path / "sweep.h5"
    args = (mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
            [0, 500, 1000], np.eye(3), path)
    options = dict(receivers=[[.1, 0, 0]], use_chief=False, backend="numpy", verbose=False,
                   precision="mixed", adjoint=True)
    solve_table(*args, **options)
    original = load_table(path).p
    with h5py.File(path, "r+") as f:
        f[key][1] = value
        f["p"][:, :, 1] = 0
        valid_time = f["frequency_seconds"][2]
    with pytest.raises(ValueError, match="refinement record at 500 Hz"):
        load_table(path)
    assert main(["inspect", str(path)]) == 0
    summary = capsys.readouterr().out
    assert "1 refined LU" in summary and "2/3 complete" in summary
    report = tmp_path / "progress.csv"
    assert main(["inspect", str(path), "--progress", "--csv", str(report)]) == 0
    with report.open() as stream:
        dc, bad, good = csv.DictReader(stream)
    assert dc["direct_method"] == "dc" and dc["refinement_steps"] == ""
    assert bad["status"] == "solver" and good["status"] == "complete"
    assert good["direct_method"] == "refined" and float(good["refinement_residual"]) <= 1e-11
    solve_table(*args, resume=True, **options)
    np.testing.assert_array_equal(load_table(path).p, original)
    with h5py.File(path) as f:
        assert f["frequency_seconds"][2] == valid_time
        assert list(f["direct_method"]) == [b"dc", b"refined", b"refined"]


def test_progress_prioritizes_double_precision_retries(tmp_path, capsys):
    mesh = mesh_from_arrays(*box(.1, .1, .1, 1))
    path = tmp_path / "mixed.h5"
    solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                [0, 500, 600, 700], np.eye(3), path, panel_indices=[1], use_chief=False,
                backend="numpy", adjoint=True, precision="mixed", verbose=False)
    with h5py.File(path, "r+") as f:
        f["freq_done"][1] = 0
        f["direct_method"][3] = b"fallback"
        f["refinement_residual"][3] = 1.e-9
    out = tmp_path / "methods.csv"
    assert main(["inspect", str(path), "--progress", "--csv", str(out)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "pending" in lines[1] and "fallback" in lines[2] and "dc" in lines[3]
    with out.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r["direct_method"] for r in rows] == ["dc", "", "refined", "fallback"]
