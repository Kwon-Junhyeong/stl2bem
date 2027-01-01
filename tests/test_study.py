"""Frequency budgets and results for paired mesh studies."""
import csv

import numpy as np
import pytest

import stl2bem as bem
from stl2bem.shapes import box


def shape(n, gap):
    vertices, faces = box(.08, .06, .04, n)
    top = vertices[:, 2] > .019
    vertices[top, 2] += gap
    return bem.mesh_from_arrays(vertices, faces)


@pytest.fixture
def inputs():
    levels = [(shape(n, 0), shape(n, .005)) for n in (2, 3, 4)]
    return dict(levels=levels, freqs=[700, 900, 2200, 4900],
                doa_grid=bem.direction_grid([0, 47, 190]),
                receivers=[[.10, .01, .02], [0, .09, .014]],
                floor=.01, threshold_db=.5, report=False)


@pytest.mark.parametrize("option,checked", [
    ({}, [700, 900, 2200, 4900]), ({"max_checks": 0}, []),
    ({"max_checks": 1}, [2200]), ({"max_checks": 2}, [700, 4900]),
    ({"check_frequencies": [2200, 700]}, [700, 2200]),
])
def test_check_design(inputs, tmp_path, option, checked):
    result = bem.check_design(**inputs, directory=tmp_path / "study", **option)
    assert result.checked_hz == tuple(checked)
    assert result.report is None
    assert len(result.tables) == (3 if checked else 2)
    with result.csv.open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    assert sum(result.counts.values()) == len(rows) == 24
    for hz in inputs["freqs"]:
        n = 3 if hz in checked else 2
        samples = bem.design_changes(*result.tables[0], checks=result.tables[1:n],
                                     floor=.01, threshold_db=.5, frequency=hz)
        actual = [row for row in rows if float(row["frequency_hz"]) == hz]
        assert len(actual) == 6
        for stored, expected in zip(actual, samples, strict=True):
            assert stored["checked"] == str(n == 3)
            assert stored["status"] == expected["status"]
            assert int(stored["pairs"]) == n
            for key in ("change_db", "phase_deg", "min_db", "max_db"):
                assert float(stored[key]) == pytest.approx(expected[key])
    with pytest.raises(FileExistsError):
        bem.check_design(**inputs, directory=tmp_path / "study")


@pytest.mark.parametrize("options", [
    {"max_checks": -1}, {"max_checks": True}, {"max_checks": 1.5},
    {"check_frequencies": [700, 700]}, {"check_frequencies": [300]},
    {"max_checks": 0, "check_frequencies": [900]},
    {"freqs": [0, 700]}, {"freqs": [2, 2]}, {"freqs": [2, 1]},
    {"threshold_db": np.nan}, {"floor": -1}, {"levels": []},
])
def test_invalid_check(inputs, tmp_path, options):
    path = tmp_path / "study"
    with pytest.raises(ValueError):
        bem.check_design(**(inputs | options), directory=path)
    assert not path.exists()


def test_wrong_side_of_changed_surface(inputs, tmp_path):
    inputs["receivers"][1] = [.003, .009, .023]
    with pytest.raises(ValueError, match=r"Pair 1 \(after\), microphone 2 .* is inside"):
        bem.check_design(**inputs, directory=tmp_path / "study")
    assert not (tmp_path / "study").exists()


def test_failed_check_preserves_directory(inputs, tmp_path, monkeypatch):
    def fail(*a, **kw):
        raise OSError("disk error")

    monkeypatch.setattr("stl2bem.study.solve_table", fail)
    with pytest.raises(OSError, match="disk error"):
        bem.check_design(**inputs, directory=tmp_path / "study")
    assert not list(tmp_path.iterdir())


def test_disjoint_and_weak(inputs, tmp_path):
    pairs = []
    for first, second in inputs["levels"]:
        second = bem.mesh_from_arrays(second.verts + [.001, 0, 0], second.tris)
        pairs.append((first, second))
    study = bem.check_design(**(inputs | dict(levels=pairs, floor=10.)),
                             directory=tmp_path / "disjoint")
    assert study.counts == {"weak": 24}
    with study.csv.open() as stream:
        assert all(np.isnan(float(row["phase_deg"])) for row in csv.DictReader(stream))


def test_study_cli(tmp_path, capsys):
    from stl2bem.run import main
    from stl2bem.stl_io import write_stl

    paths = [tmp_path / name for name in ("one.stl", "two.STL")]
    for i, path in enumerate(paths):
        m = shape(1, i * .005)
        write_stl(path, (m.verts[m.tris] + [.012, 0, 0]) * 1000)
    mic = tmp_path / "mic.txt"
    mic.write_text("150 60 0\n", encoding="ascii")
    target = tmp_path / "result with spaces"
    args = ["study", *map(str, paths), "--units", "mm", "--mics", str(mic),
            "--frequencies", "500", "800", "--azimuths", "0", "90", "--elevations", "0", "10",
            "--threshold-db", "0.25", "--check-frequencies", "500", "--out", str(target)]
    with pytest.raises(SystemExit):
        main([*args, "--edges", "50", "50", "20"])
    assert not target.exists()
    main([*args, "--edges", "110", "60", "35", "--max-triangles", "600"])
    assert "third pair at 1 of 2" in capsys.readouterr().out
    table = bem.load_table(target / "before-3.h5")
    np.testing.assert_allclose(table.positions, [[.15, .06, 0]])
    np.testing.assert_array_equal(table.freqs, [500.])
    assert table.p.shape == (1, 4, 1)
    assert (target / "index.html").is_file()


def test_third_pair_subset_matches_full(inputs, tmp_path):
    full = bem.check_design(**inputs, directory=tmp_path / "all")
    partial = bem.check_design(**inputs, directory=tmp_path / "one", check_frequencies=[700])
    for a, b in zip(full.tables[2], partial.tables[2], strict=True):
        p, q = bem.load_table(a), bem.load_table(b)
        np.testing.assert_allclose(p.p[:, :, :1], q.p, atol=1e-7, rtol=1e-5)


def test_repeated_mesh(inputs, tmp_path):
    pairs = inputs["levels"]
    keys = dict(directory=tmp_path / "study")
    pairs[-1] = pairs[1]
    with pytest.raises(ValueError, match="panel count"):
        bem.check_design(**inputs, **keys)
    a = pairs[0][0]
    pairs[0] = a, bem.mesh_from_arrays(a.verts, a.tris[::-1])
    with pytest.raises(ValueError, match="distinct mesh"):
        bem.check_design(**inputs, **keys)
    assert not keys["directory"].exists()


@pytest.mark.parametrize("limit,floor", [(0, .01), (2, 1.), (4, 10.)])
def test_report_data(inputs, tmp_path, limit, floor):
    import base64
    import json
    import re

    inputs.update(report=True, max_checks=limit, floor=floor)
    study = bem.check_design(**inputs, directory=tmp_path / "study")
    html = study.report.read_text(encoding="utf8")
    assert not re.search(r"https?://|__STUDY_DATA__", html)
    assert str(tmp_path) not in html
    data = json.loads(re.search(r'id="data">(.+?)</script>', html).group(1))
    assert data["hz"] == inputs["freqs"]
    assert tuple(data["hz"][i] for i in data["selected"]) == study.checked_hz
    assert len(data["pressures"]) == len(study.tables)
    for pair, mask, paths in zip(data["pressures"], data["usable"], study.tables, strict=True):
        bits = np.frombuffer(base64.b64decode(mask), dtype="u1")
        for k, (encoded, path) in enumerate(zip(pair, paths, strict=True)):
            p = bem.load_table(path).p.transpose(2, 0, 1)
            actual = np.frombuffer(base64.b64decode(encoded), dtype="<c8")
            np.testing.assert_array_equal(p.ravel(), actual)
            usable = np.abs(actual.astype(np.complex128)) > floor
            np.testing.assert_array_equal((bits >> k) & 1, usable)
    states = np.frombuffer(base64.b64decode(data["states"]), dtype="u1").reshape(-1, 2)
    values = np.frombuffer(base64.b64decode(data["levels"]), dtype="<f8").reshape(-1, 4)
    with study.csv.open(encoding="utf8") as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            assert i == ((data["hz"].index(float(row["frequency_hz"])) * 2
                          + int(row["microphone"]) - 1) * 3 + int(row["source"]) - 1)
            assert data["labels"][states[i, 0]] == row["initial_status"]
            assert data["labels"][states[i, 1]] == row["status"]
            keys = ("change_db", "phase_deg", "min_db", "max_db")
            np.testing.assert_equal(values[i], [float(row[key]) for key in keys])


def test_report_floor_rounding():
    import base64
    from types import SimpleNamespace

    from stl2bem._study_report import _signal_mask

    z = np.complex64(0.404680997133255 - 0.6564372181892395j)
    pair = [SimpleNamespace(p=np.array([[[x]]], dtype=np.complex64)) for x in (1., z)]
    floor = np.abs(pair[1].p.astype(np.complex128)).item()
    assert base64.b64decode(_signal_mask(pair, floor)) == bytes([1])
    assert base64.b64decode(_signal_mask(pair, np.nextafter(floor, 0.))) == bytes([3])


def test_study_cache(inputs, tmp_path):
    import h5py

    inputs.update(cache_dir=tmp_path / "cache", cache_mb=4., max_checks=1)
    a = bem.check_design(**inputs, directory=tmp_path / "first")
    b = bem.check_design(**inputs, directory=tmp_path / "second")
    assert a.csv.read_bytes() == b.csv.read_bytes()
    for ix, pair in enumerate(b.tables):
        for path in pair:
            with h5py.File(path) as f:
                if ix < 2:
                    assert f["factor_reused"][:].all()
                else:
                    assert "factor_reused" not in f
    with pytest.raises(ValueError, match="separate"):
        bem.check_design(**inputs, directory=tmp_path / "cache/stl2bem-lu/result")
