"""Additional mesh checks, decision changes and recovery after interruption."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

import stl2bem as bem
from stl2bem.run import main
from stl2bem.shapes import box


def model(n, dz):
    vertices, faces = box(.08, .06, .04, n)
    vertices[vertices[:, 2] > 0, 2] += dz
    return bem.mesh_from_arrays(vertices, faces)


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    directory = tmp_path_factory.mktemp("inputs") / "reference"
    levels = [(model(n, 0.), model(n, .007)) for n in (2, 3, 4)]
    result = bem.check_design(
        levels, [700, 900, 2200, 4900], bem.direction_grid([0, 80, 195]), directory,
        receivers=[[.11, .01, .02], [0., .10, .015]], threshold_db=.5, report=False,
    )
    return result.tables, levels[-1]


@pytest.fixture
def inputs(source, tmp_path):
    tables, meshes = source
    return dict(before=tables[0][0], after=tables[0][1], checks=tables[1:2],
                limit_db=.5, meshes=meshes, directory=tmp_path / "addition")


def test_resume_keeps_the_saved_interior_points(inputs, source, monkeypatch):
    from stl2bem import _limit_files

    first = bem.refine_limits(**inputs, check_frequencies=[2200])

    def unexpected(*args, **kwargs):
        pytest.fail("regenerated interior points on resume")

    monkeypatch.setattr(_limit_files, "_interior_points", unexpected)
    rest = bem.refine_limits(**inputs, resume=True, goal="all")
    assert rest["complete"] and rest["reused"] == 1
    assert rest["use_chief"] == first["use_chief"]


@pytest.mark.parametrize("batch", [0, 1])
def test_saved_points_must_match_the_full_study(inputs, batch):
    result = bem.refine_limits(**inputs, goal="all", max_checks=2, batch_size=1)
    file = Path(result["batches"][batch][0])
    with h5py.File(file, "r+") as f:
        if f.attrs["use_chief"]:
            f["chief_points"][0, 0] += .001
        else:
            f.attrs["use_chief"] = True
            f["chief_points"] = np.zeros((1, 3))
    # A matching local file record is insufficient if the study used other points.
    path = file.with_name("pair.json")
    record = json.loads(path.read_text(encoding="ascii"))
    record["tables"][0] = hashlib.sha256(file.read_bytes()).hexdigest()
    path.write_text(json.dumps(record), encoding="ascii")
    with pytest.raises(ValueError, match="saved pair"):
        bem.refine_limits(**inputs, goal="all", resume=True)
    assert len(list(inputs["directory"].glob("batch-*"))) == 2


def test_resume_and_change_goal(inputs, source):
    tables, _ = source
    first = bem.refine_limits(**inputs, goal="all", max_checks=0)
    assert first["checked_hz"] == []
    assert first["next_hz"] == 700
    with pytest.raises(FileExistsError):
        bem.refine_limits(**inputs, max_checks=0)
    once = bem.refine_limits(**inputs, resume=True, check_frequencies=[2200])
    assert once["checked_hz"] == [2200]
    assert once["unchecked_hz"] == [700, 900, 4900]
    assert not once["complete"]
    assert all(r["largest_increase"] is None for r in once["microphones"])
    again = bem.refine_limits(**inputs, resume=True, check_frequencies=[2200, 900])
    assert again["reused"] == 1
    assert again["checked_hz"] == [900, 2200]
    # The old decision is not a result for a different threshold or floor.
    inputs["limit_db"] = 100.
    partial = bem.refine_limits(**inputs, resume=True, max_checks=0)
    assert partial["status"] == "pending"
    assert partial["next_hz"] == 4900
    weak = bem.refine_limits(**inputs, resume=True, floor=100.)
    assert weak["status"] == "unresolved"
    assert weak["finished"] and not weak["complete"]
    assert weak["reused"] == 2
    rest = bem.refine_limits(**inputs, resume=True, goal="all")
    assert rest["status"] == "within"
    assert rest["complete"] and rest["finished"]
    assert rest["reused"] == 2
    assert rest["next_hz"] is None
    assert len(rest["batches"]) == 3
    expected = bem.check_limits(*tables[0], checks=tables[1:], limit_db=100.)
    for row, ref in zip(rest["microphones"], expected["microphones"], strict=True):
        assert row["checked_counts"] == ref["checked_counts"]
        assert row["largest_increase"]["max_db"] == pytest.approx(ref["largest_increase"]["max_db"])
    assert rest["use_chief"] == expected["use_chief"]
    for pair in rest["batches"]:
        for path, full in zip(pair, tables[-1], strict=True):
            saved, original = bem.load_table(path), bem.load_table(full)
            k = np.searchsorted(original.freqs, saved.freqs)
            np.testing.assert_allclose(saved.p, original.p[:, :, k], rtol=1e-7, atol=1e-7)
    json.dumps(rest, allow_nan=False)


@pytest.mark.parametrize("settings", [
    {"goal": "best"}, {"order": "fast"}, {"max_checks": -1}, {"max_checks": True},
    {"max_checks": 1.2}, {"max_checks": 0, "check_frequencies": [700]},
    {"check_frequencies": [900, 900]}, {"check_frequencies": [100]}, {"budget_mb": 0.},
    {"batch_size": 0}, {"batch_size": True}, {"batch_size": 1.5},
    {"meshes": []}, {"resume": 1}, {"floor": np.nan}, {"limit_db": -1.},
])
def test_reject_before_start(inputs, settings):
    with pytest.raises(ValueError):
        bem.refine_limits(**(inputs | settings))
    assert not inputs["directory"].exists()


def test_mesh_checks(inputs):
    a, b = inputs["meshes"]
    for pair in [(a, a), (a, model(2, 0.)), (a, model(2, .002))]:
        with pytest.raises(ValueError):
            bem.refine_limits(**(inputs | dict(meshes=pair)), max_checks=0)
    bem.refine_limits(**inputs, max_checks=0)
    with pytest.raises(ValueError, match="different inputs"):
        bem.refine_limits(**(inputs | dict(meshes=(b, a))), resume=True, max_checks=0)


def test_change_reference_after_solving(inputs, source):
    tables, _ = source
    first = bem.refine_limits(**inputs, microphone=2, reference=1, check_frequencies=[900])
    assert first["reference"] == 1
    assert [r["microphone"] for r in first["microphones"]] == [2]
    assert bem.load_table(first["batches"][0][0]).p.shape[0] == 2
    for ref, mic, reused in [(2, 1, 1), (None, None, 4), (1, None, 4)]:
        result = bem.refine_limits(**inputs, reference=ref, microphone=mic,
                                   goal="all", resume=True)
        assert result["reused"] == reused
        expected = bem.check_limits(*tables[0], checks=tables[1:], limit_db=.5,
                                    reference=ref, microphone=mic)
        assert result["status"] == expected["status"]
        assert result["reference_position_m"] == expected["reference_position_m"]
        assert len(result["microphones"]) == len(expected["microphones"])
        for row, other in zip(result["microphones"], expected["microphones"], strict=True):
            assert row["microphone"] == other["microphone"]
            assert row["status"] == other["status"]
            assert row["checked_counts"] == other["checked_counts"]
            peak = row["largest_increase"]
            assert peak["max_db"] == pytest.approx(other["largest_increase"]["max_db"])


def test_partial_pair_never_used(inputs, monkeypatch):
    from stl2bem import study

    solve = study.solve_table
    calls = []

    def stopped(*args, **kwargs):
        calls.append(args[7])
        if len(calls) == 2:
            raise KeyboardInterrupt
        return solve(*args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(study, "solve_table", stopped)
        with pytest.raises(KeyboardInterrupt):
            bem.refine_limits(**inputs, check_frequencies=[700])
    assert not list(inputs["directory"].rglob("*.h5"))
    result = bem.refine_limits(**inputs, check_frequencies=[700], resume=True)
    assert result["reused"] == 0
    assert result["checked_hz"] == [700]
    with h5py.File(result["batches"][0][1], "r+") as f:
        f["p"][0, 0, 0] = 3
    with pytest.raises(ValueError, match="saved pair"):
        bem.refine_limits(**inputs, resume=True)


def test_resume_after_a_complete_batch(inputs, source, monkeypatch):
    from stl2bem import study

    calls = []
    solve = study.solve_table

    def stopped(*args, **kwargs):
        calls.append(args[5].tolist())
        if len(calls) == 4:
            raise KeyboardInterrupt
        return solve(*args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(study, "solve_table", stopped)
        with pytest.raises(KeyboardInterrupt):
            bem.refine_limits(**inputs, goal="all", batch_size=2, max_checks=3)
    assert calls == [[700, 900], [700, 900], [2200], [2200]]
    assert len(list(inputs["directory"].rglob("*.h5"))) == 2
    first = bem.refine_limits(**inputs, check_frequencies=[4900, 700, 2200], batch_size=1,
                              resume=True, reference=2)
    assert first["reused"] == 2
    assert first["complete"] and len(first["batches"]) == 3
    assert first["checked_hz"] == [700, 900, 2200, 4900]
    tables, _ = source
    direct = bem.check_limits(*tables[0], checks=tables[1:], limit_db=.5, reference=2)
    assert first["microphones"][0]["checked_counts"] == direct["microphones"][0]["checked_counts"]


def test_reject_changed_history(inputs, tmp_path):
    from shutil import copyfile

    path = tmp_path / "past.h5"
    copyfile(inputs["before"], path)
    inputs["before"] = path
    bem.refine_limits(**inputs, max_checks=0)
    with h5py.File(path, "r+") as f:
        f["p"][0, 0, -1] *= 1.1
    with pytest.raises(ValueError, match="different inputs"):
        bem.refine_limits(**inputs, resume=True, max_checks=0)
    with h5py.File(path, "r+") as f:
        f.attrs.update(normalized_admittance=.2)
    with pytest.raises(ValueError, match="rigid"):
        bem.refine_limits(**inputs, resume=True, max_checks=0)


def test_reject_changed_interior_points(inputs, tmp_path):
    from shutil import copyfile

    path = tmp_path / "modified.h5"
    copyfile(inputs["before"], path)
    inputs["before"] = path
    # Exercise the saved metadata even when the small box yielded no points.
    with h5py.File(path, "r+") as f:
        if not f.attrs["use_chief"]:
            f.attrs["use_chief"] = True
            f["chief_points"] = np.zeros((1, 3))
    bem.refine_limits(**inputs, max_checks=0)
    with h5py.File(path, "r+") as f:
        f["chief_points"][0, 0] += .0001
    with pytest.raises(ValueError, match="different inputs"):
        bem.refine_limits(**inputs, resume=True, max_checks=0)
    with h5py.File(path, "r+") as f:
        f["chief_points"][0, 0] = np.nan
    with pytest.raises(ValueError, match="invalid interior"):
        bem.refine_limits(**inputs, resume=True, max_checks=0)
    with h5py.File(path, "r+") as f:
        f.attrs["use_chief"] = False
    with pytest.raises(ValueError, match="disagree"):
        bem.refine_limits(**inputs, resume=True, max_checks=0)


@pytest.mark.parametrize("key", ["impedance", "chief_weight", "solver_iterations"])
def test_reject_unexpected_solver_data(inputs, tmp_path, key):
    from shutil import copyfile

    path = tmp_path / "modified.h5"
    copyfile(inputs["after"], path)
    inputs["after"] = path
    with h5py.File(path, "r+") as f:
        f[key] = np.ones(4)
    with pytest.raises(ValueError):
        bem.refine_limits(**inputs, max_checks=0)
    assert not inputs["directory"].exists()


def test_retract_then_replace_a_witness(inputs, tmp_path, monkeypatch):
    from shutil import copyfile

    from stl2bem import _limit_files

    # The first two pairs agree. The highest frequency supports both microphones.
    # The third pair removes both of those witnesses, retaining two others.
    paths = []
    for k, pair in enumerate([(inputs["before"], inputs["after"]), inputs["checks"][0]]):
        paths.append([])
        for i, path in enumerate(pair):
            temp = tmp_path / f"{k}-{i}.h5"
            copyfile(path, temp)
            paths[-1].append(temp)
            with h5py.File(temp, "r+") as f:
                p = np.ones(f["p"].shape, dtype=complex)
                if i:
                    p[:, 0, -1] = 2
                    p[0, 1, 1] = 2
                    p[1, 2, 2] = 2
                f["p"][:] = p
    inputs.update(before=paths[0][0], after=paths[0][1], checks=paths[1:])
    solve = _limit_files._separate

    def altered(pair, hz, grid, files, *args, **kwargs):
        solve(pair, hz, grid, files, *args, **kwargs)
        for i, path in enumerate(files):
            with h5py.File(path, "r+") as f:
                p = np.ones(f["p"].shape, dtype=complex)
                if i:
                    p[0, 1, hz == 900] = 2
                    p[1, 2, hz == 2200] = 2
                f["p"][:] = p

    monkeypatch.setattr(_limit_files, "_separate", altered)
    first = bem.refine_limits(**inputs, order="coverage", max_checks=1)
    assert first["checked_hz"] == [4900]
    assert first["next_hz"] == 2200
    assert first["status"] == "pending"
    assert first["history"][0]["previous_violations"] == [1, 1]
    assert first["history"][0]["violations"] == [0, 0]
    assert len(first["history"][0]["withdrawn_examples"]) == 2
    for ex in first["history"][0]["withdrawn_examples"]:
        assert ex["source"] == 1
        assert ex["previous_lower_db"] > .5 > ex["lower_db"]
    assert [r["withdrawn"] for r in first["microphones"]] == [1, 1]
    one = bem.refine_limits(**inputs, resume=True, goal="any")
    assert one["finished"] and not one["complete"]
    assert one["status"] == "violation"
    assert [r["status"] for r in one["microphones"]] == ["pending", "violation"]
    both = bem.refine_limits(**inputs, resume=True, goal="each")
    assert both["finished"] and not both["complete"]
    assert both["checked_hz"] == [900, 2200, 4900]
    assert [r["witness"]["frequency_hz"] for r in both["microphones"]] == [900, 2200]
    assert both["unchecked_hz"] == [700]


def test_refine_stl_command(tmp_path, capsys):
    paths = [tmp_path / name for name in ("fixed.stl", "raised.stl")]
    for i, path in enumerate(paths):
        mesh = model(1, i * .007)
        bem.write_stl(path, mesh.verts[mesh.tris] * 1000.)
    microphones = tmp_path / "positions.txt"
    microphones.write_text("155 20 0\n0 180 5\n", encoding="ascii")
    src = tmp_path / "initial"
    dest = tmp_path / "added"
    main(["study", *map(str, paths), "--mics", str(microphones), "--units", "mm",
          "--edges", "110", "60", "35", "--frequencies", "1000", "4000",
          "--azimuths", "0", "90", "--threshold-db", "1", "--out", str(src),
          "--max-checks", "0", "--no-report"])
    capsys.readouterr()
    args = ["limits", str(src / "before-1.h5"), str(src / "after-1.h5"), "--check",
            str(src / "before-2.h5"), str(src / "after-2.h5"), "--limit-db", "1",
            "--refine", *map(str, paths), "--units", "mm", "--edge", "35", "--out",
            str(dest), "--goal", "all"]
    assert main([*args, "--check-frequencies", "4000", "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["checked_hz"] == [4000]
    assert summary["next_hz"] == 1000
    assert main([*args, "--resume", "--batch-size", "1"]) == 0
    assert "Checked 2 of 2" in capsys.readouterr().out
    assert main([*args, "--resume", "--mic", "2", "--reference", "1", "--json"]) == 0
    ratios = json.loads(capsys.readouterr().out)
    assert ratios["reused"] == 2
    assert ratios["reference"] == 1
    assert [row["microphone"] for row in ratios["microphones"]] == [2]
