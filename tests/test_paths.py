"""Directory names in file reports and tables."""
import importlib.util
from pathlib import Path

import h5py
import numpy as np
import pytest

from stl2bem import build_mesh, write_free_field, write_stl
from stl2bem.clean_paths import copy_table
from stl2bem.run import main
from stl2bem.shapes import icosphere


@pytest.fixture
def inputs(tmp_path):
    folder = tmp_path / "private_folder"
    folder.mkdir()
    v, t = icosphere(50., 1)
    write_stl(folder / "body.stl", v[t])
    np.savetxt(folder / "mics.csv", [[50, 0, 0], [0, 50, 0]], delimiter=",")
    return folder


def _args(folder):
    return ["--stl", str(folder / "body.stl"), "--units", "mm", "--mics",
            str(folder / "mics.csv"), "--out", str(folder / "body.h5"), "--backend", "numpy",
            "--fs", "1000", "--nfft", "4", "--n_az", "4", "--n_el", "3", "--no_chief"]


@pytest.mark.parametrize("relative", [False, True])
def test_cli_file_labels(inputs, relative, monkeypatch, capsys):
    monkeypatch.chdir(inputs.parent)
    folder = Path(inputs.name) if relative else inputs
    mesh = build_mesh(folder / "body.stl", units="mm")
    assert mesh.info["stl_path"] == "body.stl"
    args = _args(folder)
    assert main(args + ["--dry_run"]) == 0
    sofa = importlib.util.find_spec("sofar") is not None
    assert main(args + ["--free_field"] + (["--sofa"] if sofa else [])) == 0
    out, err = capsys.readouterr()
    assert inputs.name not in out + err
    tables = list(folder.glob("*.h5"))
    assert len(tables) == 2
    for table in tables:
        with h5py.File(table) as f:
            assert f.attrs["stl_file"] == "body.stl"
            assert f.attrs["description"] == "STL: body.stl"
        assert inputs.name.encode() not in table.read_bytes()
        if sofa:
            assert inputs.name.encode() not in table.with_suffix(".sofa").read_bytes()


def test_file_errors(inputs, capsys):
    (inputs / "empty.csv").write_text("", encoding="utf-8")
    for args in (["--name", str(inputs / "body")],
                 ["--materials", str(inputs / "missing.npz"), "--rho", "1.2"],
                 ["--stl", str(inputs / "missing.stl")],
                 ["--mics", str(inputs / "empty.csv")],
                 ["--mics", str(inputs / "missing.csv")]):
        with pytest.raises(SystemExit) as caught:
            main(_args(inputs) + args)
        out, err = capsys.readouterr()
        assert inputs.name not in out + err + str(caught.value)


def test_copy_and_resume(inputs, capsys):
    args = _args(inputs)
    main(args)
    original, clean = inputs / "body.h5", inputs / "shared.h5"
    with h5py.File(original, "r+") as f:
        f.attrs["stl_file"] = str(inputs / "body.stl")
        f.attrs["description"] = r"STL: private_folder\body.stl"
        f.attrs["mesh_file"] = "~/private_folder/body.stl"
        f.attrs["sofa_file"] = np.bytes_(r"\\private_folder\share\ears.sofa")
        f.attrs["body_id"] = "private_folder/body"
        f.attrs["custom"] = "keep this text"
        f["p"].attrs["units"] = "ratio"
        f["p"].attrs["stl_path"] = str(inputs / "body.stl")
    main(args + ["--resume"])
    out, err = capsys.readouterr()
    assert "clean_paths" in out and inputs.name not in out + err
    before = original.read_bytes()
    assert inputs.name.encode() in before
    copy_table(original, clean)
    assert original.read_bytes() == before
    assert inputs.name.encode() not in clean.read_bytes()
    with h5py.File(original) as src, h5py.File(clean) as dst:
        assert dst.attrs["description"] == "STL: body.stl"
        assert dst.attrs["mesh_file"] == dst.attrs["stl_file"] == "body.stl"
        assert dst.attrs["sofa_file"] == "ears.sofa"
        assert dst.attrs["body_id"] == "body"
        assert dst.attrs["custom"] == "keep this text"
        assert dst.attrs["setup_sha256"] == src.attrs["setup_sha256"]
        assert dst["p"].attrs["units"] == "ratio"
        assert dst["p"].attrs["stl_path"] == "body.stl"
        for key in src:
            np.testing.assert_array_equal(src[key][:], dst[key][:])
    main(args + ["--resume", "--out", str(clean)])
    assert "clean_paths" not in capsys.readouterr().out
    with pytest.raises(OSError):
        copy_table(original, clean)
    assert inputs.name.encode() not in clean.read_bytes()


def test_copy_discards_unreferenced_bytes(inputs):
    main(_args(inputs))
    src, dest = inputs / "body.h5", inputs / "copy.h5"
    with h5py.File(src, "r+") as f:
        f.attrs["stl_file"] = str(inputs / "body.stl")
        f.attrs["stl_file"] = "body.stl"
    copy_table(src, dest)
    assert inputs.name.encode() not in dest.read_bytes()


def test_copy_refuses_external_links(inputs):
    main(_args(inputs))
    src, dest = inputs / "body.h5", inputs / "copy.h5"
    with h5py.File(src, "r+") as f:
        f["other"] = h5py.ExternalLink("other.h5", "/p")
    with pytest.raises(ValueError, match="linked"):
        copy_table(src, dest)
    assert not dest.exists()


def test_free_field_metadata(inputs):
    path = inputs / "free.h5"
    meta = {"stl_path": inputs / "body.stl", "reference_body": r"private_folder\body",
            "body_id": "free_field_private_folder/body", "description": "level in Pa/m"}
    write_free_field(np.zeros((1, 3)), np.eye(3), [100.], path, extra_metadata=meta)
    with h5py.File(path) as f:
        assert f.attrs["body_id"] == "free_field_body"
        assert f.attrs["reference_body"] == "body"
        assert f.attrs["description"] == "level in Pa/m"
    assert inputs.name.encode() not in path.read_bytes()


def test_output_collision(inputs):
    args = _args(inputs) + ["--out", str(inputs)]
    main(args)
    [table] = inputs.glob("*.h5")
    original = table.read_bytes()
    with pytest.raises(SystemExit, match="--overwrite"):
        main(args + ["--solver", "iterative", "--maxiter", "1"])
    assert table.read_bytes() == original
    assert main(args + ["--resume"]) == 0
    assert main(args + ["--overwrite", "--fs", "2000"]) == 0
    with h5py.File(table) as f:
        assert f["freqs"][-1] == 1000


def test_free_field_collision(inputs):
    companion = inputs / "body_free_field.h5"
    companion.write_bytes(b"existing")
    with pytest.raises(SystemExit, match="--overwrite"):
        main(_args(inputs) + ["--free_field"])
    assert companion.read_bytes() == b"existing"
    assert not (inputs / "body.h5").exists()


def test_field_receivers(inputs):
    args = _args(inputs) + ["--receivers", "field"]
    i = args.index("--mics")
    with pytest.raises(SystemExit, match="--mics"):
        main(args[:i] + args[i + 2:])
    with pytest.raises(SystemExit, match="lies on the mesh"):
        main(args)
    np.savetxt(inputs / "mics.csv", [[51, 0, 0]], delimiter=",")
    assert main(args) == 0


@pytest.mark.parametrize("option,value", [("--fs", "-1"), ("--fs", "nan"),
                                          ("--c_sound", "0"), ("--nfft", "0")])
def test_cli_frequency_inputs(inputs, option, value):
    with pytest.raises(SystemExit):
        main(_args(inputs) + [option, value])
    assert not (inputs / "body.h5").exists()


@pytest.mark.parametrize("filename, flag", [
    ("body_free_field.h5", "--free_field"),
    ("body.sofa", "--sofa"),
])
def test_resume_preserves_existing_exports(inputs, filename, flag):
    if flag == "--sofa":
        pytest.importorskip("sofar")
    args = _args(inputs)
    main(args)
    other = inputs / filename
    other.write_bytes(b"existing")
    with pytest.raises(SystemExit, match="already exists"):
        main([*args, "--resume", flag])
    assert other.read_bytes() == b"existing"


def test_copy_with_saved_rows(inputs):
    from stl2bem import evaluate_directions

    main(_args(inputs) + ["--save_adjoint"])
    src = inputs / "body.h5"
    clean = inputs / "copy.h5"
    with h5py.File(src, "r+") as f:
        f["adjoint"].attrs["step_file"] = str(inputs / "part.step")
        f["adjoint/rows"].attrs["stl_path"] = str(inputs / "body.stl")
    copy_table(src, clean)
    assert inputs.name.encode() not in clean.read_bytes()
    with h5py.File(clean) as f:
        assert f["adjoint"].attrs["step_file"] == "part.step"
        assert f["adjoint/rows"].attrs["stl_path"] == "body.stl"
    a, b = [evaluate_directions(p, [0., 30.], [0.], backend="numpy") for p in (src, clean)]
    np.testing.assert_array_equal(a.p, b.p)
    with h5py.File(src, "r+") as f:
        del f["adjoint/rows"]
        f["adjoint/rows"] = h5py.ExternalLink(clean.name, "/adjoint/rows")
    with pytest.raises(ValueError, match="linked objects"):
        copy_table(src, inputs / "blocked.h5")
    assert not (inputs / "blocked.h5").exists()


def test_unavailable_backend(inputs, monkeypatch):
    import stl2bem.backend as backend

    monkeypatch.setattr(backend, "gpu_available", lambda: (False, "CuPy is not installed"))
    with pytest.raises(SystemExit, match="--backend numpy"):
        main(_args(inputs) + ["--backend", "cupy"])
    assert not (inputs / "body.h5").exists()
