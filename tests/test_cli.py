"""Command-line options and output tables."""
import numpy as np
import pytest

from stl2bem.analysis import load_table
from stl2bem.shapes import icosphere


@pytest.mark.parametrize("options", [["--rigid_plane_z", "-.5"],
                                     ["--formulation", "burton-miller"]])
def test_direct_solver_memory_warning(tmp_path, monkeypatch, capsys, options):
    from stl2bem import run, write_stl
    from stl2bem.shapes import box

    v, t = box(.1, .1, .1, 2)
    model = write_stl(tmp_path / "box.stl", v[t])
    estimate = run.estimate_cost

    def gpu_estimate(*args, **kwargs):
        return dict(estimate(*args, **kwargs), gpu_gb=2.)

    monkeypatch.setattr(run, "estimate_cost", gpu_estimate)
    monkeypatch.setattr(run.Backend, "free_memory_gb", lambda self: 1.)
    run.main(["--stl", str(model), "--units", "m", "--azimuths", "0", "--frequencies", "500",
              "--backend", "numpy", "--dry_run", *options])
    warning = capsys.readouterr().out.split("free GPU memory")[1].splitlines()[0]
    assert "--backend numpy --dry_run" in warning
    assert "--solver iterative" not in warning


def test_precision_failure_on_resume(tmp_path, capsys):
    from stl2bem import write_stl
    from stl2bem.run import main
    from stl2bem.shapes import box

    model = tmp_path / "thin.stl"
    v, t = box(.1, .08, .0005, (2, 2, 1))
    write_stl(model, v[t])
    args = ["--stl", str(model), "--units", "m", "--backend", "numpy",
            "--n_receivers", "2", "--no_chief", "--n_az", "12", "--n_el", "1",
            "--frequencies", "0", "50", "100", "150", "--solver", "iterative",
            "--max_frequencies", "1", "--maxiter", "100"]
    path = tmp_path / "single.h5"
    single = args + ["--out", str(path)]
    assert main(single + ["--dry_run"]) == 0
    text = capsys.readouterr().out
    assert "skip 3 of 3 solves" in text and "50 Hz" in text
    assert "--precision double" in text and "new --out" in text
    assert "iterations per solve" not in text and "time the first solve" not in text
    with pytest.warns(RuntimeWarning, match="Single precision GMRES"):
        with pytest.raises(SystemExit, match="50 Hz failed") as info:
            main(single)
    assert "new file" in str(info.value) and "--resume" not in str(info.value)
    before = path.read_bytes()
    capsys.readouterr()
    assert main(single + ["--resume", "--dry_run"]) == 0
    text = capsys.readouterr().out
    assert "50 Hz (precision)" in text and "new --out" in text
    assert path.read_bytes() == before
    with pytest.raises(SystemExit, match="Paused before 100 Hz"):
        main(args + ["--out", str(tmp_path / "double.h5"), "--precision", "double"])


def test_resume_solve_mode(tmp_path):
    from stl2bem import write_stl
    from stl2bem.run import main
    from stl2bem.shapes import box

    v, t = box(.1, .08, .06, 1)
    model = tmp_path / "box.stl"
    write_stl(model, v[t])
    args = ["--stl", str(model), "--units", "m", "--backend", "numpy",
            "--out", str(tmp_path / "box.h5"), "--precision", "double", "--no_chief",
            "--n_receivers", "2", "--n_az", "12", "--n_el", "1", "--solver", "iterative",
            "--frequencies", "0", "100", "200", "--max_frequencies", "1"]
    with pytest.raises(SystemExit, match="--resume"):
        main(args + ["--budget_mb", ".001"])
    preview = args + ["--budget_mb", ".0003", "--resume", "--dry_run"]
    with pytest.raises(SystemExit, match="solves per receiver"):
        main(preview)
    assert main(preview + ["--solve_per", "receiver"]) == 0


def test_open_mesh_preview(tmp_path):
    from stl2bem import write_stl
    from stl2bem.run import main
    from stl2bem.shapes import box

    model = tmp_path / "open.stl"
    v, t = box(.1, .08, .06, 1)
    write_stl(model, v[t[:-1]])
    path = tmp_path / "box.h5"
    args = ["--stl", str(model), "--units", "m", "--backend", "numpy",
            "--out", str(path), "--allow_open_mesh", "--receivers", "snap",
            "--n_receivers", "2", "--formulation", "burton-miller", "--n_az", "4",
            "--n_el", "1", "--frequencies", "50", "100", "150"]
    for extra in (["--dry_run"], []):
        with pytest.raises(SystemExit, match="Burton-Miller requires closed surfaces"):
            main(args + extra)
        assert not path.exists()


def test_resume_preview(tmp_path, monkeypatch, capsys):
    import h5py
    from stl2bem import write_stl
    from stl2bem.run import main

    model = tmp_path / "sphere.stl"
    path = tmp_path / "results" / "response.h5"
    v, t = icosphere(.1, 1)
    write_stl(model, v[t])
    args = ["--stl", str(model), "--units", "m", "--backend", "numpy",
            "--out", str(path), "--azimuths", "0", "90", "--save_adjoint",
            "--frequencies", "0", "500", "1000", "--no_chief", "--n_receivers", "2"]
    preview = args + ["--resume", "--dry_run"]
    assert main(preview) == 0
    assert "no existing table" in capsys.readouterr().out
    assert not path.parent.exists()
    path.parent.mkdir()
    reference = path.with_name("response_free_field.h5")
    reference.write_bytes(b"saved")
    with pytest.raises(SystemExit, match="already exists"):
        main(preview + ["--free_field"])
    assert reference.read_bytes() == b"saved"
    assert not path.exists()
    with pytest.raises(SystemExit, match="--resume"):
        main(args + ["--max_frequencies", "1"])
    before = path.read_bytes()
    capsys.readouterr()
    assert main(args + ["--dry_run"]) == 0
    assert "already exists" in capsys.readouterr().out
    assert path.read_bytes() == before
    read = h5py.Dataset.__getitem__

    def read_metadata(dataset, key):
        assert dataset.name not in ("/p", "/adjoint/rows")
        return read(dataset, key)

    def fail(*args, **kwargs):
        pytest.fail("pressure data read during resume preview")

    with monkeypatch.context() as patch:
        patch.setattr(h5py.Dataset, "__getitem__", read_metadata)
        patch.setattr(h5py.Dataset, "read_direct", fail)
        assert main(preview) == 0
        text = capsys.readouterr().out
        assert "2 complete, 1 pending" in text and "next frequency 1000 Hz" in text
        with pytest.raises(SystemExit, match="cannot resume"):
            main([*preview, "--c_sound", "340"])
    assert path.read_bytes() == before
    main(args + ["--resume"])
    np.testing.assert_array_equal(load_table(path).freqs, [0., 500., 1000.])
    with h5py.File(path, "r+") as f:
        f.attrs["convention"] = "exp(-jwt)"
    previous = path.read_bytes()
    for cmd in (preview, args + ["--resume"]):
        with pytest.raises(SystemExit, match="convention"):
            main(cmd)
    assert path.read_bytes() == previous


@pytest.mark.parametrize("angle, xyz", [(0, [1., 0., 0.]), (90, [0., 1., 0.])])
def test_source_at_field_microphone_in_preview(tmp_path, angle, xyz):
    from stl2bem import write_stl
    from stl2bem.run import main

    v, t = icosphere(.1, 1)
    model, mics = tmp_path / "body.stl", tmp_path / "mics.csv"
    write_stl(model, v[t])
    np.savetxt(mics, [xyz], delimiter=",")
    cmd = ["--stl", str(model), "--units", "m", "--mics", str(mics), "--mic_units", "m",
           "--receivers", "field", "--frequencies", "500", "--azimuths", str(angle),
           "--source_distance", "1", "--backend", "numpy", "--dry_run", "--no_chief"]
    with pytest.raises(SystemExit, match="point sources must not coincide"):
        main(cmd)


def test_command_line_without_chief_points(tmp_path):
    """--n_chief 0 solves with the CBIE alone: no CHIEF points in the table."""
    import h5py
    from stl2bem import write_stl
    from stl2bem.run import main
    v, t = icosphere(0.05, 2)
    stl, mics = tmp_path / "s.stl", tmp_path / "mics.csv"
    write_stl(stl, 1000 * v[t])
    np.savetxt(mics, [[50.0, 0, 0], [0, 50.0, 0]], delimiter=",")
    main(["--stl", str(stl), "--mics", str(mics), "--units", "mm", "--out", str(tmp_path / "out"),
          "--backend", "numpy", "--n_chief", "0", "--fs", "2000", "--nfft", "4", "--n_az", "8",
          "--n_el", "3"])
    tables = list((tmp_path / "out").glob("*.h5"))
    assert len(tables) == 1 and "_cbie_" in tables[0].name
    with h5py.File(tables[0]) as f:
        assert not bool(f.attrs["use_chief"]) and "chief_points" not in f


def test_command_line_needs_units(tmp_path):
    from stl2bem.run import main
    with pytest.raises(SystemExit):
        main(["--stl", str(tmp_path / "x.stl"), "--out", str(tmp_path)])


def test_command_line(tmp_path):
    """The stl2bem command: dry run, then a small solve that writes a readable table."""
    from stl2bem import write_stl
    from stl2bem.run import main
    v, t = icosphere(0.05, 2)
    stl, mics = tmp_path / "s.stl", tmp_path / "mics.csv"
    write_stl(stl, 1000 * v[t])
    np.savetxt(mics, [[50.0, 0, 0], [0, 50.0, 0], [0, 0, -50.0]], delimiter=",")
    common = ["--stl", str(stl), "--mics", str(mics), "--units", "mm", "--out",
              str(tmp_path / "out"), "--backend", "numpy", "--n_chief", "8", "--fs", "2000",
              "--nfft", "4", "--n_az", "8", "--n_el", "3"]
    main(common + ["--dry_run"])
    main(common + (["--free_field", "--sofa"] if _has("sofar") else []))
    tables = sorted((tmp_path / "out").glob("*.h5"))
    assert tables
    tab = load_table([t for t in tables if "free_field" not in t.name][0])
    assert tab.p.shape[0] == 3 and np.isfinite(tab.p).all()
    if _has("sofar"):
        assert len(list((tmp_path / "out").glob("*.sofa"))) == 2
    main(common + ["--source_distance", "0.3", "--free_field"])  # near-field sources
    near = [t for t in (tmp_path / "out").glob("*_r0.3m_*.h5") if "free_field" not in t.name]
    assert len(near) == 1
    tn = load_table(near[0])
    assert tn.sources is not None and np.allclose(np.linalg.norm(tn.sources, axis=1), 0.3)
    with pytest.raises(SystemExit):
        main(common + ["--source_distance", "0.01", "--dry_run"])  # inside the sphere


def _has(module):
    import importlib.util
    return importlib.util.find_spec(module) is not None


def test_command_line_frequencies_are_the_fft_bins_also_for_odd_nfft(tmp_path):
    from stl2bem import write_stl
    from stl2bem.run import main
    v, t = icosphere(0.05, 1)
    stl, mics = tmp_path / "s.stl", tmp_path / "mics.csv"
    write_stl(stl, 1000 * v[t])
    np.savetxt(mics, [[50.0, 0, 0], [0, 50.0, 0]], delimiter=",")
    main(["--stl", str(stl), "--mics", str(mics), "--units", "mm", "--out", str(tmp_path / "out"),
          "--backend", "numpy", "--no_chief", "--fs", "2000", "--nfft", "5", "--n_az", "4",
          "--n_el", "3"])
    tab = load_table(next((tmp_path / "out").glob("*.h5")))
    assert np.allclose(tab.freqs, [0.0, 400.0, 800.0])
    with pytest.raises(SystemExit):
        main(["--stl", str(stl), "--mics", str(mics), "--units", "mm", "--out",
              str(tmp_path / "out"), "--doa_chunk", "0", "--dry_run"])


def test_chief_band_preview_and_table(tmp_path, capsys):
    import h5py
    from stl2bem import write_stl
    from stl2bem.run import main

    v, t = icosphere(.1, 1)
    body = write_stl(tmp_path / "ball.stl", v[t])
    args = ["--stl", str(body), "--units", "m", "--backend", "numpy", "--n_receivers", "2",
            "--frequencies", "500", "930", "1715", "--azimuths", "0", "90",
            "--out", str(tmp_path), "--chief_band"]
    main([*args, "--solver", "iterative", "--dry_run"])
    preview = capsys.readouterr().out
    assert "GMRES" in preview and "LSQR" in preview
    assert not list(tmp_path.glob("*.h5"))
    main(args)
    path, = tmp_path.glob("*_chief_band_*.h5")
    with h5py.File(path) as f:
        cutoff = f.attrs["chief_cutoff_hz"]
        assert 500 < cutoff < 930 < 1.5 * cutoff < 1715
        assert 0 < f["chief_weight"][1] < 1
        np.testing.assert_array_equal(f["chief_active"][:], [0, 1, 1])
    main(["inspect", str(path), "--frequency", "930"])
    assert "CHIEF weight: 0." in capsys.readouterr().out
    with pytest.raises(SystemExit, match="chief_band"):
        main([*args, "--no_chief", "--dry_run"])


def test_factor_memory_across_chief_cutoff(tmp_path, capsys):
    from stl2bem import run, write_stl

    v, t = icosphere(.089, 4)
    body = write_stl(tmp_path / "ball.stl", v[t])
    args = ["--stl", str(body), "--units", "m", "--n_receivers", "4",
            "--n_chief", "4", "--chief_oversample", "8", "--integration", "analytic",
            "--frequencies", "191", "1197", "1591", "--azimuths", "23", "74",
            "--out", str(tmp_path), "--frequency_workers", "2", "--dry_run"]
    run.main(args)
    full = capsys.readouterr().out
    run.main([*args, "--chief_band"])
    split = capsys.readouterr().out
    assert "CHIEF weight: zero" in split
    assert split.split("RAM ~ ")[1].split(" GB")[0] == full.split("RAM ~ ")[1].split(" GB")[0]


def test_interior_bound_uses_the_first_exposed_sample(tmp_path, capsys):
    import h5py
    from stl2bem import write_stl
    from stl2bem.run import main

    v, t = icosphere(.1, 1)
    mesh = write_stl(tmp_path / "sphere.stl", v[t])
    path = tmp_path / "sphere.h5"
    options = ["--stl", str(mesh), "--units", "m", "--backend", "numpy",
               "--n_receivers", "2", "--azimuths", "0", "90", "180", "--out", str(path)]
    sweep = ["--frequencies", "500", "1715", "1722"]
    for flags in (["--no_chief", "--frequencies", "500"], ["--chief_band", *sweep],
                  ["--formulation", "burton-miller", *sweep]):
        main([*options, *flags, "--dry_run"])
        assert "box bound" not in capsys.readouterr().out
    args = [*options, *sweep, "--precision", "mixed", "--no_chief"]
    main([*args, "--dry_run"])
    assert "From 1715 Hz in this sweep" in capsys.readouterr().out
    assert not path.exists()
    main(args)
    capsys.readouterr()
    with h5py.File(path) as f:
        assert f.attrs["interior_bound_hz"] == pytest.approx(343 * np.sqrt(3) / .4)
    main(["inspect", str(path)])
    assert "From 1715 Hz in this sweep" in capsys.readouterr().out


def test_mixed_preview_matches_actual_constraints(tmp_path, capsys):
    import h5py
    from stl2bem import write_stl
    from stl2bem.run import main
    from stl2bem.shapes import box

    for name, size, expected in [("thin", .004, [b"dc", b"refined", b"refined"]),
                                 ("thick", .1, [b"dc", b"refined", b"double"])]:
        verts, tris = box(.1, .1, size, 4)
        mesh = write_stl(tmp_path / (name + ".stl"), verts[tris])
        path = tmp_path / (name + ".h5")
        args = ["--stl", str(mesh), "--units", "m", "--backend", "numpy", "--n_receivers", "1",
                "--azimuths", "0", "180", "--frequencies", "0", "500", "24000",
                "--chief_band", "--precision", "mixed", "--out", str(path)]
        main([*args, "--dry_run"])
        preview = capsys.readouterr().out
        assert ("zero at every requested frequency" in preview) == (name == "thin")
        assert f"LU refinement {expected.count(b'refined')}, QR refinement 0" in preview
        assert f"double precision {expected.count(b'double')}" in preview
        main(args)
        with h5py.File(path) as f:
            assert list(f["direct_method"]) == expected
        main([*args, "--solve_per", "direction", "--dry_run"])
        assert "LU refinement 0, QR refinement 0, double precision 2" in capsys.readouterr().out

@pytest.mark.parametrize("dry", [False, True])
def test_source_clearance(tmp_path, dry):
    from stl2bem import write_stl
    from stl2bem.run import main
    from stl2bem.shapes import box

    v, t = box(.2, .2, .2, 2)
    model = tmp_path / "cube.stl"
    write_stl(model, v[t])
    args = ["--stl", str(model), "--units", "m", "--backend", "numpy", "--no_chief",
            "--source_distance", ".101", "--azimuths", "0", "--frequencies", "100", "300",
            "--out", str(tmp_path)]
    with pytest.warns(RuntimeWarning, match="Point source 1 is 1 mm") as notices:
        main(args + (["--dry_run"] if dry else []))
    assert len(notices) == 1
    assert bool(list(tmp_path.glob("*.h5"))) != dry
