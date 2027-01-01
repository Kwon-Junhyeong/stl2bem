"""Pressure tables from microphone coordinates in the CAD frame."""
from pathlib import Path
import sys
import warnings

import h5py
import numpy as np
import pytest

import stl2bem as bem
from stl2bem.run import main
from stl2bem.shapes import box, icosphere


@pytest.fixture
def device(tmp_path):
    v, t = box(72, 44, 20, 1, center=(0, 0, 10))
    body = bem.write_stl(tmp_path / "body.stl", v[t])
    mics = tmp_path / "mics.csv"
    mics.write_text("x,y,z\n-23,-11,20\n23,-11,20\n", encoding="utf8")
    return body, mics


@pytest.mark.parametrize("name", ["mics", "freqs", "azimuths", "elevations", "source_distance"])
def test_missing_measurement_coordinates(device, tmp_path, name):
    args = dict(mics=[[-23, -11, 20], [23, -11, 20]], freqs=[0, 550], azimuths=[0, 30],
                elevations=[0, 15], source_distance=2.)
    missing = np.ma.array(args[name], mask=False)
    missing.mask.flat[-1] = True
    args[name] = missing
    path = tmp_path / "missing.h5"
    with pytest.raises(ValueError, match="masked"):
        bem.simulate(device[0], units="mm", out=path, **args)
    assert not path.exists()


@pytest.mark.parametrize("name", ["impedance", "rho", "rigid_plane_z", "max_edge",
                                   "source_edge_ratio"])
def test_missing_boundary_inputs(device, tmp_path, name):
    if name in ("impedance", "rho"):
        settings = {"impedance": [880., 300.], "rho": 1.2}
    elif name == "source_edge_ratio":
        settings = {"source_distance": 2., "source_edge_ratio": .1}
    else:
        settings = {name: -.05 if name == "rigid_plane_z" else 21.}
    value = np.ma.array(settings[name], mask=False)
    value.mask.flat[-1] = True
    settings[name] = value
    path = tmp_path / "missing.h5"
    with pytest.raises(ValueError, match="masked"):
        bem.simulate(*device, units="mm", out=path, freqs=[500, 1000], azimuths=[0, 90],
                     backend="numpy", **settings)
    assert not path.exists()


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


@pytest.mark.parametrize("origin", ["bbox", "none", "centroid"])
def test_inspect_microphones_in_input_units(device, origin):
    body, mics = device
    mics.write_text("x,y,z\n-2.3,-1.1,2.2\n0,0,2\n3.6,2.2,2\n", encoding="utf8")
    opts = dict(units="mm", mic_units="cm", recenter=origin, max_edge=21, max_triangles=500)
    rows = bem.inspect_microphones(body, mics, **opts)
    assert all(isinstance(r, bem.MicrophonePlacement) and r.units == "cm" for r in rows)
    assert [r.location for r in rows] == ["outside", "surface", "surface"]
    assert not any(r.ambiguous for r in rows)
    np.testing.assert_array_equal([r.requested for r in rows],
                                  [[-2.3, -1.1, 2.2], [0, 0, 2], [3.6, 2.2, 2]])
    np.testing.assert_allclose(rows[0].projected, [-2.3, -1.1, 2.], atol=1e-14, rtol=0)
    np.testing.assert_allclose(rows[0].evaluated, [-2.3, -1.1, 2.0000001], atol=1e-14, rtol=0)
    np.testing.assert_allclose([r.distance_m for r in rows], [.002, 0, 0], atol=1e-16)
    with pytest.warns(UserWarning, match=r"microphone 1 .*by 2 mm") as shifts:
        table = bem.simulate(body, mics, freqs=0, azimuths=0, backend="numpy", **opts)
    assert len(shifts) == 1
    np.testing.assert_allclose(table.requested_positions + table.attrs["origin_shift"],
                               np.array([r.requested for r in rows]) * .01, atol=1e-16)
    np.testing.assert_array_equal([r.position_m for r in rows], table.positions)
    np.testing.assert_allclose(np.array([r.evaluated for r in rows]) * .01,
                               table.positions + table.attrs["origin_shift"], atol=1e-16)


def test_inspect_port_centre(monkeypatch):
    from stl2bem import simulation

    model = Path(__file__).parents[1] / "examples" / "array" / "housing.stl"
    mics = [[23, 11, 20], [12, 0, 20]]
    opts = dict(units="mm", exterior_only=True)
    with monkeypatch.context() as patch:
        patch.setattr(simulation, "solve_table", lambda *a, **kw: pytest.fail("solver called"))
        on_lid, port = bem.inspect_microphones(model, mics, **opts)
    assert on_lid.location == "surface" and not on_lid.ambiguous
    assert port.location == "outside" and port.ambiguous
    assert port.distance_m == pytest.approx(.0049572, abs=1e-7)
    assert np.linalg.norm(port.projected - port.requested) == pytest.approx(port.distance_m * 1000)
    with pytest.warns(UserWarning, match=r"equally close to microphone 2 .*\(12, 0, 20\) mm"):
        table = bem.simulate(model, mics, freqs=0, azimuths=0, backend="numpy", **opts)
    np.testing.assert_array_equal(port.position_m, table.positions[1])
    field, = bem.inspect_microphones(model, mics[1], receivers="field", **opts)
    np.testing.assert_array_equal(field.projected, port.projected)
    np.testing.assert_array_equal(field.evaluated, field.requested)
    assert field.ambiguous and field.distance_m == 0


def test_inspect_snap_uses_distinct_centroids(device):
    body, _ = device
    mics = [[-23, -11, 20]] * 2
    opts = dict(units="mm", receivers="snap")
    rows = bem.inspect_microphones(body, mics, **opts)
    table = bem.simulate(body, mics, freqs=0, azimuths=0, backend="numpy", **opts)
    np.testing.assert_array_equal([r.position_m for r in rows], table.positions)
    assert rows[0].distance_m < rows[1].distance_m
    for r in rows:
        np.testing.assert_allclose(r.projected, r.requested)
        assert np.linalg.norm(r.evaluated - r.requested) == pytest.approx(r.distance_m * 1000)


def test_shared_surface_projection():
    body = Path(__file__).parents[1] / "examples" / "array" / "housing.stl"
    mics = [[23, 11, 20], [23, 11, 20], [-23, -11, 20], [23, 11, 24]]
    message = r"Microphones 1 and 4 project to the same surface point .*4 mm"
    with pytest.warns(UserWarning, match=message) as notices:
        rows = bem.inspect_microphones(body, mics, units="mm")
    assert len(notices) == 1 and not any(r.ambiguous for r in rows)
    with pytest.warns(UserWarning, match=message) as notices:
        table = bem.simulate(body, mics, units="mm", freqs=1000, azimuths=0, backend="numpy")
    assert len(notices) == 2
    assert any("moved microphone 4" in str(w.message) for w in notices)
    np.testing.assert_array_equal([r.position_m for r in rows], table.positions)
    np.testing.assert_allclose(table.p[0], table.p[3], atol=1e-12)
    repeated = np.repeat(np.array(mics, float)[[0, 3]], 2, axis=0)
    repeated[2:, 0] += 5e-13
    repeated[1::2, 0] = np.nextafter(repeated[1::2, 0], 24.)
    with pytest.warns(UserWarning, match="Microphones 1 and 3"):
        bem.inspect_microphones(body, repeated, units="mm")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        bem.inspect_microphones(body, mics[:3] + [[23.000001, 11, 24]], units="mm")
        bem.inspect_microphones(body, [mics[0], [np.nextafter(23., 24.), 11, 20]], units="mm")
        bem.inspect_microphones(body, [[23, 11, 22], [23, 11, 24]], units="mm", receivers="field")


def test_preview_shared_surface_projection(device, capsys):
    body, mics = device
    mics.write_text("-23,-11,20\n-23,-11,22\n23,-11,20\n23,-11,22\n", encoding="utf8")
    with pytest.warns(UserWarning, match="same surface point") as notices:
        main(["--stl", str(body), "--units", "mm", "--mics", str(mics), "--backend", "numpy",
              "--frequencies", "500", "--azimuths", "0", "--dry_run"])
    assert len(notices) == 1
    assert "identical stored coordinates" not in capsys.readouterr().out


@pytest.mark.parametrize("settings, reason", [
    (dict(units="inch"), "units"), (dict(mic_units="inch"), "mic_units"),
    (dict(recenter="center"), "recenter"), (dict(max_receiver_dist=True), "max_receiver_dist"),
    (dict(max_receiver_dist="1 mm"), "max_receiver_dist"),
    (dict(max_receiver_dist=[1, 2]), "max_receiver_dist"),
    (dict(max_receiver_dist=.0001), "microphone 2 .* mm is 0.2 mm"),
])
def test_placement_input_errors(device, settings, reason):
    body, _ = device
    mics = [[0, 0, 20], [2, -1, 20.2]]
    opts = {"units": "mm", **settings}
    with pytest.raises(ValueError, match=reason):
        bem.inspect_microphones(body, mics, **opts)
    with pytest.raises(ValueError, match=reason):
        bem.simulate(body, mics, freqs=0, azimuths=0, backend="numpy", **opts)


@pytest.mark.parametrize("mode, advice", [
    ("surface", "--receivers field"), ("snap", "--max_receiver_dist"),
])
def test_misplaced_microphone_input_order(device, tmp_path, mode, advice):
    body, mics = device
    mics.write_text("x,y,z\n-0.023,-0.011,0.020\n\n# right\n23,-11,20\n", encoding="utf-8-sig")
    path = tmp_path / "output.h5"
    args = ["--stl", str(body), "--units", "mm", "--mics", str(mics), "--backend", "numpy",
            "--frequencies", "2000", "--azimuths", "0", "--receivers", mode, "--out", str(path)]
    with pytest.raises(SystemExit) as error:
        main(args + ["--mic_units", "m", "--dry_run"])
    message = str(error.value)
    assert "microphone 2 at CAD coordinates (23, -11, 20) m " in message
    assert "limit 50 mm" in message and "Check the coordinates and units" in message
    assert advice in message and "19.99" not in message
    with pytest.raises(ValueError) as error:
        bem.inspect_microphones(body, mics, units="mm", mic_units="m", receivers=mode)
    message = str(error.value)
    assert "--" not in message
    assert ('receivers="field"' if mode == "surface" else "max_receiver_dist") in message
    assert not path.exists()


def test_microphone_scale_and_units(device, tmp_path):
    body, _ = device
    mics = tmp_path / "mics.json"
    mics.write_text('{"mics": [[0, 0, 200]]}', encoding="utf8")
    args = ["--stl", str(body), "--units", "mm", "--mics", str(mics), "--backend", "numpy",
            "--frequencies", "500", "--azimuths", "0", "--scale", "0.002", "--dry_run"]
    with pytest.raises(SystemExit) as error:
        main(args)
    assert "(0, 0, 200) (1 unit = 0.002 m) is 360 mm" in str(error.value)
    with pytest.raises(SystemExit) as error:
        main(args + ["--mic_units", "cm"])
    assert "(0, 0, 200) cm is 1960 mm" in str(error.value)


@pytest.mark.parametrize("text, detail", [
    ('{"mic":[[2,3,4]]}', '"mics" array'),
    ('{"mics":[[2,3,4],[7,8,{}]]}', "microphone 2: expected x, y, z"),
    ('[[1,2,3],null]', "microphone 2: expected x, y, z"),
    ('[[1,2]]', "microphone 1: expected x, y, z"),
    ('[[1,2,3],[1,2,1e500]]', "microphone 2: coordinates must be finite"),
    ('[[1,2,3],]', "invalid JSON"),
])
def test_invalid_json_microphones(device, tmp_path, text, detail):
    body, _ = device
    mics = tmp_path / "array.json"
    mics.write_text(text, encoding="utf8")
    with pytest.raises(ValueError) as error:
        bem.load_mic_positions(mics)
    message = str(error.value)
    assert message.startswith(mics.name) and detail in message
    with pytest.raises(SystemExit) as cli:
        main(["--stl", str(body), "--units", "mm", "--mics", str(mics), "--backend", "numpy",
              "--frequencies", "500", "--azimuths", "0", "--dry_run"])
    assert str(cli.value) == message


def test_submillimetre_microphone_limit(device):
    body, mics = device
    mics.write_text("0,0,20.35\n", encoding="utf8")
    with pytest.raises(SystemExit) as error:
        main(["--stl", str(body), "--units", "mm", "--mics", str(mics), "--backend", "numpy",
              "--frequencies", "500", "--azimuths", "0", "--max_receiver_dist", "0.0003",
              "--dry_run"])
    assert "0.35 mm from the surface (limit 0.3 mm)" in str(error.value)


@pytest.mark.parametrize("dtype, x", [(np.float64, "23.123456789"), (np.float32, "23.1")])
def test_original_microphone_before_recentering(device, dtype, x):
    body, _ = device
    mics = np.array([[0, 0, .02], [float(x), 0, 1e-20]], dtype=dtype)
    with pytest.raises(ValueError) as error:
        bem.simulate(body, mics, units="mm", mic_units="m", freqs=500, azimuths=0,
                     recenter="bbox", backend="numpy")
    assert f"microphone 2 at CAD coordinates ({x}, 0, 1e-20) m " in str(error.value)


@pytest.mark.parametrize("z, reason", [(10, "is inside the body"), (20, "lies on the mesh")])
def test_field_microphone_input(device, tmp_path, z, reason):
    body, mics = device
    mics.write_text(f"0,0,100\n2,-1,{z}\n", encoding="utf8")
    path = tmp_path / "field.h5"
    args = ["--stl", str(body), "--units", "mm", "--mics", str(mics), "--backend", "numpy",
            "--receivers", "field", "--frequencies", "500", "--azimuths", "0", "--out", str(path)]
    message = f"microphone 2 at CAD coordinates (2, -1, {z}) mm {reason}"
    with pytest.raises(ValueError) as error:
        bem.inspect_microphones(body, mics, units="mm", receivers="field")
    assert str(error.value) == message
    for extra in (["--dry_run"], []):
        with pytest.raises(SystemExit) as error:
            main(args + extra)
        assert message in str(error.value)
    with pytest.raises(ValueError) as error:
        bem.simulate(body, mics, units="mm", receivers="field", freqs=500, azimuths=0,
                     backend="numpy", out=path)
    assert message in str(error.value)
    assert not path.exists()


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


def test_gap_estimate_and_inspection(tmp_path, capsys):
    v, t = box(200, 100, 30, (6, 3, 1))
    offset = [0., 0., 15.25]
    body = bem.write_stl(tmp_path / "gap.stl", np.vstack([v[t] - offset, v[t] + offset]))
    mics = tmp_path / "field.csv"
    mics.write_text("x,y,z\n40,0,40\n-11,-15,100\n", encoding="utf8")
    path = tmp_path / "table.h5"
    args = ["--stl", str(body), "--units", "mm", "--mics", str(mics),
            "--receivers", "field", "--backend", "numpy", "--frequencies", "897.5",
            "--azimuths", "0", "30", "--save_adjoint", "--out", str(path)]
    main(args + ["--dry_run"])
    summary = capsys.readouterr().out
    assert "near for close opposing panels" in summary
    assert "double precision matrix" in summary
    assert not path.exists()
    main(args)
    capsys.readouterr()
    main(["inspect", str(path)])
    summary = capsys.readouterr().out
    assert "Integration: near" in summary
    assert "Double precision matrix" in summary
    assert bem.load_table(path).attrs["matrix_precision"] == "double"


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
    rows = bem.inspect_microphones(model, model.with_name("mics.csv"), units="mm",
                                   target_edge=5, min_circle_segments=32)
    np.testing.assert_array_equal([r.position_m for r in rows], table.positions)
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
        before = path.read_bytes()
        labels = bem.simulate(body, mics, out=path, resume="check", **options)
        np.testing.assert_array_equal(labels, ["complete"] * (step + 2) + ["pending"] * (2 - step))
        assert path.read_bytes() == before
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


def test_pressure_check_on_thin_wall(tmp_path):
    v, t = box(.2, .2, .0005, 3)
    u, s = icosphere(.1, 1, center=(.27, 0., 0.))
    body = bem.write_stl(tmp_path / "assembly.stl", np.vstack([v[t], u[s]]))
    mics = v[t[[0, 1, 16]]].mean(axis=1)
    settings = dict(units="m", receivers="snap", recenter="none", backend="numpy",
                    freqs=3430 / (2 * np.pi), azimuths=0, elevations=[0, 90])
    direct = bem.simulate(body, mics, **settings)
    path = tmp_path / "checked.h5"
    checked = bem.simulate(body, mics, out=path, solver="iterative", check_pressure=True,
                           **settings)
    with h5py.File(path) as f:
        assert f.attrs["check_pressure"] and f["freq_done"][0]
        assert 0 <= f["solver_pressure_ratio"][0] <= 1
    np.testing.assert_allclose(checked.p, direct.p, atol=1e-5, rtol=1e-3)


def test_resume_after_pressure_mismatch(device, tmp_path, monkeypatch):
    from stl2bem import bem_core

    body, mics = device
    path = tmp_path / "checked.h5"
    options = dict(units="mm", freqs=[500, 1200], azimuths=[0, 90], backend="numpy",
                   solver="iterative", check_pressure=True)
    with monkeypatch.context() as patch:
        values = iter([0., 2., 2.])
        patch.setattr(bem_core, "_pressure_ratio", lambda *args: next(values))
        with pytest.raises(ValueError, match="pressure check"):
            bem.simulate(body, mics, out=path, **options)
    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["freq_done"][:], [1, 0])
    checked = bem.simulate(body, mics, out=path, resume=True, **options)
    np.testing.assert_allclose(checked.p, bem.simulate(body, mics, **options).p)


def test_resume_after_iteration_limit(tmp_path):
    vertices, triangles = icosphere(.1, 1)
    body = bem.write_stl(tmp_path / "sphere.stl", vertices[triangles])
    path = tmp_path / "sweep.h5"
    settings = dict(units="m", receivers="field", freqs=[1, 100, 400, 800, 2000],
                    azimuths=[10, 30], backend="numpy", solver="iterative", tol=1e-5)
    mics = [[.2, 0, 0]]
    reference = tmp_path / "fresh.h5"
    fresh = bem.simulate(body, mics, out=reference, maxiter=100, **settings)
    with h5py.File(reference) as f:
        limit = int(f["solver_iterations"][:].min())
    with pytest.raises(ValueError, match="did not converge"):
        bem.simulate(body, mics, out=path, maxiter=limit, **settings)
    with h5py.File(path) as f:
        done = f["freq_done"][:].astype(bool)
        assert done.any() and not done.all()
        elapsed = f["frequency_seconds"][:]
        pressure = f["p"][:]
    resumed = bem.simulate(body, mics, out=path, resume=True, maxiter=100, **settings)
    with h5py.File(path) as f:
        assert f["freq_done"][:].all()
        np.testing.assert_array_equal(f["frequency_seconds"][:][done], elapsed[done])
    np.testing.assert_array_equal(resumed.p[:, :, done], pressure[:, :, done])
    np.testing.assert_allclose(resumed.p, fresh.p, rtol=1e-5, atol=1e-6)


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


@pytest.mark.parametrize("limit", [dict(max_frequencies=1), dict(time_limit=120.)])
def test_limited_sweep_keeps_concurrent_output(device, tmp_path, monkeypatch, limit):
    from stl2bem import simulation

    body, mics = device
    output = tmp_path / "shared.h5"
    solve = simulation.solve_table

    def concurrent_write(*args, **kwargs):
        output.write_bytes(b"another calculation")
        solve(*args, **kwargs)

    monkeypatch.setattr(simulation, "solve_table", concurrent_write)
    with pytest.raises(FileExistsError):
        bem.simulate(body, mics, units="mm", freqs=500, azimuths=0, out=output, backend="numpy",
                     **limit)
    assert output.read_bytes() == b"another calculation"


def test_resume_preserves_cad_origin(tmp_path):
    v, t = box(.09375, .09375, .09375, 1, center=(.5, .5, .5))
    model = bem.write_stl(tmp_path / "box.stl", v[t])
    moved = bem.write_stl(tmp_path / "moved.stl", (v + [1., 0., 0.])[t])
    path = tmp_path / "table.h5"
    opts = dict(units="m", receivers="field", azimuths=[0, 30, 60], freqs=[0, 100, 200],
                backend="numpy", out=path)
    mic = np.array([[.75, .5, .5]])
    with pytest.raises(bem.FrequencyLimitReached):
        bem.simulate(model, mic, max_frequencies=1, **opts)
    with pytest.raises(ValueError, match="origin_shift"):
        bem.simulate(moved, mic + [1., 0., 0.], resume=True, **opts)
    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["freq_done"][:], [1, 1, 0])
    resumed = bem.simulate(model, mic, resume=True, **opts)
    np.testing.assert_allclose(resumed.positions + resumed.attrs["origin_shift"], mic)


@pytest.mark.parametrize("target", ["model", "microphones", "materials", "output"])
def test_overwrite_requires_distinct_files(device, tmp_path, target):
    body, mics = device
    out = tmp_path / "response.h5"
    free = tmp_path / "response_free_field.h5"
    materials = tmp_path / "coating.npz"
    np.savez(materials, freqs=[550.], impedance=[500.])
    out.write_bytes(b"previous result")
    inputs = {"model": body, "microphones": mics, "materials": materials, "output": out}
    free.hardlink_to(inputs[target])
    before = {p: p.read_bytes() for p in inputs.values()}
    args = ["--stl", str(body), "--units", "mm", "--mics", str(mics), "--backend", "numpy",
            "--frequencies", "550", "--azimuths", "0", "--free_field", "--overwrite",
            "--out", str(out)]
    if target == "materials":
        args += ["--materials", str(materials), "--rho", "1.2"]
    with pytest.raises(SystemExit, match="distinct"):
        main(args)
    for path, original in before.items():
        assert path.read_bytes() == original


@pytest.mark.parametrize("band", [False, True])
def test_frequency_workers_resume(device, tmp_path, band):
    path = tmp_path / "parallel.h5"
    opts = dict(units="mm", freqs=[0, 210, 700, 830, 2000, 5200, 6200, 7900],
                azimuths=np.arange(0, 360, 15), backend="numpy", dyn_quad=3,
                chief_band=band, integration="near", save_adjoint=True)
    serial = tmp_path / "serial.h5"
    reference = bem.simulate(*device, out=serial, **opts)
    with pytest.raises(bem.FrequencyLimitReached):
        bem.simulate(*device, out=path, max_frequencies=3, frequency_workers=2, **opts)
    with h5py.File(path, "r+") as data:
        np.testing.assert_array_equal(data["freq_done"][:], [1, 1, 1, 1, 0, 0, 0, 0])
        data["freq_done"][2] = 0
    result = bem.simulate(*device, out=path, frequency_workers=3, resume=True, **opts)
    np.testing.assert_array_equal(result.freqs, reference.freqs)
    np.testing.assert_allclose(result.p, reference.p, atol=1e-7, rtol=1e-6)
    with h5py.File(path) as h, h5py.File(serial) as r:
        np.testing.assert_allclose(h["adjoint/rows"][1:], r["adjoint/rows"][1:], atol=1e-12)
        assert np.all(h["frequency_seconds"][1:] > 0)
    again = bem.simulate(*device, out=path, resume=True, frequency_workers=5, **opts)
    np.testing.assert_array_equal(again.p, reference.p)


@pytest.mark.parametrize("options", [
    {"frequency_workers": True}, {"frequency_workers": 0}, {"frequency_workers": 2.5},
    {"precision": "single"}, {"time_limit": 20.}, {"source_distance": .15},
    {"solver": "iterative"}, {"impedance": 415 + 5j, "rho": 1.2},
])
def test_frequency_worker_options(device, tmp_path, options):
    path = tmp_path / "incompatible.h5"
    settings = dict(units="mm", freqs=[100, 500, 800], azimuths=[0., 90., 180.],
                    backend="numpy", frequency_workers=2)
    settings.update(options)
    with pytest.raises(ValueError, match="frequency_workers"):
        bem.simulate(*device, out=path, **settings)
    assert not path.exists()


@pytest.mark.parametrize("start, finish", [(1, 3), (2, 1)])
def test_forward_sweep_worker_count(device, tmp_path, start, finish):
    path = tmp_path / "forward.h5"
    opts = dict(units="mm", freqs=[0, 170, 500, 800, 1300, 2000], azimuths=10.,
                backend="numpy", integration="near", dyn_quad=7)
    reference = bem.simulate(*device, **opts)
    with pytest.raises(bem.FrequencyLimitReached):
        bem.simulate(*device, out=path, max_frequencies=2, frequency_workers=start, **opts)
    result = bem.simulate(*device, out=path, resume=True, frequency_workers=finish, **opts)
    assert not result.attrs["adjoint"]
    np.testing.assert_allclose(result.p, reference.p, atol=1e-7, rtol=1e-6)


def test_cli_frequency_workers(device, tmp_path, capsys):
    model, mics = device
    path = tmp_path / "band.h5"
    args = ["--stl", str(model), "--units", "mm", "--mics", str(mics), "--out", str(path),
            "--frequencies", "0", "200", "500", "1000", "1800", "--azimuths", "0", "45", "90",
            "--frequency_workers", "2"]
    for extra in (["--precision", "single"], ["--solver", "iterative"],
                  ["--time_limit", "1"], ["--backend", "cupy"]):
        with pytest.raises(SystemExit, match="frequency_workers"):
            main(args + extra)
    main(args + ["--dry_run"])
    assert "2 simultaneous factorizations" in capsys.readouterr().out
    main(args + ["--dry_run", "--max_frequencies", "1"])
    text = capsys.readouterr().out
    assert "simultaneous factorizations" not in text
    assert "too few solves" in text
    assert not path.exists()
    with pytest.raises(SystemExit, match="--resume"):
        main(args + ["--max_frequencies", "2"])
    capsys.readouterr()
    main(args + ["--dry_run", "--resume"])
    text = capsys.readouterr().out
    assert "simultaneous factorizations" not in text
    assert "remaining solves use up to 1 worker" in text
    main(args + ["--resume"])
    result = bem.load_table(path)
    reference = bem.simulate(model, mics, units="mm", freqs=result.freqs, azimuths=[0, 45, 90],
                             backend="numpy")
    assert result.attrs["precision"] == "double"
    np.testing.assert_allclose(result.p, reference.p, atol=1e-7, rtol=1e-6)


def test_cpu_band_options(device, tmp_path):
    model, mics = device
    path = tmp_path / "existing.h5"
    path.write_bytes(b"keep")
    args = ["--stl", str(model), "--units", "mm", "--mics", str(mics), "--out", str(path),
            "--frequencies", "100", "--azimuths", "0", "--cpu_band_threads", "1", "--overwrite"]
    for extra in (["--cpu_band_threads", "65"], ["--frequency_workers", "2"],
                  ["--precision", "single"], ["--dtype", "c64"], ["--backend", "cupy"],
                  ["--solver", "iterative"], ["--formulation", "burton-miller"],
                  ["--dyn_quad", "7"], ["--rigid_plane_z", "-1"], ["--source_distance", "2"],
                  ["--time_limit", "1"], ["--impedance", "400", "--rho", "1.2"]):
        with pytest.raises(SystemExit, match="cpu_band_threads"):
            main(args + extra)
        assert path.read_bytes() == b"keep"
    for threads in (False, -1, 1.5, 65):
        with pytest.raises(ValueError, match="cpu_band_threads"):
            bem.simulate(*device, units="mm", freqs=100, azimuths=0, cpu_band_threads=threads)
    with pytest.raises(ValueError, match="cpu_band_threads"):
        bem.simulate(*device, units="mm", freqs=100, azimuths=0, cpu_band_threads=1,
                     frequency_workers=2)


def test_missing_cpu_band_extension(device, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "stl2bem._native_band", None)
    model, mics = device
    path = tmp_path / "table.h5"
    opts = dict(units="mm", freqs=0, azimuths=0, out=path, backend="numpy")
    bem.simulate(*device, **opts)
    saved = path.read_bytes()
    with pytest.raises(RuntimeError, match="extension"):
        bem.simulate(*device, **opts, cpu_band_threads=1, resume=True)
    args = ["--stl", str(model), "--units", "mm", "--mics", str(mics), "--out", str(path),
            "--frequencies", "0", "--azimuths", "0", "--cpu_band_threads", "1"]
    for extra in (["--dry_run"], ["--overwrite"], ["--resume"]):
        with pytest.raises(SystemExit, match="extension"):
            main(args + extra)
        assert path.read_bytes() == saved


def test_cpu_band_resume(device, tmp_path, monkeypatch, capsys):
    native = pytest.importorskip("stl2bem._native_band")
    calls = []
    fill = native.fill

    def record(state, k, near, out, threads):
        calls.append((len(k), threads))
        return fill(state, k, near, out, threads)

    monkeypatch.setattr(native, "fill", record)
    model, mics = device
    path = tmp_path / "band.h5"
    freqs = [0, 200, 500, 1200, 2100, 5400, 7300]
    opts = dict(units="mm", freqs=freqs, azimuths=[0, 45, 90], dyn_quad=3,
                chief_band=True, integration="near", save_adjoint=True)
    ref = tmp_path / "reference.h5"
    reference = bem.simulate(*device, out=ref, backend="numpy", **opts)
    assert not calls
    args = ["--stl", str(model), "--units", "mm", "--mics", str(mics), "--out", str(path),
            "--frequencies", *map(str, freqs), "--azimuths", "0", "45", "90", "--dyn_quad", "3",
            "--chief_band", "--integration", "near", "--save_adjoint", "--cpu_band_threads", "1"]
    main(args + ["--dry_run", "--max_frequencies", "1"])
    assert "1 matrix slot" in capsys.readouterr().out
    assert not path.exists() and not calls
    with pytest.raises(bem.FrequencyLimitReached):
        bem.simulate(*device, out=path, cpu_band_threads=1, max_frequencies=2, **opts)
    assert calls == [(2, 1)]
    before = path.read_bytes()
    main(args + ["--dry_run", "--resume"])
    assert path.read_bytes() == before and calls == [(2, 1)]
    main(args + ["--resume"])
    assert calls == [(2, 1), (4, 1)]
    result = bem.load_table(path)
    assert result.attrs["precision"] == "double"
    np.testing.assert_allclose(result.p, reference.p, atol=1e-7, rtol=1e-6)
    with h5py.File(path) as h, h5py.File(ref) as r:
        np.testing.assert_allclose(h["adjoint/rows"][1:], r["adjoint/rows"][1:], atol=1e-12)
    again = bem.simulate(*device, out=path, resume=True, backend="numpy", **opts)
    np.testing.assert_array_equal(again.p, result.p)


def test_cpu_band_limits(tmp_path):
    native = pytest.importorskip("stl2bem._native_band")
    verts, tris = box(60, 40, .15, 1)
    model = bem.write_stl(tmp_path / "plate.stl", verts[tris])
    path = tmp_path / "plate.h5"
    path.write_bytes(b"keep")
    args = ["--stl", str(model), "--units", "mm", "--out", str(path), "--overwrite",
            "--n_receivers", "1", "--receivers", "snap", "--no_chief", "--azimuths", "0",
            "--frequencies", "0", "100", "24000", "--cpu_band_threads", "1"]
    n = len(tris)
    minimum = native.required(n, 1) + 16 * n * n
    for flags in ([], ["--dry_run"]):
        with pytest.raises(SystemExit, match="budget_mb"):
            main(args + flags + ["--budget_mb", str((minimum - 1) / 2**20)])
        with pytest.raises(SystemExit, match="precision limit"):
            main(args + flags)
        assert path.read_bytes() == b"keep"
    main(args + ["--dry_run", "--max_frequencies", "1", "--budget_mb", str(minimum / 2**20)])
    assert path.read_bytes() == b"keep"


def test_refine_near_point_sources(device, tmp_path, capsys):
    body, mics = device
    target = tmp_path / "local.h5"
    opts = dict(units="mm", freqs=[0, 500, 1000], azimuths=[0, 180], backend="numpy",
                source_distance=.041, source_edge_ratio=1., max_triangles=700)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = bem.simulate(body, mics, **opts)
    assert 12 < result.attrs["n_full_mesh"] <= 700
    assert result.attrs["source_edge_ratio"] == 1.
    cmd = ["--stl", str(body), "--units", "mm", "--mics", str(mics), "--backend", "numpy",
           "--frequencies", "0", "500", "1000", "--azimuths", "0", "180", "--precision", "double",
           "--source_distance", ".041", "--source_edge_ratio", "1", "--max_triangles", "700",
           "--out", str(target)]
    main(cmd + ["--dry_run"])
    assert f"12 to {result.attrs['n_full_mesh']} triangles" in capsys.readouterr().out
    assert not target.exists()
    main(cmd)
    stored = bem.load_table(target)
    np.testing.assert_array_equal(stored.sources, result.sources)
    np.testing.assert_allclose(stored.p, result.p, rtol=2e-6, atol=2e-6)
    opts["max_triangles"] = 20
    with pytest.raises(ValueError, match="max_triangles"):
        bem.simulate(body, mics, **opts)
    opts.pop("source_distance")
    with pytest.raises(ValueError, match="requires source_distance"):
        bem.simulate(body, mics, **opts)


def test_preview_of_refined_microphones(device):
    body, mics = device
    opts = dict(units="mm", receivers="snap", azimuths=[0., 180.],
                source_edge_ratio=1., source_distance=.041, max_triangles=700)
    rows = bem.inspect_microphones(body, mics, **opts)
    table = bem.simulate(body, mics, freqs=[500, 1000], backend="numpy", **opts)
    np.testing.assert_array_equal([r.position_m for r in rows], table.positions)
    opts.pop("azimuths")
    with pytest.raises(ValueError, match="provide azimuths"):
        bem.inspect_microphones(body, mics, **opts)
    with pytest.raises(ValueError, match="strictly above"):
        bem.inspect_microphones(body, mics, units="mm", rigid_plane_z=0.)


def test_point_source_and_field_microphone_preview(device):
    body, _ = device
    mic = [[-37., 0., 10.]]
    opts = dict(units="mm", receivers="field", azimuths=0, source_distance=.25)
    with pytest.warns(RuntimeWarning, match="Field microphone 1 is 1 mm"):
        bem.inspect_microphones(body, mic, **opts)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        opts.update(source_edge_ratio=1., max_triangles=1200)
        preview = bem.inspect_microphones(body, mic, **opts)
        table = bem.simulate(body, mic, freqs=[100, 500], **opts, backend="numpy")
    assert table.attrs["n_full_mesh"] > 12
    np.testing.assert_array_equal(table.positions[0], preview[0].position_m)
    with pytest.raises(ValueError, match="coincide"):
        bem.inspect_microphones(body, [[250., 0., 10.]], **opts)
    with pytest.raises(ValueError, match="inside the body"):
        bem.inspect_microphones(body, mic, units="mm", receivers="field",
                                azimuths=0, source_distance=.003)


def test_coincident_microphones_after_stl_rounding(tmp_path, capsys):
    center = 1.e4
    v, t = box(.125, .125, .125, 2, center=(center,) * 3)
    path = bem.write_stl(tmp_path / "offset.stl", v[t])
    mics = np.full((2, 3), center + .0625)
    mics[1, 1] -= .0002
    with pytest.warns(UserWarning, match="same evaluation point") as notices:
        rows = bem.inspect_microphones(path, mics, units="m")
    assert len(notices) == 1
    assert not np.array_equal(rows[0].projected, rows[1].projected)
    np.testing.assert_array_equal(rows[0].position_m, rows[1].position_m)
    coords = tmp_path / "mics.csv"
    np.savetxt(coords, mics[[0, 0]], delimiter=",")
    main(["--stl", str(path), "--units", "m", "--mics", str(coords), "--frequencies", "200",
          "--azimuths", "0", "--backend", "numpy", "--dry_run"])
    assert "identical stored coordinates" in capsys.readouterr().out
