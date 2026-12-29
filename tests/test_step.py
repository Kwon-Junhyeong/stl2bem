"""STEP coordinates, solid separation and Gmsh session ownership."""
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from stl2bem.step import mesh_from_step


gmsh = pytest.importorskip("gmsh")
HOUSING = Path(__file__).resolve().parents[1] / "examples" / "array" / "housing.step"


@contextmanager
def _assembly(path):
    gmsh.initialize([], readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("assembly")
        yield gmsh.model.occ
        gmsh.model.occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def test_separate_solids(tmp_path):
    path = tmp_path / "pair.step"
    with _assembly(path) as cad:
        cad.addBox(0, 0, 0, 10, 10, 10)
        cad.addBox(10.02, 0, 0, 5, 5, 5)
    mesh = mesh_from_step(path, target_edge=3, exterior_only=True)
    assert mesh.info["n_solids"] == 2
    assert mesh.info["removed_shells"] == 0
    assert mesh.info["volume_m3"] == pytest.approx((10**3 + 5**3) * 1e-9)
    x = mesh.verts[:, 0] * 1000
    assert x[x > 10.01].min() - x[x < 10.01].max() == pytest.approx(0.02)


@pytest.mark.parametrize("corner", [(10, 0, 0), (10, 10, 0), (10, 10, 10), (9, 0, 0), (2, 2, 2)])
def test_nonseparate_solids_fail_before_meshing(tmp_path, monkeypatch, corner):
    path = tmp_path / "contact.step"
    with _assembly(path) as cad:
        cad.addBox(0, 0, 0, 10, 10, 10)
        cad.addBox(*corner, 5, 5, 5)
    monkeypatch.setattr(gmsh.model.mesh, "generate", lambda dim: pytest.fail("mesh generated"))
    with pytest.raises(ValueError, match="touch or overlap"):
        mesh_from_step(path, target_edge=3)


def test_partial_face_contact_and_free_gap(tmp_path):
    path = tmp_path / "parts.step"
    with _assembly(path) as cad:
        cad.addBox(0, 0, 0, 10, 10, 10)
        cad.addBox(10, 2, 1, 3, 4, 5)
        cad.addBox(13.02, 2, 1, 2, 4, 5)
    original = path.read_bytes()
    m = mesh_from_step(path, target_edge=2, fuse_touching=True)
    assert path.read_bytes() == original
    assert m.info["n_solids"] == 3 and m.info["n_solids_after_fusion"] == 2
    assert m.info["volume_m3"] == pytest.approx(1100e-9)
    assert m.info["area_m2"] == pytest.approx((600 + 94 + 76 - 40) * 1e-6)
    x = m.verts[:, 0] * 1000
    assert x[x > 13.01].min() - x[x < 13.01].max() == pytest.approx(0.02)
    with pytest.raises(ValueError, match="touch or overlap"):
        mesh_from_step(path, target_edge=2)


@pytest.mark.parametrize("corner", [(10, 10, 0), (10, 10, 10), (9, 0, 0), (2, 2, 2), (0, 0, 0)])
def test_fusion_rejects_overlaps_and_lower_dimensional_contacts(tmp_path, corner):
    path = tmp_path / "contact.step"
    with _assembly(path) as cad:
        cad.addBox(0, 0, 0, 10, 10, 10)
        length = 10 if corner == (0, 0, 0) else 5
        cad.addBox(*corner, length, length, length)
    with pytest.raises(ValueError, match="overlap|share a face|contact"):
        mesh_from_step(path, target_edge=2, fuse_touching=True)


def test_rotated_joints_and_separate_parts(tmp_path):
    path = tmp_path / "parts.step"
    with _assembly(path) as cad:
        parts = []
        for y in (0, 10.02):
            parts.append((3, cad.addBox(0, y, 0, 10, 10, 6)))
            parts.append((3, cad.addBox(10, y + 2, 1, 4, 4, 2)))
        parts.append((3, cad.addBox(18, 2, 1, 10, 4, 2)))
        cad.rotate(parts, 0, 0, 0, 1, 2, 3, np.pi / 4)
    mesh = mesh_from_step(path, target_edge=2.7, fuse_touching=True)
    assert mesh.info["n_solids_after_fusion"] == 3
    assert mesh.info["volume_m3"] == pytest.approx(1344e-9)
    assert mesh.info["area_m2"] == pytest.approx(1112e-6)


@pytest.mark.parametrize("gap", [0., 0.02])
def test_point_contact_away_from_join(tmp_path, gap):
    path = tmp_path / "lid.step"
    with _assembly(path) as cad:
        cad.addBox(-5, -5, 0, 30, 10, 3)
        lid = cad.addBox(-5, -5, 9, 30, 10, 2)
        foot = cad.addBox(-4, -4, 3, 5, 8, 7)
        pin = cad.addCone(14, 0, 3 + gap, 0, 0, 7, 0, 3)
        cad.fuse([(3, lid)], [(3, foot), (3, pin)])
    if gap:
        mesh = mesh_from_step(path, target_edge=2, fuse_touching=True)
        assert mesh.info["n_solids_after_fusion"] == 1
    else:
        with pytest.raises(ValueError, match="Non-manifold vertex|touch|closed"):
            mesh_from_step(path, target_edge=2, fuse_touching=True)


def test_joined_lid_and_cavity(tmp_path):
    path = tmp_path / "lid.step"
    with _assembly(path) as cad:
        block = cad.addBox(0, 0, 0, 10, 10, 10)
        hole = cad.addBox(2, 2, 2, 6, 6, 10)
        cad.cut([(3, block)], [(3, hole)])
        cad.addBox(0, 0, 10, 10, 10, 1)
    m = mesh_from_step(path, target_edge=1, fuse_touching=True)
    assert m.info["volume_m3"] == pytest.approx((1100 - 288) * 1e-9)
    assert m.info["nested_shells"] == 1
    outer = mesh_from_step(path, target_edge=1, fuse_touching=True, exterior_only=True)
    assert outer.info["removed_shells"] == 1
    assert outer.info["volume_m3"] == pytest.approx(1100e-9)


@pytest.mark.parametrize("mode", ["surface", "snap"])
def test_microphone_on_a_sealed_wall(tmp_path, mode):
    import stl2bem as bem

    path = tmp_path / "sealed.step"
    with _assembly(path) as cad:
        base = cad.addBox(0, 0, 0, 20, 14, 10)
        hole = cad.addBox(2, 3, 3, 16, 8, 8)
        cad.cut([(3, base)], [(3, hole)])
        cad.addBox(0, 0, 10, 20, 14, 2)
    settings = dict(target_edge=6, units="mm", fuse_touching=True, receivers=mode)
    mics = [[8.1, 7.2, 12.], [8.1, 7.2, 3.]]
    assert len(bem.inspect_microphones(path, mics[:1], **settings)) == 1
    with pytest.raises(ValueError, match="microphone 2 .*sealed cavity"):
        bem.inspect_microphones(path, mics, **settings)
    with pytest.raises(ValueError, match="microphone 2 .*sealed cavity"):
        bem.simulate(path, mics, freqs=[250, 500], azimuths=[0, 90], **settings)
    with pytest.warns(UserWarning, match="removal of enclosed surfaces"):
        _, inside = bem.inspect_microphones(path, mics, exterior_only=True, **settings)
    assert inside.distance_m >= 0.003 - 1e-12


def test_fusion_requires_a_boolean():
    with pytest.raises(ValueError, match="fuse_touching"):
        mesh_from_step(HOUSING, target_edge=3, fuse_touching="False")


def test_solid_in_sealed_air_pocket(tmp_path):
    path = tmp_path / "pocket.step"
    with _assembly(path) as cad:
        box = cad.addBox(0, 0, 0, 20, 20, 20)
        cavity = cad.addBox(2, 2, 2, 16, 16, 16)
        cad.cut([(3, box)], [(3, cavity)])
        cad.addBox(6, 6, 6, 8, 8, 8)
    mesh = mesh_from_step(path, target_edge=3)
    assert mesh.info["volume_m3"] == pytest.approx((20**3 - 16**3 + 8**3) * 1e-9)
    outer = mesh_from_step(path, target_edge=3, exterior_only=True)
    assert outer.info["removed_shells"] == 2
    assert outer.info["volume_m3"] == pytest.approx(20**3 * 1e-9)


def test_triangles_cross_a_curved_gap(tmp_path):
    path = tmp_path / "shaft.step"
    with _assembly(path) as cad:
        sleeve = cad.addCylinder(0, 0, 0, 0, 0, 10, 7)
        hole = cad.addCylinder(0, 0, -1, 0, 0, 12, 5)
        cad.cut([(3, sleeve)], [(3, hole)])
        cad.addCylinder(0, 0, -1, 0, 0, 12, 4.98)
    with pytest.raises(ValueError, match="Reduce target_edge"):
        mesh_from_step(path, target_edge=5)


def test_joined_parts_in_tables_and_stl_export(tmp_path):
    import stl2bem as bem
    from stl2bem.prep import main as prepare
    from stl2bem.run import main

    path = tmp_path / "device.step"
    with _assembly(path) as cad:
        cad.addBox(0, 0, 0, 20, 10, 5)
        cad.addBox(5, 0, 5, 10, 10, 5)
    mics = tmp_path / "mics.csv"
    mics.write_text("x,y,z\n10,5,10\n", encoding="utf-8")
    settings = dict(units="mm", target_edge=5, fuse_touching=True)
    assert len(bem.inspect_microphones(path, mics, **settings)) == 1
    model = bem.simulate(path, mics, freqs=[0, 500, 1000], azimuths=[0, 90], backend="numpy",
                         **settings)
    out = tmp_path / "pressure.h5"
    main(["--step", str(path), "--fuse_touching", "--units", "mm", "--target_edge", "5",
          "--mics", str(mics), "--backend", "numpy", "--precision", "double",
          "--frequencies", "0", "500", "1000", "--azimuths", "0", "90", "--out", str(out)])
    table = bem.load_table(out)
    assert table.attrs["n_solids"] == 2 and table.attrs["n_solids_after_fusion"] == 1
    np.testing.assert_allclose(table.p, model.p, rtol=2.e-6, atol=2.e-6)
    stl = tmp_path / "device.stl"
    prepare([str(path), "--fuse_touching", "--units", "mm", "--target_edge", "5",
             "--out", str(stl)])
    final = bem.build_mesh(stl, units="mm", verbose=False)
    assert final.info["volume_m3"] == pytest.approx(1500e-9)
    with pytest.raises(ValueError, match="only to STEP"):
        bem.inspect_microphones(stl, mics, units="mm", fuse_touching=True)


@pytest.mark.parametrize("gap", [0.02, 0.25])
def test_curved_gap_in_a_single_fused_solid(tmp_path, gap):
    path = tmp_path / "shaft_and_base.step"
    with _assembly(path) as cad:
        sleeve = cad.addCylinder(0, 0, 0, 0, 0, 10, 7)
        bore = cad.addCylinder(0, 0, -1, 0, 0, 12, 5)
        cad.cut([(3, sleeve)], [(3, bore)])
        cad.addCylinder(0, 0, 0, 0, 0, 10, 5 - gap)
        cad.addBox(-8, -8, -2, 16, 16, 2)
    if gap < 0.1:
        with pytest.raises(ValueError, match="Reduce target_edge"):
            mesh_from_step(path, target_edge=5, fuse_touching=True)
    else:
        mesh = mesh_from_step(path, target_edge=5, fuse_touching=True)
        assert mesh.info["n_solids_after_fusion"] == 1


def test_step_coordinates():
    mesh = mesh_from_step(HOUSING, target_edge=0.005, units="m")
    np.testing.assert_allclose(mesh.verts.min(0), [-0.036, -0.022, 0], atol=1e-12)
    np.testing.assert_allclose(mesh.verts.max(0), [0.036, 0.022, 0.020], atol=1e-12)
    assert mesh.info["open_edges"] == 0
    assert mesh.info["winding_consistent"]
    assert mesh.info["target_edge_m"] == 0.005
    assert mesh.info["stl_path"] == HOUSING.name
    centred = mesh_from_step(HOUSING, target_edge=5, recenter="bbox", exterior_only=True)
    np.testing.assert_allclose(centred.info["origin_shift"], [0, 0, 0.01], atol=1e-12)
    assert centred.info["scale_to_m"] == 0.001
    assert centred.info["units"] == "mm"
    assert centred.info["target_edge_m"] == mesh.info["target_edge_m"]


def test_step_triangle_limit():
    with pytest.raises(ValueError, match="max_triangles"):
        mesh_from_step(HOUSING, target_edge=5, max_triangles=100)
    assert not gmsh.isInitialized()


def test_closed_circles_keep_finer_sizing():
    default = mesh_from_step(HOUSING, target_edge=5)
    same = mesh_from_step(HOUSING, target_edge=5, min_circle_segments=3)
    np.testing.assert_array_equal(default.tris, same.tris)
    np.testing.assert_array_equal(default.verts, same.verts)
    mesh = mesh_from_step(HOUSING, target_edge=5, min_circle_segments=32)
    assert mesh.info["n_circles"] == 2
    assert mesh.info["min_circle_segments"] == 32
    x, y, z = 1000 * mesh.verts.T
    rim = np.isclose(np.hypot(x - 12, y), 5)
    for height in (16, 20):
        assert np.count_nonzero(rim & np.isclose(z, height)) >= 32


@pytest.mark.parametrize("segments", [2, 8.5])
def test_invalid_circle_segments(segments):
    with pytest.raises(ValueError, match="min_circle_segments"):
        mesh_from_step(HOUSING, target_edge=5, min_circle_segments=segments)


def test_step_preserves_active_model():
    gmsh.initialize([], readConfigFiles=False, interruptible=False)
    try:
        gmsh.model.add("assembly")
        with pytest.raises(RuntimeError, match="active Gmsh session"):
            mesh_from_step(HOUSING, target_edge=5)
        assert gmsh.model.getCurrent() == "assembly"
    finally:
        gmsh.finalize()


def test_fixed_origin_during_refinement(tmp_path):
    from stl2bem import refine_frequencies

    path = tmp_path / "offset.step"
    with _assembly(path) as cad:
        cad.addSphere(20, 30, 40, 10)
    r, = refine_frequencies(path, [[20., 30., 60.]], units="mm", receivers="field",
                            freqs=0, azimuths=0, edge_lengths=[10, 7, 5, 4, 3, 2],
                            limits=(1., .1, 1.), max_triangles=1300, backend="numpy")
    assert r.status == "stable"
    m = mesh_from_step(path, target_edge=10, recenter="bbox")
    np.testing.assert_allclose(r.table.attrs["origin_shift"], m.info["origin_shift"])
