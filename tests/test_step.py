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
