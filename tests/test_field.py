"""Location of field points relative to the mesh."""
from pathlib import Path

import numpy as np
import pytest

from stl2bem import build_mesh, mesh_from_arrays, points_inside, solve_table
from stl2bem import _field, viz
from stl2bem.shapes import box, icosphere


@pytest.fixture
def cube():
    return mesh_from_arrays(*box(0.2, 0.2, 0.2, 1))


@pytest.mark.parametrize("source", [False, True])
@pytest.mark.parametrize("point,reason", [
    ([0, 0, .01], "inside the body"),
    ([0.1, 0.02, -0.03], "lies on the mesh"),
    ([0.1, 0.1, 0], "lies on the mesh"),
    ([0.1, 0.1, 0.1], "lies on the mesh"),
])
def test_field_point_rejected_before_writing(cube, point, reason, source, tmp_path):
    m = cube
    path = tmp_path / "field.h5"
    name = "point source" if source else "receiver"
    points = [[.2, 0, 0], point]
    data = dict(sources=points, receivers=[[.3, 0, 0]]) if source else dict(receivers=points)
    label = 2 if source else 1
    with pytest.raises(ValueError, match=f"{name} {label} .*{reason}"):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.], [[1, 0, 0]],
                    path, backend="numpy", use_chief=False, verbose=False, **data)
    assert not path.exists()


@pytest.mark.parametrize("axis", [[1, 0, 0], [1, 1, 0], [1, 1, 1]])
def test_source_clearance_at_faces_edges_and_vertices(cube, axis, tmp_path):
    m = cube
    u = np.asarray(axis)
    source = .1 * u + .001 * u / np.linalg.norm(u)
    message = r"Point source 2 is 1 mm from a triangle with a 282.8 mm edge"
    with pytest.warns(RuntimeWarning, match=message) as notices:
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [0., 300.], None,
                    tmp_path / "sources.h5", sources=[[1., 0, 0], source],
                    receivers=[[.4, .3, .2]], backend="numpy", use_chief=False, verbose=False)
    assert len(notices) == 1


def test_sealed_cavity(cube):
    verts = np.vstack((cube.verts, 0.8 * cube.verts))
    tris = np.vstack((cube.tris, cube.tris[:, ::-1] + len(cube.verts)))
    points = [[0, 0, 0], [0, 0, .09], [0, 0, .11]]
    near, inside = _field.field_masks(points, verts, tris, use_gpu=False)
    assert not near.any()
    np.testing.assert_array_equal(inside, [True, True, False])


@pytest.mark.parametrize("scale,offset", [(1., 0.), (1., 1e6), (1e-9, 0.)])
def test_points_on_either_side_of_a_face(scale, offset):
    m = mesh_from_arrays(*icosphere(0.1, 1))
    verts = scale * m.verts + offset
    centers = scale * m.centroids + offset
    step = scale * 1e-9 * m.normals
    points = np.vstack((centers, centers + step, centers - step))
    near, inside = _field.field_masks(points, verts, m.tris, use_gpu=False)
    np.testing.assert_array_equal(near, np.repeat([True, False, False], len(m.tris)))
    np.testing.assert_array_equal(inside, np.repeat([False, False, True], len(m.tris)))


def test_ray_origin_close_to_boundary(cube):
    step = 0.5e-9 * cube.normals
    origins = np.vstack((cube.centroids + step, cube.centroids - step))
    inside = points_inside(origins, cube.verts, cube.tris, use_gpu=False)
    np.testing.assert_array_equal(inside, np.repeat([False, True], len(cube.tris)))


def test_narrow_faces():
    path = Path(__file__).resolve().parents[1] / "examples" / "devices" / "head.stl"
    if not path.is_file():
        pytest.skip("examples/devices/head.stl not found")
    m = build_mesh(path, units="mm", recenter="none", verbose=False)
    tri = m.verts[m.tris]
    points = np.vstack((m.centroids, m.verts, (tri[:, 0] + tri[:, 1]) / 2))
    near, inside = _field.field_masks(points, m.verts, m.tris, use_gpu=False)
    assert near.all() and not inside.any()


def test_surface_clearance_at_edges(cube, monkeypatch):
    monkeypatch.setattr(_field, "_PAIR_LIMIT", 5)
    grid, _ = viz.plane_grid((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), (.12, .12), (21, 21))
    near, inside = _field.field_masks(grid, cube.verts, cube.tris, use_gpu=False,
                                      min_clearance=.01)
    d = np.abs(grid) - .1
    exterior_distance = np.linalg.norm(np.maximum(d, 0.), axis=1)
    np.testing.assert_array_equal(near | inside, exterior_distance < .01)


def test_field_pressure_masks(cube):
    points = [[.2, 0, 0], [.1, .05, 0], [0, 0, 0], [.1001, .1, .1], [.1 + 1e-9, 0, 0]]
    options = dict(chief=np.empty((0, 3)), backend="numpy", precision="double")
    pressure = viz.field_on_points(cube, 500., [1, 0, 0], points, **options)
    np.testing.assert_array_equal(np.isnan(pressure), [False, True, True, False, False])
    clear = viz.field_on_points(cube, 500., [1, 0, 0], points, min_clearance=.001, **options)
    np.testing.assert_array_equal(np.isnan(clear), [False, True, True, True, True])
    np.testing.assert_allclose(clear[0], pressure[0])


@pytest.mark.parametrize("points", [[], np.empty((0, 3)), [[.1, 0, 0], [0, 0, 0]]])
def test_no_exterior_points(cube, points, monkeypatch):
    monkeypatch.setattr(viz, "solve_table", pytest.fail)
    monkeypatch.setattr(viz, "chief_points", pytest.fail)
    p = viz.field_on_points(cube, 500., [1, 0, 0], points, backend="numpy")
    assert p.shape == (len(points),) and np.isnan(p.real).all() and np.isnan(p.imag).all()


@pytest.mark.parametrize("distance", [-.001, np.nan, np.inf])
def test_invalid_clearance(cube, distance):
    with pytest.raises(ValueError, match="min_clearance"):
        viz.field_on_points(cube, 500., [1, 0, 0], [[0, 0, 0]], min_clearance=distance)
