"""Cross sections, exterior triangles and microphone positions on prismatic housings."""

from pathlib import Path

import numpy as np
import pytest

from stl2bem import build_mesh, mesh_from_arrays, write_stl
from stl2bem._prism import sections
from stl2bem.prep import refine_mesh


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "array"


def _solid():
    solid = np.ones((10, 8, 5), dtype=int)
    solid[1:9, 1:7, 1:4] = 0
    solid[5:7, 3:6, 4] = 0
    return solid


def _surface(solid):
    """Triangulate exposed cell faces with a grid spacing of (2, 3, 1) mm."""
    triangles = []
    for axis in range(3):
        diff = np.diff(solid, axis=axis, prepend=0, append=0)
        p = np.argwhere(diff)
        u, v = np.eye(3, dtype=int)[[(axis + 1) % 3, (axis + 2) % 3]]
        quads = np.stack((p, p + u, p + u + v, p + v), axis=1)
        flip = diff[tuple(p.T)] > 0
        quads[flip] = quads[flip, ::-1]
        triangles.extend([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    xyz = np.vstack(triangles).reshape(-1, 3)
    verts, index = np.unique(xyz, axis=0, return_inverse=True)
    return (verts - [5, 4, 2.5]) * [.002, .003, .001], index.reshape(-1, 3)


def test_translated_port(tmp_path):
    from stl2bem import simulate_vented

    verts, tris = _surface(_solid())
    vertices = verts * 1000
    # The 6 mm and 18 mm port edges span one and three intervals, respectively.
    vertices[:, 0] *= 1.5
    vertices[:, 1] *= 2.
    vertices[:, 2] = np.interp(vertices[:, 2], [-2.5, -1.5, 1.5, 2.5], [0., 2., 40., 43.])

    def response(offset):
        path = write_stl(tmp_path / "housing.stl", vertices[tris] + offset)
        return simulate_vented(path, np.array([[-9., 0., 43.]]) + offset, units="mm",
                               freqs=[0., 762., 7000.], azimuths=[5., 137.], max_edge=22.,
                               section_edge=6., port_layers=2)

    a = response(np.zeros(3))
    b = response(np.array([128., -128., 128.]))
    assert a.attrs["aperture_panels"] == b.attrs["aperture_panels"] == 24
    np.testing.assert_allclose(a.positions, b.positions, atol=1e-15)
    np.testing.assert_allclose(a.p, b.p, rtol=2e-6, atol=2e-6)


def _area(xy):
    x, y = xy.T
    return (x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2


@pytest.mark.parametrize("depth,length", [(32., 32.), (32., 64.), (64., 32.)])
def test_coincident_axial_resonances(tmp_path, depth, length):
    from stl2bem import simulate_vented

    verts, tris = _surface(_solid())
    mm = 1000 * verts
    roof = 4. + depth + length
    mm[:, 2] = np.interp(mm[:, 2], [-2.5, -1.5, 1.5, 2.5], [0., 4., 4. + depth, roof])
    path = write_stl(tmp_path / "column.stl", mm[tris])
    # Each air column spans one or two half wavelengths of 32 mm.
    f = 343. / (2 * .032)
    table = simulate_vented(path, [[-6., 0., roof]], units="mm", azimuths=[0., 90.],
                            freqs=[f - 1, f - .001, f, f + .001, f + 1], max_edge=18.,
                            section_edge=4., port_layers=3)
    p = table.p
    np.testing.assert_allclose(p[..., 2], (p[..., 1] + p[..., 3]) / 2, atol=2e-6, rtol=1e-6)
    np.testing.assert_allclose(p[..., 2], (p[..., 0] + p[..., 4]) / 2, atol=2e-5, rtol=1e-5)


def test_housing_sections():
    mesh = build_mesh(EXAMPLE / "housing.stl", units="mm", verbose=False)
    points = np.loadtxt(EXAMPLE / "mics.csv", delimiter=",") * .001 - mesh.info["origin_shift"]
    levels, cavity, port, exterior = sections(mesh, points)
    np.testing.assert_allclose(levels, [-.010, -.006, .006, .010])
    assert (len(cavity), len(port)) == (28, 24)
    floor = (mesh.normals[:, 2] == 1) & ~exterior
    assert _area(cavity) == pytest.approx(mesh.areas[floor].sum())
    np.testing.assert_allclose(np.linalg.norm(port - [.012, 0], axis=1), .005, atol=2e-9)
    flux = mesh.areas[exterior] @ mesh.normals[exterior]
    np.testing.assert_allclose(flux, [0, 0, -_area(port)], atol=1e-16)
    fine = refine_mesh(mesh, max_edge=.007)
    _, _, _, selected = sections(fine, points)
    np.testing.assert_array_equal(selected, exterior[fine.source_triangle_indices])


def test_rectangular_port(tmp_path):
    verts, tris = _surface(_solid())
    path = write_stl(tmp_path / "rectangular.stl", 1000 * verts[tris[::-1]] + [28, 32, 8])
    mesh = build_mesh(path, units="mm", verbose=False)
    levels, cavity, port, exterior = sections(mesh, [[-.003, 0, .0025]])
    np.testing.assert_allclose(levels, [-.0025, -.0015, .0015, .0025])
    assert _area(cavity) == pytest.approx(.016 * .018)
    assert len(port) == 4 and _area(port) == pytest.approx(.004 * .009)
    np.testing.assert_allclose(port.min(0), [0, -.003], atol=1e-16)
    np.testing.assert_allclose(port.max(0), [.004, .006])
    expected = np.any(np.isclose(abs(mesh.centroids), [.010, .012, .0025]), axis=1)
    np.testing.assert_array_equal(exterior, expected)


def test_oblique_rims(tmp_path):
    def corners(radius, z):
        x = np.array([-radius, radius, radius, -radius])
        return np.column_stack((x + 21.3, np.roll(x, 1) + .3 * x + 18.1, np.full(4, z)))

    rings = [corners(r, z) for r, z in [(10, 0), (10, 6), (2, 6), (2, 5), (7, 5), (7, 1)]]
    faces = [rings[0][[2, 1, 0]], rings[0][[3, 2, 0]]]
    for a, b in zip(rings, rings[1:]):
        for j in range(4):
            faces.extend([[a[j-1], a[j], b[j]], [a[j-1], b[j], b[j-1]]])
    faces.extend([rings[-1][[0, 1, 2]], rings[-1][[0, 2, 3]]])
    path = write_stl(tmp_path / "skew.stl", np.array(faces))
    mesh = build_mesh(path, units="mm", verbose=False)
    for point in ([29.3, 30.5, 6], [22.3, 16.4, 6]):
        position = np.array(point) * .001 - mesh.info["origin_shift"]
        with pytest.raises(ValueError, match="top face"):
            sections(mesh, [position])


def test_binary_stl_microphone_rounding(tmp_path):
    verts, tris = _surface(_solid())
    path = write_stl(tmp_path / "offset.stl", 1000 * verts[tris] + [28.1, 32.1, 8.1])
    mesh = build_mesh(path, units="mm", verbose=False)
    points = np.array([[25.1, 32.1, 10.6], [28.1, 32.1, 10.6], [25.1, 32.1, 10.60001]])
    points = points * .001 - mesh.info["origin_shift"]
    sections(mesh, points[:1])
    for p in points[1:]:
        with pytest.raises(ValueError, match="receiver 0.*top face"):
            sections(mesh, [p])


@pytest.mark.parametrize("cells, value, reason", [
    (np.s_[2:4, 2:4, 4], 0, "one port"),
    (np.s_[:, :, 4], 1, "sealed cavities"),
    (np.s_[3, 3, 2], 1, "separate parts"),
    (np.s_[3, 3, 1:4], 1, "one cavity"),
    (np.s_[3, 3, 1], 1, "four horizontal"),
    (np.s_[5, 3, 4], 1, "convex"),
    (np.s_[1, 1, 1:4], 1, "convex"),
    (np.s_[7:9, 3:6, 4], 0, "one port"),
])
def test_unsupported_housings(cells, value, reason):
    solid = _solid()
    solid[cells] = value
    mesh = mesh_from_arrays(*_surface(solid))
    assert not mesh.info["open_edges"] and mesh.info["winding_consistent"]
    with pytest.raises(ValueError, match=reason):
        sections(mesh, [[-.003, 0, .0025]])


@pytest.mark.parametrize("defect", ["taper", "notch"])
def test_irregular_wall_between_flat_faces(defect):
    verts, tris = _surface(_solid())
    if defect == "taper":
        verts[verts[:, 2] == .0005, 0] *= .99
    else:
        verts[(verts[:, 0] == -.010) & (verts[:, 1] == 0), 0] += .0001
    with pytest.raises(ValueError, match="vertical|convex"):
        sections(mesh_from_arrays(verts, tris), [[-.003, 0, .0025]])


@pytest.mark.parametrize("point", [
    [.002, .001, .0025], [0, 0, .0025], [.004, .006, .0025], [.010, 0, .0025],
    [.011, 0, .0025], [-.003, 0, .0015], [-.003, 0, .002501],
])
def test_top_face_microphones(point):
    mesh = mesh_from_arrays(*_surface(_solid()))
    with pytest.raises(ValueError, match="receiver 1.*top face"):
        sections(mesh, [[-.003, 0, .0025], point])
