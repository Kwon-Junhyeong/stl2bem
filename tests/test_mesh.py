"""STL input, mesh topology and material indices."""
import numpy as np
import pytest

from stl2bem import mesh_from_arrays
from stl2bem.shapes import box, cylinder, icosphere


@pytest.mark.parametrize("shape", ["sphere", "box", "cylinder"])
@pytest.mark.parametrize("exterior_only", [False, True])
def test_closed_shapes(shape, exterior_only):
    v, t = {"sphere": lambda: icosphere(0.1, 2), "box": lambda: box(0.2, 0.1, 0.05, 6),
            "cylinder": lambda: cylinder(0.05, 0.1, 0.02)}[shape]()
    m = mesh_from_arrays(v, t, exterior_only=exterior_only)
    assert m.info["open_edges"] == 0
    assert m.info["winding_consistent"]
    assert m.info["volume_m3"] > 0


def test_point_contact_between_closed_shells():
    v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    t = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    isolated = mesh_from_arrays(np.vstack((v, -v - 1)), np.vstack((t, t + 4)))
    assert isolated.info["shell_count"] == 2
    with pytest.raises(ValueError, match="Non-manifold vertex at .*0, 0, 0"):
        mesh_from_arrays(np.vstack((v, -v[1:])), np.vstack((t, np.where(t, t + 3, 0))))


def test_stl_round_trip_in_mm(tmp_path):
    """A mesh written as a binary STL in mm reads back in meters with the same closed, outward
    surface.
    """
    from stl2bem import build_mesh, write_stl
    v, t = cylinder(0.04, 0.1, 0.01)
    ref = mesh_from_arrays(v, t)
    fn = tmp_path / "c.stl"
    write_stl(fn, 1000 * v[t])
    m = build_mesh(fn, units="mm", recenter="none", verbose=False)
    assert len(m.tris) == len(t)
    assert m.info["open_edges"] == 0 and m.info["winding_consistent"]
    assert np.isclose(m.info["volume_m3"], ref.info["volume_m3"], rtol=1e-6)
    assert np.allclose(np.sort(m.centroids, axis=0), np.sort(ref.centroids, axis=0), atol=1e-7)


def test_frequency_limit_uses_the_longest_edge(capsys):
    from stl2bem.stl_io import print_report, valid_up_to_hz
    m = mesh_from_arrays(*box(0.2, 0.2, 0.2, (20, 20, 2)))  # 1 cm squares, sides 1 cm x 10 cm
    assert np.isclose(m.info["edge_max_m"], np.hypot(0.01, 0.1))
    assert np.isclose(valid_up_to_hz(m), 343.0 / (6 * m.info["edge_max_m"]))
    assert valid_up_to_hz(m, stat="mean") > 4 * valid_up_to_hz(m)
    # the mean passes, the long sides do not
    f_max = 0.5 * (valid_up_to_hz(m) + valid_up_to_hz(m, stat="mean"))
    print_report(m, f_max=f_max)
    out = capsys.readouterr().out
    assert "[WARN]" in out and f"320 of {len(m.tris)} elements" in out
    print_report(m, f_max=0.9 * valid_up_to_hz(m))
    assert "[OK]" in capsys.readouterr().out
    print_report(m, f_max=0.)
    assert "0 Hz" in capsys.readouterr().out


@pytest.mark.parametrize("exterior", [False, True])
def test_open_edge_in_input_coordinates(tmp_path, exterior):
    from stl2bem import build_mesh, write_stl
    v = np.array([[10., 20., 30.], [30., 20., 30.], [10., 50., 30.]])
    path = write_stl(tmp_path / "open.stl", np.stack((np.zeros_like(v), v)))
    with pytest.raises(ValueError, match="Open edge on input triangle 1") as exc:
        build_mesh(path, units="mm", exterior_only=exterior, verbose=False)
    message = str(exc.value)
    assert "(0.01, 0.02, 0.03)" in message
    assert "metres before recentering" in message


def test_nonmanifold_edge_reports_input_indices(tmp_path):
    from stl2bem import build_mesh, write_stl
    v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    faces = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2], [0, 1, 2]])
    path = write_stl(tmp_path / "duplicate.stl", v[faces])
    with pytest.raises(ValueError, match="3 input triangles") as exc:
        build_mesh(path, units="m", verbose=False)
    assert "0, 2, 4" in str(exc.value)


def test_open_mesh_is_refused_unless_allowed(tmp_path):
    from stl2bem import build_mesh, write_stl
    v, t = icosphere(0.05, 2)
    fn = tmp_path / "open.stl"
    write_stl(fn, 1000 * v[t[1:]])  # open edge loop
    with pytest.raises(ValueError, match="not closed"):
        build_mesh(fn, units="mm", verbose=False)
    assert build_mesh(fn, units="mm", verbose=False, allow_open=True).info["open_edges"] > 0
    with pytest.raises(ValueError, match="closed shells"):
        build_mesh(fn, units="mm", verbose=False, exterior_only=True)


@pytest.mark.parametrize("reverse", [False, True])
def test_sealed_cavity_exterior(tmp_path, capsys, reverse):
    from stl2bem import build_mesh, write_stl

    v, t = icosphere(.1, 1)
    u, r = icosphere(.03, 1, center=(.01, .02, 0.))
    path = tmp_path / "sealed.stl"
    write_stl(path, np.vstack((v[t], u[r[:, ::-1] if reverse else r])))
    raw = build_mesh(path, units="m")
    assert raw.info["nested_shells"] == 1 and len(raw.tris) == len(t) + len(r)
    assert "enclosed shells" in capsys.readouterr().out
    outer = build_mesh(path, units="m", exterior_only=True, recenter="centroid", verbose=False)
    assert outer.info["removed_shells"] == 1 and outer.info["removed_triangles"] == len(r)
    assert len(outer.verts) == len(v)
    ref = mesh_from_arrays(v.astype(np.float32), t, recenter="centroid")
    np.testing.assert_allclose(outer.centroids, ref.centroids, atol=1e-15)
    np.testing.assert_allclose(outer.normals, ref.normals, atol=1e-14)


def test_unrepaired_winding_is_reported_and_rejected(tmp_path, capsys):
    from stl2bem.stl_io import build_mesh, print_report, write_stl

    v, t = box(.1, .1, .1, 1)
    t[0] = t[0, ::-1]
    print_report(mesh_from_arrays(v, t))
    report = capsys.readouterr().out
    assert "inconsistent winding" in report and "corrected" not in report
    assert "mesh valid up to" not in report
    path = tmp_path / "box.stl"
    write_stl(path, v[t])
    with pytest.raises(ValueError, match="inconsistent winding") as exc:
        build_mesh(path, units="m", verbose=False)
    assert "traverse the same edge" in str(exc.value)


def test_mesh_requires_finite_vertices_and_usable_triangles():
    v, t = box(.1, .1, .1, 1)
    with np.errstate(all="raise"):
        with pytest.raises(ValueError, match="no nondegenerate triangles"):
            mesh_from_arrays(v, [[0, 0, 1]], file_normals=np.zeros((1, 3)))
        with pytest.raises(ValueError, match="no triangles"):
            mesh_from_arrays([], [])
        v[0, 1] = np.nan
        with pytest.raises(ValueError, match="finite"):
            mesh_from_arrays(v, t)


def test_triangle_indices_require_three_valid_integers():
    v, t = box(.1, .1, .1, 1)
    with pytest.raises(ValueError, match="verts must have shape"):
        mesh_from_arrays(v[:, :2], t)
    for invalid in (t + .25, t[:, :2], t.ravel()):
        with pytest.raises(ValueError, match="integer array"):
            mesh_from_arrays(v, invalid)
    for invalid in (np.where(t == len(v) - 1, -1, t), t + 1):
        with pytest.raises(ValueError, match="vertex indices"):
            mesh_from_arrays(v, invalid)


@pytest.mark.parametrize("exterior_only", [False, True])
def test_back_to_back_triangles_do_not_enclose_a_solid(tmp_path, exterior_only):
    from stl2bem import build_mesh, write_stl

    v, t = box(.1, .1, .1, 1)
    face = v[t[0]] + [0., 0., .3]
    path = write_stl(tmp_path / "pair.stl", np.concatenate((v[t], [face, face[::-1]])))
    with pytest.raises(ValueError, match="nonzero volume"):
        build_mesh(path, "m", exterior_only=exterior_only, verbose=False)
    thin = mesh_from_arrays(*box(.1, .1, 1e-8, 1), exterior_only=exterior_only)
    assert thin.info["volume_m3"] == pytest.approx(1e-10, abs=1e-24)


@pytest.mark.parametrize("reverse", [False, True])
def test_shell_orientation_is_translation_invariant(reverse):
    v, t = box(.048, .048, .048, 1)
    mesh = mesh_from_arrays(v + 1e5, t[:, ::-1] if reverse else t, recenter="bbox")
    np.testing.assert_array_equal(mesh.tris, t)
    assert mesh.info["volume_m3"] == pytest.approx(.048 ** 3, rel=1e-9)


@pytest.mark.parametrize("exterior_only", [False, True])
def test_separate_bodies_with_opposite_winding(tmp_path, exterior_only):
    from stl2bem import build_mesh, write_stl

    v, t = box(.1, .1, .1, 1)
    u, r = box(.04, .04, .04, 1, center=(.1, 0., 0.))
    path = write_stl(tmp_path / "pair.stl", np.vstack((v[t], u[r[:, ::-1]])))
    mesh = build_mesh(path, "m", recenter="none", verbose=False, exterior_only=exterior_only)
    assert mesh.info["volume_m3"] == pytest.approx(.1 ** 3 + .04 ** 3)
    assert mesh.info["nested_shells"] == mesh.info["removed_shells"] == 0
    np.testing.assert_array_equal(mesh.source_triangle_indices, np.arange(2 * len(t)))
    np.testing.assert_array_equal(mesh.normals[:len(t)], mesh.normals[len(t):])


def test_contact_identifies_stl_facets_before_filtering(tmp_path):
    import re
    from stl2bem import build_mesh
    from stl2bem.stl_io import read_stl, write_stl

    v, t = box(100., 100., 100., 1, center=(65., 5., 20.))
    u, r = box(40., 40., 40., 1, center=(105., 15., 20.))
    # Interleave the two shells and put a degenerate facet before both.
    pairs = np.stack((v[t], u[r]), axis=1).reshape(-1, 3, 3)
    tv = np.concatenate([np.zeros((1, 3, 3)), pairs])
    path = write_stl(tmp_path / "contact.stl", tv)
    with pytest.raises(ValueError, match="disjoint shells") as exc:
        build_mesh(path, units="mm", recenter="centroid", exterior_only=True, verbose=False)
    message = str(exc.value)
    pattern = (r"Input triangles (\d+) and (\d+) \(zero-based\) have centroids "
               r"\(([^)]+)\) and \(([^)]+)\) m before recentering")
    first, second, a, b = re.search(pattern, message).groups()
    i, j = int(first), int(second)
    assert i > 0 and j > 0 and i % 2 != j % 2
    triangles = read_stl(path)[0].astype(float)
    for index, center in ((i, a), (j, b)):
        np.testing.assert_allclose(np.fromstring(center, sep=","),
                                   triangles[index].mean(axis=0) / 1000, atol=1e-10)


def test_material_inside_a_sealed_cavity():
    v, t = box(.1, .1, .1, 1)
    verts = np.vstack((.4 * v, v, .8 * v))
    faces = np.vstack((t[:, ::-1], t + len(v), t + 2 * len(v)))
    original = faces.copy()
    mesh = mesh_from_arrays(verts, faces)
    assert mesh.info["volume_m3"] == pytest.approx(.1 ** 3 - .08 ** 3 + .04 ** 3)
    assert mesh.info["nested_shells"] == 2
    direction = np.einsum("ij,ij->i", mesh.centroids, mesh.normals)
    np.testing.assert_allclose(direction, np.repeat([.02, .05, -.04], len(t)))
    outer = mesh_from_arrays(verts, faces, exterior_only=True)
    assert outer.info["removed_shells"] == 2
    np.testing.assert_array_equal(outer.source_triangle_indices, np.arange(len(t), 2 * len(t)))
    np.testing.assert_array_equal(faces, original)


def test_exterior_rechecks_winding_after_normal_repair():
    v, t = box(.048, .048, .048, 1)
    verts = np.vstack((v, v * .8))
    faces = np.vstack((t, t[:, ::-1] + len(v)))
    normals = mesh_from_arrays(verts, faces).normals
    faces[0] = faces[0, ::-1]
    with pytest.raises(ValueError, match="consistent winding"):
        mesh_from_arrays(verts, faces, exterior_only=True)
    repaired = mesh_from_arrays(verts, faces, file_normals=normals)
    assert repaired.info["winding_consistent"] and repaired.info["nested_shells"] == 1
    outer = mesh_from_arrays(verts, faces, file_normals=normals, exterior_only=True)
    assert outer.info["removed_shells"] == 1
    np.testing.assert_array_equal(outer.tris, t)
    np.testing.assert_array_equal(outer.source_triangle_indices, np.arange(len(t)))


@pytest.mark.parametrize("height", [-.05, -.075])
@pytest.mark.parametrize("enclosed", [False, True])
def test_exterior_rejects_contact_within_a_folded_shell(height, enclosed):
    v, t = box(.1, .1, .1, 2)
    tip = np.flatnonzero((v == [0., 0., .05]).all(1))
    v[tip] = [.012, .006, -.04999]
    assert len(mesh_from_arrays(v, t, exterior_only=True).tris) == len(t)
    v[tip, 2] = height
    if enclosed:
        u, r = box(.3, .3, .3, 1)
        t = np.vstack((r, t + len(u)))
        v = np.vstack((u, v))
    raw = mesh_from_arrays(v, t)
    assert raw.info["open_edges"] == 0 and raw.info["winding_consistent"]
    with pytest.raises(ValueError, match="one shell touch or cross") as exc:
        mesh_from_arrays(v, t, exterior_only=True)
    assert "Input triangles" in str(exc.value)


@pytest.mark.parametrize("height", [0., .2])
def test_exterior_allows_a_crease_but_rejects_a_fold(height):
    from stl2bem.stl_io import _check_disjoint

    v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [.25, .5, height]])
    t = np.array([[0, 1, 2], [1, 0, 3]])
    if height:
        _check_disjoint(v[t], v[t], 1e-12, tris=t)
    else:
        ids = np.array([8, 12])
        with pytest.raises(ValueError, match="overlap along a shared edge") as exc:
            _check_disjoint(v[t], v[t], 1e-12, tris=t, indices=(ids, ids))
        assert "Input triangles 8 and 12" in str(exc.value)
        v[-1, 1] = -1.
        _check_disjoint(v[t], v[t], 1e-12, tris=t)


@pytest.mark.parametrize("z", [0., .5])
def test_exterior_checks_opposite_edges_at_a_shared_vertex(z):
    from stl2bem.stl_io import _check_disjoint

    v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                  [.125, .25, z], [.25, .125, -z]])
    t = np.array([[0, 1, 2], [3, 0, 4]])
    for pair in (t, t[::-1]):
        ids = np.array([4, 7])
        with pytest.raises(ValueError, match="beyond a shared vertex") as exc:
            _check_disjoint(v[pair], v[pair], 1e-12, tris=pair, indices=(ids, ids))
        assert any(s in str(exc.value) for s in ("4 and 7", "7 and 4"))
    v[3:, :2] *= -1.
    _check_disjoint(v[t], v[t], 1e-12, tris=t)


def test_exterior_keeps_separate_bodies_inside_the_bounding_box():
    v, t = icosphere(.1, 1)
    u, r = icosphere(.005, 1, center=(.08, .08, 0.))
    mesh = mesh_from_arrays(np.vstack((v, u)), np.vstack((t, r[:, ::-1] + len(v))),
                            exterior_only=True)
    assert len(mesh.tris) == len(t) + len(r) and mesh.info["removed_shells"] == 0
    offset = mesh.centroids[len(t):] - [.08, .08, 0.]
    assert (np.sum(offset * mesh.normals[len(t):], axis=1) > 0).all()


def test_exterior_preserves_input_material_indices(tmp_path):
    from stl2bem import build_mesh, write_stl

    v, t = box(.1, .1, .1, 2)
    outer = v[t]
    facets = np.empty((2 * len(t) + 1, 3, 3))
    facets[0] = 0.
    facets[1::2] = .8 * outer[:, ::-1]
    facets[2::2] = outer
    path = tmp_path / "housing.stl"
    write_stl(path, facets)
    raw = build_mesh(path, units="m", verbose=False)
    mesh = build_mesh(path, units="m", exterior_only=True, verbose=False)
    np.testing.assert_array_equal(raw.source_triangle_indices, np.arange(1, len(facets)))
    np.testing.assert_array_equal(mesh.source_triangle_indices, np.arange(2, len(facets), 2))
    labels = np.arange(len(facets)) % 3
    np.testing.assert_array_equal(labels[mesh.source_triangle_indices], labels[2::2])
    np.testing.assert_allclose(mesh.centroids, outer.mean(1), atol=1e-8)
