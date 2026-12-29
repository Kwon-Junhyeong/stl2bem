"""Passages, refinement and voxel preparation."""
import numpy as np
import pytest

from stl2bem import mesh_from_arrays
from stl2bem.shapes import box, icosphere


def _square_walls(rings, through=False):
    corners = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
    v = np.vstack([np.column_stack((r * corners, np.full(4, z))) for r, z in rings])
    end = len(v) - 4
    faces = [] if through else [(0, 2, 1), (0, 3, 2), (end, end+1, end+2), (end, end+2, end+3)]
    for base in range(0, len(v) if through else end, 4):
        for i in range(4):
            a, b = base + i, base + (i + 1) % 4
            c, d = (b + 4) % len(v), (a + 4) % len(v)
            faces.extend([(a, b, c), (a, c, d)])
    return v, np.array(faces)


@pytest.mark.parametrize("width, thickness", [(4, 2), (8, 4), (12, 8)])
def test_straight_passage_in_rotated_housing(width, thickness):
    from scipy.spatial.transform import Rotation
    from stl2bem._passages import locate

    z = 48 - thickness
    r = 24 - thickness
    v, t = _square_walls([(24, 0), (24, 48), (width / 2, 48), (width / 2, z),
                          (r, z), (r, thickness)])
    rotation = Rotation.from_rotvec([.7, .4, -.3])
    offset = [70, 20, -3]
    xyz = (rotation.apply(v) + offset).astype(np.float32)
    rims, passages = locate(mesh_from_arrays(xyz.astype(float) * .001, t))
    assert len(rims) == 2 and len(passages) == 1
    p = passages[0]
    assert p.width * 1000 == pytest.approx(width, abs=1e-5)
    assert p.depth * 1000 == pytest.approx(thickness, abs=1e-5)
    expected = rotation.apply([0, 0, 48 - thickness / 2]) + offset
    np.testing.assert_allclose(500 * (p.a.center + p.b.center), expected, atol=1e-5)


@pytest.mark.parametrize("case", ["blind", "tilt", "bend", "neck"])
def test_report_omits_unsupported_passages(case):
    from stl2bem._passages import locate

    rings = [(24, 0), (24, 48), (4, 48)]
    if case == "blind":
        rings.append((4, 45))
    else:
        rings += [(3 if case == "neck" else 4, 46), (4, 44), (20, 44), (20, 4)]
    v, t = _square_walls(rings)
    if case == "tilt":
        v[16:24, 2] += .02 * v[16:24, 0]
    if case == "bend":
        v[12:16, 0] += 1
    rims, passages = locate(mesh_from_arrays(v * .001, t))
    assert len(rims) == (1 if case == "blind" else 2)
    assert not passages


def test_passage_report_preserves_refinement(tmp_path, capsys):
    from stl2bem import write_stl
    from stl2bem.prep import main

    v, t = _square_walls([(24, 0), (24, 48), (4, 48), (4, 44), (20, 44), (20, 4)])
    src, out = tmp_path / "port.stl", tmp_path / "refined.stl"
    write_stl(src, v[t])
    args = [str(src), "--units", "mm"]
    flag = ["--report_passages"]
    assert main(args + flag) == 0
    assert "minimum rim width 8, depth 4" in capsys.readouterr().out
    assert not out.exists()
    for invalid in [args, args + flag + ["--max_edge", "10"], args + [str(src)] + flag,
                    args + flag + ["--air_point", "0", "0", "46"]]:
        with pytest.raises(SystemExit):
            main(invalid)
    manual = ["--max_edge", "12", "--refine_at", "24", "0", "24", "--radius", "7",
              "--local_edge", "2", "--out", str(out)]
    assert main(args + manual) == 0
    expected = out.read_bytes()
    assert main(args + manual + flag) == 0
    assert out.read_bytes() == expected


def test_axial_paths_crossing_or_inside_a_solid():
    from stl2bem._passages import _clear_paths

    v, t = box(2., 2., 2., 1)
    xy = np.array([[.1, .2], [1.1, .1]])
    for low, high in [(-2., 2.), (-.5, .5), (-2., .5), (0., 2.)]:
        np.testing.assert_array_equal(_clear_paths(v[t], xy, low, high), [False, True])
    for low, high in [(-3., -2.), (2., 3.)]:
        assert _clear_paths(v[t], xy, low, high).all()


def test_passage_report_in_a_blind_recess(tmp_path, capsys):
    from stl2bem import write_stl
    from stl2bem.prep import main

    v, t = _square_walls([(24, 0), (24, 48), (4, 48), (4, 45)])
    src = tmp_path / "blind.stl"
    write_stl(src, v[t])
    assert main([str(src), "--units", "mm", "--report_passages"]) == 0
    text = capsys.readouterr().out
    assert "inner rims 1, straight passage candidates 0" in text
    assert "may still be open" in text


def test_passage_report_after_voxelization(tmp_path, capsys):
    pytest.importorskip("skimage")
    from stl2bem import write_stl
    from stl2bem.prep import main

    v, t = _square_walls([(24, 0), (24, 48), (4, 48), (4, 44), (20, 44), (20, 4)])
    src, out = tmp_path / "port.stl", tmp_path / "merged.stl"
    write_stl(src, v[t])
    args = [str(src), "--units", "mm", "--out", str(out)]
    assert main(args + ["--pitch", "4"]) == 0
    expected = out.read_bytes()
    args.append("--report_passages")
    assert main(args + ["--pitch", "4"]) == 0
    assert "Some axial paths are blocked" in capsys.readouterr().out
    assert out.read_bytes() == expected
    with pytest.raises(SystemExit, match="air point 1"):
        main(args + ["--pitch", "8", "--air_point", "0", "0", "24"])
    assert "No sampled axial path remains" in capsys.readouterr().out
    assert out.read_bytes() == expected


def test_exterior_keeps_a_cup_and_an_object_in_its_open_cavity():
    v, faces = _square_walls([(1., -1.), (1., 1.), (.8, 1.), (.8, -.8)])
    u, r = icosphere(.2, 1)
    t = np.vstack((faces, r + len(v)))
    m = mesh_from_arrays(np.vstack((v, u)), t, exterior_only=True)
    np.testing.assert_array_equal(m.tris, t)
    assert m.info["removed_shells"] == 0


@pytest.mark.parametrize("width, thickness", [(4, 1), (8, 4), (12, 8)])
def test_gap_and_wall_samples(width, thickness):
    from scipy.spatial.transform import Rotation
    from stl2bem.prep import find_close_surfaces

    r = 24 - thickness
    v, t = _square_walls([(24, 0), (24, 48), (width/2, 48), (width/2, 48-thickness),
                          (r, 48-thickness), (r, thickness)])
    v = Rotation.from_rotvec([.2, -.6, .4]).apply(v) + [73, 87, -42]
    mesh = mesh_from_arrays(v.astype(np.float32).astype(float) / 1000, t)
    gaps, walls = find_close_surfaces(mesh, max_gap=.013, max_wall=.009)
    assert gaps.shape == (8, 2, 3) and len(walls) >= 32
    for samples, expected in ((gaps, width), (walls, thickness)):
        spans = np.linalg.norm(samples[:, 0] - samples[:, 1], axis=1)
        np.testing.assert_allclose(spans, expected / 1000, atol=2e-8)
    gaps, walls = find_close_surfaces(mesh, max_gap=(width - .1) / 1000)
    assert gaps.shape == walls.shape == (0, 2, 3)


def test_gap_search_stops_at_a_slanted_surface():
    from scipy.spatial.transform import Rotation
    from stl2bem.prep import find_close_surfaces

    v, f = box(.002, .002, .002, 1)
    u, t = box(.010, .010, .001, 1)
    u = Rotation.from_euler("x", 45, degrees=True).apply(u) + [0, 0, .006]
    pair = np.vstack((v, v + [0, 0, .012]))
    faces = np.vstack((f, f + len(v)))
    clear = mesh_from_arrays(pair, faces)
    gaps, _ = find_close_surfaces(clear, max_gap=.010)
    assert len(gaps) == 4
    blocked = mesh_from_arrays(np.vstack((pair, u)), np.vstack((faces, t + len(pair))))
    gaps, _ = find_close_surfaces(blocked, max_gap=.010)
    assert not len(gaps)
    reversed_body = mesh_from_arrays(pair, np.vstack((f, f[:, ::-1] + len(v))))
    gaps, _ = find_close_surfaces(reversed_body, max_gap=.010)
    assert len(gaps) == 4
    reversed_body.normals[len(f):] *= -1
    with pytest.raises(ValueError, match="outward"):
        find_close_surfaces(reversed_body, max_gap=.010)


def test_gap_search_invalid_inputs():
    from stl2bem.prep import find_close_surfaces

    v, t = box(1., 1., 1., 1)
    mesh = mesh_from_arrays(v, t)
    for options in ({}, dict(max_gap=0), dict(max_wall=np.nan), dict(max_gap=np.inf)):
        with pytest.raises(ValueError, match="positive finite"):
            find_close_surfaces(mesh, **options)
    nested = mesh_from_arrays(np.vstack((v, v/2)), np.vstack((t, t + len(v))))
    for invalid in (nested, mesh_from_arrays(v, t[:-1])):
        with pytest.raises(ValueError, match="outer shells"):
            find_close_surfaces(invalid, max_wall=.1)


def test_gap_refinement_cli(tmp_path, capsys):
    from stl2bem import build_mesh, write_stl
    from stl2bem.prep import main

    v, t = _square_walls([(24, 0), (24, 48), (4, 48), (4, 44), (20, 44), (20, 4)])
    path, output = tmp_path / "housing.stl", tmp_path / "fine.stl"
    write_stl(path, v[t])
    args = [str(path), "--units", "mm", "--out", str(output)]
    settings = ["--max_edge", "9", "--local_edge", "1.5", "--radius", "2"]
    assert main(args + settings + ["--max_gap", "8", "--max_wall", "3"]) == 0
    report = capsys.readouterr().out
    assert "8 samples, minimum 8" in report and "No wall samples" in report
    mesh = build_mesh(output, units="mm", recenter="none", verbose=False)
    assert mesh.info["volume_m3"] == pytest.approx(46336e-9)
    faces = mesh.verts[mesh.tris]
    in_port = (np.abs(faces[:, :, :2]) <= .004001).all(axis=(1, 2))
    assert in_port.sum() > 8
    assert main(args + settings + ["--max_wall", "4", "--refine_at", "0", "0", "0"]) == 0
    assert "36 samples, minimum 4" in capsys.readouterr().out
    previous = output.read_bytes()
    for options in (settings + ["--max_gap", "7"], ["--max_edge", "9", "--max_gap", "8"],
                    ["--pitch", "2", "--max_wall", "4"]):
        with pytest.raises(SystemExit):
            main(args + options)
        assert output.read_bytes() == previous


def test_local_refinement_preserves_port_and_materials():
    from stl2bem import points_inside
    from stl2bem.prep import refine_mesh

    v, f = _square_walls([(24, 0), (24, 48), (4, 48), (4, 44), (20, 44), (20, 4)])
    raw = mesh_from_arrays(v * .001, np.vstack(([0, 0, 0], f)))
    coarse = refine_mesh(raw, .018)
    centers = np.array([[0., 0., .046], [.024, .01, .025]])
    local = refine_mesh(coarse, .018, centers=centers, local_edge=.002, radius=.006)
    assert len(raw.tris) < len(coarse.tris) < len(local.tris)
    assert local.info["open_edges"] == 0 and local.info["winding_consistent"]
    assert local.info["volume_m3"] == pytest.approx(raw.info["volume_m3"], rel=1e-12)
    air = np.array([[0., 0., .024], [.003, 0., .046], [.005, 0., .046]])
    inside = points_inside(air, local.verts, local.tris, use_gpu=False)
    np.testing.assert_array_equal(inside, [False, False, True])
    source = local.source_triangle_indices - 1
    np.testing.assert_allclose(local.normals, raw.normals[source], atol=1e-13)
    np.testing.assert_allclose(np.bincount(source, weights=local.areas), raw.areas, rtol=1e-12)
    faces = local.verts[local.tris]
    other = np.roll(faces, 1, axis=1)
    lengths = np.linalg.norm(faces - other, axis=2)
    assert lengths.max() <= .018 + 1e-12
    for point in centers:
        dist = np.linalg.norm(.5 * (faces + other) - point, axis=2)
        assert lengths[dist <= .006].max() <= .002 + 1e-12


def test_frequency_and_span_limits():
    from stl2bem.prep import find_close_surfaces, refine_mesh

    v, t = _square_walls([(24, 0), (24, 48), (4, 48), (4, 44), (20, 44), (20, 4)])
    mesh = mesh_from_arrays(v * .001, t)
    gaps, _ = find_close_surfaces(mesh, max_gap=.009)
    auto = refine_mesh(mesh, f_max=6000., c=324., spans=gaps, edges_per_span=4)
    manual = refine_mesh(mesh, .009, centers=gaps.reshape(-1, 3), local_edge=.002, radius=.002)
    capped = refine_mesh(mesh, .009, f_max=650., spans=gaps, edges_per_span=4)
    for result in (auto, capped):
        np.testing.assert_array_equal(result.tris, manual.tris)
        np.testing.assert_array_equal(result.verts, manual.verts)
        np.testing.assert_array_equal(result.source_triangle_indices,
                                      manual.source_triangle_indices)
    wave = refine_mesh(mesh, .02, f_max=8000.)
    assert wave.info["edge_max_m"] <= 343 / 48000
    assert wave.info["edge_max_m"] > .004


def test_overlapping_span_limits():
    from stl2bem.prep import _mark_spans
    from scipy.spatial import cKDTree

    # The nearest centre allows a longer edge than the one farther away.
    points = np.array([[0., 0., 0.], [.001, 0., 0.]])
    sizes = np.array([.004, .001])
    marked = np.array([False])
    _mark_spans(marked, points[:1], np.array([.002]), cKDTree(points), sizes, sizes)
    assert marked[0]
    rng = np.random.default_rng(87)
    points = rng.random((53, 3))
    mid = rng.random((1000, 3))
    length = rng.random(len(mid)) * .25
    sizes = rng.uniform(.02, .2, len(points))
    radii = rng.uniform(0., .2, len(points))
    marked = length > .22
    _mark_spans(marked, mid, length, cKDTree(points), sizes, radii)
    d = np.linalg.norm(mid[:, None] - points, axis=2)
    limit = sizes + .7 * np.maximum(d - radii, 0.)
    np.testing.assert_array_equal(marked, length > np.minimum(.22, limit.min(1)))


def test_span_search_on_offset_plates():
    from stl2bem.prep import find_close_surfaces, refine_mesh

    v, t = box(.04, .02, .004, 1)
    pair = mesh_from_arrays(np.vstack((v, v + [.036, 0, .010])), np.vstack((t, t + len(v))))
    gaps, _ = find_close_surfaces(pair, max_gap=.007)
    assert not len(gaps)
    gaps, _ = find_close_surfaces(refine_mesh(pair, .006), max_gap=.007)
    assert len(gaps)
    np.testing.assert_allclose(np.linalg.norm(gaps[:, 1] - gaps[:, 0], axis=1), .006)


def test_span_sizing_cli(tmp_path):
    from stl2bem import build_mesh, write_stl
    from stl2bem.prep import main

    v, t = _square_walls([(24, 0), (24, 48), (4, 48), (4, 44), (20, 44), (20, 4)])
    path, out = tmp_path / "input.stl", tmp_path / "output.stl"
    write_stl(path, v[t])
    args = [str(path), "--units", "mm", "--out", str(out)]
    settings = ["--f_max", "6000", "--c_sound", "324", "--max_gap", "9", "--edges_per_span", "4"]
    assert main(args + settings) == 0
    expected = out.read_bytes()
    assert build_mesh(out, units="mm", verbose=False).info["edge_max_m"] <= .009001
    assert main(args + ["--max_edge", "9", "--f_max", "650", "--max_gap", "9",
                        "--local_edge", "2", "--radius", "2"]) == 0
    assert out.read_bytes() == expected
    for invalid in (["--f_max", "0"], ["--f_max", "nan"], ["--max_edge", "8", "--c_sound", "320"],
                    ["--pitch", "2", "--f_max", "6000"],
                    ["--f_max", "6000", "--edges_per_span", "5"],
                    settings + ["--refine_at", "0", "0", "0"], settings + ["--local_edge", "2"],
                    settings + ["--max_triangles", "200"]):
        with pytest.raises(SystemExit):
            main(args + invalid)
        assert out.read_bytes() == expected


def test_refinement_keeps_the_coordinate_frame(tmp_path):
    from stl2bem import build_mesh, write_stl
    from stl2bem.prep import refine_mesh

    v, t = box(32, 24, 16, 1, center=(10., 20., 30.))
    path = tmp_path / "box.stl"
    write_stl(path, v[t])
    mesh = build_mesh(path, units="mm", verbose=False)
    result = refine_mesh(mesh, .01)
    np.testing.assert_array_equal(result.info["origin_shift"], mesh.info["origin_shift"])
    assert result.info["scale_to_m"] == .001
    assert result.info["edge_max_m"] <= .01 + 1e-12
    unchanged = refine_mesh(result, .01)
    np.testing.assert_array_equal(unchanged.tris, result.tris)
    np.testing.assert_array_equal(unchanged.source_triangle_indices, result.source_triangle_indices)


@pytest.mark.parametrize("merge", [True, False])
def test_prep_preserves_input_stl(tmp_path, merge):
    from stl2bem import write_stl
    from stl2bem.prep import main

    v, t = box(10., 10., 10., 1)
    source = write_stl(tmp_path / "box.stl", v[t])
    original = source.read_bytes()
    if merge:
        other = write_stl(tmp_path / "part.stl", v[t] + [5., 0., 0.])
        args = [str(other), str(source), "--pitch", "2"]
    else:
        args = [str(source), "--max_edge", "5"]
    with pytest.raises(SystemExit, match="--out must differ"):
        main([*args, "--units", "mm", "--out", str(source)])
    assert source.read_bytes() == original


def test_refinement_cli(tmp_path, capsys):
    from stl2bem import build_mesh, write_stl
    from stl2bem.prep import main

    v, t = box(20, 20, 20, 1, center=(60., 0., 0.))
    path, output = tmp_path / "box.stl", tmp_path / "refined.stl"
    write_stl(path, v[t])
    args = [str(path), "--units", "mm", "--out", str(output)]
    options = ["--max_edge", "10", "--local_edge", "2", "--radius", "4",
               "--refine_at", "70", "0", "0", "--refine_at", "90", "0", "0"]
    assert main(args + options + ["--air_point", "71", "0", "0"]) == 0
    assert "Region 2 contains no edge midpoint" in capsys.readouterr().out
    result = build_mesh(output, units="mm", recenter="none", verbose=False)
    np.testing.assert_allclose(result.info["bbox_min"], [.05, -.01, -.01])
    assert result.info["edge_max_m"] <= .01 + 1e-12
    previous = output.read_bytes()
    for invalid in (options + ["--max_triangles", "24"], options + ["--air_point", "60", "0", "0"],
                    options + ["--keep_all"], ["--pitch", "1", "--local_edge", "1"],
                    ["--max_edge", "3", "--refine_at", "0", "0", "0"]):
        with pytest.raises(SystemExit):
            main(args + invalid)
        assert output.read_bytes() == previous


def test_refinement_requires_closed_mesh_and_valid_limits():
    from stl2bem.prep import refine_mesh

    v, t = box(.02, .02, .02, 1)
    with pytest.raises(ValueError, match="closed"):
        refine_mesh(mesh_from_arrays(v, t[:-1]), .01)
    m = mesh_from_arrays(v, t)
    for h in [0., -1., np.nan, np.inf]:
        with pytest.raises(ValueError, match="max_edge"):
            refine_mesh(m, h)
    for options in (dict(local_edge=.001), dict(radius=-1.), dict(max_triangles=-1),
                    dict(centers=[[0., 0., np.nan]], local_edge=.001),
                    dict(spans=[], edges_per_span=6), dict(edges_per_span=4),
                    dict(f_max=np.inf), dict(f_max=600., c=0.),
                    dict(spans=[[[0., 0., 0.], [0., 0., 0.]]], edges_per_span=4),
                    dict(spans=[[[0., 0., 0.], [0., 0., .002]]], edges_per_span=0),
                    dict(centers=[[0., 0., 0.]], local_edge=.02)):
        with pytest.raises(ValueError):
            refine_mesh(m, .01, **options)


@pytest.mark.parametrize("blind", [False, True])
def test_refinement_air_point_requires_exterior_air(tmp_path, blind):
    from stl2bem import write_stl
    from stl2bem.prep import main

    # Both openings are 8 mm wide. The blind recess leaves a 1 mm partition.
    rings = [(24, 0), (24, 48), (4, 48)]
    if blind:
        v, f = _square_walls(rings + [(4, 45)])
        u, t = box(40, 40, 40, 1, center=(0., 0., 24.))
        facets = np.vstack((v[f], u[t[:, ::-1]]))
    else:
        v, f = _square_walls(rings + [(4, 44), (20, 44), (20, 4)])
        facets = v[f]
    path, out = tmp_path / "housing.stl", tmp_path / "refined.stl"
    write_stl(path, facets)
    args = [str(path), "--units", "mm", "--max_edge", "12", "--out", str(out),
            "--air_point", "0", "0", "46"]
    assert main(args) == 0
    saved = out.read_bytes()
    args += ["--air_point", "0", "0", "24"]
    if blind:
        with pytest.raises(SystemExit, match="air point 2.*enclosed"):
            main(args)
        assert out.read_bytes() == saved
    else:
        assert main(args) == 0


def test_prep_warns_when_a_port_closes(tmp_path, capsys):
    pytest.importorskip("skimage")
    from stl2bem import write_stl
    from stl2bem.prep import main

    v, f = _square_walls([(24, 0), (24, 48), (2, 48), (2, 44), (20, 44), (20, 4)])
    path = tmp_path / "port.stl"
    out = tmp_path / "prepared.stl"
    write_stl(path, v[f])
    args = [str(path), "--units", "mm", "--out", str(out)]
    assert main(args + ["--pitch", "4"]) == 0
    assert "filled air" in capsys.readouterr().out
    probes = ["--air_point", "0", "0", "60", "--air_point", "0", "0", "24"]
    assert main(args + ["--pitch", "2"] + probes) == 0
    assert "2 points outside" in capsys.readouterr().out
    saved = out.read_bytes()
    with pytest.raises(SystemExit, match="air point 2"):
        main(args + ["--pitch", "4"] + probes)
    assert out.read_bytes() == saved


@pytest.mark.parametrize("side", [20., 21., 21.5])
def test_solid_preserves_box_centre_and_aligned_faces(side):
    pytest.importorskip("skimage")
    from stl2bem.prep import voxel_union

    v, f = box(side, side, side, 2)
    body = v[f] + [1.25, 5., -3.5]
    x, _, info = voxel_union([body], 2., solid=True)
    assert info["input_volume"] == pytest.approx(side ** 3)
    np.testing.assert_allclose((x.min(0) + x.max(0)) / 2, [1.25, 5., -3.5])
    assert np.all(abs(np.ptp(x, axis=0) - side) <= 1.)
    assert info["input_handles"] == info["output_handles"] == 0
    for face in (np.min, np.max):
        z = face(body[:, :, 2])
        x, _, _ = voxel_union([body], 2., align_z=z, solid=True)
        assert face(x[:, 2]) == pytest.approx(z)


def test_solid_classifies_an_oblique_box():
    from scipy.spatial.transform import Rotation
    from stl2bem.prep import _solid_grid

    size = np.array([8., 7., 4.])
    vertices, faces = box(*size, 2)
    rotation = Rotation.from_rotvec([.18, -.75, .93]).as_matrix()
    offset = np.array([11., -19., 3.])
    part = vertices[faces] @ rotation + offset
    cells, origin = _solid_grid([part], part, .5, None, None)
    centres = np.moveaxis(np.indices(cells.shape), 0, -1) * .5 + origin
    local = (centres - offset) @ rotation.T
    np.testing.assert_array_equal(cells, np.all(abs(local) < size / 2, axis=-1))


def test_solid_unites_overlapping_and_reversed_parts():
    pytest.importorskip("skimage")
    from stl2bem.prep import voxel_union

    v, f = box(6., 6., 6., 1)
    parts = [v[f], v[f[:, ::-1]] + [4., 0., 0.]]
    x, t, info = voxel_union(parts, 1., solid=True)
    np.testing.assert_allclose(x.min(0), [-3., -3., -3.])
    np.testing.assert_allclose(x.max(0), [7., 3., 3.])
    assert info["n_bodies"] == 1
    assert mesh_from_arrays(x, t, exterior_only=True).info["volume_m3"] == pytest.approx(
        info["volume"]
    )
    with pytest.raises(ValueError, match="air point 1"):
        voxel_union(parts, 1., solid=True, air_points=[[2., 0., 0.]])


def test_solid_rejects_invalid_parts_and_unresolved_plates():
    from stl2bem.prep import voxel_union

    v, f = box(6., 6., 6., 1)
    triangles = v[f]
    for bad in (triangles[1:], np.vstack((triangles, triangles + 12.))):
        with pytest.raises(ValueError, match="part 2 must be one closed"):
            voxel_union([triangles, bad], 1., solid=True)
    thin = triangles * [1., 1., .01]
    with pytest.raises(ValueError, match="no voxel centres inside part 2"):
        voxel_union([triangles, thin], 1., solid=True)
    with pytest.raises(ValueError, match="align_z"):
        voxel_union([triangles], 1., solid=True, align_z=np.nan)


def test_solid_rejects_wall_perforation_before_writing(tmp_path):
    pytest.importorskip("skimage")
    from pathlib import Path
    from stl2bem.prep import main

    path = Path(__file__).resolve().parents[1] / "examples" / "devices" / "coupled.stl"
    if not path.exists():
        pytest.skip("coupled cavity example not installed")
    out = tmp_path / "body.stl"
    common = [str(path), "--solid", "--out", str(out), "--units", "mm",
              "--air_point", "0", "0", "50", "--air_point", "0", "0", "17"]
    with pytest.raises(SystemExit):
        main(common + ["--max_edge", "2"])
    assert not out.exists()
    assert main(common + ["--pitch", "2"]) == 0
    saved = out.read_bytes()
    with pytest.raises(SystemExit, match="through holes changed"):
        main(common + ["--pitch", "4"])
    assert out.read_bytes() == saved


def test_air_paths_can_cross_a_wall_between_two_clear_points():
    pytest.importorskip("skimage")
    from stl2bem.prep import voxel_union

    v, f = box(10., 10., 10., 2)
    clear = [[-6., 6., 0.], [6., 6., 0.]]
    blocked = [[-6., 0., 0.], [6., 0., 0.]]
    _, _, info = voxel_union([v[f]], 1., solid=True, air_points=blocked, air_paths=[clear])
    assert info["n_air_paths"] == 1
    with pytest.raises(ValueError, match="air path 2 touches or crosses"):
        voxel_union([v[f]], 1., solid=True, air_paths=[clear, blocked])
    with pytest.raises(ValueError, match="exterior air"):
        voxel_union([v[f]], 1., solid=True, air_paths=[[[0., 0., 0.], [1., 1., 1.]]])


@pytest.mark.parametrize("segment", [
    [[-2., 1., 0.], [2., 1., 0.]],
    [[-2., 1., 1.], [2., 1., 1.]],
    [[0., 2., 1.], [2., 0., 1.]],
    [[1., 1., 1.], [2., 2., 2.]],
    [[-2., -2., -2.], [2., 2., 2.]],
])
def test_air_paths_reject_contact_at_faces_edges_and_vertices(segment):
    from stl2bem.prep import _check_air_paths

    v, f = box(2., 2., 2., 2)
    with pytest.raises(ValueError, match="air path 1 touches or crosses"):
        _check_air_paths(v[f], [segment])
    assert _check_air_paths(v[f], [[[-2., 1.0001, 0.], [2., 1.0001, 0.]]]) == 1
    assert _check_air_paths(v[f], [[[2., 1., 1.], [3., 1., 1.]]]) == 1


def test_air_path_coordinates():
    from stl2bem.prep import _check_air_paths

    v, f = box(2., 2., 2., 1)
    for invalid in ([], [[0., 0., 0.]], [[[0., 0., 0.], [np.inf, 0., 0.]]]):
        with pytest.raises(ValueError, match="air_paths"):
            _check_air_paths(v[f], invalid)
    with pytest.raises(ValueError, match="distinct endpoints"):
        _check_air_paths(v[f], [[[0., 0., 0.], [0., 0., 0.]]])


@pytest.mark.parametrize("args", [["--pitch", "1"], ["--max_edge", "5"]])
def test_air_path_stops_before_writing(tmp_path, args):
    if "--pitch" in args:
        pytest.importorskip("skimage")
    from stl2bem import write_stl
    from stl2bem.prep import main

    v, f = box(10., 10., 10., 1)
    src = write_stl(tmp_path / "box.stl", v[f])
    out = tmp_path / "checked.stl"
    good = [str(src), "--units", "mm", "--out", str(out), *args,
            "--air_path", "-8", "8", "0", "8", "8", "0"]
    assert main(good) == 0
    old = out.read_bytes()
    with pytest.raises(SystemExit, match="air path 2"):
        main(good + ["--air_path", "-8", "0", "0", "8", "0", "0"])
    assert out.read_bytes() == old


def test_air_path_cannot_stay_inside_a_sealed_shell(tmp_path):
    from stl2bem import write_stl
    from stl2bem.prep import main

    v, f = box(10., 10., 10., 1)
    src = write_stl(tmp_path / "box.stl", np.concatenate([v[f], .5 * v[f[:, ::-1]]]))
    out = tmp_path / "refined.stl"
    with pytest.raises(SystemExit, match="air path 1 is not in exterior air"):
        main([str(src), "--units", "mm", "--max_edge", "5", "--out", str(out),
              "--air_path", "0", "0", "0", "1", "0", "0"])
    assert not out.exists()


def test_voxel_union_checks_both_chambers():
    pytest.importorskip("skimage")
    from pathlib import Path
    from stl2bem import read_stl
    from stl2bem.prep import voxel_union

    path = Path(__file__).resolve().parents[1] / "examples" / "devices" / "coupled.stl"
    if not path.exists():
        pytest.skip("coupled cavity example not installed")
    triangles, _ = read_stl(path)
    # The inlet reaches the upper chamber even when the connecting bore closes.
    points = [[0., 0., 50.], [0., 0., 17.]]
    _, _, info = voxel_union([triangles], 2., air_points=points)
    assert len(info["air_clearance"]) == 2 and min(info["air_clearance"]) > 0
    with pytest.raises(ValueError, match="air point 2"):
        voxel_union([triangles], 4., air_points=points)


def test_prep_through_hole_and_air_clearance(capsys):
    pytest.importorskip("skimage")
    from stl2bem.prep import prep_report, voxel_union

    v, f = _square_walls([(12, 0), (12, 24), (2, 24), (2, 0)], through=True)
    body = v[f]
    fine = voxel_union([body], 1., air_points=[[0., 0., 12.]])
    assert fine[2]["air_clearance"][0] > 0
    assert fine[2]["input_handles"] == fine[2]["output_handles"] == 1
    coarse = voxel_union([body], 4.)
    prep_report(*coarse)
    assert "Through holes changed from 1 to 0" in capsys.readouterr().out
    with pytest.raises(ValueError, match="on or inside"):
        voxel_union([body], 4., air_points=[coarse[0][0]])


def test_prep_separate_parts_and_invalid_inputs(capsys):
    pytest.importorskip("skimage")
    from stl2bem.prep import prep_report, voxel_union

    v, f = box(6, 6, 6, 1)
    parts = [v[f], v[f] + [20, 0, 0]]
    result = voxel_union(parts, 1., keep_largest=False)
    assert result[2]["n_bodies"] == 2 and result[2]["input_handles"] is None
    prep_report(*result)
    assert "only the largest" not in capsys.readouterr().out
    with pytest.raises(ValueError, match="air point 1"):
        voxel_union(parts, 1., keep_largest=False, air_points=[[20, 0, 0]])
    for pitch in [0, -1, np.inf, np.nan]:
        with pytest.raises(ValueError, match="pitch"):
            voxel_union(parts, pitch)
    for points in [[], [1., 2., 3.], [[0, 0, np.nan]]]:
        with pytest.raises(ValueError, match="air_points"):
            voxel_union(parts, 1., air_points=points)


@pytest.mark.parametrize("offset", [.07, .09])
def test_exterior_rejects_touching_and_crossing_shells(offset):
    v, t = icosphere(.1, 1)
    u, r = icosphere(.03, 1, center=(offset, 0., 0.))
    with pytest.raises(ValueError, match="touch or cross"):
        mesh_from_arrays(np.vstack((v, u)), np.vstack((t, r + len(v))), exterior_only=True)


def test_exterior_cli(tmp_path, capsys):
    from stl2bem import write_stl
    from stl2bem.run import main

    v, t = box(.1, .1, .1, 2)
    path = tmp_path / "walls.stl"
    write_stl(path, np.vstack((v[t], .8 * v[t[:, ::-1]])))
    args = ["--stl", str(path), "--units", "m", "--exterior_only", "--dry_run",
            "--n_receivers", "2", "--no_chief", "--backend", "numpy", "--out", str(tmp_path)]
    assert main(args) == 0
    assert "enclosed shells removed: 1" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(args + ["--allow_open_mesh"])


def test_refine_for_point_sources():
    from stl2bem.panels import closest_points_on_triangles
    from stl2bem.prep import refine_mesh

    mesh = mesh_from_arrays(*box(.1, .06, .04, 3))
    points = np.array([[.051, 0., 0.], [-.051, .031, .021]])
    fine = refine_mesh(mesh, sources=points, source_edge_ratio=1., max_triangles=1500)
    assert len(mesh.tris) < len(fine.tris) <= 1500
    assert not fine.info["open_edges"] and fine.info["winding_consistent"]
    tri = fine.verts[fine.tris]
    h = np.linalg.norm(tri - np.roll(tri, 1, 1), axis=2).max(axis=1)
    for p in points:
        nearest = closest_points_on_triangles(p, *tri.transpose(1, 0, 2))
        assert np.all(h <= np.linalg.norm(nearest - p, axis=1) + 1e-15)
    areas = np.bincount(fine.source_triangle_indices, weights=fine.areas)
    np.testing.assert_allclose(areas, mesh.areas)
    again = refine_mesh(fine, sources=points[::-1], source_edge_ratio=1.)
    np.testing.assert_array_equal(again.tris, fine.tris)


@pytest.mark.parametrize("ratio", [None, 0, -1, True, np.inf, np.nan, [1.]])
def test_invalid_source_refinement(ratio):
    from stl2bem.prep import refine_mesh

    mesh = mesh_from_arrays(*box(.1, .06, .04, 1))
    with pytest.raises(ValueError, match="source_edge_ratio"):
        refine_mesh(mesh, sources=[[.051, 0., 0.]], source_edge_ratio=ratio)
