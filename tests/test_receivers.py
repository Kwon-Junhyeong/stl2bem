"""Surface projection and receiver evaluation."""
import numpy as np
import pytest

from stl2bem import (ReceiverProjection, chief_points, map_to_elements, mesh_from_arrays,
                      project_to_surface, receiver_projections, rigid_sphere, solve_table)
from stl2bem.analysis import load_table
from stl2bem.backend import Backend
from stl2bem.kernels import Elements
from stl2bem.panels import _contact_angles, closest_points_on_triangles
from stl2bem.shapes import box, icosphere


@pytest.mark.parametrize("h", [2.**-24, 2.**-40])
@pytest.mark.parametrize("corner", [False, True])
def test_contact_angle_at_small_heights(h, corner):
    # Orthogonal axes with equal lengths and exactly representable coordinates.
    u, v, n = np.array([[5., 0., 0.], [0., 3., 4.], [0., -4., 3.]])
    a, b, c = np.array([np.zeros(3) if corner else -u, u, v])
    radius = np.hypot(1., h)
    den = (radius + h) ** 2 if corner else 2 * h * radius
    expected = -2 * np.arctan2(1., den)
    for sign in [1, -1]:
        tri = np.array([a, b, c])[::sign]
        angles = _contact_angles(h * n, tri, np.roll(tri, -1, 0), np.roll(tri, 1, 0))
        np.testing.assert_allclose(angles, sign * expected, rtol=0, atol=1e-14)


def test_closest_point_on_triangle():
    a, b, c = np.array([[0.0, 0, 0]]), np.array([[1.0, 0, 0]]), np.array([[0.0, 1, 0]])
    for p, q in [((0.2, 0.2, 1.0), (0.2, 0.2, 0)), ((-1.0, -1.0, 0.0), (0, 0, 0)),
                 ((2.0, 0.0, 0.5), (1, 0, 0)), ((0.5, -1.0, 0.0), (0.5, 0, 0)),
                 ((1.0, 1.0, 0.0), (0.5, 0.5, 0))]:
        assert np.allclose(closest_points_on_triangles(np.array(p), a, b, c)[0], q)


def test_receivers_on_vertices_and_edges(tmp_path):
    """Microphones exactly on mesh vertices and edge midpoints: the shared-jump correction keeps
    them as accurate as points inside elements.
    """
    from stl2bem import surface_receivers
    a = 0.1
    v, t = icosphere(a, 3)
    m = mesh_from_arrays(v, t)
    on_vertex = m.verts[[0, 5, 17, 40]]
    e = m.verts[m.tris[[3, 50, 200]]]
    on_edge = 0.5 * (e[:, 0] + e[:, 1])
    mics = np.concatenate([on_vertex, on_edge])
    rec, elem, _ = surface_receivers(mics, m, verbose=False)
    assert elem[0].shape[1] >= 5  # vertices touch 5-6 elements
    exact_pts = a * mics / np.linalg.norm(mics, axis=1, keepdims=True)
    doa = np.array([[1.0, 0, 0], [0, 0, 1.0], [0.6, 0.8, 0]])
    pts = chief_points(m, n=12, seed=0, use_gpu=False, verbose=False)
    fn = tmp_path / "v.h5"
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [1500.0], doa, str(fn),
                receivers=rec, receiver_elements=elem, chief_points=pts, backend="numpy",
                precision="double", verbose=False)
    ref = rigid_sphere(2 * np.pi * 1500 / 343, a, exact_pts, doa)
    err = np.abs(load_table(fn).p[:, :, 0] - ref).mean() / np.abs(ref).mean()
    assert err < 0.008, err


@pytest.mark.parametrize("adjoint", [True, False])
def test_surface_receivers_do_not_depend_on_the_evaluation_height(tmp_path, adjoint):
    """The corrected surface value holds at zero height and its error grows linearly with the
    height. With the receiver rows from double-precision coordinates a nanometre works in single
    precision too: the table no longer depends on the height, solved per receiver or per direction.
    """
    from stl2bem import spherical_doa_grid, surface_receivers
    a = 0.1
    m = mesh_from_arrays(*icosphere(a, 2))
    mics = np.random.default_rng(0).normal(size=(4, 3))
    mics = a * mics / np.linalg.norm(mics, axis=1, keepdims=True)
    doa = spherical_doa_grid(12, 5)[0]
    pts = chief_points(m, n=8, seed=0, use_gpu=False, verbose=False)
    p = {}
    for precision, offset in (("double", 1e-11), ("double", 1e-9), ("single", 1e-9),
                              ("double", 1e-6)):
        rec, w, _ = surface_receivers(mics, m, offset=offset, verbose=False)
        fn = tmp_path / f"{precision}{offset}.h5"
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [3000.0], doa, str(fn),
                    receivers=rec, receiver_elements=w, chief_points=pts, backend="numpy",
                    precision=precision, verbose=False, adjoint=adjoint)
        p[precision, offset] = load_table(fn).p
    ref = p["double", 1e-11]
    scale = np.abs(ref).max()
    assert np.abs(p["double", 1e-9] - ref).max() < 1e-5 * scale  # linear in the height: 1.6e-6 here
    assert np.abs(p["single", 1e-9] - ref).max() < 3e-5 * scale  # single precision, same height
    assert np.abs(p["double", 1e-6] - ref).max() > 1e-4 * scale


def test_default_surface_height_is_one_nanometre():
    import inspect
    from stl2bem import project_to_surface, surface_receivers
    from stl2bem.run import build_parser
    assert inspect.signature(surface_receivers).parameters["offset"].default == 1e-9
    assert inspect.signature(project_to_surface).parameters["offset"].default == 1e-9
    args = build_parser().parse_args(["--stl", "x.stl", "--units", "mm"])
    assert args.surface_offset == 1e-9


def _box_edge_points():
    """A face point, a point on an edge between two elements of one face, a point on an edge of the
    body and a vertex of the body, on a 0.2 x 0.1 x 0.05 m box with 4 divisions per side (centred at
    the origin).
    """
    return np.array([[0.0213, 0.0117, 0.025], [0.0, 0.0117, 0.025], [0.0213, -0.05, 0.025],
                     [0.1, -0.05, 0.025]])


@pytest.mark.parametrize("points", [[], [0, 1], [0, 0, np.nan], [0, 0, np.inf],
                                    [0, 0, 1j], np.zeros((2, 1, 3))])
def test_projection_requires_finite_xyz_coordinates(points):
    m = mesh_from_arrays(*box(.2, .1, .05, 1))
    for project in (receiver_projections, project_to_surface, map_to_elements):
        with pytest.raises(ValueError, match="three finite coordinates"):
            project(points, m)


def test_projection_distinguishes_shared_points_from_opposite_walls():
    m = mesh_from_arrays(*box(.2, .1, .05, 4))
    targets = np.vstack([_box_edge_points(), [.11, -.06, .035], [0., 0., 0.],
                         [0., 0., 1e-10], [1e-10, .04, .03]])
    rows = receiver_projections(targets, m)
    assert all(isinstance(row, ReceiverProjection) for row in rows)
    assert [r.location for r in rows] == ["surface"] * 4 + ["outside", "inside", "inside",
                                                           "outside"]
    assert [i for i, r in enumerate(rows) if r.ambiguous] == [5]
    np.testing.assert_allclose(rows[4].delta, [-.01, .01, -.01])
    np.testing.assert_allclose(rows[6].point, [0., 0., .025])
    with pytest.warns(UserWarning, match="Microphones 4 and 5"):
        positions, elements, distances = project_to_surface(targets, m, verbose=False)
    np.testing.assert_array_equal([r.element for r in rows], elements)
    np.testing.assert_array_equal([r.distance for r in rows], distances)
    np.testing.assert_array_equal([r.point + 1e-9 * m.normals[r.element] for r in rows],
                                  positions)


def test_projection_separates_surface_roundoff_from_the_evaluation_offset():
    m = mesh_from_arrays(*box(.2, .1, .05, 4))
    p = _box_edge_points()[0]
    targets = p + np.array([[0., 0., dz] for dz in (-1e-9, np.spacing(p[2]), 1e-9)])
    rows = receiver_projections(targets, m)
    assert [r.location for r in rows] == ["inside", "surface", "outside"]
    np.testing.assert_allclose([r.point for r in rows], [p, p, p])


def test_open_mesh_reports_only_surface_contact():
    v, t = box(.2, .1, .05, 2)
    m = mesh_from_arrays(v, t[:-1])
    on, off = receiver_projections([m.centroids[0], np.zeros(3)], m)
    assert on.location == "surface"
    assert off.location == "unknown"


def test_projection_inside_sealed_cavity_is_inaccessible_from_outside():
    v, t = box(.2, .2, .2, 2)
    m = mesh_from_arrays(np.vstack((v, v / 2)), np.vstack((t, t + len(v))))
    row, = receiver_projections([.04, 0., 0.], m)
    assert row.location == "inside"
    np.testing.assert_allclose(row.point, [.05, 0., 0.])


def test_surface_receiver_weights_on_faces_edges_and_vertices():
    """Solid-angle fractions S of the elements under a surface point: 1/2 inside a face (also on an
    edge between two elements of a flat face), 1/4 on a 90-degree edge, 1/8 at a box vertex; weights
    s_j / (1 - S), so that the corrected value (1 + sum w) rep - sum w p_j is 2 rep - p_j inside an
    element. The limits agree with the solid angles at the evaluation point 1 nm above.
    """
    from stl2bem import surface_receivers
    from stl2bem.panels import solid_angle, tangent_solid_angle_fraction
    m = mesh_from_arrays(*box(0.2, 0.1, 0.05, 4))
    rec, (idx, w), _ = surface_receivers(_box_edge_points(), m, verbose=False)
    S = 1 - 1 / (1 + w.sum(axis=1))
    assert np.allclose(S, [0.5, 0.5, 0.25, 0.125], atol=1e-12)
    # inside an element: exactly 2 rep - p_j
    assert w[0].tolist()[:1] == [1.0] and np.all(w[0, 1:] == 0)
    v = m.verts[m.tris]
    tol = 1e-7 * float(np.linalg.norm(m.verts.max(0) - m.verts.min(0)))
    for r in range(len(rec)):
        j = np.unique(idx[r])
        u = m.normals[idx[r, 0]]
        q = rec[r] - 1e-9 * u
        lim = [tangent_solid_angle_fraction(q, u, v[t], m.normals[t], tol) for t in j]
        at_x = -solid_angle(rec[r], v[j, 0], v[j, 1], v[j, 2]) / (4 * np.pi)
        assert np.allclose(lim, at_x, atol=1e-6)


@pytest.mark.parametrize("adjoint", [True, False])
@pytest.mark.parametrize("coated_top", [False, True])
def test_corrected_value_on_an_edge_and_a_vertex_is_the_general_form(tmp_path, adjoint, coated_top):
    """On an edge or a vertex of the body the corrected value is (rep - sum_j s_j p_j) / (1 - S):
    rebuilt here from the plain representation at the same evaluation points and the element values
    of the touching elements.
    """
    from stl2bem import surface_receivers
    m = mesh_from_arrays(*box(0.2, 0.1, 0.05, 4))
    rec, (idx, w), _ = surface_receivers(_box_edge_points(), m, verbose=False)
    materials = {}
    if coated_top:
        materials = dict(rho=1.2, impedance=600 - 150j,
                         material_ids=(m.normals[:, 2] > 0).astype(int))
    doa = np.array([[0.48, -0.62, 0.62], [-0.3, 0.2, -0.93]])
    doa /= np.linalg.norm(doa, axis=1, keepdims=True)
    pts = chief_points(m, n=8, min_clearance=.020, use_gpu=False, verbose=False)
    assert len(pts) == 8

    def table(name, **kw):
        fn = tmp_path / f"{name}.h5"
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [1500.0], doa, str(fn),
                    chief_points=pts, backend="numpy", precision="double", verbose=False,
                    adjoint=adjoint, **materials, **kw)
        return load_table(fn).p[:, :, 0].astype(np.complex128)
    corr = table("corr", receivers=rec, receiver_elements=(idx, w))
    rep = table("rep", receivers=rec)
    pj = table("pj", panel_indices=idx.ravel()).reshape(*idx.shape, len(doa))
    scale = 1 + w.sum(axis=1)
    general = scale[:, None] * rep - np.einsum("rk,rkd->rd", w, pj)
    assert np.abs(corr - general).max() < 1e-6 * np.abs(corr).max()
    assert np.allclose(scale, [2.0, 2.0, 4 / 3, 8 / 7])


def _l_block(n=4):
    """L-shaped block: 0.2 x 0.2 x 0.12 m minus the quadrant x > 0, y > 0 (a concave edge along z
    at x = y = 0), n squares per 0.1 m and 5 along z, each split into two triangles.
    Returns (verts, tris).
    """
    xb, zb = np.array([-0.1, 0.0, 0.1]), np.array([-0.06, 0.06])
    cells = {(0, 0), (1, 0), (0, 1)}
    nodes = [np.concatenate([np.linspace(xb[i], xb[i + 1], n + 1)]) for i in range(2)]
    zn = np.linspace(zb[0], zb[1], 6)
    V, T = [], []

    def quad_grid(P, flip):
        base = sum(len(x) for x in V)
        nu, nw = P.shape[:2]
        V.append(P.reshape(-1, 3))
        idx = base + np.arange(nu * nw).reshape(nu, nw)
        a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
        t = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3),
                            np.stack([a, c, d], -1).reshape(-1, 3)])
        T.append(t[:, ::-1] if flip else t)
    for (i, j) in cells:
        X, Y = np.meshgrid(nodes[i], nodes[j], indexing="ij")
        for z, flip in ((zb[0], True), (zb[1], False)):  # bottom and top
            quad_grid(np.stack([X, Y, np.full_like(X, z)], -1), flip)
        for ax, side in ((0, 0), (0, 1), (1, 0), (1, 1)):  # side faces not shared with a cell
            nb = (i + (2 * side - 1), j) if ax == 0 else (i, j + (2 * side - 1))
            if nb in cells:
                continue
            u = nodes[j] if ax == 0 else nodes[i]
            U, Z = np.meshgrid(u, zn, indexing="ij")
            c0 = np.full_like(U, xb[i + side] if ax == 0 else xb[j + side])
            P = np.stack([c0, U, Z], -1) if ax == 0 else np.stack([U, c0, Z], -1)
            quad_grid(P, (ax == 0) == (side == 0))
    V = np.concatenate(V)
    key = np.round(V / 1e-10).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return V[first], inv.ravel()[np.concatenate(T)]


def test_projection_in_a_recess_between_two_faces():
    m = mesh_from_arrays(*_l_block())
    rows = receiver_projections([[.004, .004, .01], [.005, .004, .01], [0., 0., .01]], m)
    assert [r.location for r in rows] == ["outside", "outside", "surface"]
    assert [r.ambiguous for r in rows] == [True, False, False]
    np.testing.assert_allclose(rows[1].delta, [0., -.004, 0.], atol=1e-15)


def test_rotated_concave_edge_far_from_origin(tmp_path):
    from scipy.spatial.transform import Rotation
    from stl2bem import surface_receivers
    from stl2bem.chief import points_inside

    v, t = _l_block(1)
    rotation = Rotation.from_rotvec([.618, .212, .114]).as_matrix()
    shift = np.array([1e6, 7e5, 2.5e5])
    points = np.array([[0., 0., .0123], [0., 0., .06], [-.1, -.1, .06]]) @ rotation
    grid = np.array([[.6, .48, -.64], [.8, 0., .6]])
    tables = []
    for i, offset in enumerate((np.zeros(3), shift)):
        mesh = mesh_from_arrays(v @ rotation + offset, t)
        pos, weights, _ = surface_receivers(points + offset, mesh, verbose=False)
        assert not points_inside(pos, mesh.verts, mesh.tris, use_gpu=False).any()
        totals = weights[1].sum(axis=1)
        np.testing.assert_allclose(totals/(1 + totals), [.75, .375, .125], atol=1e-7)
        path = tmp_path / f"rotated{i}.h5"
        solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                    [58 * 343 / (2*np.pi)], grid, path, receivers=pos, receiver_elements=weights,
                    use_chief=False, backend="numpy", adjoint=True, precision="double",
                    verbose=False)
        tables.append(load_table(path).p[:, :, 0])
    reference = tables[0] * np.exp(58j * (grid @ shift))
    np.testing.assert_allclose(tables[1], reference, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("divisions, limits", [(4, ()), (1, (.3,)), (1, (.12, .06))])
def test_surface_contacts_after_binary_stl_rounding(tmp_path, divisions, limits):
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation
    from stl2bem import build_mesh, surface_receivers, write_stl
    from stl2bem.prep import refine_mesh

    v, t = box(.2, .1, .05, divisions)
    rotation = Rotation.from_rotvec([.618, .212, .114]).as_matrix()
    cad = v @ rotation + [.15, .05, 1.5]
    faces = np.vstack(([0, 0, 0], t)) if limits else t
    path = write_stl(tmp_path / "body.stl", cad[faces] * 1000)
    m = build_mesh(path, "mm", recenter="bbox", verbose=False)
    cad -= m.info["origin_shift"]
    stored = m.verts[cKDTree(m.verts).query(cad)[1]]
    edges = np.unique(np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0)

    def locations(p):
        return np.vstack((p, .73 * p[edges[:, 0]] + .27 * p[edges[:, 1]]))

    mic = np.vstack((locations(cad), locations(stored)))
    for limit in limits:
        m = refine_mesh(m, limit)
    rec, weights, _ = surface_receivers(mic, m, verbose=False)
    out = tmp_path / "contacts.h5"
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [1100., 3100.],
                np.eye(3), out, receivers=rec, receiver_elements=weights,
                use_chief=False, backend="numpy", precision="double", verbose=False)
    actual, expected = np.split(load_table(out).p, 2)
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize("resolve_seams", [False, True])
def test_refined_stl_contacts_across_a_gap(tmp_path, resolve_seams):
    from stl2bem import build_mesh, surface_receivers, write_stl
    from stl2bem.prep import refine_mesh

    gap = np.spacing(np.float32(10.))
    v, t = box(.125, .125, .125, 1, center=(10., 10., 10.))
    faces = np.vstack((v[t], v[t] + [0., 0., .125 + gap]))
    path = write_stl(tmp_path / "gap.stl", faces)
    m = build_mesh(path, "m", verbose=False)
    m = refine_mesh(refine_mesh(m, .1), .048)
    m = refine_mesh(m, .048)
    # Points close to a new midpoint and a new edge on the lower box.
    points = np.array([[1e-7, .0625, .0625], [.021, 1e-7, .0625],
                       [.03125, .03125, .0625 + .4 * gap], [.03125, .03125, .0625 + .6 * gap]])
    points += 10. - m.info["origin_shift"]
    rec, (idx, weights), _ = surface_receivers(points, m, verbose=False,
                                               resolve_seams=resolve_seams)
    np.testing.assert_allclose(rec[:, :2], points[:, :2], atol=1e-14, rtol=0)
    np.testing.assert_allclose(weights.sum(1), [1/3, 1., 1., 1.])
    lower = m.source_triangle_indices[idx] < len(t)
    assert lower[:3].all() and not lower[3].any()
    with pytest.raises(ValueError, match="surface offset reaches"):
        surface_receivers(points[2:], m, offset=2 * gap, verbose=False)


def test_concave_vertex_after_binary_stl_rounding():
    from scipy.spatial.transform import Rotation
    from stl2bem import surface_receivers

    v, t = _l_block(2)
    j = np.argmin(np.linalg.norm(v - [0., 0., .012], axis=1))
    rotation = Rotation.from_rotvec([.618, .212, .114]).as_matrix()
    stored = (v @ rotation * 1000).astype(np.float32).astype(float) * .001
    m = mesh_from_arrays(stored, t)
    x, (_, weights), _ = surface_receivers(stored[[j]], m, verbose=False)
    np.testing.assert_allclose(weights.sum(), 3., atol=1e-6)
    ray = (x[0] - stored[j]) @ rotation.T
    np.testing.assert_allclose(ray, np.array([1., 1., 0.]) * 1e-9 / np.sqrt(2), atol=1e-15)


def test_surface_offset_crossing_a_gap():
    from stl2bem import surface_receivers

    v, t = box(.2, .1, .05, 2)
    m = mesh_from_arrays(np.vstack([v, v + [0., 0., .05005]]), np.vstack([t, t + len(v)]))
    point = [[.0234, .0187, .025]]
    x, _, _ = surface_receivers(point, m, verbose=False)
    assert .025 < x[0, 2] < .02505
    for offset in (50e-6, 60e-6, .06):
        with pytest.raises(ValueError, match="surface offset reaches"):
            surface_receivers(point, m, offset=offset, verbose=False)


@pytest.mark.parametrize("adjoint", [False, True])
def test_zero_weight_does_not_change_the_receiver_operator(tmp_path, adjoint):
    m = mesh_from_arrays(*box(.2, .1, .05, 4))
    p = []
    for indices, weights in (([[33]], [[1.]]), ([[33, 0]], [[1., 0.]])):
        path = tmp_path / f"weights{len(p)}.h5"
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [3100.],
                    np.eye(3), path, receivers=m.centroids[[33]] + 1e-9 * m.normals[[33]],
                    receiver_elements=(indices, weights), adjoint=adjoint,
                    use_chief=False, backend="numpy", precision="double", verbose=False)
        p.append(load_table(path).p)
    np.testing.assert_array_equal(*p)


def test_surface_receivers_on_a_concave_edge_and_vertex():
    """On a concave edge the evaluation point along the normal of one face would lie on the other
    face; it moves along the bisector of the open side instead, and S is the interior solid-angle
    fraction of the tangent cone: 3/4 on the 90-degree concave edge, 3/8 where it meets the top face
    (two convex edges and the concave one), 1/4 and 1/8 at the convex edge and vertex. The
    evaluation points lie outside the body, the corrected value on the concave edge agrees with the
    value 1 mm beside it.
    """
    from stl2bem import surface_receivers
    from stl2bem.chief import points_inside
    m = mesh_from_arrays(*_l_block())
    assert m.info["open_edges"] == 0 and m.info["winding_consistent"]
    pts = np.array([[0.0, 0.0, 0.0123], [0.0, 0.0, 0.06], [-0.1, -0.1, 0.0071], [-0.1, -0.1, 0.06],
                    [0.0, 0.001, 0.0123], [0.001, 0.0, 0.0123]])
    rec, (idx, w), _ = surface_receivers(pts, m, verbose=False)
    S = 1 - 1 / (1 + w.sum(axis=1))
    assert np.allclose(S[:4], [0.75, 0.375, 0.25, 0.125], atol=1e-12)
    assert not points_inside(rec, m.verts, m.tris, use_gpu=False).any()
    d = np.linalg.norm(closest_points_on_triangles(rec[0],
                                                   *(m.verts[m.tris[:, k]] for k in range(3)))
                       - rec[0], axis=1)
    assert np.isclose(d.min(), 1e-9, rtol=1e-3)  # 1 nm from the surface, not on a face
    doa = np.array([[0.6, 0.48, -0.64]])
    doa /= np.linalg.norm(doa)
    fn = "concave.h5"
    import os
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        fn = os.path.join(tmp, fn)
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [700.0], doa, fn,
                    chief_points=chief_points(m, n=8, seed=0, use_gpu=False, verbose=False),
                    receivers=rec, receiver_elements=(idx, w), backend="numpy", precision="double",
                    verbose=False)
        p = load_table(fn).p[:, 0, 0].astype(np.complex128)
    assert abs(p[0] - p[4]) < 0.05 * abs(p[4]) and abs(p[0] - p[5]) < 0.05 * abs(p[5])


@pytest.mark.parametrize("order", [1, 3, 7])
@pytest.mark.parametrize("adjoint", [False, True])
def test_surface_quadrature_nodes(tmp_path, order, adjoint):
    """Probe each node from both sides in the plane of a triangle."""
    from stl2bem import surface_receivers

    m = mesh_from_arrays(*box(.16, .16, .16, 4))
    j = 44
    nodes = Elements(Backend("numpy"), m.verts, m.tris, m.centroids, m.normals, m.areas,
                     dyn_quad=order, real_dtype=np.float64).qp[:, j]
    dx = np.array([1e-6, 0, 0])
    pts = np.vstack([nodes, nodes - dx, nodes + dx, m.centroids[j]])
    rec, weights, _ = surface_receivers(pts, m, verbose=False)
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [1000.], np.eye(3))
    kw = dict(backend="numpy", use_chief=False, precision="double", dyn_quad=order,
              verbose=False, adjoint=adjoint)
    path = tmp_path / "surface.h5"
    solve_table(*args, path, receivers=rec, receiver_elements=weights, **kw)
    p = load_table(path).p
    center, left, right = np.split(p[:-1], 3)
    np.testing.assert_allclose(center, (left + right) / 2, atol=5e-7, rtol=0)
    solve_table(*args, path, panel_indices=[j], **kw)
    np.testing.assert_allclose(p[-1], load_table(path).p[0], atol=5e-7, rtol=0)


@pytest.mark.parametrize("solver", ["direct", "iterative"])
def test_surface_centroid_with_impedance(tmp_path, solver):
    """The double-layer surface limit retains the single-layer contribution."""
    from stl2bem import surface_receivers

    m = mesh_from_arrays(*box(.1, .1, .1, 2))
    indices = [2, 7, 30]
    rec, weights, _ = surface_receivers(m.centroids[indices], m, verbose=False)
    path = tmp_path / "impedance.h5"
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [800.], np.eye(3), path)
    kw = dict(backend="numpy", solver=solver, use_chief=False, precision="double",
              verbose=False, adjoint=False, impedance=500, rho=1.2, tol=1e-9,
              check_pressure=solver == "iterative", budget_mb=.001)
    solve_table(*args, receivers=rec, receiver_elements=weights, **kw)
    surface = load_table(path).p
    solve_table(*args, panel_indices=indices, **kw)
    np.testing.assert_allclose(surface, load_table(path).p, atol=1e-6, rtol=0)


@pytest.mark.parametrize("gap, expected", [(.00035, "0.35"), (.00030000001, "0.30000001")])
def test_snap_distance_precision(gap, expected):
    mesh = mesh_from_arrays(*box(.1, .1, .1, 1))
    target = mesh.centroids[0] + gap * mesh.normals[0]
    with pytest.raises(ValueError) as error:
        map_to_elements(target, mesh, max_dist=.0003, verbose=False)
    message = str(error.value)
    assert f"{expected} mm from the closest free element centroid (limit 0.3 mm)" in message


def test_surface_receiver_limits(tmp_path):
    from stl2bem import surface_receivers
    from stl2bem.panels import auto_panel_targets

    m = mesh_from_arrays(*box(.1, .1, .1, 1))
    for offset in (0., -1e-9, np.nan, np.inf):
        for project in (project_to_surface, surface_receivers):
            with pytest.raises(ValueError, match="offset"):
                project(m.centroids[:1], m, offset=offset, verbose=False)
    for n in (0, 13):
        with pytest.raises(ValueError, match="automatic"):
            auto_panel_targets(m, n=n)
    assert len(np.unique(auto_panel_targets(m, n=12), axis=0)) == 12
    with pytest.raises(ValueError, match="distinct"):
        map_to_elements(np.vstack([m.centroids, [.05, .049, .049]]), m, max_dist=.001)
    for project in (map_to_elements, project_to_surface, surface_receivers):
        with pytest.raises(ValueError, match="receiver 1") as error:
            project([m.centroids[0], [.7, .2, 0]], m, verbose=False)
        assert "CAD" not in str(error.value)
    rec, weights, _ = surface_receivers(m.centroids[:1], m, verbose=False)
    with pytest.raises(ValueError, match="analytic"):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [200.], np.eye(3),
                    tmp_path / "surface.h5", receivers=rec, receiver_elements=weights,
                    backend="numpy", integration="centroid", verbose=False)
