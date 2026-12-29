"""Plane-wave evaluation from receiver rows at additional angles."""

import csv

import h5py
import numpy as np
import pytest

import stl2bem as bem
from stl2bem.run import main
from stl2bem.shapes import icosphere


@pytest.fixture
def mesh():
    return bem.mesh_from_arrays(*icosphere(.1, 1))


def system(mesh, freqs=(0, 600, 1715)):
    return mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas, freqs


def receivers(mesh, kind):
    if kind == "element":
        return dict(panel_indices=[2, 5])
    if kind == "field":
        return dict(receivers=.22 * np.eye(3))
    edge = mesh.verts[mesh.tris[3, :2]].mean(axis=0)
    mics = np.vstack((mesh.verts[1], edge, mesh.centroids[12]))
    pos, elements, _ = bem.surface_receivers(mics, mesh, verbose=False)
    return dict(receivers=pos, receiver_elements=elements)


def test_far_receivers(mesh, tmp_path):
    from stl2bem.analysis import free_field

    az, el = [31., 71., 220., 307.], [-40., 0., 20.]
    grid = bem.direction_grid(az, el)
    rec = np.array([[1000., 700., 250.], [-35., 200., 33.]])
    a, b = tmp_path / "single.h5", tmp_path / "double.h5"
    options = dict(receivers=rec, backend="numpy", use_chief=False, verbose=False)
    args = (*system(mesh, [3166.]), grid)
    bem.solve_table(*args, a, precision="single", save_adjoint=True, **options)
    bem.solve_table(*args, b, precision="double", adjoint=True, **options)
    ref = bem.load_table(b)
    np.testing.assert_allclose(bem.load_table(a).p, ref.p, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(bem.evaluate_directions(a, az, el).p, ref.p, rtol=1e-4, atol=1e-5)
    path = tmp_path / "free.h5"
    bem.write_free_field(rec, grid, ref.freqs, path, verbose=False)
    np.testing.assert_allclose(bem.load_table(path).p, free_field(ref).p, rtol=1e-6)


@pytest.mark.parametrize("precision", ["single", "double"])
def test_rounded_wave_direction(tmp_path, precision):
    from stl2bem.analysis import free_field

    mesh = bem.mesh_from_arrays(*icosphere(.01, 2))
    grid = np.array([[.6, .8, 0]], np.float32)
    unit = grid.astype(float)
    unit /= np.linalg.norm(unit)
    rec = unit * 100.
    hz = [20000.]
    args = (*system(mesh, hz), grid)
    file = tmp_path / "rounded.h5"
    options = dict(precision=precision, backend="numpy", receivers=rec,
                   use_chief=False, verbose=False, save_adjoint=True)
    bem.solve_table(*args, file, **options)
    bem.solve_table(*args, file, resume=True, **options)
    table = bem.load_table(file)
    np.testing.assert_array_equal(table.doa, grid)
    k = 2 * np.pi * hz[0] / 343
    ref = bem.rigid_sphere(k, .01, rec, grid)
    np.testing.assert_allclose(table.p[:, :, 0], ref, atol=1e-5, rtol=0)
    az = np.degrees(np.arctan2(unit[0, 1], unit[0, 0]))
    np.testing.assert_allclose(bem.evaluate_directions(file, [az]).p, table.p, atol=1e-6)
    field = tmp_path / "free.h5"
    bem.write_free_field(rec, grid, hz, field, verbose=False)
    expected = np.exp(1j * k * 100.)
    for p in (bem.load_table(field).p, free_field(table).p, free_field(table, doa=grid).p):
        np.testing.assert_allclose(p, expected, atol=1e-7, rtol=0)
    with h5py.File(file, "r+") as f:
        del f.attrs["normalized_directions"]
    with pytest.raises(ValueError, match="direction normalization"):
        bem.solve_table(*args, file, resume=True, **options)


def test_unused_vertices(mesh, tmp_path):
    origin = np.array([1000., 700., 250.])
    verts = np.vstack([mesh.verts + origin, np.zeros(3), [1e8, 0., 0.]])
    tris = np.vstack([mesh.tris, [len(verts)-1] * 3])
    moved = bem.mesh_from_arrays(verts, tris)
    centered = bem.mesh_from_arrays(verts, tris, recenter="bbox")
    np.testing.assert_allclose(centered.info["origin_shift"], origin)
    np.testing.assert_allclose(centered.centroids, mesh.centroids, atol=1e-12)
    grid = bem.direction_grid([81., 220.], [-20., 40.])
    path = tmp_path / "moved.h5"
    kw = dict(panel_indices=[0, 1], backend="numpy", verbose=False)
    bem.solve_table(*system(moved), grid, path, precision="single", **kw)
    with h5py.File(path) as f:
        np.testing.assert_allclose(f["operator_origin"][:], origin)
        assert len(f["chief_points"]) > 0
    ref = tmp_path / "centered.h5"
    bem.solve_table(*system(mesh), grid, ref, precision="double", **kw)
    table = bem.load_table(ref)
    phase = np.exp((2j*np.pi/343) * (grid @ origin)[:, None] * table.freqs)
    np.testing.assert_allclose(bem.load_table(path).p, table.p * phase, atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize("solver", ["direct", "iterative"])
@pytest.mark.parametrize("move", [0., 3000.])
def test_separated_bodies_keep_coordinates_and_phases(tmp_path, mesh, solver, move):
    centers = np.array([[1000., 700., 250.], [-1000., -700., -250.]]) + move
    v = np.vstack([mesh.verts + c for c in centers])
    t = np.vstack((mesh.tris, mesh.tris + len(mesh.verts)))
    m = bem.mesh_from_arrays(v, t)
    az, el = [13., 81., 203., 307.], [-40., 0., 20.]
    args = (*system(m, (730., 3100.)), bem.direction_grid(az, el))
    faces = m.verts[m.tris[[0, len(mesh.tris)]]]
    points = np.vstack([faces[:, 0], faces[:, :2].mean(1), faces.mean(1)])
    x, weights, _ = bem.surface_receivers(points, m, verbose=False)
    opts = dict(receivers=x, receiver_elements=weights, chief_points=centers,
                verbose=False, backend="numpy")
    ref, path = tmp_path / "direct.h5", tmp_path / "single.h5"
    bem.solve_table(*args, ref, adjoint=False, precision="double", **opts)
    opts.update(adjoint=True, precision="single", solver=solver, save_adjoint=True)
    bem.solve_table(*args, path, **opts)
    bem.solve_table(*args, path, resume=True, **opts)
    with h5py.File(path) as f:
        assert f["adjoint/points"].dtype == np.float64
        assert f["adjoint/rows"].dtype == np.complex64
        assert ("operator_origin" in f) == bool(move)
    expected = bem.load_table(ref).p
    np.testing.assert_allclose(bem.load_table(path).p, expected, atol=1e-5, rtol=1e-3)
    for dtype in ("stored", "double"):
        result = bem.evaluate_directions(path, az, el, precision=dtype, doa_chunk=5)
        assert result.attrs["evaluation_precision"] == ("single" if dtype == "stored" else dtype)
        np.testing.assert_allclose(result.p, expected, atol=1e-5, rtol=1e-3)
    with h5py.File(path, "r+") as f:
        del f.attrs["coordinate_precision"]
    with pytest.raises(ValueError, match="coordinate_precision"):
        bem.solve_table(*args, path, resume=True, **opts)
    with pytest.raises(ValueError, match="precision"):
        bem.evaluate_directions(path, az, el)


@pytest.mark.parametrize("backend", ["numpy", "cupy"])
def test_thin_plate_against_svd(tmp_path, backend):
    from stl2bem.backend import gpu_available
    from stl2bem.kernels import Elements, double_layer
    from stl2bem.shapes import box

    if backend == "cupy" and not gpu_available()[0]:
        pytest.skip("no usable GPU")
    m = bem.mesh_from_arrays(*box(.2, .1, .0001, (6, 3, 1)))
    pts = np.array([[0., 0., 0.], [.023, .012, 0.]])
    mic = np.array([[.04, 0., .02], [-.011, -.015, .1]])
    az, el = np.arange(-180, 180, 30), [0., 27.]
    grid = bem.direction_grid(az, el)
    freqs = [837.3, 849.]
    elements = Elements(bem.Backend("numpy"), *system(m)[:5], real_dtype=np.float64)
    targets = np.vstack([m.centroids, pts])
    goal = []
    for hz in freqs:
        k = 2 * np.pi * hz / 343
        a = double_layer(k, targets, elements, np.complex128)
        np.fill_diagonal(a, .5)
        b = np.exp(1j * k * (targets @ grid.T))
        x = np.linalg.lstsq(a, b, rcond=None)[0]
        field = double_layer(k, mic, elements, np.complex128)
        goal.append(np.exp(1j * k * (mic @ grid.T)) - field @ x)
    expected = np.stack(goal, axis=-1)
    for adjoint in (True, False):
        path = tmp_path / f"plate-{adjoint}.h5"
        args = (*system(m, freqs), grid, path)
        opts = dict(backend=backend, precision="single", receivers=mic, chief_points=pts,
                    integration="analytic", adjoint=adjoint, save_adjoint=adjoint, verbose=False)
        bem.solve_table(*args, **opts)
        bem.solve_table(*args, resume=True, **opts)
        np.testing.assert_allclose(bem.load_table(path).p, expected, rtol=1e-3, atol=1e-5)
        if adjoint:
            result = bem.evaluate_directions(path, az, el, backend=backend)
            np.testing.assert_allclose(result.p, expected, rtol=1e-3, atol=1e-5)
            assert result.attrs["evaluation_precision"] == "double"
            with h5py.File(path, "r+") as f:
                assert f.attrs["matrix_precision"] == "double"
                assert f["adjoint/rows"].dtype == np.complex128
                del f.attrs["matrix_precision"]
            with pytest.raises(ValueError, match="matrix_precision"):
                bem.load_table(path)
            with pytest.raises(ValueError, match="matrix_precision"):
                bem.solve_table(*args, resume=True, **opts)
            with pytest.raises(ValueError, match="precision"):
                bem.evaluate_directions(path, az, el)


@pytest.mark.parametrize("backend", ["numpy", "cupy"])
def test_burton_miller_shells(tmp_path, backend):
    """A separate large body must not set the coupling for a small one."""
    from stl2bem.backend import gpu_available

    if backend == "cupy" and not gpu_available()[0]:
        pytest.skip("no usable GPU")
    a, t = icosphere(.001, 1)
    b, u = icosphere(.1, 1)
    m = bem.mesh_from_arrays(np.vstack([a, b + [0., .35, 0.]]), np.vstack([t, u + len(a)]))
    hz = [0., 1., 343 * 5 / (2 * np.pi), 1715.]
    az = [18., 38., 82., 145.]
    opts = dict(panel_indices=[1, 12, len(t) + 8], verbose=False, formulation="burton-miller",
                precision="double", integration="near")
    path, ref = tmp_path / "two.h5", tmp_path / "direct.h5"
    args = (*system(m, hz), np.eye(3), path)
    bem.solve_table(*args, adjoint=True, save_adjoint=True, backend=backend, **opts)
    with h5py.File(path, "r+") as f:
        lengths = f["bm_length_m"][:]
        np.testing.assert_allclose(lengths[:len(t)], np.sqrt(m.areas[:len(t)].sum() / np.pi))
        np.testing.assert_allclose(lengths[len(t):], 100 * lengths[:len(t)])
        f["freq_done"][1] = 0
    bem.solve_table(*args, adjoint=True, save_adjoint=True, backend=backend, resume=True, **opts)
    bem.solve_table(*system(m, hz), bem.direction_grid(az, [0.]), ref, adjoint=False,
                    backend="numpy", **opts)
    p = bem.evaluate_directions(path, az, backend=backend, doa_chunk=2).p
    np.testing.assert_allclose(p, bem.load_table(ref).p, atol=2e-6, rtol=2e-6)
    with h5py.File(path, "r+") as f:
        f["bm_length_m"][0] *= 2
    with pytest.raises(ValueError, match="Burton-Miller"):
        bem.evaluate_directions(path, az, backend=backend)
    with pytest.raises(ValueError, match="Burton-Miller"):
        bem.solve_table(*args, adjoint=True, save_adjoint=True, backend=backend,
                        resume=True, **opts)


@pytest.mark.parametrize("backend", ["numpy", "cupy"])
@pytest.mark.parametrize("staggered", [False, True])
def test_burton_miller_opposing_faces(tmp_path, backend, staggered):
    from scipy.spatial.transform import Rotation
    from stl2bem.backend import gpu_available
    from stl2bem.shapes import box

    if backend == "cupy" and not gpu_available()[0]:
        pytest.skip("no usable GPU")
    gap = 1e-6
    v, t = box(.1, .075, .012, (2, 2, 1))
    offset = np.array([0., 0., .012 + gap])
    rotation = np.eye(3)
    if staggered:
        # A seven-point quadrature node nearly faces the opposite centroid.
        offset += (.470142064105115 - 1/3) * np.array([.1, .0375, 0.]) + [gap, 0., 0.]
        rotation = Rotation.from_rotvec([.25, .35, .56]).as_matrix()
    xyz = np.vstack((v, v + offset)) - [0., 0., .5 * offset[2]]
    m = bem.mesh_from_arrays(xyz @ rotation, np.vstack((t, t + len(v))))
    az, el = np.arange(0, 360, 30), [-20., 0., 36.]
    args = (*system(m, [0., 200., 1000., 1800.]), bem.direction_grid(az, el))
    rec = np.array([[.101, .03, 0.], [-.105, .02, .005], [.04, .03, .13], [0., 0., .129]])
    opts = dict(receivers=rec @ rotation, formulation="burton-miller", dyn_quad=3, verbose=False)
    path, ref = tmp_path / "gap.h5", tmp_path / "ref.h5"
    bem.solve_table(*args, ref, precision="double", backend="numpy", adjoint=False, **opts)
    expected = bem.load_table(ref).p
    opts.update(precision="single", backend=backend, save_adjoint=True)
    bem.solve_table(*args, path, **opts)
    with h5py.File(path, "r+") as f:
        assert f.attrs["integration"] == "near"
        assert f.attrs["matrix_precision"] == "double"
        assert f["adjoint/rows"].dtype == np.complex128
        f["freq_done"][-1] = 0
    bem.solve_table(*args, path, integration="near", resume=True, **opts)
    np.testing.assert_allclose(bem.load_table(path).p, expected, rtol=1e-3, atol=1e-5)
    repeated = bem.evaluate_directions(path, az, el, backend=backend)
    np.testing.assert_allclose(repeated.p, expected, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("tilted", [False, True])
@pytest.mark.parametrize("backend", ["numpy", "cupy"])
def test_burton_miller_local_gap(tmp_path, tilted, backend):
    """One nearby edge or one overlapping cell can affect exterior receivers."""
    from scipy.spatial.transform import Rotation
    from stl2bem.backend import gpu_available
    from stl2bem.shapes import box

    if backend == "cupy" and not gpu_available()[0]:
        pytest.skip("no usable GPU")
    gap = 1e-5
    if tilted:
        a, t = box(.1, .1, .012, 1)
        b, u = box(.02, .02, .02, 1)
        b = Rotation.from_euler("y", 45, degrees=True).apply(b)
        edge = b[b[:, 2].argmin()]
        target = np.array([.1/6, -.1/6, .006])
        b += target + [-edge[0], 0., gap - edge[2]]
        rec = [target + [.008, .004, .001], target + [0., 0., .04]]
    else:
        # Only two of the 252 triangles on each box face the other box.
        a, t = box(.1, .1, .012, (7, 7, 1))
        offset = .1 - .1/7 + gap/2
        b, u = a + [offset, offset, .012 + gap], t
        rec = [[.042, .042, .006 + gap/2], [.05001, .042, .006 + gap/2]]
    rot = Rotation.from_rotvec([.91, -.63, .84])
    m = bem.mesh_from_arrays(rot.apply(np.vstack([a, b])), np.vstack([t, u + len(a)]))
    args = (*system(m, [1000.]), np.eye(3))
    opts = dict(receivers=rot.apply(rec), formulation="burton-miller", verbose=False)
    path, ref = tmp_path / "auto.h5", tmp_path / "near.h5"
    bem.solve_table(*args, ref, backend="numpy", adjoint=False, integration="near",
                    precision="double", **opts)
    bem.solve_table(*args, path, backend=backend, adjoint=True, precision="single", **opts)
    with h5py.File(path) as f:
        assert f.attrs["integration"] == "near"
        assert f.attrs["matrix_precision"] == "double"
    np.testing.assert_allclose(bem.load_table(path).p, bem.load_table(ref).p, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("offset, order", [(0., 1), (.004, 3), (.004, 7)])
def test_opposite_faces_across_gap(tmp_path, offset, order):
    from stl2bem.shapes import box

    v, t = box(.2, .1, .03, (6, 3, 1))
    centers = np.array([[0., 0., -.01525], [offset, 0., .01525]])
    m = bem.mesh_from_arrays(np.vstack([v + c for c in centers]), np.vstack([t, t + len(v)]))
    az, el = np.arange(-180, 180, 30), [0., 27.]
    args = (*system(m, [897.5, 1100.]), bem.direction_grid(az, el))
    opts = dict(backend="numpy", chief_points=centers, dyn_quad=order, verbose=False,
                receivers=[[.04, 0., .04], [-.011, -.015, .1]])
    ref, path = tmp_path / "ref.h5", tmp_path / "gap.h5"
    bem.solve_table(*args, ref, integration="near", adjoint=False, precision="double", **opts)
    expected = bem.load_table(ref).p
    bem.solve_table(*args, path, precision="single", save_adjoint=True, **opts)
    result = bem.load_table(path)
    assert result.attrs["integration"] == "near"
    assert ("matrix_precision" in result.attrs) == (offset == 0.)
    np.testing.assert_allclose(result.p, expected, rtol=1e-3, atol=1e-5)
    again = bem.evaluate_directions(path, az, el)
    np.testing.assert_allclose(again.p, expected, rtol=1e-3, atol=1e-5)
    with pytest.raises(ValueError, match="cannot resume"):
        bem.solve_table(*args, path, precision="single", save_adjoint=True,
                        resume=True, integration="analytic", **opts)


@pytest.mark.parametrize("backend", ["numpy", "cupy"])
@pytest.mark.parametrize("use_chief", [True, False])
def test_thin_plate_near_a_sphere(tmp_path, backend, use_chief):
    from scipy.spatial.transform import Rotation
    from stl2bem.backend import gpu_available
    from stl2bem.shapes import box

    if backend == "cupy" and not gpu_available()[0]:
        pytest.skip("no usable GPU")
    v, t = icosphere(.1, 2)
    b, s = box(.2, .1, .0005, (6, 3, 1))
    rotation = Rotation.from_rotvec([.618, .212, .114]).as_matrix()
    m = bem.mesh_from_arrays(np.vstack([v, b @ rotation + [.5, .35, .125]]),
                             np.vstack([t, s + len(v)]))
    face = m.verts[m.tris[len(t)]]
    mic = np.vstack([face[0], face[:2].mean(0), face.mean(0)])
    x, w, _ = bem.surface_receivers(mic, m, verbose=False)
    az, el = np.arange(0., 360., 10.), np.arange(-80., 81., 20.)
    args = (*system(m, (20 * 343 / (2*np.pi),)), bem.direction_grid(az, el))
    opts = dict(receivers=x, receiver_elements=w, verbose=False, use_chief=use_chief)
    if use_chief:
        pts = bem.chief_points(m, n=20, k_max=20., seed=0, use_gpu=False, verbose=False)
        assert len(pts) == 20
        opts["chief_points"] = pts
    ref = tmp_path / "reference.h5"
    bem.solve_table(*args, ref, backend="numpy", adjoint=False, precision="double", **opts)
    goal = bem.load_table(ref).p
    for adjoint in (True, False):
        path = tmp_path / f"table{adjoint}.h5"
        bem.solve_table(*args, path, backend=backend, precision="single", adjoint=adjoint,
                        save_adjoint=adjoint, budget_mb=4., **opts)
        with h5py.File(path) as f:
            assert f.attrs["coordinate_precision"] == "double"
        np.testing.assert_allclose(bem.load_table(path).p, goal, atol=1e-5, rtol=1e-3)
        if adjoint:
            again = bem.evaluate_directions(path, az, el, backend=backend, doa_chunk=17)
            np.testing.assert_allclose(again.p, goal, atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize("kind", ["element", "field", "surface"])
@pytest.mark.parametrize("method", ["direct", "iterative", "burton-miller"])
def test_translated_rows(mesh, tmp_path, kind, method):
    shift = np.array([1000., 700., 250.])
    moved = bem.mesh_from_arrays(mesh.verts + shift, mesh.tris)
    az, el = [31., 71., 220., 307.], [-40., 0., 20.]
    grid = bem.direction_grid(az, el)
    receiver = receivers(mesh, kind)
    if kind == "surface":
        receiver["receivers"] += shift
    options = dict(**receiver, backend="numpy", verbose=False, adjoint=True)
    if method == "burton-miller":
        options.update(formulation=method)
    else:
        options.update(chief_points=shift[None], integration="near")
    path, ref = tmp_path / "rows.h5", tmp_path / "double.h5"
    args = (*system(moved, (0., 1300.)), grid)
    bem.solve_table(*args, ref, precision="double", **options)
    opts = dict(precision="single", save_adjoint=True, **options)
    if method == "iterative":
        opts.update(solver="iterative", krylov="lsqr")
    bem.solve_table(*args, path, **opts)
    bem.solve_table(*args, path, resume=True, **opts)
    result = bem.load_table(path)
    np.testing.assert_array_equal(result.doa, grid)
    np.testing.assert_allclose(result.p, bem.load_table(ref).p, atol=1e-5, rtol=1e-3)
    for precision in ("stored", "double"):
        again = bem.evaluate_directions(path, az, el, precision=precision, doa_chunk=5)
        np.testing.assert_allclose(again.p, result.p, atol=4e-6, rtol=1e-5)
    with h5py.File(path, "r+") as f:
        f["operator_origin"][0] -= 1.
    with pytest.raises(ValueError, match="adjoint geometry"):
        bem.evaluate_directions(path, az, el)
    with pytest.raises(ValueError, match="operator_origin"):
        bem.solve_table(*args, path, resume=True, **opts)


@pytest.mark.parametrize("kind", ["element", "field", "surface"])
@pytest.mark.parametrize("options", [
    dict(precision="single", use_chief=False),
    dict(precision="double", chief_points=np.zeros((1, 3))),
    dict(precision="mixed", use_chief=False),
    dict(precision="double", normalized_admittance=.25, use_chief=False),
    dict(precision="double", formulation="burton-miller", use_chief=False),
    dict(precision="mixed", solver="iterative", use_chief=False),
    dict(precision="double", solver="iterative", chief_points=np.zeros((1, 3)),
         krylov="lsqr"),
])
def test_evaluate_directions(mesh, tmp_path, options, kind):
    a, b = tmp_path / "one.h5", tmp_path / "more.h5"
    az, el = [31., 70., 135., 260.], [-30., 0., 75.]
    cfg = dict(**receivers(mesh, kind), **options, backend="numpy", tol=1e-8, verbose=False)
    bem.solve_table(*system(mesh), np.eye(3)[:1], a, save_adjoint=True, **cfg)
    bem.solve_table(*system(mesh), bem.direction_grid(az, el), b, adjoint=True, **cfg)
    expected = bem.load_table(b)
    result = bem.evaluate_directions(a, az, el, doa_chunk=5)
    np.testing.assert_allclose(result.doa, expected.doa, atol=1e-7)
    np.testing.assert_array_equal(result.positions, expected.positions)
    np.testing.assert_array_equal(result.freqs, expected.freqs)
    atol = 3e-6 if options["precision"] == "single" else 2e-7
    np.testing.assert_allclose(result.p, expected.p, atol=atol, rtol=0)
    np.testing.assert_array_equal(result.p[:, :, 0], 1)
    with h5py.File(b) as f:
        assert "adjoint" not in f and "save_adjoint" not in f.attrs
    with pytest.raises(ValueError, match="save_adjoint"):
        bem.evaluate_directions(b, az)


@pytest.mark.parametrize("n, chief, bm", [(16383, 0, True), (16384, 0, False),
                                         (16384, 1, False), (17134, 20, False)])
@pytest.mark.parametrize("single, wide", [(False, False), (True, False), (True, True)])
def test_adjoint_storage(n, chief, bm, single, wide, tmp_path):
    from stl2bem.adjoint import _prepare_rows, _storage_bytes, _store_rows

    real = np.float32 if single and not wide else np.float64
    dtype = np.complex64 if single else np.complex128
    xyz = np.zeros((n, 3), real)
    interior = np.zeros((chief, 3), real) if chief else None
    with h5py.File(tmp_path / "storage.h5", "w") as f:
        f["freqs"] = [0., 500., 1000.]
        ds = _prepare_rows(f, True, xyz, xyz if bm else None, interior, xyz[:2],
                           np.ones(2, real), real, dtype)
        for index in [1, 2]:
            _store_rows(ds, index, np.ones((2, n + chief), dtype), n, 1.)
        f.flush()
        used = sum(v.id.get_storage_size() for v in f["adjoint"].values())
        assert used == _storage_bytes(n, chief, 2, 2, single, bm, wide=wide)
        assert used < 1.01 * (2 * ds[1].nbytes + xyz.nbytes * (1 + int(bm)))


@pytest.mark.parametrize("options", [
    dict(precision="single", chief_points=np.zeros((1, 3))),
    dict(precision="single", formulation="burton-miller", use_chief=False),
    dict(precision="mixed", use_chief=False),
    dict(precision="double", use_chief=False),
])
def test_evaluation_precision(mesh, tmp_path, options):
    path = tmp_path / "rows.h5"
    bem.solve_table(*system(mesh), np.eye(3), path, backend="numpy", save_adjoint=True,
                    **receivers(mesh, "surface"), **options, verbose=False)
    az, el = [15, 91, 207], [-15, 45]
    grid = bem.direction_grid(az, el)
    stored = bem.evaluate_directions(path, az, el)
    out = bem.evaluate_directions(path, az, el, precision="double", doa_chunk=2)
    assert stored.p.dtype == np.complex64
    assert out.p.dtype == np.complex128
    assert out.attrs["solver_precision"] == options["precision"]
    assert out.attrs["evaluation_precision"] == "double"
    arithmetic = "single" if options["precision"] == "single" else "double"
    assert stored.attrs["evaluation_precision"] == arithmetic
    np.testing.assert_array_equal(out.p[:, :, 0], 1.)
    with h5py.File(path) as f:
        g = f["adjoint"]
        centers = g["points"][:].astype(float)
        rec = g["receivers"][:].astype(float)
        weights = g["scale"][:].astype(float)
        for j, hz in enumerate(out.freqs[1:], 1):
            k = 2 * np.pi * hz / f.attrs["c_sound"]
            wave = np.exp(1j * k * (centers @ grid.T))
            if "normals" in g:
                wave *= 1 + g["normals"][:].astype(float) @ grid.T
            expected = g["rows"][j].astype(complex) @ wave
            expected += weights[:, None] * np.exp(1j * k * (rec @ grid.T))
            np.testing.assert_allclose(out.p[:, :, j], expected, atol=1e-12, rtol=0)
    for precision in ("single", "mixed", None, 0):
        with pytest.raises(ValueError, match="precision"):
            bem.evaluate_directions(path, az, precision=precision)


def test_cancellation_in_saved_rows(mesh, tmp_path):
    path = tmp_path / "rows.h5"
    bem.solve_table(*system(mesh, (600,)), np.eye(3), path, backend="numpy", save_adjoint=True,
                    panel_indices=[0], precision="single", use_chief=False, verbose=False)
    with h5py.File(path, "r+") as f:
        g = f["adjoint"]
        k = 2 * np.pi * 600 / f.attrs["c_sound"]
        # Two large contributions with nearly opposite phases at azimuth zero.
        phase = np.exp(1j * k * g["points"][:2, 0].astype(float))
        row = np.zeros(len(mesh.tris), np.complex64)
        row[:2] = [1.e5, -1.e5 * phase[0] / phase[1]]
        g["rows"][0, 0] = row
    result = bem.evaluate_directions(path, 0, precision="double")
    assert result.p.dtype == np.complex128
    expected = row[0] * phase[0] + row[1] * phase[1]
    assert abs(expected) < .01
    np.testing.assert_allclose(result.p, expected, atol=5.e-10, rtol=0)


@pytest.mark.parametrize("precision", ["stored", "double"])
def test_evaluate_csv(mesh, tmp_path, precision):
    path, out = tmp_path / "rows.h5", tmp_path / "extra.csv"
    with pytest.raises(bem.FrequencyLimitReached):
        bem.solve_table(*system(mesh), np.eye(3), path, save_adjoint=True, panel_indices=[0, 3],
                        backend="numpy", precision="double", verbose=False, use_chief=False,
                        max_frequencies=1)
    original = path.read_bytes()
    args = ["evaluate", str(path), "--azimuths", "5", "45", "--elevations", "-30", "15",
            "--doa_chunk", "3", "--csv", str(out)]
    if precision == "double":
        args.extend(["--precision", "double"])
    with pytest.raises(SystemExit, match="incomplete"):
        main(args)
    assert not out.exists()
    args.extend(["--band", "600", "600"])
    assert main(args) == 0
    with out.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    expected = bem.evaluate_directions(path, [5, 45], [-30, 15], band=(600, 600),
                                       precision=precision, doa_chunk=3)
    assert len(rows) == 8
    assert all(float(row["frequency_hz"]) == 600 for row in rows)
    angles = [(float(row["azimuth_deg"]), float(row["elevation_deg"])) for row in rows]
    np.testing.assert_allclose(angles, [(a, e) for a in [5, 45] for e in [-30, 15] for _ in (0, 1)])
    values = [complex(float(row["real"]), float(row["imag"])) for row in rows]
    np.testing.assert_array_equal(values, expected.p[:, :, 0].T.ravel())
    assert path.read_bytes() == original
    with pytest.raises(SystemExit, match="already exists"):
        main(args)


def test_evaluate_csv_frequency_order(mesh, tmp_path):
    file = tmp_path / "rows.h5"
    expected = tmp_path / "full.csv"
    out = tmp_path / "extra.csv"
    order = [1715, 600, 0, 600]
    bem.solve_table(*system(mesh, order), np.eye(3), file, save_adjoint=True, panel_indices=[0, 3],
                    backend="numpy", precision="double", verbose=False, use_chief=False)
    args = ["evaluate", str(file), "--azimuths", "10", "45", "--csv", str(out)]
    full = bem.evaluate_directions(file, [10, 45])
    np.testing.assert_array_equal(full.freqs, order)
    assert bem.write_csv(full, expected) == 12
    assert main(args) == 0
    assert out.read_bytes() == expected.read_bytes()
    with expected.open(newline="", encoding="utf-8") as stream:
        hz = [float(row["frequency_hz"]) for row in csv.DictReader(stream)]
    np.testing.assert_array_equal(hz, np.repeat([0, 600, 1715], 4))

    with h5py.File(file, "r+") as f:
        f["adjoint/rows"][3, 0, 0] += 1
    bad = tmp_path / "failed.csv"
    args[-1] = str(bad)
    with pytest.raises(SystemExit, match="duplicate frequency"):
        main(args)
    with h5py.File(file, "r+") as f:
        f["adjoint/rows"][3] = f["adjoint/rows"][1]
        f["adjoint/rows"][0, 0, 0] = complex(np.nan)
    with pytest.raises(SystemExit, match="1715 Hz"):
        main(args)
    assert set(tmp_path.iterdir()) == {file, expected, out}


def test_inconsistent_geometry(mesh, tmp_path):
    file = tmp_path / "rows.h5"
    bem.solve_table(*system(mesh), np.eye(3), file, save_adjoint=True, panel_indices=[0, 3],
                    backend="numpy", precision="double", verbose=False,
                    chief_points=np.zeros((1, 3)))
    with h5py.File(file, "r+") as f:
        f["chief_points"][0, 0] = .01
    with pytest.raises(ValueError, match="geometry"):
        bem.evaluate_directions(file, 45)
    with h5py.File(file, "r+") as f:
        f["chief_points"][0, 0] = 0
        del f.attrs["formulation"]
    with pytest.raises(ValueError, match="formulation"):
        bem.evaluate_directions(file, 45)
    with h5py.File(file, "r+") as f:
        f.attrs["formulation"] = "chief"
        del f.attrs["c_sound"]
    with pytest.raises(ValueError, match="metadata"):
        bem.evaluate_directions(file, 45)


def test_evaluate_unrelated_file(tmp_path):
    file, out = tmp_path / "other.h5", tmp_path / "extra.csv"
    with h5py.File(file, "w") as f:
        f["values"] = [0, 1]
    with pytest.raises(SystemExit, match="pressure table"):
        main(["evaluate", str(file), "--azimuths", "0", "--csv", str(out)])
    assert not out.exists()


@pytest.mark.parametrize("precision", ["single", "double"])
def test_gmres_saved_receiver_blocks(mesh, tmp_path, precision):
    grid = bem.direction_grid(np.arange(0, 360, 15))
    angles = [7., 21., 95., 310.]
    args = system(mesh, [450., 970.])
    common = dict(panel_indices=[37, 2, 17, 41, 5, 79, 7], backend="numpy",
                  use_chief=False, verbose=False)
    run = dict(solver="iterative", krylov="gmres", save_adjoint=True, precision=precision,
               tol=1.e-6 if precision == "single" else 1.e-10, **common)
    path = tmp_path / "blocks.h5"
    small = 16 * len(mesh.tris) * 11 * 3 / 2**20
    with pytest.raises(bem.FrequencyLimitReached):
        bem.solve_table(*args, grid, path, max_frequencies=1, budget_mb=small, **run)
    with h5py.File(path) as f:
        first = f["adjoint/rows"][0]
    bem.solve_table(*args, grid, path, resume=True, budget_mb=1., **run)
    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["adjoint/rows"][0], first)
        assert f["solver_converged"][:].all()
    reference = tmp_path / "reference.h5"
    bem.solve_table(*args, bem.direction_grid(angles), reference, precision="double",
                    adjoint=False, **common)
    out = bem.evaluate_directions(path, angles)
    tol = 1.e-5 if precision == "single" else 1.e-7
    np.testing.assert_allclose(out.p, bem.load_table(reference).p, rtol=tol, atol=tol)


@pytest.mark.parametrize("precision", ["single", "mixed", "double"])
def test_gmres_pressure_minimum_from_saved_rows(tmp_path, precision):
    from stl2bem.shapes import box

    mesh = bem.mesh_from_arrays(*box(.2, .14, .08, (4, 3, 2)))
    args = system(mesh, [2600.])
    common = dict(backend="numpy", panel_indices=[20, 4, 88], adjoint=True, use_chief=False,
                  verbose=False)
    path = tmp_path / "rows.h5"
    direct = tmp_path / "direct.h5"
    first = bem.direction_grid([177.], [33.])
    az, el = np.arange(9., 13.1, .5), np.arange(39., 42.1, .5)
    bem.solve_table(*args, bem.direction_grid(az, el), direct, precision="double", **common)
    opts = dict(solver="iterative", precision=precision, save_adjoint=True, **common)
    budget = 16 * len(mesh.tris) * 11 / 2**20
    bem.solve_table(*args, first, path, budget_mb=budget, **opts)
    expected = bem.load_table(direct).p
    actual = bem.evaluate_directions(path, az, el, doa_chunk=7).p
    np.testing.assert_allclose(actual, expected, atol=1.e-5, rtol=1.e-3)
    with h5py.File(path, "r+") as f:
        assert f.attrs["gmres_tol"] == (1.e-6 if precision == "single" else 1.e-7)
        if precision == "single":
            assert f["adjoint/rows"].dtype == np.complex64
            assert 1 <= f["solver_refined_columns"][0] <= len(common["panel_indices"])
            assert f["solver_correction_residual"][0] <= 1.e-8
            del f.attrs["gmres_correction_tol"]
            del f["solver_correction_residual"]
            del f["solver_refined_columns"]
            for name in ("adjoint/points", "adjoint/receivers", "adjoint/scale"):
                old = f[name][:].astype(np.float32)
                del f[name]
                f[name] = old
        del f.attrs["gmres_tol"]
        f["solver_residual"][0] = 4.e-6
        f["adjoint/rows"][0] = 0.
    with pytest.warns(RuntimeWarning, match="Earlier GMRES"):
        bem.evaluate_directions(path, az, el)
    before = path.read_bytes()
    status = bem.solve_table(*args, first, path, resume="check", **opts)
    np.testing.assert_array_equal(status, ["recheck"])
    assert before == path.read_bytes()
    bem.solve_table(*args, first, path, resume=True, **opts)
    actual = bem.evaluate_directions(path, az, el).p
    np.testing.assert_allclose(actual, expected, atol=1.e-5, rtol=1.e-3)


@pytest.mark.parametrize("panel,hz,az,el", [
    (76, 2200, -89.1, 9.7), (54, 4300, 120., -30.), (8, 3600, -10.4, 29.8)])
def test_saved_row_at_weak_response(tmp_path, panel, hz, az, el):
    from stl2bem.shapes import box

    mesh = bem.mesh_from_arrays(*box(.2, .14, .08, (4, 3, 2)))
    args = system(mesh, [hz])
    common = dict(backend="numpy", panel_indices=[panel], use_chief=False, verbose=False)
    direct, path = tmp_path / "reference.h5", tmp_path / "row.h5"
    bem.solve_table(*args, bem.direction_grid([az], [el]), direct,
                    precision="double", adjoint=False, **common)
    setup = (*args, bem.direction_grid([177.], [33.]), path)
    opts = dict(solver="iterative", precision="single", save_adjoint=True, **common)
    bem.solve_table(*setup, **opts)
    actual = bem.evaluate_directions(path, az, el).p
    np.testing.assert_allclose(actual, bem.load_table(direct).p, atol=1.e-5, rtol=1.e-3)
    with h5py.File(path, "r+") as f:
        f.attrs["gmres_tol"] = 1.e-5
        f["solver_residual"][0] = 5.e-6
    with pytest.warns(RuntimeWarning, match="Earlier GMRES"):
        bem.evaluate_directions(path, az, el)
    assert bem.solve_table(*setup, resume="check", **opts)[0] == "recheck"


def test_phase_at_receiver_minimum(tmp_path):
    from stl2bem.shapes import box

    mesh = bem.mesh_from_arrays(*box(.2, .14, .08, (4, 3, 2)))
    args = system(mesh, [2590.])
    opts = dict(backend="numpy", panel_indices=[32], use_chief=False, verbose=False)
    az, el = [117.48, 117.49, 117.5, 117.53], [22.14, 22.16, 22.17]
    grid = bem.direction_grid(az, el)
    direct, path = tmp_path / "reference.h5", tmp_path / "row.h5"
    bem.solve_table(*args, grid, direct, precision="double", adjoint=False, **opts)
    expected = bem.load_table(direct).p
    bem.solve_table(*args, grid, path, solver="iterative", precision="single",
                    save_adjoint=True, **opts)
    actual = bem.load_table(path).p
    np.testing.assert_allclose(actual, expected, atol=1.e-5, rtol=1.e-3)
    with h5py.File(path) as f:
        assert f["adjoint/points"].dtype == np.float64
        assert f["adjoint/rows"].dtype == np.complex64
    for chunk in (1, 12):
        replay = bem.evaluate_directions(path, az, el, doa_chunk=chunk).p
        np.testing.assert_allclose(replay, expected, atol=1.e-5, rtol=1.e-3)
        np.testing.assert_allclose(replay, actual, atol=1.e-7, rtol=1.e-5)


@pytest.mark.parametrize("boundary", [dict(normalized_admittance=.1),
                                      dict(impedance=4116., rho=1.2)])
def test_saved_impedance_row(tmp_path, boundary):
    from stl2bem.shapes import box

    mesh = bem.mesh_from_arrays(*box(.2, .14, .08, (4, 3, 2)))
    args = system(mesh, [2200.])
    opts = dict(backend="numpy", precision="double", panel_indices=[58],
                use_chief=False, verbose=False, **boundary)
    direct, path = tmp_path / "reference.h5", tmp_path / "row.h5"
    bem.solve_table(*args, bem.direction_grid([99.2], [19.4]), direct, adjoint=False, **opts)
    setup = (*args, bem.direction_grid([177.], [33.]), path)
    bem.solve_table(*setup, solver="iterative", save_adjoint=True, **opts)
    actual = bem.evaluate_directions(path, 99.2, 19.4).p
    np.testing.assert_allclose(actual, bem.load_table(direct).p, atol=1.e-5, rtol=1.e-3)
    with h5py.File(path, "r+") as f:
        assert f.attrs["gmres_tol"] == 1.e-7
        del f.attrs["gmres_tol"]
        f["solver_residual"][0] = 4.89e-6
    with pytest.warns(RuntimeWarning, match="Earlier GMRES"):
        bem.evaluate_directions(path, 99.2, 19.4)
    status = bem.solve_table(*setup, solver="iterative", save_adjoint=True,
                             resume="check", **opts)
    assert status[0] == "recheck"


def test_inconsistent_row_correction(tmp_path):
    from stl2bem.shapes import box

    mesh = bem.mesh_from_arrays(*box(.2, .14, .08, (4, 3, 2)))
    path = tmp_path / "rows.h5"
    args = (*system(mesh, [2600.]), bem.direction_grid([177.], [33.]), path)
    opts = dict(backend="numpy", panel_indices=[20], use_chief=False, verbose=False,
                solver="iterative", precision="single", save_adjoint=True)
    bem.solve_table(*args, **opts)
    with h5py.File(path, "r+") as f:
        assert f["solver_refined_columns"][0] == 1
        f["solver_refined_columns"][0] = 0
    assert bem.solve_table(*args, resume="check", **opts)[0] != "complete"
    with pytest.raises(ValueError, match="incomplete|converge"):
        bem.evaluate_directions(path, 11.5, 40.5)
    with h5py.File(path, "r+") as f:
        f["solver_refined_columns"][0] = 1
        f["solver_krylov"][0] = b"lsqr"
    assert bem.solve_table(*args, resume="check", **opts)[0] != "complete"
    with h5py.File(path, "r+") as f:
        del f["solver_refined_columns"]
        del f["solver_correction_residual"]
    with pytest.raises(ValueError, match="solver_refined_columns"):
        bem.solve_table(*args, resume="check", **opts)


@pytest.mark.parametrize("stored,requested", [("single", "double"), ("double", "single")])
def test_adjoint_coordinate_precision(mesh, tmp_path, stored, requested):
    file = tmp_path / "precision.h5"
    args = (*system(mesh), np.eye(3), file)
    cfg = dict(panel_indices=[0, 3], backend="numpy", save_adjoint=True,
               verbose=False, use_chief=False)
    with pytest.raises(bem.FrequencyLimitReached):
        bem.solve_table(*args, max_frequencies=1, precision=stored, **cfg)
    before = file.read_bytes()
    for resume in ("check", True):
        with pytest.raises(ValueError, match="precision"):
            bem.solve_table(*args, resume=resume, precision=requested, **cfg)
        assert file.read_bytes() == before


def test_adjoint_resume(mesh, tmp_path):
    file = tmp_path / "partial.h5"
    args = (*system(mesh), np.eye(3), file)
    cfg = dict(panel_indices=[0, 3], backend="numpy", precision="double", verbose=False,
               use_chief=False)
    with pytest.raises(bem.FrequencyLimitReached):
        bem.solve_table(*args, save_adjoint=True, max_frequencies=1, **cfg)
    with pytest.raises(ValueError, match="incomplete"):
        bem.evaluate_directions(file, 60)
    seen = bem.evaluate_directions(file, [5, 45], band=(600, 600))
    with pytest.raises(ValueError, match="save_adjoint"):
        bem.solve_table(*args, resume=True, **cfg)
    with h5py.File(file, "r+") as f:
        saved = f["adjoint/rows"][1]
    bem.solve_table(*args, resume=True, save_adjoint=True, **cfg)
    out = bem.evaluate_directions(file, [5, 45])
    np.testing.assert_array_equal(out.p[..., 1:2], seen.p)
    with h5py.File(file, "r+") as f:
        np.testing.assert_array_equal(f["adjoint/rows"][1], saved)
        f["adjoint/rows"][1, 0, 0] = complex(np.nan)
    with pytest.raises(ValueError, match="invalid adjoint rows"):
        bem.evaluate_directions(file, 0)
    bem.solve_table(*args, resume=True, save_adjoint=True, **cfg)
    np.testing.assert_array_equal(bem.evaluate_directions(file, [5, 45]).p, out.p)
    with h5py.File(file, "r+") as f:
        f["adjoint/points"][1, 1] = .2
    with pytest.raises(ValueError, match="adjoint points"):
        bem.solve_table(*args, resume=True, save_adjoint=True, **cfg)


def _previous_grid(path):
    with h5py.File(path, "r+") as f:
        grid = f["doa_grid"][:].astype(np.float32)
        del f["doa_grid"]
        f["doa_grid"] = grid


def test_previous_chief_rows_on_close_panels(tmp_path, capsys):
    from stl2bem.shapes import box

    mesh = bem.mesh_from_arrays(*box(.2, .1, .0001, (6, 3, 1)))
    path = tmp_path / "plate.h5"
    args = (*system(mesh, [837.3, 849.]), np.eye(3)[:1], path)
    opts = dict(backend="numpy", precision="double", integration="analytic",
                receivers=[[.04, 0., .02]], chief_points=[[0., 0., 0.], [.023, .012, 0.]],
                save_adjoint=True, verbose=False)
    with pytest.raises(bem.FrequencyLimitReached):
        bem.solve_table(*args, max_frequencies=1, **opts)
    _previous_grid(path)
    before = path.read_bytes()
    band = (837., 838.)
    with pytest.warns(RuntimeWarning, match="close panel centers"):
        bem.load_table(path, band=band)
    with pytest.warns(RuntimeWarning, match="close panel centers"):
        bem.evaluate_directions(path, [-120.], band=band, precision="double")
    main(["inspect", str(path)])
    assert "close panel centers" in capsys.readouterr().out
    with pytest.raises(ValueError, match="previous CPU CHIEF"):
        bem.solve_table(*args, resume=True, **opts)
    assert path.read_bytes() == before


def test_previous_chief_rows_on_sphere(mesh, tmp_path):
    path = tmp_path / "sphere.h5"
    args = (*system(mesh), np.eye(3), path)
    opts = dict(backend="numpy", precision="double", panel_indices=[2],
                chief_points=[[0., 0., 0.]], save_adjoint=True, verbose=False)
    with pytest.raises(bem.FrequencyLimitReached):
        bem.solve_table(*args, max_frequencies=1, **opts)
    _previous_grid(path)
    before = bem.evaluate_directions(path, [8.], band=(600., 600.))
    bem.solve_table(*args, resume=True, **opts)
    np.testing.assert_array_equal(bem.evaluate_directions(path, [8.]).p[:, :, 1:2], before.p)


@pytest.mark.parametrize("kind, message", [
    ("point", "rounded point-source distances"),
    ("field", "external receivers"),
    ("bm", "normal derivative"),
])
def test_previous_incident_fields(mesh, tmp_path, kind, message):
    path = tmp_path / "previous.h5"
    opts = dict(backend="numpy", precision="single", use_chief=False, verbose=False)
    grid = np.eye(3)
    if kind == "point":
        opts.update(sources=[[.200001, 0., 0.]], receivers=[[.2, 0., 0.]])
        grid = None
    elif kind == "field":
        opts.update(receivers=[[1000., 700., 250.]], save_adjoint=True)
    else:
        opts.update(formulation="burton-miller", integration="near", precision="double",
                    panel_indices=[2])
    args = (*system(mesh, [1800.]), grid, path)
    bem.solve_table(*args, **opts)
    _previous_grid(path)
    if kind in ("point", "field"):
        with pytest.warns(RuntimeWarning, match="single precision"):
            bem.load_table(path)
    before = path.read_bytes()
    with pytest.raises(ValueError, match=message):
        bem.solve_table(*args, resume=True, **opts)
    assert path.read_bytes() == before


def test_adjoint_chief_weights(mesh, tmp_path):
    a, b = tmp_path / "saved.h5", tmp_path / "direct.h5"
    from stl2bem.chief import _chief_cutoff

    cutoff = _chief_cutoff(mesh.verts, 343.)
    args = system(mesh, freqs=cutoff * np.array([.8, 1., 1.25, 1.5]))
    cfg = dict(panel_indices=[0], backend="numpy", precision="double", verbose=False,
               chief_band=True, chief_points=np.array([[.003, .02, .001]]))
    bem.solve_table(*args, np.eye(3)[:1], a, save_adjoint=True, **cfg)
    with h5py.File(a) as f:
        weights = f["chief_weight"][:]
        assert weights[0] == 0 and np.any((weights > 0) & (weights < 1))
        np.testing.assert_array_equal(f["adjoint/rows"][0, :, -1], 0)
    bem.solve_table(*args, bem.direction_grid([45, 90], 20), b, adjoint=False, **cfg)
    output = bem.evaluate_directions(a, [45, 90], 20)
    np.testing.assert_allclose(output.p, bem.load_table(b).p, atol=1e-7)


def test_simulate_adjoint(mesh, tmp_path, capsys):
    model, file = tmp_path / "body.stl", tmp_path / "saved.h5"
    bem.write_stl(model, mesh.verts[mesh.tris])
    args = (model, mesh.verts[:4])
    cfg = dict(units="m", freqs=[0., 500., 800.], azimuths=[30.], backend="numpy")
    with pytest.raises(ValueError, match="output path"):
        bem.simulate(*args, save_adjoint=True, **cfg)
    with pytest.raises(ValueError, match="plane waves"):
        bem.simulate(*args, save_adjoint=True, source_distance=.5, out=file, **cfg)
    seen = bem.simulate(*args, save_adjoint=True, out=file, **cfg)
    out = bem.evaluate_directions(file, 30)
    np.testing.assert_array_equal(seen.p, out.p)
    assert main(["inspect", str(file)]) == 0
    assert "Adjoint rows saved" in capsys.readouterr().out
    with pytest.raises(ValueError, match="no frequencies"):
        bem.evaluate_directions(file, 20, band=(10, 20))
    with pytest.raises(ValueError, match="doa_chunk"):
        bem.evaluate_directions(file, 20, doa_chunk=0)


def test_adjoint_command(mesh, tmp_path, capsys):
    model, file = tmp_path / "body.stl", tmp_path / "cli.h5"
    bem.write_stl(model, mesh.verts[mesh.tris])
    cmd = ["--stl", str(model), "--units", "m", "--out", str(file), "--frequencies",
           "500", "--save_adjoint", "--azimuths", "0", "--n_receivers", "3", "--backend", "numpy"]
    with pytest.raises(SystemExit, match="--save_adjoint"):
        main(cmd + ["--solve_per", "direction"])
    assert main(cmd + ["--dry_run"]) == 0 and not file.exists()
    assert "additional data" in capsys.readouterr().out
    assert main(cmd) == 0
    assert bem.evaluate_directions(file, [0, 30]).p.shape == (3, 2, 1)


def test_saved_receiver_precision(tmp_path, mesh):
    path = tmp_path / "rows.h5"
    bem.solve_table(*system(mesh), bem.direction_grid([0, 90, 180]), path,
                    receivers=[[.22, 0, 0]], precision="double", backend="numpy",
                    adjoint=True, save_adjoint=True, verbose=False)
    bem.evaluate_directions(path, [10])
    with h5py.File(path, "r+") as f:
        f["adjoint/receivers"][0, 0] += 1e-10
    with pytest.raises(ValueError, match="geometry"):
        bem.evaluate_directions(path, [10])
