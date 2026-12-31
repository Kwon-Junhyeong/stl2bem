"""Receiver input, pressure table selection and interrupted solves."""

import h5py
import numpy as np
import pytest

import stl2bem as bem
from stl2bem import mesh_from_arrays, solve_table
from stl2bem.analysis import _music, angle_between, doa_error, free_field, load_table, summarize
from stl2bem.shapes import box, icosphere


@pytest.fixture
def table(tmp_path):
    path = tmp_path / "array.h5"
    xyz = np.array([[.1, 0, 0], [0, .1, 0], [-.1, 0, 0], [0, -.1, 0]])
    grid, _, _ = bem.spherical_doa_grid(12, 3)
    bem.write_free_field(xyz, grid, [0, 500, 1000, 1500], path, verbose=False)
    return path


@pytest.mark.parametrize("name", ["verts", "tris", "centroids", "normals", "areas",
                                   "material_ids", "panel_indices", "normalized_admittance",
                                   "receiver_elements"])
def test_missing_boundary_data(tmp_path, name):
    mesh = mesh_from_arrays(*icosphere(.05, 0))
    args = {key: getattr(mesh, key) for key in ("verts", "tris", "centroids", "normals", "areas")}
    if name == "receiver_elements":
        args.update(receivers=mesh.centroids[:1], receiver_elements=[0])
    else:
        args["panel_indices"] = [0]
    if name == "material_ids":
        args.update(material_ids=np.ones(len(mesh.tris), int), impedance=880., rho=1.2)
    if name == "normalized_admittance":
        args[name] = .1
    data = np.ma.array(args[name], mask=False)
    data.mask.flat[0] = True
    args[name] = data
    path = tmp_path / "missing.h5"
    with pytest.raises(ValueError, match="masked"):
        solve_table(**args, freqs=[500, 1000], doa_grid=[[1., 0., 0.]], out_h5_path=path,
                    backend="numpy", precision="double", use_chief=False, verbose=False)
    assert not path.exists()


@pytest.mark.parametrize("name", ["receivers", "doa", "freqs"])
def test_missing_indices(table, name):
    missing = np.ma.array([0, 1], mask=[False, True])
    model = load_table(table)
    with pytest.raises(ValueError, match="masked"):
        model.select(**{name: missing})
    if name == "receivers":
        with pytest.raises(ValueError, match="masked"):
            load_table(table, receivers=missing)
        with pytest.raises(ValueError, match="masked"):
            load_table(table, elevations=missing)
    selected = model.select(**{name: np.ma.array([0, 1], mask=False)})
    np.testing.assert_array_equal(selected.p, model.select(**{name: [0, 1]}).p)


def test_missing_pressure_csv(tmp_path, table):
    model = load_table(table)
    model.p = np.ma.array(model.p, mask=False)
    model.p[1, 0, 0] = np.ma.masked
    target = tmp_path / "pressure.csv"
    with pytest.raises(ValueError, match="masked"):
        bem.write_csv(model, target)
    assert not target.exists()
    model.p[1, 0, 0] = 0.
    assert bem.write_csv(model, target) == model.p.size


def test_receiver_coordinate_names(table):
    with h5py.File(table) as f:
        assert f["positions"].id == f["centroids"].id
        expected = f["positions"][:]
    with h5py.File(table, "r+") as f:
        del f["positions"]
    np.testing.assert_array_equal(load_table(table).positions, expected)


def test_resume_separate_coordinate_arrays(tmp_path):
    m = mesh_from_arrays(*icosphere(.1, 0))
    path = tmp_path / "previous.h5"
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [500.], np.eye(3), path)
    opts = dict(backend="numpy", precision="double", panel_indices=[2, 4],
                use_chief=False, verbose=False)
    solve_table(*args, **opts)
    with h5py.File(path, "r+") as f:
        assert f["positions"].id == f["centroids"].id
        del f["centroids"]
        f["centroids"] = f["positions"][:]
    status = solve_table(*args, resume="check", **opts)
    assert status.tolist() == ["complete"]
    with h5py.File(path, "r+") as f:
        f["centroids"][0, 0] += .01
    with pytest.raises(ValueError, match="centroids"):
        solve_table(*args, resume="check", **opts)


def test_elevation_groups_limit_total_spread(tmp_path):
    path = tmp_path / "elevations.h5"
    grid = bem.direction_grid(0, [12e-6, 0, 18e-6, 6e-6])
    bem.write_free_field([[0, 0, .1]], grid, [500], path, verbose=False)
    low = load_table(path, elevations=0)
    all_rows = load_table(path)
    np.testing.assert_array_equal(low.doa, all_rows.doa[[1, 3]])
    np.testing.assert_allclose(all_rows.azimuth_rms(0), low.azimuth_rms(0))


def test_direction_norm_after_storage(tmp_path):
    path = tmp_path / "field.h5"
    grid = np.array([[.8576, .1205, -.5]])
    bem.write_free_field([[.1, 0., 0.]], grid, [1000., 2000.], path, verbose=False)
    np.testing.assert_array_equal(load_table(path).doa, grid)
    with h5py.File(path, "r+") as table:
        del table["doa_grid"]
        table["doa_grid"] = grid.astype(np.float32)
    np.testing.assert_array_equal(load_table(path).doa, grid.astype(np.float32))
    stored = load_table(path)
    merged = bem.join_frequencies(stored.select(freqs=[0]), stored.select(freqs=[1]))
    np.testing.assert_array_equal(merged.doa, grid.astype(np.float32))
    np.testing.assert_array_equal(merged.freqs, [1000., 2000.])
    with pytest.raises(ValueError, match="unit vectors"):
        bem.write_free_field([[.1, 0., 0.]], grid.astype(np.float32), [1000.], path,
                             verbose=False)


def test_rounded_direction_lookup_and_join(tmp_path):
    grid = np.array([[.707107, .707107, 0.]])
    unit = grid / np.linalg.norm(grid)
    rec = np.array([[100., 0., 0.]])
    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    bem.write_free_field(rec, grid, [1000., 2000.], a, verbose=False)
    bem.write_free_field(rec, unit, [3000., 4000.], b, verbose=False)
    joined = bem.join_frequencies(a, b)
    for t in (load_table(a), joined, joined.interpolate_frequencies([1000., 2000.])):
        np.testing.assert_array_equal(t.response(1000., 45., 0.), t.p[:, 0, 0])
        np.testing.assert_allclose(free_field(t).p, t.p, atol=1e-7, rtol=0)
        with pytest.raises(ValueError, match="absent"):
            t.response(1000., 45.001, 0.)


def test_join_checks_phase_of_legacy_directions(tmp_path):
    grid = np.array([[.6, .8, 0]], np.float32)
    rec = np.array([[60., 80., 0.]])
    a, b = tmp_path / "current.h5", tmp_path / "legacy.h5"
    bem.write_free_field(rec, grid, [10000.], a, verbose=False)
    bem.write_free_field(rec, grid, [20000.], b, verbose=False)
    with h5py.File(b, "r+") as f:
        del f.attrs["normalized_directions"]
        f["p"][:] = np.exp(2j * np.pi * 20000 / 343 * (rec @ grid.T))[:, :, None]
    old = load_table(b)
    np.testing.assert_allclose(free_field(old).p, old.p, rtol=1e-7)
    for tables in ((a, b), (b, a), (old, load_table(a)), (load_table(a), old)):
        with pytest.raises(ValueError, match="direction lengths"):
            bem.join_frequencies(*tables)


@pytest.mark.parametrize("ids", [[2, 3, 0, 1], [3, 0, 3], [-1, 0]])
def test_channel_order(table, ids):
    options = dict(elevations=[0], band=(500, 1500))
    expected = load_table(table, **options).select(receivers=ids)
    actual = load_table(table, receivers=ids, **options)
    np.testing.assert_array_equal(actual.positions, expected.positions)
    np.testing.assert_array_equal(actual.p, expected.p)
    if len(ids) == 4:
        np.testing.assert_allclose(doa_error(expected, actual)["azimuth_error"], 0, atol=1e-5)


@pytest.mark.parametrize("method", ["srp-phat", "music"])
def test_empty_band(table, method):
    t = load_table(table, elevations=[0])
    with pytest.raises(ValueError, match="frequenc"):
        doa_error(t, t, band=(150, 450), method=method)
    with pytest.raises(ValueError, match="frequenc"):
        load_table(table, band=(150, 450))
    assert load_table(table, band=(500, 500)).p.shape == (4, 36, 1)


@pytest.mark.parametrize("complex_type", [np.complex64, np.complex128])
def test_srp_source_blocks(table, monkeypatch, complex_type):
    from stl2bem import analysis

    truth = load_table(table)
    truth.p = truth.p.astype(complex_type)
    model = free_field(truth, doa=analysis.azimuth_ring(73, 12.5))
    model.p = model.p.astype(complex_type)
    sources = [9, -1, 5, 9, 8, 13, 0]
    band = (500, 1000)
    keep = (truth.freqs >= band[0]) & (truth.freqs <= band[1])
    s = model.p[:, :, keep]
    single = np.array([analysis._srp_phat(truth.p[:, i, keep], s) for i in sources])
    block = analysis._srp_phat(truth.p[:, sources][:, :, keep], s)
    np.testing.assert_allclose(block, single, atol=2e-6 if complex_type == np.complex64 else 1e-14)
    monkeypatch.setattr(analysis, "_SRP_BLOCK_BYTES", 4500)
    out = doa_error(truth, model, band=band, sources=sources)
    np.testing.assert_array_equal(out["true"], truth.doa[sources])
    np.testing.assert_array_equal(out["estimate"], model.doa[single.argmax(axis=1)])
    np.testing.assert_array_equal(doa_error(truth, model, sources=[])["angle"], [])


@pytest.mark.parametrize("obs_type", [np.complex64, np.complex128])
@pytest.mark.parametrize("model_type", [np.complex64, np.complex128])
def test_srp_pair_scores(table, monkeypatch, obs_type, model_type):
    from stl2bem import analysis

    truth = load_table(table)
    truth.p = truth.p.astype(obs_type)
    model = free_field(truth, doa=bem.direction_grid(np.arange(0, 360, 10), [-40, 0, 40]))
    model.p = model.p.astype(model_type)
    sources = np.tile([1, -1, 4, 7, 5, 1, 3], 19)
    band = truth.freqs > 0
    obs = truth.p[:, sources][:, :, band]
    steering = model.p[:, :, band]
    packed = analysis._phase_pairs(obs) @ analysis._phase_pairs(steering).T
    single = np.array([analysis._srp_phat(x, steering) for x in obs.transpose(1, 0, 2)])
    atol = 2e-6 if np.complex64 in (obs_type, model_type) else 1e-12
    np.testing.assert_allclose(packed, single, atol=atol, rtol=0)
    full = doa_error(truth, model, sources=sources)
    monkeypatch.setattr(analysis, "_SRP_BLOCK_BYTES", 1)
    reference = doa_error(truth, model, sources=sources)
    for key in full:
        np.testing.assert_array_equal(full[key], reference[key])


def test_srp_steering_blocks(monkeypatch):
    from stl2bem import analysis

    rng = np.random.default_rng(16)
    p = rng.normal(size=(3, 17, 33)) + 1j * rng.normal(size=(3, 17, 33))
    s = rng.normal(size=(3, 101, 33)) + 1j * rng.normal(size=(3, 101, 33))
    band = np.ones(33, bool)
    monkeypatch.setattr(analysis, "_SRP_BLOCK_BYTES", 128 * 1024)
    rows = analysis._direction_scores(p, np.arange(17), band, s, "srp-phat")
    for i, scores in rows:
        np.testing.assert_allclose(scores, analysis._srp_phat(p[:, i], s), atol=1e-12)


def test_srp_unresolved_source(table):
    t = load_table(table, elevations=0)
    model = free_field(t)
    t.p[:, 3] = 0
    with pytest.raises(ValueError, match="source 3"):
        doa_error(t, model, sources=[2, 3, 4])


def test_srp_tied_directions(table):
    t = load_table(table, elevations=0)
    model = t.select(doa=[1, 3, 6, 7])
    model.p[:, 0] = model.p[:, 2]
    result = doa_error(t, model, sources=[6, 3, 6])
    np.testing.assert_array_equal(result["estimate"], model.doa[[0, 1, 0]])
    np.testing.assert_array_equal(result["ambiguous"], [True, False, True])
    np.testing.assert_allclose(result["angle_bounds"], [[0, 150], [0, 0], [0, 150]], atol=1e-5)
    assert "mean signed" in summarize(result)
    assert "signed" not in summarize(result, "angle")


@pytest.mark.parametrize("method", ["srp-phat", "music"])
def test_mirror_directions(table, method):
    source = load_table(table)
    source.positions[:, 2] = .036
    grid = bem.direction_grid([0., 90., 180.], [-45., 0., 45.])
    model = free_field(source, doa=grid)
    truth = model.select(doa=[0, 1, 2])
    for order in (1, -1):
        result = doa_error(truth, model.select(doa=slice(None, None, order)), method=method,
                           search="full")
        np.testing.assert_array_equal(result["ambiguous"], [True, False, True])
        np.testing.assert_allclose(result["angle_bounds"], [[0, 90], [0, 0], [0, 90]], atol=1e-9)
        np.testing.assert_allclose(result["elevation_bounds"], [[0, 90], [0, 0], [-90, 0]],
                                   atol=1e-9)
        expected = [0, 0, -90] if order == 1 else [90, 0, 0]
        np.testing.assert_allclose(result["elevation_error"], expected, atol=1e-9)
        summary = summarize(result)
        assert "mean great-circle error 30.00 deg" in summary and "signed" not in summary
        assert "2 of 3 with tied directions" in summary
        assert f"mean signed {np.mean(expected):+.2f}" in summarize(result, "elevation_error")
    other = free_field(source, doa=grid)
    other.p[0] *= np.exp(1j * np.linspace(0., .001, len(grid)))[:, None]
    result = doa_error(other, other, method=method, search="full")
    assert not result["ambiguous"].any()
    np.testing.assert_allclose(result["angle_bounds"], 0, atol=1e-9)


@pytest.mark.parametrize("method", ["srp-phat", "music"])
def test_stored_mirror_directions(tmp_path, method):
    grid = bem.direction_grid(np.arange(0., 360., 10.), [-43., 43.])
    freqs = np.arange(1, 17) * 500.
    pos = np.array([[23, 11, 10], [-21, 11, 10], [24, -13, 10], [-20, -13, 10]]) * .001
    for dz in (0., 1.e-8, 1.e-6):
        path = tmp_path / f"array-{dz}.h5"
        pos[2, 2] = .01 + dz
        bem.write_free_field(pos, grid, freqs, path, verbose=False)
        t = load_table(path)
        out = doa_error(t, t, method=method, search="full")
        if dz == 0.:
            assert out["ambiguous"].all()
            np.testing.assert_allclose(out["angle_bounds"][:, 0], 0., atol=1.e-9)
            np.testing.assert_allclose(out["angle_bounds"][:, 1], 86., atol=1.e-9)
        else:
            from stl2bem.analysis import _stored_aliases
            aliases = _stored_aliases(t.p, method)
            assert all(not aliases(i).size for i in range(len(grid)))
            # A small phase change can still leave the summed SRP score tied.
            if dz == 1.e-6 or method == "music":
                assert not out["ambiguous"].any()


@pytest.mark.parametrize("height, step, count, offset", [
    (1.35, 100., 20, .001), (-350., 100., 20, .001), (1.2, 1000., 8, .0001),
])
def test_mirror_directions_with_shifted_origin(height, step, count, offset):
    from stl2bem.analysis import azimuth_ring

    pos = np.array([[-23, -11, 0], [23, -11, 0], [23, 11, 0], [-23, 11, 0]]) * .001
    pos[:, 2] = height
    grid = np.vstack([azimuth_ring(32, 53), azimuth_ring(32, -53)])
    freq = np.arange(1, count + 1) * step
    base = bem.Table(np.empty((4, 64, count)), grid, freq, pos)
    model = free_field(base, doa=grid)
    truth = free_field(model, doa=azimuth_ring(32, 53 - offset))
    result = doa_error(truth, model, method="music", search="full", min_separation=45.)
    assert result["ambiguous"].all()
    np.testing.assert_allclose(result["angle_bounds"][:, 0], offset, atol=1e-8)
    np.testing.assert_allclose(result["angle_bounds"][:, 1], 106 - offset, atol=1e-8)
    pos = pos.copy()
    pos[1, 2] += 1.e-7
    tilted = free_field(model, positions=pos, doa=grid)
    result = doa_error(tilted, tilted, method="music", search="full")
    assert not result["ambiguous"].any()


@pytest.mark.parametrize("scale", [.0625, .125, .25])
def test_mirror_directions_on_inclined_plane(scale):
    from stl2bem.analysis import azimuth_ring

    pos = scale * np.array([[-1, -1, -1], [1, -1, -1], [1, 1, 1], [-1, 1, 1]])
    pos += [.5, 1.25, -.75]
    ring = azimuth_ring(8, 53)
    # The microphones lie in y - z = 2. Reflection exchanges y and z.
    grid = np.vstack([ring, ring[:, [0, 2, 1]]])
    freq = np.arange(1, 9) * 3000.
    base = bem.Table(np.empty((4, 16, 8)), grid, freq, pos)
    model = free_field(base, doa=grid)
    truth = free_field(model, doa=azimuth_ring(8, 52.9999))
    result = doa_error(truth, model, method="music", search="full", min_separation=5.)
    assert result["ambiguous"].all()
    np.testing.assert_allclose(result["angle_bounds"][:, 0], .0001, atol=1e-8)
    np.testing.assert_allclose(result["angle_bounds"][:, 1], angle_between(truth.doa, grid[8:]),
                               atol=1e-8)


def test_rotated_mirror_pair():
    from scipy.spatial.transform import Rotation
    from stl2bem.analysis import azimuth_ring

    rot = Rotation.from_euler("xyz", [24, -31, 53], degrees=True).as_matrix()
    pos = np.array([[-.09, -.04, 0.], [.09, -.04, 0.], [.09, .04, 0.], [-.09, .04, 0.]])
    pos = pos @ rot + 1.25
    ring = azimuth_ring(16, 53)
    grid = np.vstack([ring, azimuth_ring(16, -53)]) @ rot
    freq = np.arange(1, 9) * 3000.
    base = bem.Table(np.empty((4, 32, 8)), grid, freq, pos)
    model = free_field(base)
    truth = free_field(model, doa=azimuth_ring(16, 52.9999) @ rot)
    result = doa_error(truth, model, method="music", search="full")
    assert result["ambiguous"].all()
    np.testing.assert_allclose(result["angle_bounds"][:, 1], 105.9999, atol=1e-8)
    subset = [3, 1, 2]
    selected = model.select(receivers=subset).interpolate_frequencies(freq)
    result = doa_error(truth.select(receivers=subset), selected, method="music", search="full")
    assert result["ambiguous"].all()
    # The same geometry cannot explain a measured change in one channel.
    model.p[1, 16:, 3] *= np.exp(1.e-9j)
    result = doa_error(truth, model, method="music", search="full")
    assert not result["ambiguous"].any()


@pytest.mark.parametrize("name", ["freqs", "doa", "positions", "source_distance", "c"])
def test_missing_free_field_coordinates(table, name):
    t = load_table(table)
    args = dict(source_distance=5., c=343.)
    if name in args:
        args[name] = np.ma.array(args[name], mask=True)
    else:
        setattr(t, name, np.ma.array(getattr(t, name), mask=True))
    with pytest.raises(ValueError, match="masked"):
        free_field(t, **args)


@pytest.mark.parametrize("method", ["music", "srp-phat"])
def test_masked_steering_data(table, method):
    truth = load_table(table)
    model = free_field(truth)
    expected = doa_error(truth, model, method=method, search="full")
    for t in (model, truth):
        for name in ("p", "freqs", "doa", "positions"):
            setattr(t, name, np.ma.array(getattr(t, name), mask=False))
    result = doa_error(truth, model, method=method, search="full")
    np.testing.assert_array_equal(result["angle"], expected["angle"])
    model.p[0, 0, 1] = np.ma.masked
    with pytest.raises(ValueError, match="masked"):
        doa_error(truth, model, method=method, search="full")


@pytest.mark.parametrize("split", ["common", "mixed"])
def test_joined_mirror_directions(split):
    from scipy.spatial.transform import Rotation
    from stl2bem.analysis import azimuth_ring

    rot = Rotation.from_euler("xyz", [11, -39, 42], degrees=True).as_matrix()
    pos = np.array([[-.035, -.014, 3], [.035, -.014, 3], [.035, .014, 3], [-.035, .014, 3]]) @ rot
    grid = np.vstack([azimuth_ring(12, 47), azimuth_ring(12, -47)]) @ rot
    f = np.arange(1, 17) * 500.
    base = bem.Table(np.empty((4, 24, 16)), grid, f, pos)
    m = free_field(base)
    x = free_field(base, doa=azimuth_ring(12, 46.9999) @ rot)
    high = m
    if split == "mixed":
        high = free_field(base, positions=pos[::-1]).select(receivers=slice(None, None, -1))
    joined = bem.join_frequencies(high.select(freqs=slice(1, None, 2)),
                                  m.select(freqs=slice(None, None, 2)))
    np.testing.assert_array_equal(joined.p[:, :, 1::2], high.p[:, :, 1::2])
    for model in (joined, joined.interpolate_frequencies(f)):
        result = doa_error(x, model, method="music", search="full")
        assert result["ambiguous"].all()
        np.testing.assert_allclose(result["angle_bounds"][:, 1], 93.9999, atol=1e-8)
    joined.p[1, 12:, 3] *= np.exp(1.e-9j)
    assert not doa_error(x, joined, method="music")["ambiguous"].any()


def test_selected_array_angular_reference():
    from scipy.spatial.transform import Rotation
    from stl2bem.analysis import azimuth_ring

    rot = Rotation.from_euler("xyz", [28, -47, 12], degrees=True).as_matrix().T
    pos = np.array([[-.023, -.011, 0], [.023, -.011, 0], [.023, .011, 0], [-.023, .011, 0]])
    pos = pos @ rot + [.4, -.2, 1.2]
    f = np.arange(1, 9) * 1000.
    grid = bem.direction_grid(np.arange(0., 360., 45.), np.arange(-90., 91., 30.))
    base = bem.Table(np.empty((5, len(grid), 8)), grid, f, np.vstack(([0., 0., 0.], pos)))
    train = free_field(base).select(receivers=[1, 2, 3, 4])
    d = np.vstack([azimuth_ring(1, 53), azimuth_ring(1, -53)]) @ rot
    m = train.interpolate_directions(np.degrees(np.arctan2(d[:, 1], d[:, 0])),
                                     np.degrees(np.arcsin(d[:, 2])))
    x = free_field(train, doa=azimuth_ring(1, 52.9999) @ rot)
    result = doa_error(x, m, method="music", search="full")
    np.testing.assert_allclose(result["angle_bounds"], [[.0001, 105.9999]], atol=1e-8)


@pytest.mark.parametrize("offset", [1.e-6, -1.e-3])
def test_point_source_mirror(offset):
    pos = np.array([[-.023, -.011, .5], [.023, -.011, .5], [.023, .011, .5], [-.023, .011, .5]])
    f = np.arange(1, 9) * 1000.
    base = bem.Table(np.ones((4, 1, len(f))), np.array([[1., 0., 0.]]), f, pos)
    # The first two sources are at (.75, 0, 1) and (.75, 0, 0).
    m = free_field(base, doa=[[.6, 0, .8], [1, 0, 0], [0, 1, 0]], source_distance=[1.25, .75, .75])
    s = np.array([.75 + offset, 0., 1.])
    x = free_field(base, doa=[s / np.linalg.norm(s)], source_distance=np.linalg.norm(s))
    result = doa_error(x, m, method="music", search="full", min_separation=45.)
    assert result["ambiguous"][0]
    np.testing.assert_allclose(result["angle_bounds"][0], angle_between(x.doa, m.doa[:2]))
    moved = pos.copy()
    moved[0, 2] += 1.e-7
    shifted = free_field(m, positions=moved)
    assert not doa_error(x, shifted, method="music")["ambiguous"][0]
    m.p[2, 0, 3] *= np.exp(1.e-9j)
    assert not doa_error(x, m, method="music")["ambiguous"][0]


@pytest.mark.parametrize("saved", [True, False])
def test_free_field_after_band_join(tmp_path, saved):
    from scipy.spatial.transform import Rotation
    from stl2bem.analysis import azimuth_ring

    rot = Rotation.from_euler("xyz", [11, -39, 42], degrees=True).as_matrix()
    pos = np.array([[-.035, -.014, 3], [.035, -.014, 3], [.035, .014, 3], [-.035, .014, 3]]) @ rot
    grid = np.vstack([azimuth_ring(12, 47), azimuth_ring(12, -47)]) @ rot
    f = 3000. + np.arange(16) * 10.
    if saved:
        path = tmp_path / "array.h5"
        bem.write_free_field(pos, grid, f, path, verbose=False)
        low = load_table(path)
    else:
        low = free_field(bem.Table(np.empty((4, 24, 16)), grid, f, pos)).select(receivers=[1, 2, 3])
    high = free_field(low, positions=low.positions)
    joined = bem.join_frequencies(low.select(freqs=slice(8)), high.select(freqs=slice(8, None)))
    if not saved:
        joined = joined.interpolate_frequencies(f[1:] - 5.)
    x = free_field(joined, doa=azimuth_ring(12, 46.9999) @ rot)
    result = doa_error(x, free_field(joined), method="music", search="full")
    assert result["ambiguous"].all()
    np.testing.assert_allclose(result["angle_bounds"][:, 1], 93.9999, atol=1e-8)


def test_azimuth_ring_inputs():
    from stl2bem.analysis import azimuth_ring

    for n, angle in [(np.ma.masked, 0.), (3, np.ma.array(30., mask=True)), (4, np.nan),
                     (0, 0.), (2.5, 0.)]:
        with pytest.raises(ValueError):
            azimuth_ring(n, angle)
    grid = azimuth_ring(np.int64(12), np.ma.array(30., mask=False))
    np.testing.assert_allclose(grid, bem.direction_grid(np.arange(0, 360, 30), [30.]), atol=1.e-15)


@pytest.mark.parametrize("ring", [True, False])
def test_proportional_point_source_distances(ring):
    if ring:
        # Every microphone is equally far from a given source on the ring axis.
        c = np.array([.3, .2, .8])
        pos = c + .0625 * np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]])
        src = c + np.array([[0., 0., .5], [0., 0., -.9], [.9, 0., 0.]])
        f = np.arange(1, 17) * 500.
        offset = [1.e-3, 0., 0.]
    else:
        # The second distance is twice the first. Each difference spans whole cycles.
        r = np.arange(6., 11.) / 8
        y = np.sqrt(r**2 - (r**2 - .75)**2) * [1, -1, 1, -1, 1]
        pos = np.column_stack([r**2, y, np.zeros(5)])
        src = np.array([[.75, 0., 0.], [-.75, 0., 0.], [0., .75, 0.]])
        f = np.arange(1, 5) * 2744.
        offset = [0., 1.e-5, 0.]

    def field(s):
        d = s / np.linalg.norm(s, axis=1)[:, None]
        return free_field(bem.Table(np.ones((len(pos), len(s), len(f))), d, f, pos, sources=s))

    m = field(src)
    x = field(src[:1] + offset)
    result = doa_error(x, m, method="music", search="full")
    assert result["ambiguous"][0]
    np.testing.assert_allclose(result["angle_bounds"][0], angle_between(x.doa, m.doa[:2]))
    m.p[0, 1, 0] *= 1. + 1.e-8
    assert not doa_error(x, m, method="music", search="full")["ambiguous"][0]
    if not ring:
        f[-1] += 5.
        assert not doa_error(field(src[:1] + offset), field(src), method="music")["ambiguous"][0]
        f[-1] -= 5.
    pos[0, 0] += 1.e-5
    assert not doa_error(field(src[:1] + offset), field(src), method="music")["ambiguous"][0]


def test_nearby_point_sources():
    pos = np.array([[.4, 0, 1.7], [.423, -.011, 1.7], [.423, .011, 1.7], [.377, .011, 1.7]])
    f = np.arange(1, 17) * 500.
    base = bem.Table(np.ones((4, 1, len(f))), np.array([[1., 0., 0.]]), f, pos)

    def field(s):
        r = np.linalg.norm(s, axis=1)
        return free_field(base, doa=s / r[:, None], source_distance=r)

    m = field(np.array([[.4, 0, 1.71], [.4, 0, 1.69], [0., 1., 0.]]))
    x = field(np.array([[.4001, 0, 1.71], [.400001, 0, 1.71]]))
    for method in ("music", "srp-phat"):
        assert doa_error(x, m, method=method, search="full")["ambiguous"].all()
    m.p[2, 0, 3] *= 1. + 1.e-9
    assert not doa_error(x, m, method="music")["ambiguous"].any()


@pytest.mark.parametrize("step, fundamental", [(.08575, 2000.), (.0625, 2744.)])
def test_array_spacing_alias(step, fundamental):
    pos = np.zeros((8, 3))
    pos[:, 0] = np.arange(len(pos)) * step
    f = np.arange(1., 5.) * fundamental
    grid = np.array([[1., 0., 0.], [-1., 0., 0.], [0., 1., 0.]])
    angles = np.array([.01, .02, .05, .1, .25])
    # Opposite endfire directions differ by whole cycles at every microphone.
    def estimate(positions, hz):
        base = bem.Table(np.ones((8, 3, 4)), grid, hz, positions)
        model = free_field(base)
        truth = free_field(base, doa=bem.direction_grid(angles))
        return doa_error(truth, model, method="music", search="full", min_separation=45.)

    result = estimate(pos, f)
    assert result["ambiguous"].all()
    np.testing.assert_allclose(result["angle_bounds"][:, 0], angles, atol=1e-9)
    np.testing.assert_allclose(result["angle_bounds"][:, 1], 180. - angles, atol=1e-9)
    shifted = pos.copy()
    shifted[-1, 0] += .0001
    assert not estimate(shifted, f)["ambiguous"].any()
    f[-1] += 5.
    assert not estimate(pos, f)["ambiguous"].any()


def test_mirror_directions_after_frequency_join(tmp_path):
    grid = bem.direction_grid(np.arange(0., 360., 45.), [-43., 43.])
    freqs = np.arange(1, 17) * 500.
    pos = np.array([[23, 11, 10], [-21, 11, 10], [24, -13, 10], [-20, -13, 10]]) * .001
    path = tmp_path / "steering.h5"
    bem.write_free_field(pos, grid, freqs, path, verbose=False)
    t = load_table(path)
    promoted = t.interpolate_frequencies(freqs)
    combined = bem.join_frequencies(t.select(freqs=slice(8)), promoted.select(freqs=slice(8, None)))
    for model in (free_field(t), promoted, combined):
        assert doa_error(t, model, method="music")["ambiguous"].all()


def test_doa_frequency_mismatch(table):
    t = load_table(table)
    model = free_field(t)
    model.freqs = model.freqs + .001
    with pytest.raises(ValueError, match="same receivers and frequencies"):
        doa_error(t, model)


def test_tied_pole_and_repeated_sources(table):
    t = load_table(table, band=(500, 1500))
    out = doa_error(t, t, sources=[0, 3, 3, -1])
    assert out["ambiguous"].all()
    np.testing.assert_allclose(out["angle_bounds"], [[0, 180]] * 4, atol=1e-9)
    upper = t.select(doa=t.doa[:, 2] >= 0.)
    out = doa_error(t, upper, sources=[2])
    assert not out["ambiguous"].any()
    np.testing.assert_allclose(out["angle_bounds"], 0., atol=1e-9)
    empty = doa_error(t, upper, sources=[])
    assert empty["angle_bounds"].shape == (0, 2) and not empty["ambiguous"].size
    assert empty["elevation_bounds"].shape == (0, 2)
    assert empty["elevation_error"].shape == (0,)


@pytest.mark.parametrize("option, value", [
    ("method", "invalid"), ("search", "invalid"), ("sources", [0.5]),
    ("sources", [[0, 1]]), ("sources", [True, False]),
])
def test_doa_options(table, option, value):
    t = load_table(table)
    with pytest.raises(ValueError, match=option):
        doa_error(t, t, **{option: value})


def test_periodic_interpolation(table):
    t = free_field(load_table(table), doa=bem.direction_grid(np.arange(0, 360, 10)))
    t.doa = t.doa.astype(np.float32)
    order = np.arange(1, t.p.shape[1], 2)[::-1]
    ring = t.select(doa=order)
    az = np.arange(10., 360., 20.)
    p = ring.interpolate_azimuths(az)
    np.testing.assert_allclose(p.p, ring.p[:, ::-1], rtol=0, atol=1e-14)
    np.testing.assert_array_equal(p.freqs, t.freqs)
    np.testing.assert_array_equal(p.positions, t.positions)
    assert p.attrs["azimuth_step_deg"] == 20.
    assert "azimuth_step_deg" not in t.attrs
    mid = ring.interpolate_azimuths([360., -20., 0., 340.])
    np.testing.assert_array_equal(mid.p[:, :2], mid.p[:, 2:])
    np.testing.assert_allclose(mid.p[:, 0, 1], t.p[:, 0, 1], atol=1e-3)
    np.testing.assert_allclose(mid.p[:, 1, 1], t.p[:, 34, 1], atol=1e-3)
    np.testing.assert_array_equal(mid.p[:, :, 0], 1.)


def test_interpolate_point_sources(table):
    grid = bem.direction_grid(np.tile([0, 90, 180, 270], 2), 30)
    t = load_table(table, elevations=0).select(doa=slice(8))
    t.doa = grid
    t.sources = grid * np.repeat([1., 2.], 4)[:, None]
    t = free_field(t)
    with pytest.raises(ValueError, match="multiple ranges"):
        t.interpolate_azimuths(90, 30)
    p = t.interpolate_azimuths(90, 30, distance=2.)
    np.testing.assert_allclose(p.p[:, 0], t.p[:, 5])
    np.testing.assert_allclose(p.sources[0], t.sources[5])


@pytest.mark.parametrize("point", [False, True])
def test_azimuth_free_field_normalization(table, point, monkeypatch):
    from stl2bem import analysis

    monkeypatch.setattr(analysis, "_SPLINE_BLOCK_BYTES", 1)
    axes = bem.direction_grid([193, 103, 13, 283], [-30, 0, 15, 40])
    t = free_field(load_table(table), doa=axes, c=329.)
    if point:
        t.sources = 1.3 * t.doa
        t = free_field(t)
    gain = np.array([1., 2j, -1., .5+.1j])[:, None, None]
    t.p *= gain
    az = [328, 13, -32, 89, 103]
    out = t.interpolate_azimuths(az, 15, normalize=True)
    np.testing.assert_allclose(out.p, gain * free_field(out).p, atol=1e-13)
    np.testing.assert_array_equal(out.p[:, [1, 4]], t.p[:, [10, 6]])
    np.testing.assert_allclose(out.p, t.interpolate_directions(az, 15).p, atol=1e-13)
    assert out.attrs["free_field_normalized"] is True
    raw = t.interpolate_azimuths(az, 15)
    np.testing.assert_array_equal(raw.p, t.interpolate_azimuths(az, 15, normalize=False).p)
    assert np.max(abs(raw.p - out.p)) > .1
    with pytest.raises(ValueError, match="normalize"):
        t.interpolate_azimuths(az, 15, normalize="false")


def test_interpolation_preserves_frequency_precision(table):
    grid = bem.direction_grid([0, 90, 180, 270], [-20, 0, 20, 40])
    t = load_table(table).select(freqs=0)
    t.freqs = np.array([837.3], np.float32)
    field = free_field(t, doa=grid)
    for out in (field.interpolate_azimuths(0), field.interpolate_azimuths(0, normalize=True),
                field.interpolate_directions(0, 0)):
        assert out.freqs.dtype == t.freqs.dtype
        np.testing.assert_array_equal(out.response(837.3, 0), field.response(837.3, 0))


def test_incomplete_azimuths(table):
    t = load_table(table, elevations=0)
    for ids in [[0, 3, 6], [0, 3, 6, 6], [0, 3, 6, 10], np.arange(11)]:
        with pytest.raises(ValueError, match="four directions|full circle"):
            t.select(doa=ids).interpolate_azimuths(0)
    with pytest.raises(ValueError, match="poles"):
        load_table(table).interpolate_azimuths(0, 90)
    with pytest.raises(ValueError, match="azimuths"):
        t.interpolate_azimuths([np.nan])


def test_interpolate_directions(table, monkeypatch):
    from stl2bem import analysis

    monkeypatch.setattr(analysis, "_SPLINE_BLOCK_BYTES", 1)
    a = np.arange(15., 360., 30.)
    z = np.array([-90., -46., -15., 10., 41., 65., 90.])
    t = load_table(table)
    t.attrs["c_sound"] = 332.
    body = free_field(t, doa=bem.direction_grid(a, z))
    body = body.select(doa=np.random.default_rng(31).permutation(len(body.doa)))
    out = body.interpolate_directions([85., 0., 360., -15.], [48., -90., -11., 90.])
    expected = free_field(t, doa=bem.direction_grid([85., 0., 360., -15.], [48., -90., -11., 90.]))
    np.testing.assert_allclose(out.doa, expected.doa)
    np.testing.assert_allclose(out.p, expected.p, atol=2e-14, rtol=0)
    np.testing.assert_allclose(out.attrs["elevation_nodes_deg"], z)
    np.testing.assert_array_equal(out.freqs, t.freqs)
    np.testing.assert_array_equal(out.positions, t.positions)
    assert out.attrs["free_field_normalized"] and out.sources is None
    assert "elevation_nodes_deg" not in t.attrs


@pytest.mark.parametrize("normalize", [True, False])
def test_interpolate_directions_stored_values(table, normalize):
    rng = np.random.default_rng(74)
    a = np.arange(0, 360, 15)
    z = np.arange(-75, 76, 15)
    t = free_field(load_table(table), doa=bem.direction_grid(a, z))
    t.doa = t.doa.astype(np.float32).astype(float)
    t.p *= rng.random(t.p.shape) + 1j*rng.random(t.p.shape)
    selected = t.select(doa=np.arange(len(t.doa))[::-1])
    out = selected.interpolate_directions(a, z, normalize=normalize)
    np.testing.assert_array_equal(out.p, t.p)
    single = selected.interpolate_directions(90., 45., normalize=normalize)
    np.testing.assert_array_equal(single.p, t.p[:, [6 * len(z) + 8]])
    if not normalize:
        test = selected.interpolate_directions([20, 40, 110], -15, normalize=False)
        ring = selected.interpolate_azimuths([20, 40, 110], -15)
        np.testing.assert_allclose(test.p, ring.p, atol=1e-13)


def test_interpolate_direction_ranges(table):
    grid = bem.direction_grid(np.arange(0., 360., 30.), [-60., -20., 0., 20., 60.])
    t = free_field(load_table(table), doa=np.tile(grid, (2, 1)))
    t.sources = t.doa * np.repeat([1., 2.], len(grid))[:, None]
    model = free_field(t)
    with pytest.raises(ValueError, match="multiple ranges"):
        model.interpolate_directions([10, 100], 15.)
    with pytest.raises(ValueError, match="Nearest distance"):
        model.interpolate_directions(0, 0, distance=.5)
    part = model.interpolate_directions([10., 100.], [15., -35.], distance=2.)
    np.testing.assert_allclose(part.sources, 2*part.doa, rtol=0, atol=1e-14)
    np.testing.assert_allclose(part.p, free_field(part).p, rtol=1e-13)


@pytest.mark.parametrize("normalize", [True, False])
def test_interpolate_source_at_receiver(table, normalize):
    grid = bem.direction_grid([45, 135, 225, 315], [-30, 0, 30, 60])
    t = free_field(load_table(table), doa=grid)
    t.sources = .1 * grid
    point = free_field(t)
    with pytest.raises(ValueError, match="coincide"):
        point.interpolate_azimuths(0, distance=.1, normalize=normalize)
    with pytest.raises(ValueError, match="coincide"):
        point.interpolate_directions(0, 0, distance=.1, normalize=normalize)


@pytest.mark.parametrize("normalize", [True, False])
def test_interpolate_stored_point_source(tmp_path, normalize):
    path = tmp_path / "ring.h5"
    grid = bem.direction_grid(np.arange(0, 360, 30), [-30, 0, 30, 60])
    sources = (.1 * grid).astype(np.float32).astype(float)
    mic = sources[[5]] * (1 + 1e-7)
    bem.write_free_field(mic, None, [500.], path, sources=sources, verbose=False)
    t = load_table(path)
    a, e = t.az_el
    az = [a[5], a[5] + 1e-7]
    for out in (t.interpolate_azimuths(az, e[5], normalize=normalize),
                t.interpolate_directions(az, e[5], normalize=normalize)):
        np.testing.assert_array_equal(out.sources[0], sources[5])
        np.testing.assert_array_equal(out.p[:, 0], t.p[:, 5])
        assert not np.array_equal(out.sources[1], sources[5])
    moved = t.interpolate_azimuths(a[5], e[5], distance=.1, normalize=normalize)
    np.testing.assert_allclose(moved.sources, .1 * bem.direction_grid(a[5], e[5]), atol=1e-16,
                               rtol=0)


def test_interpolate_close_source(tmp_path):
    grid = bem.direction_grid([0, 90, 180, 270], [-45, 0, 30, 65])
    path = tmp_path / "point.h5"
    bem.write_free_field([[1.00000001, 0., 0.]], None, [1000.], path, sources=grid, verbose=False)
    t = load_table(path)
    out = t.interpolate_directions([0., 1e-6, 5e-6, 8e-6], 0., distance=1.)
    np.testing.assert_array_equal(out.p[:, 0], t.p[:, 1])
    np.testing.assert_allclose(out.p, free_field(out).p, rtol=1e-7)
    ring = t.interpolate_azimuths([0., 1e-6, 5e-6, 8e-6], distance=1., normalize=True)
    np.testing.assert_array_equal(ring.p[:, 0], t.p[:, 1])
    np.testing.assert_allclose(ring.p, free_field(ring).p, rtol=1e-7)


@pytest.mark.parametrize("normalize", [True, False])
def test_interpolate_normalized_directions(table, normalize):
    az = np.arange(0, 360, 5)
    grid = bem.direction_grid(az, [0, 10, 20, 30]).astype(np.float32)
    field = free_field(load_table(table), doa=grid)
    assert field.attrs["normalized_directions"]
    for out in (field.interpolate_azimuths(az, normalize=normalize),
                field.interpolate_directions(az, 0, normalize=normalize)):
        np.testing.assert_array_equal(out.doa, grid[::4])
        np.testing.assert_array_equal(out.p, field.p[:, ::4])
        np.testing.assert_array_equal(out._wave_directions, field._wave_directions[::4])
        np.testing.assert_array_equal(out.response(500, 35), field.response(500, 35))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("offset, level", [(59.13, 0.), (0., 52.5)])
def test_interpolate_azimuths_from_previous_table(table, dtype, offset, level):
    t = load_table(table).select(doa=np.arange(72) % 12)
    az = offset + np.arange(72) * 5
    t.doa = bem.direction_grid(az, level).astype(np.float32).astype(dtype)
    t.attrs.pop("normalized_directions", None)
    field = free_field(t)
    for normalize in (True, False):
        a, e = field.az_el
        out = field.interpolate_azimuths(a, e[0], normalize=normalize)
        np.testing.assert_array_equal(out.doa, field.doa)
        np.testing.assert_array_equal(out.p, field.p)


def test_interpolate_previous_directions(tmp_path):
    grid = bem.direction_grid([45, 135, 225, 315], [-45, 0, 30, 65]).astype(np.float32)
    path = tmp_path / "field.h5"
    pos = np.array([[10000., 0., 0.]])
    bem.write_free_field(pos, grid, [20000.], path, verbose=False)
    with h5py.File(path, "r+") as f:
        del f.attrs["normalized_directions"]
        f["p"][:] = np.exp(2j * np.pi * 20000 / 343 * (pos @ grid.T))[:, :, None]
        del f["doa_grid"]
        f["doa_grid"] = grid
    t = load_table(path)
    out = t.interpolate_directions([45., 45.00002], 0.)
    np.testing.assert_allclose(out.p, free_field(out).p, rtol=1e-7)
    other = tmp_path / "other.h5"
    bem.write_free_field(pos, bem.direction_grid(45.), [19999.], other, verbose=False)
    for part in (out.select(doa=[0]), t.interpolate_azimuths(45.),
                 t.interpolate_azimuths(45., normalize=True)):
        np.testing.assert_array_equal(part.doa, grid[[1]])
        np.testing.assert_array_equal(part.p, t.p[:, [1]])
        with pytest.raises(ValueError, match="source directions"):
            bem.join_frequencies(part, other)


def test_incomplete_direction_grid(table):
    t = load_table(table)
    with pytest.raises(ValueError, match="four elevations"):
        t.interpolate_directions(0, 0)
    grid = bem.direction_grid([0, 90, 180, 270], [-45, 0, 45, 90])
    x = free_field(t, doa=grid)
    with pytest.raises(ValueError, match="sampled range"):
        x.interpolate_directions(0, -46)
    with pytest.raises(ValueError, match="at least four directions"):
        x.select(doa=slice(1, None)).interpolate_directions(90, -22.5)
    with pytest.raises(ValueError, match="normalize"):
        x.interpolate_directions(0, 0, normalize=1)
    with pytest.raises(ValueError, match="point sources"):
        x.interpolate_directions(0, 0, distance=1.)
    x.p[:, -1] = -x.p[:, -1]
    with pytest.raises(ValueError, match="conflicting pressures"):
        x.interpolate_directions(90, 90)


def test_angles_for_stored_directions(table):
    t = load_table(table, elevations=0, band=(500., 1500.))
    np.testing.assert_array_equal(angle_between(t.doa, t.doa), 0.)
    np.testing.assert_array_equal(angle_between(t.doa, -t.doa), 180.)
    np.testing.assert_array_equal(doa_error(t, t, search="full")["angle"], 0.)
    a = np.deg2rad(1e-8)
    pairs = np.array([[np.cos(a), np.sin(a), 0.], [-np.cos(a), np.sin(a), 0.]])
    np.testing.assert_allclose(angle_between([1., 0., 0.], pairs), [1e-8, 180. - 1e-8],
                               atol=1e-13, rtol=0)
    with pytest.raises(ValueError, match="nonzero"):
        angle_between(np.zeros(3), pairs)


def test_music_null_vectors(table):
    t = load_table(table, elevations=0, band=(500, 500))
    silent = load_table(table, elevations=0, band=(500, 500))
    silent.p.fill(0)
    with pytest.raises(ValueError, match="direction"):
        doa_error(silent, t, method="music", sources=[0])
    x = np.array([[1.], [2.], [1.]])
    s = np.array([[0., 1., 1.], [0., 1., 0.], [0., 1., 0.]])[:, :, None]
    scores = _music(x, s)
    assert scores[0] == 0 and scores.argmax() == 1
    np.testing.assert_array_equal(_music(x * 0, s), np.zeros(3))
    np.testing.assert_array_equal(_music(x, s * 0), np.zeros(3))
    np.testing.assert_array_equal(_music(np.c_[x, x * 0], np.repeat(s, 2, axis=2)), scores)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_music_matches_noise_subspace(dtype):
    rng = np.random.default_rng(9)
    x = (rng.normal(size=(5, 7)) + 1j * rng.normal(size=(5, 7))).astype(dtype)
    a = (rng.normal(size=(5, 13, 7)) + 1j * rng.normal(size=(5, 13, 7))).astype(dtype)
    expected = np.zeros(13)
    for j in range(7):
        column = x[:, j:j + 1].astype(complex)
        _, vectors = np.linalg.eigh(column @ column.conj().T)
        steering = a[:, :, j].astype(complex)
        steering /= np.linalg.norm(steering, axis=0)
        noise = vectors[:, :-1].conj().T @ steering
        score = 1. / (np.linalg.norm(noise, axis=0)**2 + 1e-12)
        expected += score / score.max()
    np.testing.assert_allclose(_music(x, a), expected, rtol=1e-13)


def test_partial_read(table, monkeypatch):
    read = h5py.Dataset.__getitem__
    calls = []

    def record(dataset, key):
        data = read(dataset, key)
        if dataset.name == "/p":
            calls.append(data.size)
        return data

    monkeypatch.setattr(h5py.Dataset, "__getitem__", record)
    t = load_table(table, receivers=[3, 1], elevations=0, band=(500, 500))
    assert t.p.shape == (2, 12, 1)
    assert sum(calls) == t.p.size


@pytest.mark.parametrize("index", [(2, 0, 2), np.array(2), slice(None, None, -1), []])
def test_receiver_selection_matches_partial_read(table, index):
    part = load_table(table, receivers=index)
    selected = load_table(table).select(receivers=index)
    np.testing.assert_array_equal(part.p, selected.p)
    np.testing.assert_array_equal(part.original_microphones, selected.original_microphones)


def test_original_microphones(table):
    part = load_table(table, receivers=[2, 0, 2])
    np.testing.assert_array_equal(part.original_microphones, [3, 1, 3])
    masked = part.select(receivers=[True, True, False]).select(receivers=slice(None, None, -1))
    for result in (masked, free_field(masked), masked.interpolate_frequencies([250, 500]),
                   masked.interpolate_azimuths([30, 45]), masked.select(freqs=0)):
        np.testing.assert_array_equal(result.original_microphones, [1, 3])
    np.testing.assert_array_equal(masked.select(receivers=-1).original_microphones, [3])
    assert free_field(masked, positions=masked.positions[::-1]).original_microphones is None


def test_join_microphones_at_same_position(tmp_path):
    path = tmp_path / "shared.h5"
    bem.write_free_field([[.1, 0, 0]] * 2, np.eye(3), [500, 1000], path, verbose=False)
    t = load_table(path)
    low = t.select(freqs=0)
    high = load_table(path, receivers=[0, 1], band=(1000, 1000))
    joined = bem.join_frequencies(low, high)
    np.testing.assert_array_equal(joined.original_microphones, [1, 2])
    mixed = bem.join_frequencies(low, high.select(receivers=[1, 0]))
    assert mixed.original_microphones is None
    assert mixed.select(receivers=0).original_microphones is None
    out = tmp_path / "mixed.csv"
    with pytest.raises(ValueError, match="original microphone"):
        bem.write_csv(mixed, out, original_microphones=True)
    assert not out.exists()
    assert bem.write_csv(mixed, out) == 12


@pytest.mark.parametrize("index", [2**64 - 1, np.array([2**64 - 1], dtype=np.uint64)])
def test_oversized_index(table, index):
    full = load_table(table)
    with pytest.raises(IndexError, match="receivers"):
        load_table(table, receivers=index)
    for key, name in (("receivers", "receivers"), ("doa", "directions"), ("freqs", "frequencies")):
        with pytest.raises(IndexError, match=name):
            full.select(**{key: index})
    with pytest.raises(IndexError, match="sources"):
        doa_error(full, full, sources=np.atleast_1d(index))
    ok = full.select(receivers=np.array([3, 0, 3], dtype=np.uint64))
    np.testing.assert_array_equal(ok.p, full.p[[-1, 0, -1]])


def test_selected_axis_counts(table):
    with h5py.File(table, "r+") as f:
        f.attrs.update(n_az=12, n_el=3)
    full = load_table(table)
    part = load_table(table, receivers=[2, 0, 2], elevations=0, band=(500, 1000))
    selected = full.select(receivers=[2, 0, 2], doa=slice(1, None, 3), freqs=[1, 2])
    np.testing.assert_array_equal(part.p, selected.p)
    for t in (part, selected):
        assert tuple(t.attrs[k] for k in ("n_panels", "n_doa", "n_freq")) == t.p.shape
        assert (t.attrs["n_az"], t.attrs["n_el"]) == (12, 1)
    mask = np.tile([True, False, True], 12)
    for t in (full.select(doa=mask), load_table(table, elevations=[-90, 90])):
        assert (t.attrs["n_az"], t.attrs["n_el"]) == (12, 2)
        assert t.select(doa=slice(1, None, 2)).attrs["n_el"] == 1
    for idx in ([1, 4, 8, 10], [0, 1, 3, 3], [0, 1, 4, 3], [], [1, 1], [1, -35]):
        subset = full.select(doa=idx)
        assert "n_az" not in subset.attrs and "n_el" not in subset.attrs
    assert full.attrs["n_az"] == 12 and full.attrs["n_el"] == 3
    assert full.attrs["n_doa"] == 36


@pytest.mark.parametrize("value", [11, 0, "12", 12.5])
def test_inconsistent_grid_counts(table, value):
    with h5py.File(table, "r+") as f:
        f.attrs.update(n_az=value, n_el=3)
    part = load_table(table, elevations=0)
    assert "n_az" not in part.attrs and "n_el" not in part.attrs


@pytest.mark.parametrize("name, value, message", [
    ("doa_grid", [0., 0., 0.], "unit vectors"),
    ("positions", [np.nan, 0., 0.], "receivers"),
    ("freqs", -1., "frequencies"),
])
def test_load_invalid_axis(table, name, value, message):
    with h5py.File(table, "r+") as f:
        f[name][0] = value
    with pytest.raises(ValueError, match=message):
        load_table(table)


def test_load_point_source_direction(tmp_path):
    path = tmp_path / "point.h5"
    bem.write_free_field([[.1, 0, 0]], None, [1000], path, sources=[[.7, 0, 0]], verbose=False)
    with h5py.File(path, "r+") as f:
        f["doa_grid"][0] = [-1, 0, 0]
    with pytest.raises(ValueError, match="point sources and directions disagree"):
        load_table(path)


def test_disjoint_selection(table):
    with h5py.File(table, "r+") as f:
        f["freqs"][:] = [500, 0, 1500, 1000]
    t = load_table(table)
    part = load_table(table, receivers=[3, 1], elevations=[-90, 0], band=(500, 1000))
    expected = t.select(receivers=[3, 1], doa=t.az_el[1] <= 0, freqs=[0, 3])
    np.testing.assert_array_equal(part.p, expected.p)
    np.testing.assert_array_equal(part.doa, expected.doa)
    np.testing.assert_array_equal(part.freqs, expected.freqs)


@pytest.mark.parametrize("bad", ["4,NA,6", "4,,6", "4,6", "4,5,6,7", "4,inf,6", "4,5,nan"])
def test_invalid_microphone_row(tmp_path, bad):
    path = tmp_path / "mics.csv"
    path.write_text(f"# mm\nx,y,z\n1,2,3\n{bad}\n7,8,9\n")
    with pytest.raises(ValueError, match="line 4"):
        bem.load_mic_positions(path)


@pytest.mark.parametrize("bad", ["1,NA,3", "id,x,y,z", "x,y,z,"])
def test_first_microphone_row(tmp_path, bad):
    path = tmp_path / "mics.csv"
    path.write_text(f"{bad}\n1,2,3\n")
    with pytest.raises(ValueError, match="line 1"):
        bem.load_mic_positions(path)


def test_microphone_formats(tmp_path):
    path = tmp_path / "mics.csv"
    path.write_text("# mm\nX, Y, Z\n1, 2, 3\n\n4 5 6\n")
    np.testing.assert_array_equal(bem.load_mic_positions(path), [[1, 2, 3], [4, 5, 6]])
    path = tmp_path / "mics.json"
    path.write_text('{"mics": [[1, 2, 3], [4, 5, 6]]}')
    np.testing.assert_array_equal(bem.load_mic_positions(path), [[1, 2, 3], [4, 5, 6]])
    path.write_text('[[1, 2, NaN]]')
    with pytest.raises(ValueError, match="finite"):
        bem.load_mic_positions(path)


def solve(path, receiver, **kwargs):
    m = bem.mesh_from_arrays(*box(.1, .1, .1, 2))
    bem.solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [1000, 1200],
                    np.eye(3)[:2], path, receivers=[receiver], use_chief=False,
                    backend="numpy", verbose=False, **kwargs)


def test_resume_receiver_precision(tmp_path):
    path = tmp_path / "p.h5"
    a = [.050000001, .0500000001, .01]
    b = [a[1], a[0], a[2]]
    np.testing.assert_array_equal(np.float32(a), np.float32(b))
    solve(path, a)
    expected = load_table(path).p
    with h5py.File(path, "r+") as f:
        f["freq_done"][1] = 0
        f["p"][:, :, 1] = np.nan
    with pytest.raises(ValueError, match="cannot resume"):
        solve(path, b, resume=True)
    solve(path, a, resume=True)
    np.testing.assert_array_equal(load_table(path).p, expected)


def test_resume_centroid_quadrature(tmp_path):
    mesh = mesh_from_arrays(*icosphere(.1, 1))
    path = tmp_path / "centroid.h5"
    args = (mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
            [500.], np.eye(3), path)
    opts = dict(panel_indices=[0], use_chief=False, integration="centroid",
                backend="numpy", verbose=False)
    solve_table(*args, **opts)
    before = path.read_bytes()
    for mode in ("check", True):
        with pytest.raises(ValueError, match="dyn_quad"):
            solve_table(*args, dyn_quad=2, resume=mode, **opts)
        assert path.read_bytes() == before


@pytest.mark.parametrize("adjoint", [True, False])
def test_resume_nonfinite_slice(tmp_path, adjoint):
    path = tmp_path / "p.h5"
    receiver = [.2, 0, 0]
    solve(path, receiver, adjoint=adjoint)
    expected = load_table(path).p
    with h5py.File(path, "r+") as f:
        f["p"][0, 0, 1] = np.nan
        f["p"][0, 0, 0] = 123.
    expected[0, 0, 0] = 123.
    solve(path, receiver, adjoint=adjoint, resume=True)
    np.testing.assert_array_equal(load_table(path).p, expected)


@pytest.mark.parametrize("adjoint", [True, False])
def test_nonfinite_direct_pressure(tmp_path, monkeypatch, adjoint):
    path = tmp_path / "p.h5"
    plane_waves = bem.bem_core.plane_waves

    def invalid(*args, **kwargs):
        values = plane_waves(*args, **kwargs)
        if len(args[2]) == 1:
            values[:] = np.nan
        return values

    monkeypatch.setattr(bem.bem_core, "plane_waves", invalid)
    with pytest.raises(FloatingPointError, match="1000"):
        solve(path, [.2, 0, 0], adjoint=adjoint)
    with h5py.File(path) as f:
        assert not f["freq_done"][:].any()


@pytest.mark.parametrize("angle", [90, 180, 270, 360, 990, 1440, -990])
def test_source_on_axis(tmp_path, angle):
    source = bem.direction_grid([angle]) * .2
    same = np.round(source[0], 1)
    path = tmp_path / "axial.h5"
    with pytest.raises(ValueError, match="coincide"):
        solve(path, same, sources=source, precision="double")
    with pytest.raises(ValueError, match="coincide"):
        bem.write_free_field([same], None, [500], path, sources=source)
    with pytest.raises(ValueError, match="coincide"):
        bem.rigid_sphere_point(1., .1, [same], source)
    assert not path.exists()
    nearby = same + [0., 0., 1e-9]
    bem.write_free_field([nearby], None, [500], path, sources=source, verbose=False)
    table = load_table(path)
    assert np.isfinite(table.p).all()
    with pytest.raises(ValueError, match="coincide"):
        free_field(table, positions=[same])


def test_coincident_source(tmp_path):
    path = tmp_path / "p.h5"
    point = [.2, 0, 0]
    with pytest.raises(ValueError, match="coincide"):
        solve(path, point, sources=[point], precision="double")
    assert not path.exists()
    with pytest.raises(ValueError, match="coincide"):
        bem.write_free_field([point], None, [500], path, sources=[point])
    assert not path.exists()
    bem.write_free_field([[.3, 0, 0]], None, [500], path, sources=[point], verbose=False)
    with pytest.raises(ValueError, match="coincide"):
        free_field(load_table(path), positions=[point])


@pytest.mark.parametrize("point", [[0, 0, 0], [0, np.nan, .2]])
def test_invalid_point_source(tmp_path, point):
    path = tmp_path / "p.h5"
    receiver = [.2, 0, 0]
    with pytest.raises(ValueError, match="point source"):
        solve(path, receiver, sources=[point])
    with pytest.raises(ValueError, match="point source"):
        bem.write_free_field([receiver], None, [500], path, sources=[point])
    assert not path.exists()


def test_nonfinite_receiver(tmp_path):
    path = tmp_path / "p.h5"
    receiver = [np.nan, 0, 0]
    with pytest.raises(ValueError, match="receiver"):
        solve(path, receiver)
    with pytest.raises(ValueError, match="receiver"):
        bem.write_free_field([receiver], np.eye(3), [500], path)
    assert not path.exists()


@pytest.mark.parametrize("dtype", ["f4", "f8"])
@pytest.mark.parametrize("method", ["music", "srp-phat"])
def test_band_endpoint(tmp_path, dtype, method):
    from stl2bem.analysis import azimuth_ring

    path = tmp_path / "ring.h5"
    freqs = np.fft.rfftfreq(24, 1 / 16000)
    bem.write_free_field(.1 * azimuth_ring(4), azimuth_ring(12), freqs, path, verbose=False)
    with h5py.File(path, "r+") as f:
        np.testing.assert_array_equal(f["freqs"][:], freqs)
        if dtype == "f4":
            del f["freqs"]
            f["freqs"] = freqs.astype(dtype)
    band = (freqs[1], freqs[1])
    t = load_table(path)
    part = load_table(path, band=band)
    np.testing.assert_array_equal(part.p, t.p[:, :, 1:2])
    e = doa_error(t, free_field(t), band=band, method=method)
    np.testing.assert_allclose(e["azimuth_error"], 0., atol=1e-5)
    with pytest.raises(ValueError, match="direction"):
        doa_error(t, t, band=(0, 0), method=method)


def test_free_field_sound_speed(tmp_path):
    path = tmp_path / "free.h5"
    bem.write_free_field([[.1, 0, 0]], np.eye(3), [4000], path, c=330, verbose=False)
    t = load_table(path)
    u = free_field(t)
    assert u.attrs["c_sound"] == 330
    np.testing.assert_allclose(u.p, t.p, atol=2e-6)
    assert abs(free_field(t, c=343).p - t.p).max() > .1


@pytest.mark.parametrize("grid", [np.fft.fftfreq(5, 1/2000), [np.nan], [np.inf], [1j], [], [[1]]])
def test_invalid_frequency_grid(tmp_path, grid):
    path = tmp_path / "table.h5"
    m = bem.mesh_from_arrays(*box(.1, .1, .1, 1))
    with pytest.raises(ValueError, match="frequencies"):
        bem.solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, grid, np.eye(3),
                        path, panel_indices=[0], backend="numpy", verbose=False)
    with pytest.raises(ValueError, match="frequencies"):
        bem.write_free_field([[.1, 0, 0]], np.eye(3), grid, path, verbose=False)
    assert not path.exists()


def test_resume_refuses_other_settings(tmp_path):
    m = mesh_from_arrays(*icosphere(0.05, 1))
    kw = dict(receivers=np.array([[0.1, 0.0, 0.0]]), use_chief=False, backend="numpy",
              verbose=False)
    doa = np.array([[1.0, 0, 0]])
    fn = str(tmp_path / "r.h5")
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0, 600.0], doa, fn, **kw)
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0, 600.0], doa, fn,
                resume=True, **kw)
    with pytest.raises(ValueError, match="freqs"):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0, 700.0], doa, fn,
                    resume=True, **kw)
    with pytest.raises(ValueError, match="formulation"):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0, 600.0], doa, fn,
                    resume=True, formulation="burton-miller", **kw)
    # same shapes, other problem: speed of sound, a moved mesh, the integration rule order
    with pytest.raises(ValueError, match="speed of sound"):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0, 600.0], doa, fn,
                    resume=True, c=340.0, **kw)
    with pytest.raises(ValueError, match="mesh"):
        solve_table(m.verts * 1.01, m.tris, m.centroids * 1.01, m.normals, m.areas * 1.0201,
                    [500.0, 600.0], doa, fn, resume=True, **kw)
    with pytest.raises(ValueError, match="dyn_quad"):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0, 600.0], doa, fn,
                    resume=True, dyn_quad=3, **kw)
    import h5py
    with h5py.File(fn, "a") as f:
        del f.attrs["setup_sha256"]
    with pytest.raises(ValueError, match="fingerprint"):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0, 600.0], doa, fn,
                    resume=True, **kw)


def test_load_checks_only_selected_frequencies(tmp_path):
    import h5py

    path = tmp_path / "partial.h5"
    with h5py.File(path, "w") as f:
        f["p"] = np.ones((1, 1, 3), np.complex64)
        f["positions"] = np.zeros((1, 3))
        f["doa_grid"] = [[1., 0., 0.]]
        f["freqs"] = [0., 500., 1000.]
    assert load_table(path).p.shape == (1, 1, 3)
    with h5py.File(path, "r+") as f:
        f["freq_done"] = [1, 1, 0]
    assert load_table(path, band=(0., 500.)).p.shape == (1, 1, 2)
    with pytest.raises(ValueError, match="incomplete.*1000"):
        load_table(path)
    with h5py.File(path, "r+") as f:
        f["freq_done"][2] = 1
        f["p"][0, 0, 2] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        load_table(path)
    assert load_table(path, band=(500., 500.)).p.shape == (1, 1, 1)


def test_sofa_rejects_incomplete_table(tmp_path):
    import h5py
    pytest.importorskip("sofar")
    from stl2bem.sofa import main

    path = tmp_path / "incomplete.h5"
    with h5py.File(path, "w") as f:
        f["p"] = np.zeros((1, 1, 1), np.complex64)
        f["positions"] = np.zeros((1, 3))
        f["doa_grid"] = [[1., 0., 0.]]
        f["freqs"] = [500.]
        f["freq_done"] = [0]
    with pytest.raises(SystemExit, match="incomplete.*500"):
        main([str(path)])
    assert not path.with_suffix(".sofa").exists()


def test_resume_continues_an_interrupted_table(tmp_path):
    """Resuming preserves completed frequencies and requires the same setup fingerprint.
    """
    import h5py
    m = mesh_from_arrays(*icosphere(0.05, 1))
    kw = dict(receivers=np.array([[0.1, 0.0, 0.0], [0.0, 0.0, 0.1]]), use_chief=False,
              backend="numpy", verbose=False, extra_metadata={"setup_sha256": "not the solver's"})
    doa = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    freqs = [300.0, 500.0, 700.0]
    full, cut = str(tmp_path / "full.h5"), str(tmp_path / "cut.h5")
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, freqs, doa, full, **kw)
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, freqs, doa, cut, **kw)
    with h5py.File(cut, "a") as f:  # interrupted after one frequency
        assert f.attrs["setup_sha256"] != "not the solver's"
        f["p"][:, :, 1:] = 0
        f["freq_done"][1:] = 0
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, freqs, doa, cut,
                resume=True, **kw)
    assert np.array_equal(load_table(cut).p, load_table(full).p)
    with pytest.raises(ValueError, match="frequencies"):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas,
                    [300.0, 500.0, 700.0 * (1 + 1e-7)], doa, cut, resume=True, **kw)


@pytest.mark.parametrize("r, d, n", [(3, 32760, 2), (5, 30001, 3), (4, 65000, 1),
                                   (31, 5, 4), (2, 65537, 3)])
def test_pressure_storage(tmp_path, r, d, n):
    from stl2bem._table_io import pressure_bytes

    grid = bem.direction_grid(360 * np.arange(d) / d, [0.])
    path = tmp_path / "field.h5"
    bem.write_free_field(np.zeros((r, 3)), grid, np.arange(n), path, verbose=False)
    with h5py.File(path) as f:
        p = f["p"]
        assert p.id.get_storage_size() == pressure_bytes(r, d, n)
        if p.chunks:
            assert p.chunks[2] == 1
            assert np.prod(p.chunks) * p.dtype.itemsize <= 512 * 1024
        if (r, d) == (3, 32760):
            assert p.id.get_storage_size() == p.nbytes


@pytest.mark.parametrize("point", [False, True])
def test_free_field_blocks(point, tmp_path, monkeypatch):
    from stl2bem import bem_core
    from stl2bem.kernels import point_sources

    d = 16385
    directions = bem.direction_grid(np.arange(d) * (360. / d), [0.])
    microphones = np.array([[0., 0., 0.], [.01, .01, 0.], [.05, 0., .02], [0., .01, 0.]])
    if not point:
        microphones += [1.2, -.8, .25]
    sources = directions * np.geomspace(.1, 1e6, d)[:, None] if point else None
    frequencies = np.r_[0., 31.25, np.linspace(90., 24000., 15)]
    path = tmp_path / "field.h5"
    block_size = []
    fill = bem_core._free_field_spectrum

    def measure(block, *args):
        block_size.append(block.nbytes)
        fill(block, *args)

    monkeypatch.setattr(bem_core, "_free_field_spectrum", measure)
    bem.write_free_field(microphones, directions, frequencies, path, verbose=False,
                         freq_chunk=100, sources=sources)
    assert max(block_size) <= 8 * 1024 ** 2
    assert sum(block_size) == d * len(microphones) * len(frequencies) * 16
    stored = load_table(path)
    result = free_field(stored)
    for i, f in enumerate(frequencies):
        k = 2 * np.pi * f / 343.
        if point:
            exact = point_sources(k, sources, microphones, np.complex128, np)
        else:
            exact = np.exp(1j * k * (microphones @ directions.T))
        np.testing.assert_allclose(stored.p[:, :, i], exact, atol=1e-7, rtol=1e-7)
        np.testing.assert_allclose(result.p[:, :, i], exact, atol=1e-12, rtol=1e-12)


def test_frequency_chunks_resume(tmp_path):
    """A large direction grid can be read by receiver and resumed by frequency."""
    import h5py
    from stl2bem import spherical_doa_grid

    mesh = mesh_from_arrays(*icosphere(0.05, 0))
    grid, _, _ = spherical_doa_grid(512, 4)
    path = tmp_path / "chunked.h5"
    args = (mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
            [0., 400., 800.], grid, path)
    opts = dict(panel_indices=[0, 1], backend="numpy", use_chief=False, verbose=False)
    solve_table(*args, **opts)
    with h5py.File(path, "r+") as f:
        assert f["p"].chunks[-1] == 1
        expected = f["p"][:]
        f["freq_done"][1] = 0
        f["p"][:, :, 1] = np.nan
    solve_table(*args, resume=True, **opts)
    np.testing.assert_array_equal(load_table(path).p, expected)


def test_sofa_export(tmp_path):
    """A table written as SOFA (GeneralTF) reads back with the same values, directions and
    receivers.
    """
    sf = pytest.importorskip("sofar")
    from stl2bem.analysis import Table
    from stl2bem.sofa import write_sofa
    rng = np.random.default_rng(1)
    doa = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [-0.6, 0, 0.8]])
    pos = rng.normal(size=(3, 3)) * 0.05
    freqs = np.array([0.0, 500.0, 1000.0])
    p = rng.normal(size=(3, 4, 3)) + 1j * rng.normal(size=(3, 4, 3))
    fn = write_sofa(Table(p, doa, freqs, pos, {"body_id": "test"}), tmp_path / "t.sofa")
    s = sf.read_sofa(str(fn))
    assert s.GLOBAL_SOFAConventions == "GeneralTF"
    assert np.allclose(s.Data_Real + 1j * s.Data_Imag, p.transpose(1, 0, 2))
    assert np.allclose(s.N, freqs) and np.allclose(s.ReceiverPosition, pos)
    az, el = np.radians(s.SourcePosition[:, 0]), np.radians(s.SourcePosition[:, 1])
    assert np.allclose(np.column_stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az),
                                        np.sin(el)]), doa)
