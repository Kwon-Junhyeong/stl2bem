"""Reflection from a rigid plane and coupling to the body."""
import warnings

import h5py
import numpy as np
import pytest

import stl2bem as bem
from stl2bem.analysis import free_field
from stl2bem.run import main
from stl2bem.shapes import box


@pytest.fixture
def device():
    return bem.mesh_from_arrays(*box(.08, .04, .06, 2, center=(.01, .02, .12)))


def solve(mesh, path, grid, **options):
    settings = dict(backend="numpy", precision="double", verbose=False,
                    use_chief=False, panel_indices=[0, 6])
    if "receivers" in options:
        del settings["panel_indices"]
    settings.update(options)
    f = settings.pop("freqs", [0., 250., 500., 750., 1000.])
    return bem.solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                           f, grid, path, **settings)


@pytest.mark.parametrize("mode", ["surface", "field", "panel"])
@pytest.mark.parametrize("chief", [False, True])
@pytest.mark.parametrize("rule", ["near", "analytic"])
def test_image_body(device, tmp_path, mode, chief, rule):
    m, z = device, .032
    grid = bem.direction_grid([0., 37.], [0., 58., 90.])
    sign = np.array([1., 1., -1.])
    image = m.verts * sign + [0., 0., 2 * z]
    tri = np.vstack((m.tris, m.tris[:, ::-1] + len(m.verts)))
    pair = bem.mesh_from_arrays(np.vstack((m.verts, image)), tri)
    points = np.array([[.01, .02, .12], [.018, .014, .129]])
    settings = dict(integration=rule, use_chief=chief, dyn_quad=3)
    if mode == "surface":
        p, w, _ = bem.surface_receivers([[.05, .04, .15], [.05, 0., .11]], m, verbose=False)
        settings.update(receivers=p, receiver_elements=w)
    elif mode == "field":
        settings.update(receivers=[[.08, .013, .09], [.01, .02, .065]])
    full = tmp_path / "pair.h5"
    mirrored = np.vstack((points, points * sign + [0., 0., 2 * z]))
    solve(pair, full, np.vstack((grid, grid * sign)), **settings, adjoint=False,
          chief_points=mirrored if chief else None)
    table = bem.load_table(full)
    k = 2 * np.pi * table.freqs / 343.
    phase = np.exp(2j * z * np.outer(grid[:, 2], k))
    direct, reflected = np.split(table.p, 2, axis=1)
    expected = direct + phase * reflected
    for adjoint in (True, False):
        path = tmp_path / "plane.h5"
        solve(m, path, grid, **settings, rigid_plane_z=z, adjoint=adjoint,
              chief_points=points if chief else None, doa_chunk=2)
        result = bem.load_table(path)
        np.testing.assert_array_equal(result.p[:, :, 0], 2.)
        np.testing.assert_allclose(result.p, expected, atol=2e-6, rtol=2e-6)


def test_plane_without_interior_points(device, tmp_path, capsys):
    out = tmp_path / "plane.h5"
    with pytest.warns(RuntimeWarning, match="No CHIEF points") as caught:
        solve(device, out, bem.direction_grid([0, 90]), freqs=[1000., 7000.],
              rigid_plane_z=0.)
    assert "Burton-Miller" not in str(caught[0].message)
    main(["inspect", str(out)])
    detail = capsys.readouterr().out
    assert "No CHIEF points" in detail and "Burton-Miller" not in detail


def test_plane_rows_and_resume(device, tmp_path):
    path, grid = tmp_path / "saved.h5", bem.direction_grid([0, 37, 81], [0, 37])
    opts = dict(receivers=[[.071, .05, .11]], save_adjoint=True, frequency_workers=2)
    solve(device, path, grid, rigid_plane_z=-0., **opts)
    table = bem.load_table(path)
    assert table.attrs["rigid_plane_z"] == 0
    other = bem.evaluate_directions(path, [0, 37, 81], [0, 37])
    np.testing.assert_allclose(table.p, other.p, atol=1e-7)
    assert other.attrs["rigid_plane_z"] == 0
    with pytest.raises(ValueError, match="nonnegative"):
        bem.evaluate_directions(path, 0, -1)
    solve(device, path, grid, rigid_plane_z=0., resume=True, **opts)
    for z in (None, .01):
        with pytest.raises(ValueError, match="rigid_plane_z"):
            solve(device, path, grid, rigid_plane_z=z, resume=True, **opts)
    with h5py.File(path, "r+") as f:
        f.attrs["rigid_plane_z"] = .01
    with pytest.raises(ValueError, match="rigid_plane_z"):
        bem.evaluate_directions(path, 0)


def test_rejected_height_metadata_preserves_file(device, tmp_path):
    path = tmp_path / "old.h5"
    path.write_bytes(b"old")
    for key in (b"rigid_plane_z", "rigid_plane_z", "rigid_plane_z\0"):
        with pytest.raises(ValueError, match="extra_metadata|rigid_plane_z"):
            solve(device, path, bem.direction_grid(0), extra_metadata={key: 0.})
        assert path.read_bytes() == b"old"


def test_interpolation_at_negative_half_period():
    grid = bem.direction_grid(0)
    pos = np.array([[.5, 0., 0.]])
    table = free_field(bem.Table(None, grid, np.arange(5) * 300., pos), c=300.)
    with pytest.warns(UserWarning, match="Interpolation can miss"):
        table.interpolate_frequencies([0, 150, 300])


def test_reflected_elevation_sampling(device, tmp_path):
    path = tmp_path / "coarse.h5"
    grid = bem.direction_grid(np.arange(0, 360, 45), [0, 30, 60, 90])
    solve(device, path, grid, rigid_plane_z=-.4, save_adjoint=True)
    coarse = bem.load_table(path)
    with pytest.warns(UserWarning, match="evaluate_directions"):
        coarse.interpolate_directions(0, 15)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        coarse.interpolate_directions(10, 30)
        coarse.select(freqs=[0, 1]).interpolate_directions(0, 15)
    direct = tmp_path / "between.h5"
    solve(device, direct, bem.direction_grid(0, 15), rigid_plane_z=-.4)
    evaluated = bem.evaluate_directions(path, 0, 15)
    np.testing.assert_allclose(bem.load_table(direct).p, evaluated.p, atol=1e-7)


def test_plane_height_and_interpolation(device, tmp_path):
    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    grid = bem.direction_grid(0, 90)
    # The specular reflection arrives one full period after the phase reference.
    z = (.09 - 343. / 250) / 2
    solve(device, a, grid, rigid_plane_z=z, receivers=[[.1, .02, .09]])
    solve(device, b, grid, freqs=[1250], receivers=[[.1, .02, .09]])
    with pytest.raises(ValueError, match="rigid_plane_z"):
        bem.join_frequencies(a, b)
    original = bem.load_table(a)
    with pytest.warns(UserWarning, match="Interpolation can miss"):
        fine = original.interpolate_frequencies(np.arange(0, 1001, 50))
    left = fine.select(freqs=slice(0, 10))
    joined = bem.join_frequencies(left, fine.select(freqs=slice(10, None)))
    assert joined.attrs["rigid_plane_z"] == z
    with pytest.warns(UserWarning, match="plane reflection.*250 Hz"):
        joined.impulse_response(sample_rate=4000)
    with pytest.warns(UserWarning, match="250 Hz"):
        fine.interpolate_frequencies([0, 25, 50])


@pytest.mark.parametrize("options", [
    dict(rigid_plane_z=z) for z in (.09, .15, np.inf, True, [0.])
] + [
    dict(precision="single"), dict(solver="iterative"), dict(formulation="burton-miller"),
    dict(integration="centroid"), dict(normalized_admittance=.1), dict(sources=[[1., 0., 0.]]),
    dict(receivers=[[.2, .1, 0.]]), dict(extra_metadata={b"rigid_plane_z": .01}),
])
def test_invalid_plane_keeps_output(device, tmp_path, options):
    path = tmp_path / "existing.h5"
    path.write_bytes(b"previous")
    settings = dict(rigid_plane_z=0.)
    settings.update(options)
    with pytest.raises(ValueError):
        solve(device, path, bem.direction_grid(0), **settings)
    assert path.read_bytes() == b"previous"


def test_cli_and_simulation(device, tmp_path, capsys):
    model = bem.write_stl(tmp_path / "box.stl", device.verts[device.tris])
    mics, dest = tmp_path / "mics.csv", tmp_path / "plane.h5"
    mics.write_text(".05,.014,.105\n", encoding="ascii")
    args = ["--stl", str(model), "--units", "m", "--mic_units", "m", "--mics", str(mics),
            "--rigid_plane_z", "-.1", "--n_el", "3", "--n_az", "2", "--backend", "numpy",
            "--frequencies", "0", "500", "1500", "--out", str(dest)]
    main(args + ["--dry_run"])
    preview = capsys.readouterr().out
    assert "minimum gap 70 mm" in preview
    assert "near for" not in preview
    close = args.copy()
    close[close.index("--rigid_plane_z") + 1] = "-.031"
    with pytest.warns(RuntimeWarning, match="Rigid plane gap"):
        main(close + ["--dry_run"])
    preview = capsys.readouterr().out
    assert "near for a narrow gap above the rigid plane" in preview
    assert "close opposing panels" not in preview
    assert not dest.exists()
    main(args)
    table = bem.simulate(model, mics, units="m", freqs=[0, 500, 1500], azimuths=[0, 180],
                         elevations=[0, 45, 90], rigid_plane_z=-.1, backend="numpy")
    np.testing.assert_allclose(bem.load_table(dest).p, table.p, rtol=2e-6)
    with pytest.warns(RuntimeWarning, match="Rigid plane gap"):
        narrow = bem.simulate(model, mics, units="m", freqs=[0, 500], azimuths=0,
                              backend="numpy", rigid_plane_z=-.031)
    assert narrow.attrs["integration"] == "near"
    with pytest.raises(SystemExit, match="nonnegative"):
        main(args[:args.index("--n_el")] + ["--dry_run", "--elevations", "-1"])


@pytest.mark.parametrize("quad", [1, 3, 7])
def test_compiled_image_columns(device, quad, monkeypatch):
    pytest.importorskip("numba")
    from stl2bem import kernels
    from stl2bem._plane import image_boundary

    m = device
    el = kernels.Elements(bem.Backend("numpy"), m.verts, m.tris, m.centroids,
                          m.normals, m.areas, dyn_quad=quad, real_dtype=np.float64)
    k, z = 70., -.012
    reflected = el.centroids.copy()
    reflected[:, 2] = 2 * z - reflected[:, 2]
    expected = kernels.double_layer(k, el.centroids, el, complex, exclude_self=True, fused=False)
    expected += kernels.double_layer(k, reflected, el, complex, fused=False)
    out = np.full((el.n + 4, el.n), 2j, dtype=complex, order="F")
    monkeypatch.setattr(kernels, "_compiled_columns", lambda *args: True)
    assert image_boundary(out[:el.n], k, el, z, 1.)
    np.testing.assert_allclose(out[:el.n], expected, rtol=2e-12, atol=1e-13)
    np.testing.assert_array_equal(out[el.n:], 2j)
    assert not image_boundary(out[:el.n], k, el, -1.e8, 1.)


@pytest.mark.skipif(not bem.gpu_available()[0], reason="requires a CUDA device")
@pytest.mark.parametrize("rule", ["analytic", "near"])
def test_plane_on_gpu(device, rule, tmp_path):
    path = tmp_path / "pressure.h5"
    grid = bem.direction_grid([0, 37, 81], [0, 37, 90])
    options = dict(rigid_plane_z=.02, use_chief=True, integration=rule, dyn_quad=3,
                   receivers=[[.075, .05, .16]], chief_points=[[.01, .02, .12]])
    solve(device, path, grid, **options)
    cpu = bem.load_table(path)
    solve(device, path, grid, **options, backend="cupy")
    np.testing.assert_allclose(bem.load_table(path).p, cpu.p, rtol=2e-6, atol=2e-6)
