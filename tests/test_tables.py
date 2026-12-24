"""Receiver input, pressure table selection and interrupted solves."""

import h5py
import numpy as np
import pytest

import stl2bem as bem
from stl2bem.analysis import doa_error, free_field, load_table
from stl2bem.shapes import box


@pytest.fixture
def table(tmp_path):
    path = tmp_path / "array.h5"
    xyz = np.array([[.1, 0, 0], [0, .1, 0], [-.1, 0, 0], [0, -.1, 0]])
    grid, _, _ = bem.spherical_doa_grid(12, 3)
    bem.write_free_field(xyz, grid, [0, 500, 1000, 1500], path, verbose=False)
    return path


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
