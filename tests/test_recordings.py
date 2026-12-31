"""Channel assignment, calibration and source-independent recording errors."""
from collections import UserList, deque

import h5py
import numpy as np
import pytest

from stl2bem import Table, compare_recordings, load_table, write_free_field


@pytest.fixture
def model():
    doa = np.array([[1., 0., 0.], [0., -1., 0.]])
    positions = np.eye(3) * .02
    pressure = np.array([[[1., 1j], [1., 0.5]], [[2., -1.], [2j, 3.]],
                         [[3j, 3.], [1., 2.]]])
    return Table(pressure, doa, np.array([500., 2000.]), positions)


def test_channel_assignment_and_complex_calibration(model):
    order = [2, 0, 3]
    source = np.array([[1j, 2.], [.01, -10j]])
    gains = np.ones((4, 2), complex)
    gains[3] = np.exp(-2j * np.pi * model.freqs / 16000)
    gains[0] = .5
    recorded = np.full((4, 2, 2), np.nan + 0j)
    recorded[order] = source * model.p * gains[order, None, :]
    original = recorded.copy()
    axes = dict(freqs=model.freqs, doa=model.doa, channels=order)
    result = compare_recordings(model, recorded, **axes)
    np.testing.assert_allclose(result["level_db"][1], 20 * np.log10(.5))
    np.testing.assert_allclose(result["phase_deg"][2, :, 1], -45.)
    assert result["relative_error"].min() > .1
    result = compare_recordings(model, recorded, reference=2, channel_response=gains, **axes)
    np.testing.assert_array_equal(recorded, original)
    np.testing.assert_array_equal(result["channels"], order)
    assert result["valid"].all()
    np.testing.assert_allclose(result["relative_error"], 0., atol=1e-14)
    np.testing.assert_allclose(result["recorded"], model.p / model.p[2])
    np.testing.assert_allclose(result["predicted"], model.p / model.p[2])


def test_weak_reference_and_missing_signal(model):
    model.p[2, 1, 1] = 0
    y = model.p.copy()
    y[0, 0, 0] = 1e-8
    y[:, 1, 0] = 0
    y[2, 1, 1] = 1
    result = compare_recordings(model, y, freqs=model.freqs, doa=model.doa,
                                min_amplitude=1e-4, min_pressure=1e-5)
    assert not result["valid"][:, :, 0].any()
    np.testing.assert_array_equal(result["valid"][:, 1, 1], [True, True, False])
    for key in ("predicted", "recorded", "phase_deg", "level_db"):
        assert np.isnan(result[key][~result["valid"]]).all()
    assert np.isnan(result["relative_error"][1, 0])
    assert 0 < result["relative_error"][0, 0] < 1
    assert result["relative_error"][1, 1] > 0


def test_point_source_distances_and_channel_norm(model):
    model.sources = .5 * model.doa
    y = model.p.copy()
    y[2] *= -1
    weights = np.array([[1e-190j, 1e190], [1e190j, -1e-190]])
    result = compare_recordings(model, y * weights, freqs=model.freqs, sources=model.sources)
    for i, j in np.ndindex(2, 2):
        p = model.p[:, i, j:j+1]
        v = y[:, i, j]
        gain = np.linalg.lstsq(p, v, rcond=None)[0]
        expected = np.linalg.norm(v - p @ gain) / np.linalg.norm(v)
        assert result["relative_error"][i, j] == pytest.approx(expected)
    with pytest.raises(ValueError, match="source positions"):
        compare_recordings(model, y, freqs=model.freqs, sources=model.doa)
    with pytest.raises(ValueError, match="provide sources"):
        compare_recordings(model, y, freqs=model.freqs, doa=model.doa)


@pytest.mark.parametrize("changes, message", [
    ({"channels": [2, 2, 1]}, "several microphones"),
    ({"channels": [0., 1., 2.]}, "one integer"),
    ({"channels": [-1, 0, 1]}, "out of range"),
    ({"reference": True}, "zero-based"),
    ({"min_pressure": np.nan}, "finite nonnegative"),
    ({"channel_response": np.zeros((3, 2))}, "nonzero"),
    ({"channel_response": np.ones((2, 3))}, "shape"),
    ({"freqs": [2000., 500.]}, "frequencies"),
    ({"doa": [[0., -1., 0.], [1., 0., 0.]]}, "source directions"),
    ({"doa": None}, "provide doa"),
])
def test_mismatched_recordings(model, changes, message):
    args = dict(freqs=model.freqs, doa=model.doa)
    args.update(changes)
    with pytest.raises((ValueError, IndexError), match=message):
        compare_recordings(model, model.p, **args)


def test_saved_frequencies(tmp_path, model):
    path = tmp_path / "free.h5"
    write_free_field(model.positions, model.doa, model.freqs, path, verbose=False)
    spectra = load_table(path).p
    axes = dict(freqs=model.freqs, doa=model.doa)
    result = compare_recordings(path, spectra * (3. - 2.j), **axes)
    np.testing.assert_allclose(result["relative_error"], 0., atol=1e-7)
    np.testing.assert_allclose(result["phase_deg"], 0., atol=1e-5)
    with h5py.File(path, "r+") as h:
        h["freq_done"][1] = 0
    with pytest.raises(ValueError, match="incomplete pressure table"):
        compare_recordings(path, spectra, **axes)


def test_subnormal_response(model):
    gain = np.full((3, 2), 2.**-1050)
    y = model.p * gain[:, None, :]
    axes = dict(freqs=model.freqs, doa=model.doa)
    for correction in (None, gain):
        result = compare_recordings(model, y, channel_response=correction, **axes)
        assert result["valid"].all()
        np.testing.assert_allclose(result["relative_error"], 0., atol=1e-14)
        np.testing.assert_allclose(result["level_db"], 0., atol=1e-14)
    with pytest.raises(ValueError, match="numeric range"):
        compare_recordings(model, y, channel_response=np.full((3, 2), 1e100), **axes)


def test_nonfinite_data(model):
    y = model.p.copy()
    axes = dict(freqs=model.freqs, doa=model.doa)
    y[1, 1, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite spectrum"):
        compare_recordings(model, y, **axes)
    model.p[2, 0, 1] = np.inf
    with pytest.raises(ValueError, match="non-finite pressure"):
        compare_recordings(model, np.ones_like(y), **axes)


@pytest.mark.parametrize("name", [
    "spectra", "channel_response", "freqs", "doa", "channels", "reference",
    "min_amplitude", "min_pressure",
])
def test_masked_recording_inputs(model, name):
    args = dict(spectra=model.p, freqs=model.freqs, doa=model.doa,
                channels=[0, 1, 2], reference=0, min_amplitude=0., min_pressure=0.,
                channel_response=np.ones((3, 2)))
    missing = np.ma.array(args[name], mask=False)
    missing.mask.flat[-1] = True
    args[name] = missing
    with pytest.raises(ValueError, match="masked"):
        compare_recordings(model, **args)


@pytest.mark.parametrize("name", ["spectra", "channel_response"])
def test_masked_channel_in_row_list(model, name):
    args = dict(spectra=model.p, channel_response=np.ones((3, 2)))
    rows = np.ma.array(args[name], mask=False)
    rows[1] = np.ma.masked
    args[name] = list(rows)
    with pytest.raises(ValueError, match="masked"):
        compare_recordings(model, freqs=model.freqs, doa=model.doa, **args)


@pytest.mark.parametrize("container", [list, tuple, deque, UserList])
def test_masked_frequency_in_nested_rows(model, container):
    data = np.ma.array(np.concatenate((model.p, model.p[:1])), mask=False)
    data.mask[0, 0, 0] = True
    spectra = container(container(row) for row in data)
    with pytest.raises(ValueError, match="masked"):
        compare_recordings(model, spectra, freqs=model.freqs, doa=model.doa, channels=[0, 1, 2])
    result = compare_recordings(model, spectra, freqs=model.freqs, doa=model.doa,
                                channels=[3, 1, 2])
    np.testing.assert_allclose(result["relative_error"], 0., atol=1e-14)


@pytest.mark.parametrize("name", ["spectra", "channel_response"])
def test_masked_scalar_in_channel(model, name):
    args = dict(spectra=model.p.tolist(), channel_response=np.ones((3, 2)).tolist())
    row = args[name][1][0] if name == "spectra" else args[name][1]
    row[0] = np.ma.array(2., mask=True)
    with pytest.raises(ValueError, match="masked"):
        compare_recordings(model, freqs=model.freqs, doa=model.doa, **args)


@pytest.mark.parametrize("field", ["positions", "freqs", "doa"])
def test_masked_model_axis(model, field):
    hz, grid = model.freqs, model.doa
    setattr(model, field, np.ma.array(getattr(model, field), mask=True))
    with pytest.raises(ValueError, match="masked"):
        compare_recordings(model, model.p, freqs=hz, doa=grid)


def test_masked_source_and_model(model):
    model.sources = 2 * model.doa
    masked = np.ma.array(model.sources, mask=True)
    with pytest.raises(ValueError, match="masked"):
        compare_recordings(model, model.p, freqs=model.freqs, sources=masked)
    spectra = model.p.copy()
    model.p = np.ma.array(model.p, mask=True)
    with pytest.raises(ValueError, match="masked"):
        compare_recordings(model, spectra, freqs=model.freqs, sources=model.sources)


def test_recording_buffers(model):
    result = compare_recordings(model, memoryview(model.p), freqs=memoryview(model.freqs),
                                doa=memoryview(model.doa),
                                channel_response=memoryview(np.ones((3, 2))))
    np.testing.assert_allclose(result["relative_error"], 0., atol=1e-14)


def test_unused_masked_channel(model):
    recorded = np.ma.array(np.concatenate((model.p, model.p[:1])), mask=False)
    recorded[-1] = np.ma.masked
    response = np.ma.ones((4, 2))
    response[-1] = np.ma.masked
    result = compare_recordings(model, recorded, freqs=np.ma.array(model.freqs), doa=model.doa,
                                channels=[0, 1, 2], channel_response=response)
    assert result["valid"].all()
    np.testing.assert_allclose(result["relative_error"], 0., atol=1e-14)
