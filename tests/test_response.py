"""Microphone responses at stored frequencies and source angles."""
import warnings

import numpy as np
import pytest

from stl2bem import (Table, compare_tables, direction_grid, join_frequencies, load_table,
                     write_free_field)
from stl2bem.analysis import doa_error, free_field


@pytest.mark.parametrize("method", ["srp-phat", "music"])
def test_separated_directions(method):
    grid = direction_grid([0, 5, 90, 180], [0])
    p = np.array([[1., 1., 1., 1.], [1., np.exp(.01j), 1j, -1.]])
    model = Table(p[:, :, None], grid, np.array([1000.]), np.zeros((2, 3)))
    truth = model.select(doa=[0])
    base = doa_error(truth, model, method=method)
    err = doa_error(truth, model, method=method, min_separation=90)
    for key in base:
        np.testing.assert_array_equal(base[key], err[key])
    np.testing.assert_array_equal(err["alternative"], grid[2:3])
    np.testing.assert_allclose(err["separation"], 90)
    assert err["score_gap"][0] == pytest.approx(1.)
    near = doa_error(truth, model, method=method, min_separation=5)
    np.testing.assert_array_equal(near["alternative"], grid[1:2])
    assert 0 < near["score_gap"][0] < err["score_gap"][0]
    if method == "srp-phat":
        assert near["score_gap"][0] == pytest.approx(1 - np.cos(.01))
    part = model.select(doa=[0, 1])
    missing = doa_error(truth, part, method=method, min_separation=10)
    for key in ("separation", "alternative", "score_gap"):
        assert np.isnan(missing[key]).all()
    model.p[:, -1] = model.p[:, 0]
    tie = doa_error(truth, model, method=method, min_separation=180)
    assert tie["ambiguous"][0]
    np.testing.assert_allclose(tie["separation"], 180.)
    assert tie["score_gap"][0] == 0.


@pytest.mark.parametrize("angle", [0, 181, True, np.nan, [60]])
def test_invalid_separation(angle):
    model = Table(np.ones((2, 1, 1)), np.eye(3)[:1], np.ones(1), np.zeros((2, 3)))
    with pytest.raises(ValueError, match="min_separation"):
        doa_error(model, model, min_separation=angle)


def test_angles_and_channel_order(tmp_path):
    path = tmp_path / "array.h5"
    doa = direction_grid([0, 37, 270], [-90, 0, 23, 89.99, 90])
    write_free_field([[.04, 0, 0], [0, .05, 0]], doa, [500, 2000], path, verbose=False)
    t = load_table(path, receivers=[1, 0])
    np.testing.assert_array_equal(t.response(2000, -90), t.p[:, 11, 1])
    np.testing.assert_array_equal(t.response(500, 37, 23), t.p[:, 7, 0])
    np.testing.assert_array_equal(t.response(500, 37, 89.99), t.p[:, 8, 0])
    np.testing.assert_allclose(t.response(2000, 120, 90), 1, atol=1e-14)
    np.testing.assert_allclose(t.response(500, -80, -90), 1, atol=1e-14)
    with pytest.raises(ValueError, match="Nearest direction.*270"):
        t.response(500, -89)
    with pytest.raises(ValueError, match="Nearest frequency.*2000 Hz"):
        t.response(1999, 0)


def test_source_range(tmp_path):
    path = tmp_path / "near.h5"
    sources = [[.3, .4, 0], [.6, .8, 0]]
    write_free_field([[.1, 0, 0]], None, [500], path, sources=sources, verbose=False)
    t = load_table(path)
    az = np.degrees(np.arctan2(.4, .3))
    with pytest.raises(ValueError, match="Specify distance"):
        t.response(500, az)
    with pytest.raises(ValueError, match="Nearest distance.*0.5 m"):
        t.response(500, az, distance=.4)
    np.testing.assert_array_equal(t.response(500, az, distance=1), t.p[:, 1, 0])
    np.testing.assert_array_equal(t.spectrum(az, distance=1), t.p[:, 1, :])
    with pytest.raises(ValueError, match="Specify distance"):
        t.spectrum(az)
    with pytest.raises(ValueError, match="Nearest distance"):
        t.spectrum(az, distance=.4)


def test_lookup_precision():
    grid = direction_grid([90.])
    table = Table(np.ones((1, 1, 1)), grid, np.array([500.]), np.zeros((1, 3)))
    model = free_field(table, source_distance=np.float32(.1))
    with pytest.raises(ValueError, match="Nearest distance") as error:
        model.spectrum(90, distance=.1)
    assert "0.10000000149011612 m" in str(error.value)
    np.testing.assert_array_equal(model.spectrum(90, distance=float(np.float32(.1))), model.p[:, 0])
    with pytest.raises(ValueError, match="Nearest frequency") as error:
        table.response(np.nextafter(500., 501.), 90)
    assert "500.00000000000006 Hz" in str(error.value)
    with pytest.raises(ValueError, match="Nearest direction") as error:
        table.spectrum(90.000001)
    assert "90.000001" in str(error.value)


def test_explicit_ranges_across_directions(tmp_path):
    from stl2bem import write_csv

    grid = direction_grid(np.arange(0., 360., 45.))
    base = Table(np.ones((1, 8, 2)), grid, np.array([0., 400.]), np.array([[.02, 0., 0.]]))
    radius = np.float32(.1)
    model = free_field(base, source_distance=radius)
    for i, az in enumerate(range(0, 360, 45)):
        with pytest.raises(ValueError, match="Nearest distance"):
            model.spectrum(az, distance=.1)
        np.testing.assert_array_equal(model.spectrum(az, distance=radius), model.p[:, i])
    with pytest.raises(ValueError, match="Nearest distance"):
        free_field(model).azimuth_rms(distance=.1)
    with pytest.raises(ValueError, match="Nearest distance"):
        model.interpolate_azimuths(0, distance=.1)
    with pytest.raises(ValueError, match="Nearest distance"):
        write_csv(model, tmp_path / "ring.csv", azimuth=0, distance=.1)

    distances = np.array([.1, float(radius)])
    pair = free_field(base, doa=grid[[0, 0]], source_distance=distances)
    for i, distance in enumerate(distances):
        np.testing.assert_array_equal(pair.spectrum(0, distance=distance), pair.p[:, i])
    with pytest.raises(ValueError, match="Nearest distance"):
        pair.spectrum(0, distance=distances.mean())


def test_spectrum_preserves_both_axes(tmp_path):
    path = tmp_path / "array.h5"
    grid = direction_grid([0, 270], [-20, 0, 90])
    write_free_field([[.04, 0, 0], [0, .05, 0]], grid, [0, 500, 2000], path, verbose=False)
    t = load_table(path, receivers=[1, 0]).select(freqs=[2, 0, 1, 2])
    spectrum = t.spectrum(-90, -20)
    assert spectrum.shape == (2, 4) and spectrum.dtype == t.p.dtype
    np.testing.assert_array_equal(spectrum, t.p[:, 3, :])
    for i, hz in enumerate(t.freqs):
        np.testing.assert_array_equal(spectrum[:, i], t.response(hz, -90, -20))
    np.testing.assert_array_equal(t.spectrum(120, 90), t.p[:, 2, :])
    with pytest.raises(ValueError, match="Nearest direction"):
        t.spectrum(45)
    with pytest.raises(ValueError, match="only to point sources"):
        t.spectrum(0, distance=1)
    with pytest.raises(ValueError, match="no frequencies"):
        t.select(freqs=[]).spectrum(0)
    t.p[0, 5, 2] += 1j
    with pytest.raises(ValueError, match="duplicate"):
        t.spectrum(0, 90)
    np.testing.assert_array_equal(t.response(2000, 0, 90), t.p[:, 2, 0])


@pytest.mark.parametrize("method", ["srp-phat", "music"])
def test_permuted_microphones(method):
    mics = np.array([[.025, 0, 0], [-.025, 0, 0], [0, .04, 0]])
    grid = Table(None, direction_grid([0, 90, 180, 270]), np.array([500, 1000, 2000]), mics)
    truth = free_field(grid)
    for model in (truth.select(receivers=[1, 0, 2]),
                  free_field(grid, positions=mics[[1, 0, 2]].astype(np.float32))):
        with pytest.warns(UserWarning, match="channel order"):
            result = doa_error(truth, model, method=method)
        np.testing.assert_allclose(result["angle"], [180, 0, 180, 0], atol=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        np.testing.assert_allclose(doa_error(truth, truth, method=method)["angle"], 0)
        moved = mics[[1, 0, 2]] + [.8e-6, .8e-6, 0]
        doa_error(truth, free_field(grid, positions=moved), method=method)


def test_ambiguous_microphone_positions():
    mics = np.array([[.025, 0, 0], [.025, 0, .5e-6], [0, .04, 0]])
    grid = Table(None, direction_grid([0, 180]), np.array([500]), mics)
    truth = free_field(grid)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        doa_error(truth, truth.select(receivers=[2, 1, 0]))


@pytest.mark.parametrize("radius, dtype", [(.5, np.float32), (.3, np.float32), (.3, float)])
def test_rounded_source_ring(tmp_path, radius, dtype):
    path = tmp_path / "ring.h5"
    angles = np.arange(0, 360, 30)
    grid = direction_grid(angles).astype(np.float32)
    sources = grid.astype(dtype) * radius
    write_free_field([[.45, 0, 0]], None, [1000], path, sources=sources, verbose=False)
    t = load_table(path)
    expected = np.sqrt(np.mean(np.abs(t.p.astype(complex))**2, axis=1))
    np.testing.assert_allclose(t.azimuth_rms(), expected)
    np.testing.assert_allclose(t.azimuth_rms(distance=radius), expected)
    np.testing.assert_array_equal(t.response(1000, 30, distance=radius), t.p[:, 1, 0])
    ring = t.interpolate_azimuths(angles, distance=radius)
    np.testing.assert_allclose(ring.p, t.p)
    np.testing.assert_allclose(ring.response(1000, 30, distance=radius), t.p[:, 1, 0])
    if radius == .5:
        implicit = t.interpolate_azimuths(30)
        np.testing.assert_allclose(implicit.response(1000, 30, distance=radius), t.p[:, 1, 0])


def test_rounded_point_source_directions(tmp_path):
    path = tmp_path / "sources.h5"
    angles = np.arange(0, 90)
    sources = (.3 * direction_grid(angles)).astype(np.float32)
    write_free_field([[.15, 0, 0]], None, [1000], path, sources=sources, verbose=False)
    t = load_table(path)
    stored, _ = t.az_el
    for i, az in enumerate(angles):
        np.testing.assert_array_equal(t.response(1000, az, distance=.3), t.p[:, i, 0])
        np.testing.assert_array_equal(t.response(1000, stored[i], distance=.3), t.p[:, i, 0])


def test_scaled_source_direction(tmp_path):
    path = tmp_path / "scaled.h5"
    grid = direction_grid(11, 53).astype(np.float32).astype(float)
    write_free_field([[.1, 0, 0]], None, [1000], path, sources=.3 * grid, verbose=False)
    t = load_table(path)
    np.testing.assert_array_equal(t.response(1000, 11, 53, distance=.3), t.p[:, 0, 0])


@pytest.mark.parametrize("radius, step", [(.3, 30), (2.1, 45)])
def test_mixed_source_coordinates(tmp_path, radius, step):
    path = tmp_path / "ring.h5"
    angles = np.arange(0, 360, step)
    sources = radius * direction_grid(angles)
    sources[::2] = sources[::2].astype(np.float32)
    write_free_field([[.25, .01, 0]], None, [1000], path, sources=sources, verbose=False)
    t = load_table(path)
    expected = np.sqrt(np.mean(np.abs(t.p.astype(complex))**2, axis=1))
    for distance in (None, radius):
        np.testing.assert_allclose(t.azimuth_rms(distance=distance), expected)
        ring = t.interpolate_azimuths(angles, distance=distance)
        np.testing.assert_array_equal(ring.p, t.p)


@pytest.mark.parametrize("radius, offset, step", [(.5, 0, 30), (.1, 13, 30), (.3, 45, 90)])
def test_combined_stored_and_new_directions(tmp_path, radius, offset, step):
    path = tmp_path / "ring.h5"
    grid = direction_grid(np.arange(0, 360, step) + offset)
    grid[::2] = grid[::2].astype(np.float32)
    write_free_field([[.45, 0, 0]], None, [1000], path, sources=radius * grid, verbose=False)
    t = load_table(path)
    expected = np.sqrt(np.mean(np.abs(t.p.astype(complex))**2, axis=1))
    np.testing.assert_allclose(t.azimuth_rms(distance=radius), expected)
    np.testing.assert_allclose(t.azimuth_rms(), expected)
    ring = t.interpolate_azimuths(offset + 10)
    np.testing.assert_array_equal(ring.response(1000, offset + 10, distance=radius),
                                  ring.p[:, 0, 0])


def test_rounded_range_at_a_known_angle(tmp_path):
    path = tmp_path / "sources.h5"
    other = np.nextafter(np.float32(.3), np.float32(1))
    sources = (other * direction_grid(26)).astype(np.float32)
    write_free_field([[.25, .01, 0]], None, [1000], path, sources=sources, verbose=False)
    t = load_table(path)
    with pytest.raises(ValueError, match="Nearest distance"):
        t.response(1000, 26, distance=.3)
    np.testing.assert_array_equal(t.response(1000, 26, distance=other), t.p[:, 0, 0])


@pytest.mark.parametrize("start", [0, 45])
def test_close_rays_with_mixed_coordinates(tmp_path, start):
    path = tmp_path / "sources.h5"
    angles = [start, start + 1e-5]
    sources = .3 * direction_grid(angles)
    sources[1] = sources[1].astype(np.float32)
    write_free_field([[.3, .001, 0]], None, [1000], path, sources=sources, verbose=False)
    t = load_table(path)
    for i, az in enumerate(angles):
        np.testing.assert_array_equal(t.response(1000, az, distance=.3), t.p[:, i, 0])
    expected = np.sqrt(np.mean(np.abs(t.p.astype(complex))**2, axis=1))
    np.testing.assert_allclose(t.azimuth_rms(distance=.3), expected, rtol=1e-14)
    np.testing.assert_allclose(t.azimuth_rms(), expected, rtol=1e-14)


def test_exact_range_only_overrides_a_match_on_the_same_ray(tmp_path):
    path = tmp_path / "ranges.h5"
    sources = [[.3, 0, 0], [np.float32(.3), 0, 0], [0, np.float32(.3), 0]]
    write_free_field([[.25, 0, 0]], None, [1000], path, sources=sources, verbose=False)
    t = load_table(path)
    expected = np.sqrt(np.mean(np.abs(t.p[:, [0, 2]].astype(complex))**2, axis=1))
    np.testing.assert_allclose(t.azimuth_rms(distance=.3), expected, rtol=1e-14)


@pytest.mark.parametrize("other", [.50000001, float(np.nextafter(np.float32(.5), np.float32(1)))])
def test_close_source_ranges(tmp_path, other):
    path = tmp_path / "ranges.h5"
    sources = [[.5, 0, 0], [other, 0, 0]]
    write_free_field([[.4999, 0, 0]], None, [1000], path, sources=sources, verbose=False)
    t = load_table(path)
    with pytest.raises(ValueError, match="multiple"):
        t.response(1000, 0)
    with pytest.raises(ValueError, match="multiple"):
        t.azimuth_rms()
    for i, distance in enumerate([.5, other]):
        np.testing.assert_array_equal(t.response(1000, 0, distance=distance), t.p[:, i, 0])
        np.testing.assert_allclose(t.azimuth_rms(distance=distance), abs(t.p[:, i]))


def test_adjacent_radii_at_different_azimuths(tmp_path):
    path = tmp_path / "ranges.h5"
    other = np.nextafter(np.float32(.5), np.float32(1))
    sources = [[.5, 0, 0], [0, other, 0]]
    write_free_field([[.45, 0, 0]], None, [1000], path, sources=sources, verbose=False)
    t = load_table(path)
    with pytest.raises(ValueError, match="multiple ranges"):
        t.azimuth_rms()
    np.testing.assert_allclose(t.azimuth_rms(distance=.5), abs(t.p[:, 0]))


@pytest.mark.parametrize("elevations", [0, [0, 1e-9]])
def test_ambiguous_rounded_ranges(tmp_path, elevations):
    path = tmp_path / "ranges.h5"
    other = np.nextafter(np.float32(2.1), np.float32(3))
    grid = direction_grid(2, elevations)
    sources = np.vstack([2.1 * grid, other * grid]).astype(np.float32)
    write_free_field([[.45, 0, 0]], None, [1000], path, sources=sources, verbose=False)
    t = load_table(path)
    with pytest.raises(ValueError, match="multiple ranges"):
        t.azimuth_rms(distance=2.1)
    with pytest.raises(ValueError, match="multiple ranges"):
        t.response(1000, 2, distance=2.1)


@pytest.mark.parametrize("first", [False, True])
def test_join_keeps_requested_point_source_ranges(first):
    grid = direction_grid(np.arange(0, 360, 45))
    base = Table(None, grid, np.arange(4) * 500., np.array([[.05, 0., 0.]]))
    radius = float(np.float32(.1))
    model = free_field(base, source_distance=radius)
    lo = model.select(freqs=slice(2))
    hi = model.select(freqs=slice(2, None))
    (hi if first else lo).attrs.pop("explicit_ranges")
    joined = join_frequencies(lo, hi)
    for table in (model, joined, joined.select(doa=[0, 1])):
        with pytest.raises(ValueError, match="absent"):
            table.azimuth_rms(distance=.1)
    np.testing.assert_allclose(joined.azimuth_rms(distance=radius),
                               model.azimuth_rms(distance=radius))


def test_level_and_duplicate_frequencies():
    p = np.array([[[0, 1j, 1j]], [[1j, 3+4j, 3+4j]]])
    t = Table(p, direction_grid(0), np.array([0, 500, 500]), np.zeros((2, 3)))
    assert t.level_db.shape == p.shape
    assert np.isneginf(t.level_db[0, 0, 0])
    np.testing.assert_allclose(t.level_db[:, 0, 1], [0, 20 * np.log10(5)])
    np.testing.assert_array_equal(t.response(500, 360), [1j, 3+4j])
    t.p[0, 0, 2] = 1
    with pytest.raises(ValueError, match="duplicate"):
        t.response(500, 0)
    with pytest.raises(ValueError, match="duplicate"):
        t.spectrum(0)


def test_plane_wave_arrival_times():
    # The receivers are one sample to either side of the origin.
    positions = np.array([[.042875, 0, 0], [-.042875, 0, 0]])
    grid = Table(None, direction_grid([0, 180]), np.arange(0, 4001, 1000), positions)
    table = free_field(grid, c=343)
    time, h = table.impulse_response(sample_rate=8000)
    np.testing.assert_array_equal(time, np.arange(-4, 4) / 8000)
    np.testing.assert_allclose(h, np.eye(8)[[[3, 5], [5, 3]]], atol=1e-15)
    np.testing.assert_allclose(np.fft.rfft(np.fft.ifftshift(h, axes=-1)), table.p, atol=1e-15)


def test_point_source_amplitude_and_odd_length():
    # A source at twice the receiver distance gives a gain of two at the receiver.
    grid = Table(None, direction_grid(0), np.arange(0, 401, 100), np.array([[.1, 0, 0]]),
                 sources=np.array([[.2, 0, 0]]))
    table = free_field(grid, c=343)
    time, h = table.impulse_response(sample_rate=900)
    np.testing.assert_array_equal(time, np.arange(-4, 5) / 900)
    np.testing.assert_allclose(h.sum(axis=-1), 2)
    np.testing.assert_allclose(np.fft.rfft(np.fft.ifftshift(h, axes=-1)), table.p, atol=1e-15)
    with pytest.raises(ValueError, match="Nyquist"):
        table.impulse_response(sample_rate=800)


@pytest.mark.parametrize("distance", [None, 2.])
def test_wrapped_direct_arrival(distance):
    grid = Table(None, direction_grid([90, 0, 180]), np.arange(0, 2001, 500),
                 np.array([[0., 0., 0.], [.42875, 0., 0.]]))
    table = free_field(grid, source_distance=distance)
    message = r"microphone 2 from source 2 .*-1\.25 ms.*smaller frequency spacing"
    with pytest.warns(UserWarning, match=message) as notices:
        time, h = table.impulse_response(sample_rate=16000)
    assert len(notices) == 1
    np.testing.assert_allclose(time[np.argmax(abs(h[1, 1:]), axis=-1)], [.00075, -.00075])
    actual = np.fft.rfft(np.fft.ifftshift(h, axes=-1))
    np.testing.assert_allclose(actual[..., :5], table.p, atol=1e-15)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        table.select(doa=0).impulse_response(sample_rate=16000)


def test_direct_delay_reference_and_period_boundary():
    grid = Table(None, direction_grid([90, 90]), np.arange(0, 2001, 500),
                 np.array([[.48, 0., 0.]]))
    table = free_field(grid, source_distance=[2., .14], c=300)
    with pytest.warns(UserWarning, match=r"source 2 .*1\.2 ms"):
        table.impulse_response(sample_rate=15500)
    plane = free_field(grid, doa=direction_grid([0, 180]), c=480)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        plane.select(doa=0).impulse_response(sample_rate=16000)
    with pytest.warns(UserWarning, match="source 2"):
        plane.impulse_response(sample_rate=16000)


def test_reflected_arrival_outside_period():
    grid = Table(None, direction_grid(0, 90), np.arange(0, 2001, 500), np.array([[0., 0., .12]]))
    table = free_field(grid, c=350)
    table.attrs["rigid_plane_z"] = -.15
    with pytest.warns(UserWarning, match=r"plane reflection.*1\.2 ms"):
        table.impulse_response(sample_rate=16000)
    table.attrs["rigid_plane_z"] = -.05
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        table.impulse_response(sample_rate=16000)


def test_taper_and_zero_padding():
    p = np.array([[[1, 2j, 1 + 2j, -3j, 4 + 2j]]], dtype=np.complex64)
    t = Table(p.copy(), direction_grid(0), np.arange(0, 501, 125), np.zeros((1, 3)))
    for rate, taper, spectrum in (
        (1000, 250, [1, 2j, 1 + 2j, -1.5j, 0]),
        (1500, None, [1, 2j, 1 + 2j, -3j, 4 + 2j, 0, 0]),
    ):
        _, h = t.impulse_response(sample_rate=rate, taper_from=taper)
        actual = np.fft.rfft(np.fft.ifftshift(h, axes=-1))
        np.testing.assert_allclose(actual[0, 0], spectrum, atol=1e-14)
    np.testing.assert_array_equal(t.p, p)


@pytest.mark.parametrize("freqs", [[0], [5, 10], [0, 0], [0, 5, 5], [0, 10, 5], [0, 5, 15]])
def test_impulse_response_grid(freqs):
    t = Table(np.ones((1, 1, len(freqs))), direction_grid(0), np.array(freqs), np.zeros((1, 3)))
    message = "frequencies" if 0 in freqs else "frequencies starting at 0 Hz.*join_frequencies"
    with pytest.raises(ValueError, match=message):
        t.impulse_response(sample_rate=40)


def test_impulse_response_endpoints():
    t = Table(np.ones((1, 1, 3), complex), direction_grid(0), np.array([0, 5, 10]),
              np.zeros((1, 3)))
    for rate in [0, -1, 15, 21, np.inf, True]:
        with pytest.raises(ValueError, match="sample_rate"):
            t.impulse_response(sample_rate=rate)
    for start in [-1, 10, 15, np.nan]:
        with pytest.raises(ValueError, match="taper_from"):
            t.impulse_response(sample_rate=20, taper_from=start)
    t.p[0, 0, 0] = 1j
    with pytest.raises(ValueError, match="0 Hz"):
        t.impulse_response(sample_rate=20)
    t.p[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        t.impulse_response(sample_rate=20)


def test_frequency_interpolation():
    def pressures(hz):
        x = hz / 1000
        return np.array([[1, 2], [3, 4]])[..., None] * (1 - x*x + 1j * x**3)

    nodes = np.array([0., 200., 450., 700., 1000.])
    sources = np.array([[1., 0, 0], [0, 2., 0]])
    table = Table(pressures(nodes), direction_grid([0, 90]), nodes, np.zeros((2, 3)),
                  {"c_sound": 345, "solve_seconds": 3, "n_freq": 5}, sources)
    target = np.array([1000., 300., 0., 800., 300., 450.])
    result = table.interpolate_frequencies(target)
    np.testing.assert_array_equal(result.freqs, target)
    np.testing.assert_allclose(result.p, pressures(target), atol=1e-14)
    np.testing.assert_array_equal(result.p[..., [0, 2, 5]], table.p[..., [4, 0, 2]])
    np.testing.assert_array_equal(result.sources, table.sources)
    np.testing.assert_array_equal(result.positions, table.positions)
    np.testing.assert_array_equal(result.doa, table.doa)
    np.testing.assert_array_equal(result.attrs["frequency_nodes_hz"], nodes)
    assert result.attrs["c_sound"] == 345
    assert "solve_seconds" not in result.attrs and "n_freq" not in result.attrs
    assert table.interpolate_frequencies(450).p.shape == (2, 2, 1)
    result.p[:] = 0
    np.testing.assert_array_equal(table.p, pressures(nodes))


def test_shared_rational_response(monkeypatch):
    from stl2bem import analysis

    f = np.array([300., 310., 322., 340., 353., 360., 375., 390.])
    grid = direction_grid([0, 90, 180], 10)
    src = grid * 1.25
    phase = np.exp(1j * np.arange(6)).reshape(2, 3, 1)

    def pressure(hz):
        return (phase + .001 * hz + 2 / (hz - 318 + .7j)
                + phase**2 / (hz - 363 + .5j))

    table = Table(pressure(f), grid, f, np.zeros((2, 3)), {"c_sound": 345}, src)
    target = np.array([375., 317.5, 300., 363., 317.5, 389.])
    full = table.interpolate_frequencies(target, rational_order=2)
    monkeypatch.setattr(analysis, "_FIT_BLOCK_BYTES", 1)
    split = table.interpolate_frequencies(target, rational_order=2)
    for result in (full, split):
        np.testing.assert_array_equal(result.freqs, target)
        np.testing.assert_array_equal(result.p[:, :, [0, 2]], table.p[:, :, [6, 0]])
        np.testing.assert_allclose(result.p, pressure(target), atol=1e-10, rtol=0)
        np.testing.assert_array_equal(result.sources, src)
        np.testing.assert_array_equal(result.attrs["frequency_nodes_hz"], f)
        assert result.attrs["frequency_rational_order"] == 2
        assert result.attrs["c_sound"] == 345
    np.testing.assert_array_equal(table.p, pressure(f))


def test_rational_fit_guards():
    f = np.array([1., 2., 3., 5., 6., 7.])
    table = Table(np.ones((1, 1, 6)), direction_grid(0), f, np.zeros((1, 3)))
    for order in [0, -1, .5, True]:
        with pytest.raises(ValueError, match="positive integer"):
            table.interpolate_frequencies(4., rational_order=order)
    with pytest.raises(ValueError, match="at least 7"):
        table.interpolate_frequencies(4., rational_order=3)
    with pytest.raises(ValueError, match="variation"):
        table.interpolate_frequencies(4., rational_order=1)
    with pytest.raises(ValueError, match="within"):
        table.interpolate_frequencies(8., rational_order=1)
    np.testing.assert_array_equal(table.interpolate_frequencies(f, rational_order=1).p, 1)
    table.p = (1. / (f - 4.))[None, None, :]
    with pytest.raises(ValueError, match="vanishes"):
        table.interpolate_frequencies(4., rational_order=1)
    out = table.interpolate_frequencies([2., 3.5], rational_order=1)
    np.testing.assert_allclose(out.p, [[[-.5, -2.]]], atol=1e-12)
    table.p = (np.exp(1j * f))[None, None, :]
    with pytest.raises(ValueError, match="unique denominator"):
        table.interpolate_frequencies(4., rational_order=2)
    table.p = np.tile(table.p, (1, 3, 1))
    table.doa = direction_grid([0, 15, 30])
    with pytest.raises(ValueError, match="unique denominator"):
        table.interpolate_frequencies(4., rational_order=2)


def test_rational_spline_continuity(monkeypatch):
    from stl2bem import analysis

    f = np.array([300., 310., 322., 340., 353., 360., 375., 390.])
    phase = np.arange(1, 7).reshape(2, 3, 1)
    p = np.exp(.013j * phase * f) + phase / (f - 347 - 4j)
    table = Table(p, direction_grid([0, 30, 60]), f, np.zeros((2, 3)))
    targets = np.r_[f, np.nextafter(f[1:], -np.inf), np.nextafter(f[:-1], np.inf)]
    fit = table.interpolate_frequencies(targets, rational_order=2)
    assert np.max(abs(fit.p[:, :, -7:] - p[:, :, :-1])) > .01
    options = dict(rational_order=2, spline_residual=True)
    full = table.interpolate_frequencies(targets, **options)
    monkeypatch.setattr(analysis, "_FIT_BLOCK_BYTES", 1)
    split = table.interpolate_frequencies(targets, **options)
    for result in (full, split):
        np.testing.assert_array_equal(result.p[:, :, :8], p)
        np.testing.assert_allclose(result.p[:, :, 8:15], p[:, :, 1:], atol=1e-11, rtol=0)
        np.testing.assert_allclose(result.p[:, :, 15:], p[:, :, :-1], atol=1e-11, rtol=0)
        assert result.attrs["frequency_spline_residual"]
    assert "frequency_spline_residual" not in fit.attrs


def test_frequency_fit_after_azimuth_interpolation():
    grid = direction_grid(np.arange(0., 360., 45.))
    base = Table(None, grid, np.arange(10) * 100., np.array([[.05, .02, 0.]]))
    fit = free_field(base).interpolate_frequencies([50., 150.], rational_order=2,
                                                   spline_residual=True)
    result = fit.interpolate_azimuths([10., 80.])
    assert result.attrs["frequency_spline_residual"]
    assert result.attrs["frequency_rational_order"] == 2


def test_rational_comparison_options():
    f = np.arange(8.)
    table = Table((1 / (f - 4.5))[None, None], direction_grid(0), f, np.zeros((1, 3)))
    for bad in (1, "yes", None):
        with pytest.raises(ValueError, match="spline_residual"):
            table.interpolate_frequencies(2.5, rational_order=1, spline_residual=bad)
        with pytest.raises(ValueError, match="spline_residual"):
            table.suggest_frequency_checks(2.5, count=1, spline_residual=bad)
    with pytest.raises(ValueError, match="vanishes"):
        table.interpolate_frequencies(4.5, rational_order=1, spline_residual=True)
    with pytest.raises(ValueError, match="rational_order"):
        table.interpolate_frequencies(2.5, spline_residual=True)
    with pytest.raises(ValueError, match="rational_order"):
        table.suggest_frequency_checks(2.5, count=1, compare_order=2)
    for bad in (0, True, 1, 1.5):
        with pytest.raises(ValueError, match="compare_order"):
            table.suggest_frequency_checks(2.5, count=1, rational_order=1, compare_order=bad)
    with pytest.raises(ValueError, match="at least 9"):
        table.suggest_frequency_checks(2.5, count=1, rational_order=2, compare_order=5)


@pytest.mark.parametrize("order, other, correct", [(3, None, False), (2, 3, True), (1, 2, False)])
def test_frequency_checks(monkeypatch, order, other, correct):
    import stl2bem.analysis as analysis

    rng = np.random.default_rng(7)
    doa = direction_grid([0, 30, 60, 90], [-20, 10])[1:]
    f = np.arange(0., 201., 20.)
    p = rng.normal(size=(2, len(doa), len(f), 2))
    table = Table(p[..., 0] + 1j * p[..., 1], doa, f, np.zeros((2, 3)))
    choices = np.arange(0., 201., 5.)
    targets = np.setdiff1d(choices, f)
    ref = table.interpolate_frequencies(targets, rational_order=order, spline_residual=correct)
    alt = table.interpolate_frequencies(targets, rational_order=other or order - 1,
                                        spline_residual=correct)
    for scales in [(1., .1, 1.), (1., 10., .1), (.1, 20., 30.)]:
        scores = dict.fromkeys(targets, 0.)
        for row in compare_tables(alt, ref):
            hz = row["frequency_hz"]
            scores[hz] = max(scores[hz], row["relative_pct"] / scales[0],
                             row["level_db_p95"] / scales[1], row["phase_deg_p95"] / scales[2])
        expected = []
        for hz in sorted(scores, key=scores.get, reverse=True):
            if all(abs(hz - kept) >= 25 for kept in expected):
                expected.append(hz)
        kwargs = dict(rational_order=order, compare_order=other, spline_residual=correct,
                      count=4, min_spacing=25, scales=scales)
        result = table.suggest_frequency_checks(np.r_[choices[::-1], choices], **kwargs)
        np.testing.assert_array_equal(result, expected[:4])
    monkeypatch.setattr(analysis, "_FIT_BLOCK_BYTES", 1)
    np.testing.assert_array_equal(table.suggest_frequency_checks(targets, **kwargs), result)
    assert table.suggest_frequency_checks(f, **kwargs).size == 0
    np.testing.assert_array_equal(table.suggest_frequency_checks(95, **kwargs), [95.])
    with pytest.raises(ValueError, match="original samples"):
        ref.suggest_frequency_checks(targets, **kwargs)


def test_spline_frequency_checks():
    f = np.arange(5.)
    table = Table((1 + f**2)[None, None, :], direction_grid(0), f, np.zeros((1, 3)))
    candidates = [0, .5, 1, 1.5, 3.5, 4]
    np.testing.assert_array_equal(table.suggest_frequency_checks(candidates, count=2), [.5, 1.5])
    picks = table.suggest_frequency_checks(candidates, count=3, min_spacing=2)
    np.testing.assert_array_equal(picks, [.5, 3.5])
    table.p[:] = 1
    np.testing.assert_array_equal(table.suggest_frequency_checks([3.5, 2.5], count=1), [2.5])
    table.p[:] = 0
    np.testing.assert_array_equal(table.suggest_frequency_checks([1.5, .5], count=2), [.5, 1.5])


def test_frequency_checks_after_combining_tables():
    f = np.arange(7.)
    doa = direction_grid([0, 90, 180, 270], [-30, 0, 30, 60])
    table = Table(np.ones((1, len(doa), len(f))), doa, f, np.zeros((1, 3)))
    estimates = table.interpolate_frequencies([.5, 1.5, 2.5, 3.5])
    joined = join_frequencies(table, estimates)
    assert joined.attrs["frequency_interpolated"]
    assert "frequency_nodes_hz" not in joined.attrs
    for source in (joined, estimates, join_frequencies(joined, table.interpolate_frequencies(4.5))):
        for angled in (source.interpolate_directions([15], [5]), source.interpolate_azimuths(15)):
            with pytest.raises(ValueError, match="original samples"):
                angled.suggest_frequency_checks(1.25, count=1)
    original = join_frequencies(table.select(freqs=slice(3)), table.select(freqs=slice(3, None)))
    np.testing.assert_array_equal(original.suggest_frequency_checks([2.5, 1], count=1), [2.5])


def test_azimuth_interpolation_metadata():
    grid = direction_grid([0, 90, 180, 270], [0, 30])
    attrs = dict(n_doa=8, n_az=4, n_el=2, setup_sha256="original", solve_seconds=5,
                 c_sound=338., incidence="plane", origin_shift=[.1, .2, 0.])
    t = Table(np.ones((1, 8, 1)), grid, np.array([500.]), np.zeros((1, 3)), attrs)
    estimate = t.interpolate_azimuths([10, 35, 45])
    assert estimate.p.shape == (1, 3, 1)
    assert estimate.attrs["azimuth_step_deg"] == 90
    for key in ("n_doa", "n_az", "n_el", "setup_sha256", "solve_seconds"):
        assert key not in estimate.attrs and key in t.attrs
    for key in ("c_sound", "incidence", "origin_shift"):
        assert estimate.attrs[key] == t.attrs[key]


def test_frequency_check_inputs():
    f = np.arange(9.)
    table = Table(np.ones((1, 1, len(f))), direction_grid(0), f, np.zeros((1, 3)))
    kwargs = dict(rational_order=2, count=1)
    for name, value in [("rational_order", 1), ("count", True), ("count", 0),
                        ("min_spacing", -1.), ("min_spacing", np.inf),
                        ("scales", (1, 0, 1)), ("scales", [1, 2]), ("scales", (1, np.nan, 1))]:
        with pytest.raises(ValueError, match=name):
            table.suggest_frequency_checks(2.5, **{**kwargs, name: value})
    with pytest.raises(ValueError, match="variation"):
        table.suggest_frequency_checks(2.5, **kwargs)
    with pytest.raises(ValueError, match="within"):
        table.suggest_frequency_checks([2.5, 8.5], **kwargs)
    with pytest.raises(ValueError, match="increasing"):
        table.select(freqs=slice(5)).suggest_frequency_checks(2.5, **kwargs)


def test_frequency_interpolation_bounds():
    table = Table(np.ones((1, 1, 4)), direction_grid(0), np.array([100, 200, 300, 400]),
                  np.zeros((1, 3)))
    for target in (99, 401, [150, 500], [np.nan], [], [[250]], True):
        with pytest.raises(ValueError):
            table.interpolate_frequencies(target)
    for indices in ([0, 1, 2], [0, 1, 1, 3], [0, 2, 1, 3]):
        with pytest.raises(ValueError, match="increasing"):
            table.select(freqs=indices).interpolate_frequencies(150)
    np.testing.assert_array_equal(table.interpolate_frequencies([100, 400]).p, 1)


def test_point_source_steering_grid():
    positions = np.array([[.024, 0., .004], [-.025, .003, .01]])
    f = np.array([0., 250., 875., 1500., 2000.])
    grid = direction_grid([0., 30., 90.])
    t = Table(np.ones((2, 3, len(f))), grid, f, positions, {"c_sound": 340.})
    truth = free_field(t, source_distance=.1)
    np.testing.assert_allclose(truth.sources, .1 * grid)
    assert truth.attrs["incidence"] == "point"
    np.testing.assert_array_equal(free_field(truth).p, truth.p)
    with pytest.warns(UserWarning, match="plane waves"):
        plane = free_field(truth, doa=grid)
    np.testing.assert_allclose(abs(plane.p), 1)
    assert plane.sources is None

    search = direction_grid([0., 0., 35., 90.])
    radius = np.array([.1, .2, .09, .1])
    model = free_field(truth, doa=search, source_distance=radius)
    source = search * radius[:, None]
    path = np.linalg.norm(positions[:, None] - source, axis=2)
    phase = 2 * np.pi * (radius - path)[..., None] * f / 340.
    expected = (radius / path)[..., None] * np.exp(1j * phase)
    np.testing.assert_allclose(model.p, expected, atol=1e-14)
    np.testing.assert_allclose(model.spectrum(0, distance=.2), expected[:, 1])
    one = free_field(truth, doa=search[:1], source_distance=.1)
    np.testing.assert_allclose(one.p, truth.p[:, :1])


def test_point_source_steering_input():
    t = Table(np.ones((1, 2, 2)), direction_grid([0., 90.]), np.array([0., 1000.]),
              np.array([[.1, 0., 0.]]))
    for radius in (0, -1, True, np.nan, np.inf, .2j, [.1], [.2, 0], [[.1], [.2]]):
        with pytest.raises(ValueError, match="source_distance"):
            free_field(t, source_distance=radius)
    with pytest.raises(ValueError, match="coincide"):
        free_field(t, source_distance=.1)
