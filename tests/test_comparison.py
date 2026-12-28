"""Differences at a single microphone and elevation."""
import csv
import warnings

import h5py
import numpy as np
import pytest

from stl2bem import (Table, compare_tables, direction_grid, join_frequencies, load_table,
                     write_free_field)
from stl2bem.run import main


@pytest.fixture
def pair(tmp_path):
    grid = direction_grid(np.arange(0, 360, 10), [-60, 0, 60])
    files = tmp_path / "first.h5", tmp_path / "second.h5"
    for path in files:
        write_free_field([[0, 0, 0], [.1, 0, 0]], grid, [1000, 2000], path, verbose=False)
    with h5py.File(files[0], "r+") as f:
        f["p"][1, 2::3, 0] *= 2 * np.exp(1j * np.deg2rad(359))
    return files


def test_previous_solver_notices(pair, tmp_path):
    first, second = pair
    with h5py.File(first, "r+") as f:
        f.attrs["solver_precision"] = "single"
        f["solver_krylov"] = np.array([b"lsqr", b""])
    notice = "no inverse gain check"
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        list(compare_tables(first, second, frequency=2000))
    with pytest.warns(RuntimeWarning, match=notice):
        list(compare_tables(first, second, frequency=1000))
    with pytest.warns(RuntimeWarning, match=notice):
        main(["compare", str(first), str(second)])
    with pytest.warns(RuntimeWarning, match=notice):
        main(["inspect", str(first), "--spectrum", "1"])
    with pytest.warns(RuntimeWarning, match=notice):
        main(["inspect", str(first), "--csv", str(tmp_path / "all.csv")])
    with h5py.File(second, "r+") as f:
        f["freqs"][:] = [3000, 4000]
    with pytest.warns(RuntimeWarning, match=notice):
        join_frequencies(first, second)


def test_phase_steps(pair, capsys):
    a, b = pair
    with h5py.File(a, "r+") as f, h5py.File(b, "r+") as g:
        f["p"][:] = g["p"][:]
        f["p"][0, 1::3, :] = np.exp(1j * np.deg2rad([179., -179.]))
        g["p"][0, 1::3, :] = np.exp(1j * np.deg2rad([10., 8.]))
        f["p"][0, 4, 1] = np.exp(1j * np.deg2rad(-144.))
        f["p"][0, 1, 0] = 0.
        g["p"][0, 7, 1] = 0.
    options = dict(microphone=1, elevation=0)
    first, second = compare_tables(a, b, phase_step=True, **options)
    assert np.isnan(first["step_from_hz"]) and np.isnan(first["phase_step_deg_max"])
    assert second["step_from_hz"] == 1000 and second["step_nulls"] == 2
    assert second["phase_step_deg_p95"] == pytest.approx(4., abs=1e-5)
    assert second["phase_step_deg_max"] == pytest.approx(39., abs=1e-5)
    assert second["phase_step_azimuth_deg"] == pytest.approx(10.)
    assert main(["compare", str(a), str(b), "--phase_step", "--elevation", "0"]) == 0
    text = capsys.readouterr().out
    assert "39 deg at 1000 to 2000 Hz, microphone 1" in text
    assert "azimuth 10 deg" in text and "exclude 2 samples" in text
    rows = list(compare_tables(a, b, **options))
    assert "step_from_hz" not in rows[0] and "phase_step_deg_max" not in rows[1]


def test_phase_step_grid(pair):
    a, b = [load_table(p).select(freqs=[1, 0]) for p in pair]
    with pytest.raises(ValueError, match="increasing"):
        list(compare_tables(a, b, phase_step=True))
    with pytest.raises(ValueError, match="at least two"):
        list(compare_tables(a, b, phase_step=True, frequency=2000))
    extra = b.select(freqs=[1, 0, 0])
    extra.freqs = np.array([1000, 1500, 2000])
    extra.p[:, :, 1] *= 1j
    rows = list(compare_tables(a, b, second_reference=extra, common=True, phase_step=True,
                               microphone=2, elevation=60))
    assert [r["frequency_hz"] for r in rows] == [1000]*3 + [2000]*3
    assert [r["phase_step_deg_p95"] for r in rows[3:]] == pytest.approx([1, 1, 0], abs=1e-5)
    b.p[:, :, :] = 0
    row = list(compare_tables(a, b, phase_step=True, common=True))[-1]
    assert row["step_nulls"] == 36 and np.isnan(row["phase_step_deg_p95"])


def test_join_frequencies(pair, tmp_path):
    left, _ = pair
    t = load_table(left)
    other = tmp_path / "other.h5"
    write_free_field(t.positions, t.doa, [2500, 1500], other, verbose=False)
    low = load_table(other)
    joined = join_frequencies(other, t)
    np.testing.assert_array_equal(joined.freqs, [1000, 1500, 2000, 2500])
    np.testing.assert_array_equal(joined.p[:, :, [0, 2]], t.p)
    np.testing.assert_array_equal(joined.p[:, :, [3, 1]], low.p)
    assert joined.attrs["mesh_type"] == "free_field"
    assert "n_freq" not in joined.attrs and "setup_sha256" not in joined.attrs
    np.testing.assert_array_equal(joined.response(1000, 0, 60), t.response(1000, 0, 60))
    np.testing.assert_array_equal(join_frequencies(left, low).p, joined.p)
    with pytest.raises(ValueError, match="duplicate frequency 1000"):
        join_frequencies(left, t)
    with pytest.raises(ValueError, match="duplicate frequency 1500"):
        join_frequencies(left, low.select(freqs=[1, 1]))
    with pytest.raises(ValueError, match="at least two"):
        join_frequencies(t)


def test_join_point_sources(pair, tmp_path):
    t = load_table(pair[0])
    sources = 3 * t.doa
    lo, hi = tmp_path / "lo.h5", tmp_path / "hi.h5"
    for path, hz in [(lo, 500), (hi, 1500)]:
        write_free_field(t.positions, t.doa, [hz], path, sources=sources, verbose=False)
    joined = join_frequencies(hi, lo)
    np.testing.assert_allclose(joined.sources, sources)
    np.testing.assert_array_equal(joined.p[:, :, 0], load_table(lo).p[:, :, 0])
    with pytest.raises(ValueError, match="point sources with plane waves"):
        join_frequencies(lo, t)
    moved = load_table(lo)
    moved.sources *= 2
    with pytest.raises(ValueError, match="source positions"):
        join_frequencies(moved, hi)


def test_join_nearby_sources(tmp_path):
    paths = [tmp_path / name for name in ("low.h5", "high.h5")]
    for i, path in enumerate(paths):
        source = [[1. + (i + 1) * 1e-9, 0., 0.]]
        write_free_field([[1., 0., 0.]], None, [1000. + i], path, sources=source, verbose=False)
    low, high = map(load_table, paths)
    np.testing.assert_allclose(abs(low.p), 2 * abs(high.p), rtol=1e-6)
    for inputs in (paths, (high, low)):
        with pytest.raises(ValueError, match="source positions"):
            join_frequencies(*inputs)


def test_join_point_source_turns(tmp_path):
    files = [tmp_path / "a.h5", tmp_path / "b.h5"]
    for path, hz, angle in zip(files, [500, 1000], [-90., 270.]):
        source = .4 * direction_grid(angle)
        write_free_field([[0., 0., 0.]], None, [hz], path, sources=source, verbose=False)
    np.testing.assert_array_equal(join_frequencies(*files).freqs, [500, 1000])
    assert direction_grid(-1e-14)[0, 1] < 0.


def test_join_boundary_conditions(tmp_path):
    from stl2bem import mesh_from_arrays, solve_table
    from stl2bem.shapes import box

    mesh = mesh_from_arrays(*box(.1, .1, .1, 2))
    paths = [tmp_path / name for name in ("rigid.h5", "lined.h5")]
    grid = direction_grid([0., 90.])
    for path, hz, beta in zip(paths, [1000., 1100.], [0., .8]):
        solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas, [hz],
                    grid, path, panel_indices=[1], backend="numpy", use_chief=False,
                    normalized_admittance=beta, precision="double", verbose=False)
    with pytest.warns(UserWarning, match="admittances"):
        join_frequencies(*paths)
    field = tmp_path / "field.h5"
    write_free_field(load_table(paths[0]).positions, grid, [500.], field, verbose=False)
    with h5py.File(field, "r+") as f:
        f.attrs["mesh_type"] = np.bytes_("free_field")
    for a, b in [(field, paths[0]), (paths[0], field), (load_table(field), load_table(paths[0]))]:
        with pytest.raises(ValueError, match="free-field"):
            join_frequencies(a, b)


@pytest.mark.parametrize("az, speed, reason", [
    (5e-6, 343., "source directions"), (0., 343.0000009, "sound speeds")])
def test_join_distant_receiver(tmp_path, az, speed, reason):
    pos = [[10000., 10000., 0.]]
    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    write_free_field(pos, direction_grid(0.), [18000.], a, verbose=False)
    write_free_field(pos, direction_grid(az), [20000.], b, c=speed, verbose=False)
    with pytest.raises(ValueError, match=reason):
        join_frequencies(a, b)


def test_join_different_coordinates(pair):
    t = load_table(pair[1])
    lo, hi = t.select(freqs=[0]), t.select(freqs=[1])
    with pytest.raises(ValueError, match="source directions"):
        join_frequencies(lo, hi.select(doa=slice(None, None, -1)))
    hi.positions = hi.positions.copy()
    hi.positions[0, 2] += 1e-9
    with pytest.raises(ValueError, match="microphone 1 positions"):
        join_frequencies(lo, hi)
    hi = t.select(freqs=[1])
    for name, value, reason in [("origin_shift", [0, 1, 0], "origin_shift"),
                                ("c_sound", 340, "sound speeds"),
                                ("mesh_type", "stl", "free-field"),
                                ("convention", "opposite sign", "conventions"),
                                ("incidence", "point", "incidence")]:
        hi.attrs = dict(t.attrs, **{name: value})
        with pytest.raises(ValueError, match=reason):
            join_frequencies(lo, hi)


def test_join_mesh_metadata(pair):
    t = load_table(pair[1])
    lo, hi = t.select(freqs=[0]), t.select(freqs=[1])
    for table, count in ((lo, 100), (hi, 200)):
        table.attrs.update(n_full_mesh=count, mesh_type="stl", origin_shift=np.zeros(3))
    hi.p = hi.p.astype(np.complex128)
    hi.p[1, 2, 0] += 1.e-10
    combined = join_frequencies(lo, hi)
    assert combined.p.dtype == np.complex128
    np.testing.assert_array_equal(combined.p[:, :, 1], hi.p[:, :, 0])
    assert "n_full_mesh" not in combined.attrs
    combined.attrs["origin_shift"][0] = .1
    assert lo.attrs["origin_shift"][0] == 0.


def test_join_incomplete(pair):
    first, ref = pair
    tail = load_table(first, band=(2000, 2000))
    tail.freqs = np.array([3000])
    with h5py.File(ref, "r+") as f:
        f["freq_done"][1] = False
    with pytest.raises(ValueError, match="incomplete pressure table at 2000 Hz"):
        join_frequencies(ref, tail)
    ok = load_table(ref, band=(1000, 1000))
    np.testing.assert_array_equal(join_frequencies(tail, ok).freqs, [1000, 3000])
    tail.p[1, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite pressure"):
        join_frequencies(ok, tail)


def test_directional_changes(pair, tmp_path, capsys):
    first, ref = pair
    rows = list(compare_tables(first, load_table(ref)))
    assert len(rows) == 12
    changed, = [r for r in rows if r["relative_pct"] > 0]
    assert changed["microphone"] == 2
    assert changed["frequency_hz"] == 1000
    assert changed["elevation_deg"] == pytest.approx(60)
    assert changed["level_db_p95"] == pytest.approx(20 * np.log10(2))
    assert changed["phase_deg_p95"] == pytest.approx(1, abs=1e-5)
    csv_path = tmp_path / "changes.csv"
    args = ["compare", str(first), str(ref), "--csv", str(csv_path)]
    assert main(args) == 0
    assert "microphone 2, elevation 60" in capsys.readouterr().out
    with csv_path.open(newline="") as f:
        assert len(list(csv.DictReader(f))) == 12
    with pytest.raises(SystemExit, match="already exists"):
        main(args)


def test_individual_maxima(pair, tmp_path, capsys):
    first, ref = pair
    with h5py.File(first, "r+") as a, h5py.File(ref, "r+") as b:
        a["p"][:, :, :] = b["p"][:]
        # The weak source has the largest level change, the loud one the largest difference.
        b["p"][1, [2, 5, 8, 11], 0] = [1, .0001, .005, 1]
        a["p"][1, [2, 5, 8, 11], 0] = [0, .001, .005j, 3]
    output = tmp_path / "maxima.csv"
    assert main(["compare", str(first), str(ref), "--maxima", "--csv", str(output)]) == 0
    text = capsys.readouterr().out
    assert "Maximum level difference: 20 dB" in text and "azimuth 10 deg (source 6)" in text
    assert "Maximum phase difference: 90 deg" in text and "azimuth 20 deg (source 9)" in text
    with output.open(newline="") as f:
        row, = [r for r in csv.DictReader(f) if int(r["nulls"])]
    assert int(row["peak_source"]) == 12
    assert int(row["level_source"]) == 6
    assert int(row["phase_source"]) == 9
    assert float(row["level_magnitude"]) == pytest.approx(.001)
    assert float(row["level_reference_magnitude"]) == pytest.approx(.0001)
    assert "level_source" not in next(compare_tables(first, ref))


def test_maxima_without_nonzero_pair():
    a = Table(np.array([[[1.], [0.]]]), direction_grid([0, 90]), np.array([500]), np.zeros((1, 3)))
    b = Table(a.p[:, ::-1], a.doa, a.freqs, a.positions)
    row, = compare_tables(a, b, maxima=True, limits=(1., .1, 1.))
    assert row["peak_source"] == 1 and row["nulls"] == 2
    assert row["level_source"] is None and row["phase_source"] is None
    assert np.isnan(row["level_azimuth_deg"]) and "undefined" in row["status"]


def test_partial_comparison(pair, tmp_path):
    first, ref = pair
    with h5py.File(first, "r+") as f:
        f["freq_done"][1] = 0
    path = tmp_path / "changes.csv"
    with pytest.raises(SystemExit, match="2000 Hz"):
        main(["compare", str(first), str(ref), "--csv", str(path)])
    assert not path.exists()
    assert len(list(compare_tables(first, ref, frequency=1000))) == 6


def test_coordinates_and_channel_order(pair):
    a, b = map(load_table, pair)
    with pytest.raises(ValueError, match="microphone"):
        list(compare_tables(a.select(receivers=[1, 0]), b))
    with pytest.raises(ValueError, match="source directions"):
        list(compare_tables(a.select(doa=slice(None, None, -1)), b))
    b.positions[0, 0] += .0005
    with pytest.raises(ValueError, match="0.5 mm") as exc:
        list(compare_tables(a, b))
    assert "table uses (0, 0, 0) mm and the reference uses (0.5, 0, 0) mm" in str(exc.value)
    assert max(r["shift_mm"] for r in compare_tables(a, b, max_shift=.0006)) == .5


def test_two_references(pair, tmp_path, monkeypatch, capsys):
    left, ref = pair
    other = tmp_path / "other.h5"
    t = load_table(ref)
    write_free_field(t.positions, t.doa, t.freqs, other, verbose=False)
    with h5py.File(left, "r+") as a, h5py.File(ref, "r+") as b, h5py.File(other, "r+") as c:
        a["p"][:] = b["p"][:]
        b["p"][1, 2::3, 0] *= .994
        c["p"][1, 2::3, 0] *= 1.006
    limits = (1., 1., 1.)
    options = dict(limits=limits, microphone=2, elevation=60, maxima=True)
    expected = [list(compare_tables(a, b, **options))
                for a, b in ((left, ref), (left, other), (ref, other))]
    read = h5py.Dataset.__getitem__
    pressure_sizes = []

    def track(dataset, index):
        result = read(dataset, index)
        if dataset.name == "/p":
            pressure_sizes.append(result.size)
        return result

    monkeypatch.setattr(h5py.Dataset, "__getitem__", track)
    rows = list(compare_tables(left, ref, second_reference=other, **options))
    assert pressure_sizes == [36] * 6
    assert [r["status"] for r in rows[:3]] == ["within", "within", "relative_pct"]
    names = ["table/reference", "table/second_reference", "reference/second_reference"]
    for i, row in enumerate(rows):
        assert row["pair"] == names[i % 3]
        assert row == dict(expected[i % 3][i // 3], pair=names[i % 3])
    output = tmp_path / "three.csv"
    args = ["compare", str(left), str(ref), "--second_reference", str(other),
            "--csv", str(output), "--limits", "1", "1", "1", "--maxima"]
    assert main(args) == 0
    text = capsys.readouterr().out
    assert "References outside limits or undefined: 1000 Hz" in text
    assert "reference/second_reference: relative pressure 1.1928 % > 1 %" in text
    assert "reference/second_reference: 1.1928" in text and "1 of 2 frequencies" in text
    assert all(f"  {name}:" in text for name in names)
    with output.open(newline="") as f:
        records = list(csv.DictReader(f))
    assert len(records) == 36
    assert [r["pair"] for r in records[:3]] == names


def test_three_frequency_grids(pair):
    a, b = map(load_table, pair)
    reverse = a.select(freqs=[1, 0])
    with pytest.raises(ValueError, match="frequencies"):
        list(compare_tables(a, b, second_reference=reverse))
    rows = list(compare_tables(reverse, a, second_reference=b.select(freqs=[1]), common=True))
    assert len(rows) == 18
    assert {r["frequency_hz"] for r in rows} == {2000}
    assert all(r["relative_pct"] == 0. for r in rows)
    with pytest.raises(ValueError, match="no common"):
        list(compare_tables(a, b.select(freqs=0), second_reference=reverse.select(freqs=0),
                            common=True))
    with pytest.raises(ValueError, match="unique"):
        list(compare_tables(a, b, second_reference=b.select(freqs=[0, 0]), common=True))


def test_reference_displacement(pair):
    t = load_table(pair[0])
    b, c = t.select(), t.select()
    b.positions = b.positions + [9e-7, 0, 0]
    c.positions = c.positions - [9e-7, 0, 0]
    with pytest.raises(ValueError, match="reference/second_reference.*microphone"):
        list(compare_tables(t, b, second_reference=c))
    out = list(compare_tables(t, b, second_reference=c, max_shift=2e-6, frequency=1000))
    assert out[2]["shift_mm"] == pytest.approx(.0018)


def test_incomplete_second_reference(pair, tmp_path):
    a, b = pair
    with h5py.File(b, "r+") as f:
        f["freq_done"][1] = 0
    path = tmp_path / "partial.csv"
    args = ["compare", str(a), str(a), "--second_reference", str(b), "--csv", str(path)]
    with pytest.raises(SystemExit, match="second reference.*2000 Hz"):
        main(args)
    assert not path.exists()
    assert main([*args, "--frequency", "1000"]) == 0


def test_zero_reference():
    a = Table(np.ones((1, 1, 1)), direction_grid(0), np.array([500]), np.zeros((1, 3)))
    b = Table(np.zeros_like(a.p), a.doa, a.freqs, a.positions)
    row, = compare_tables(a, b)
    assert row["nulls"] == 1 and row["incident_rms_pct"] == 100
    for name in ("relative_pct", "level_db_p95", "phase_deg_p95"):
        assert np.isnan(row[name])


def test_only_one_elevation_exceeds_limits(pair, capsys):
    a, b = pair
    limits = (150., 1., 2.)
    rows = list(compare_tables(a, b, limits=limits))
    assert [r["status"] for r in rows if r["status"] != "within"] == ["level_db_p95"]
    main(["compare", str(a), str(b), "--limits", *map(str, limits)])
    out = capsys.readouterr().out
    assert "1 of 2 frequencies" in out and "1000 Hz" in out
    assert "Lowest frequency outside limits or undefined: 1000 Hz, microphone 2" in out
    assert "elevation 60 deg: level (95th percentile) 6.0206 dB > 1 dB" in out


def test_limit_details_in_frequency_order(pair, capsys):
    a, b = pair
    with h5py.File(a, "r+") as x, h5py.File(b, "r+") as y:
        for f in (x, y):
            f["freqs"][:] = [2000., 1000.]
        x["p"][0, 1::3, 1] *= np.exp(1j * np.deg2rad(1.00001))
    main(["compare", str(a), str(b), "--limits", "10", "1", "1"])
    text = capsys.readouterr().out
    assert "undefined: 1000 Hz, microphone 1, elevation 0 deg: phase (95th percentile)" in text
    assert "1 deg > 1 deg" not in text
    with h5py.File(a, "r+") as x:
        x["p"][0, 1, 1] = 0.
    main(["compare", str(a), str(b), "--limits", "200", "1", "2"])
    assert "undefined level and phase at zero pressure" in capsys.readouterr().out


def test_common_frequencies(pair, capsys):
    a, b = map(load_table, pair)
    left = a.select(freqs=[1])
    with pytest.raises(ValueError, match="frequencies"):
        list(compare_tables(left, b))
    rows = list(compare_tables(left, b, common=True))
    assert len(rows) == 6 and all(r["frequency_hz"] == 2000 for r in rows)
    with pytest.raises(ValueError, match="no common"):
        list(compare_tables(left, b.select(freqs=0), common=True))
    with pytest.raises(ValueError, match="unique"):
        list(compare_tables(a.select(freqs=[0, 0]), b, common=True))
    assert main(["compare", *map(str, pair), "--common"]) == 0
    assert "Common frequencies (2): 1000, 2000 Hz" in capsys.readouterr().out


def test_missing_phase_reference(pair):
    a, b = map(load_table, pair)
    a.attrs["origin_shift"] = [0, 0, .01]
    with pytest.raises(ValueError, match="no origin_shift"):
        list(compare_tables(a, b))
    b.attrs["origin_shift"] = [0, 0, .02]
    with pytest.raises(ValueError, match="recenter"):
        list(compare_tables(a, b))


def test_microphone_and_elevation_subset(pair, monkeypatch, capsys):
    first, ref = pair
    expected = [r for r in compare_tables(first, ref, maxima=True)
                if r["microphone"] == 2 and r["elevation_deg"] > 50]
    read = h5py.Dataset.__getitem__
    reads = []

    def track(dataset, index):
        result = read(dataset, index)
        if dataset.name == "/p":
            reads.append(result.size)
        return result

    monkeypatch.setattr(h5py.Dataset, "__getitem__", track)
    rows = list(compare_tables(first, ref, microphone=2, elevation=60, maxima=True))
    assert rows == expected
    assert reads == [36] * 4
    args = ["compare", str(first), str(ref), "--microphone", "2", "--elevation", "60",
            "--common", "--limits", "1", ".1", "1"]
    assert main(args) == 0
    text = capsys.readouterr().out
    assert "Within limits for the selection: 1 of 2" in text
    assert "microphone 2, elevation 60" in text


def test_point_source_range_selection():
    grid = direction_grid([0, 90, 180, 270])
    src = np.array([1., 2., 1., 2.])[:, None] * grid
    ref = Table(np.ones((1, 4, 1)), grid, np.array([500]), np.zeros((1, 3)), sources=src)
    other = Table(np.array([20., 1., 1., 2.]).reshape(1, 4, 1), grid, ref.freqs, ref.positions,
                  sources=src)
    with pytest.raises(ValueError, match="multiple ranges"):
        list(compare_tables(other, ref, elevation=0))
    row, = compare_tables(other, ref, elevation=0, distance=2, maxima=True)
    assert row["peak_source"] == 4 and row["directions"] == 2
    assert row["incident_rms_pct"] == pytest.approx(100 / np.sqrt(2))


@pytest.mark.parametrize("options", [
    dict(microphone=0), dict(microphone=3), dict(microphone=True), dict(microphone=1.1),
    dict(elevation=45), dict(elevation=-91), dict(distance=1.), dict(elevation=0, distance=1.),
])
def test_invalid_comparison_selection(pair, options):
    with pytest.raises(ValueError):
        list(compare_tables(*pair, **options))


def _reading(p, **attrs):
    return Table(np.array([[[complex(p)]]]), np.array([[1., 0., 0.]]), np.array([200.]),
                 np.zeros((1, 3)), attrs)


def test_incidence_and_convention():
    with pytest.raises(ValueError, match="incidence"):
        list(compare_tables(_reading(1, incidence="point"), _reading(1)))
    with pytest.raises(ValueError, match="conventions"):
        list(compare_tables(_reading(1, convention="a"), _reading(1, convention="b")))


@pytest.mark.parametrize("scale", [1.e-180, 1.e180])
def test_scaled_pressure_difference(scale):
    with np.errstate(over="raise", invalid="raise"):
        row, = compare_tables(_reading(scale), _reading(1j * scale), limits=(1., .1, 1.))
    assert row["status"] == "relative_pct phase_deg_p95"
    assert row["relative_pct"] == pytest.approx(100 * np.sqrt(2.))
    assert row["phase_deg_max"] == pytest.approx(90.)


def test_free_field_keeps_coordinates_and_interpolation_type():
    from stl2bem.analysis import free_field

    grid = direction_grid([0, 90, 180, 270], [-45, 0, 30, 60])
    attrs = dict(origin_shift=np.array([0., 0., .01]), convention="test", incidence="plane")
    t = Table(np.ones((1, len(grid), 4), complex), grid, np.arange(1., 5.), np.zeros((1, 3)), attrs)
    field = free_field(t)
    assert list(compare_tables(t, field))
    assert field.attrs["convention"] == attrs["convention"]
    subset = field.interpolate_directions([0, 90, 180, 270], [0])
    assert subset.attrs["mesh_type"] == "free_field"
    middle = field.interpolate_frequencies([1.5])
    assert join_frequencies(field, middle).attrs["mesh_type"] == "free_field"
    with pytest.raises(ValueError, match="free-field"):
        join_frequencies(t, middle)
