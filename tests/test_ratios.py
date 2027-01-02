"""Complex pressure ratios and their changes between fixed pairs of microphones."""
import csv

import h5py
import numpy as np
import pytest

from stl2bem import Table, direction_grid, pressure_ratios, write_free_field
from stl2bem.run import main


def sample(mic, ref=1., **attrs):
    p = np.array(np.broadcast_arrays(ref, mic), dtype=complex).reshape(2, -1, 1)
    return Table(p, direction_grid(np.arange(p.shape[1]) * 30), np.array([500.]),
                 np.array([[.01, 0., 0.], [-.01, 0., 0.]]), attrs)


def test_single_ratio():
    table = sample([2j, 1 - 2j, -1], [1, 2 + 1j, 1])
    rows = list(pressure_ratios(table, microphone=2, reference=1))
    assert [r["source"] for r in rows] == [1, 2, 3]
    assert [r["phase_deg"] for r in rows] == [90., -90., -180.]
    for row, (ref, mic) in zip(rows, table.p[:, :, 0].T):
        ratio = mic / ref
        assert complex(row["before_ratio_real"], row["before_ratio_imag"]) == pytest.approx(ratio)
        assert row["before_db"] == pytest.approx(20 * np.log10(abs(ratio)))
        assert row["phase_deg"] == row["before_phase_deg"]
        assert row["after_db"] is row["change_db"] is row["min_db"] is row["max_db"] is None
        assert row["pairs"] == 0 and row["status"] == "observed"


def test_ratio_change_and_phase_wrap():
    a = sample([1., -1 + .001j, 1 + 4j], [1.01, 1, 1])
    b = sample([1.01j, 3 * (-1 - .001j), -1 - 4j], [1j, 3, 1])
    rows = list(pressure_ratios(a, b, microphone=2, reference=1))
    assert rows[0]["change_db"] == pytest.approx(40 * np.log10(1.01))
    assert rows[0]["phase_deg"] == 0
    assert rows[1]["phase_deg"] == pytest.approx(2 * np.rad2deg(np.arctan(.001)))
    assert rows[1]["change_db"] == pytest.approx(0.)
    assert rows[2]["phase_deg"] == -180.
    for row in rows:
        assert row["status"] == "observed" and row["pairs"] == 1
        assert row["min_db"] == row["max_db"] == row["change_db"]


def test_mesh_range_uses_ratios_from_individual_tables():
    def pair(mesh, scale, before, after):
        return (sample(scale * np.array(before), scale, mesh_sha256=mesh),
                sample(scale * np.array(after), scale, mesh_sha256=mesh))

    initial = pair("coarse", 1, [1, 1, 1, 1], [2, .5, 1., 2])
    checks = [pair("middle", 10j, [1, 1, 1, 1.9], [2, .5, 1., 3.8]),
              pair("fine", .1, [1, 1, 1, 1.5], [2, .5, 1., 3])]
    rows = list(pressure_ratios(*initial, microphone=2, reference=1, checks=checks,
                                threshold_db=1.))
    assert [r["status"] for r in rows] == [
        "sampled_increase", "sampled_decrease", "sampled_within", "recheck"]
    assert rows[3]["pairs"] == 3
    assert rows[3]["min_db"] == pytest.approx(20 * np.log10(2 / 1.9))
    assert rows[3]["max_db"] == pytest.approx(20 * np.log10(3.8))
    assert rows[3]["change_db"] == pytest.approx(20 * np.log10(2))


def test_threshold_boundary_and_one_spread_margin():
    def pair(mesh, factor):
        return sample(1, mesh_sha256=mesh), sample(factor, mesh_sha256=mesh)

    options = dict(microphone=2, reference=1, checks=[pair("fine", 2.)])
    boundary = 20 * np.log10(2.)
    row, = pressure_ratios(*pair("base", 2.), threshold_db=boundary, **options)
    assert row["status"] == "sampled_within"
    lower = np.nextafter(boundary, 0.)
    row, = pressure_ratios(*pair("base", 2.), threshold_db=lower, **options)
    assert row["status"] == "sampled_increase"
    row, = pressure_ratios(*pair("base", 2.1), threshold_db=6., **options)
    assert row["min_db"] > 6. and row["status"] == "recheck"


@pytest.mark.parametrize("mic, ref, factor", [
    (1, 7, 3), (3 + 4j, 20, 7), (2 + 7j, 11 - 3j, 3),
    (708100 - 1725420j, 13647700 + 14925505j, (3 + 5j) / 8),
])
def test_exact_common_gain_at_zero_limit(mic, ref, factor):
    from stl2bem import check_limits

    def pair(mesh):
        return (sample(mic, ref, mesh_sha256=mesh),
                sample(mic * factor, ref * factor, mesh_sha256=mesh))

    options = dict(microphone=2, reference=1, checks=[pair("check")])
    row, = pressure_ratios(*pair("first"), threshold_db=0., **options)
    assert row["change_db"] == 0.
    assert row["status"] == "sampled_within"
    assert check_limits(*pair("first"), limit_db=0., **options)["status"] == "within"


@pytest.mark.parametrize("gain", [2., 10.])
def test_gain_at_limit(gain):
    from stl2bem import check_limits

    m = np.arange(1., 12.)
    limit = 20 * np.log10(gain)

    def pair(mesh):
        return (sample(m, 137., mesh_sha256=mesh), sample(gain * m, 137., mesh_sha256=mesh))

    options = dict(microphone=2, reference=1, checks=[pair("check")])
    rows = list(pressure_ratios(*pair("first"), threshold_db=limit, **options))
    assert all(row["change_db"] == limit and row["status"] == "sampled_within" for row in rows)
    assert check_limits(*pair("first"), limit_db=limit, **options)["status"] == "within"
    lower = np.nextafter(limit, 0.)
    assert check_limits(*pair("first"), limit_db=lower, **options)["status"] == "violation"


def test_one_step_above_a_nonunit_ratio():
    m = np.arange(1., 12.)
    rows = list(pressure_ratios(sample(m, 137.), sample(np.nextafter(m, np.inf), 137.),
                                microphone=2, reference=1))
    assert all(row["change_db"] > 0 for row in rows)


def test_one_step_above_unit_ratio():
    numerator = np.nextafter(1., 2.)
    row, = pressure_ratios(sample(1), sample(numerator), microphone=2, reference=1)
    assert row["change_db"] > 0.


def test_common_gain_among_distinct_ratios_and_weak_samples():
    from stl2bem import check_limits

    mic, ref = 708100 - 1725420j, 13647700 + 14925505j
    gain = (3 + 5j) / 8

    def pair(mesh):
        return (sample([mic, 1., mic], [ref, 1., ref], mesh_sha256=mesh),
                sample([mic * gain, np.nextafter(1., 2.), mic * gain],
                       [ref * gain, 1., ref * gain if mesh == "base" else 0.], mesh_sha256=mesh))

    options = dict(microphone=2, reference=1, checks=[pair("check")])
    rows = list(pressure_ratios(*pair("base"), threshold_db=0., **options))
    assert [r["status"] for r in rows] == ["sampled_within", "sampled_increase", "weak"]
    result = check_limits(*pair("base"), limit_db=0., **options)
    point, = result["microphones"]
    assert point["witness"]["source"] == 2
    assert point["checked_counts"] == dict(violation=1, within=1, weak=1, uncertain=0)


def test_small_phase_with_strict_error_handling():
    from stl2bem import check_limits

    tables = [sample(1 + i * 1e-206j, mesh_sha256=str(i)) for i in range(1, 5)]
    options = dict(microphone=2, reference=1, checks=[tables[2:]])
    with np.errstate(all="raise"):
        row, = pressure_ratios(*tables[:2], **options)
        assert row["change_db"] == 0.
        assert np.isclose(row["phase_deg"], np.degrees(1e-206), atol=0.)
        assert check_limits(*tables[:2], limit_db=.1, **options)["status"] == "within"


def test_weak_pressures_preserve_raw_samples():
    a = sample([0, 1, 2, 3, 4], [1, 0, 1, 1, 1], mesh_sha256="a")
    b = sample([2, 2, .01j, 2, 2], [1, 1, 1, -.01, 1], mesh_sha256="b")
    checks = [(sample([1] * 5, mesh_sha256="c"), sample([2, 2, 2, 2, .001], mesh_sha256="d"))]
    rows = list(pressure_ratios(a, b, microphone=2, reference=1, checks=checks,
                                threshold_db=.5, floor=.01))
    for i, row in enumerate(rows):
        assert row["status"] == "weak"
        for key in ("change_db", "phase_deg", "min_db", "max_db"):
            assert np.isnan(row[key])
        for design, table in (("before", a), ("after", b)):
            for k, name in enumerate(("reference", "mic")):
                key = f"{design}_{name}"
                assert complex(row[key + "_real"], row[key + "_imag"]) == table.p[k, i, 0]
    assert np.isnan(rows[0]["before_db"]) and np.isnan(rows[1]["before_ratio_real"])
    assert np.isnan(rows[2]["after_phase_deg"]) and np.isnan(rows[3]["after_ratio_imag"])
    assert rows[4]["before_ratio_real"] == 4 and rows[4]["after_ratio_real"] == 2


def test_extreme_pressure_scales():
    a = sample([1e308 + 1e308j, 1e-320 + 1e-320j, 1e300, 1e-300],
               [1e308 - 1e308j, 1e-320 - 1e-320j, 1e-300, 1e300])
    b = sample([1, 1, 1e-300j, 1e300j], [1, 1, 1e300, 1e-300])
    with np.errstate(all="raise"):
        rows = list(pressure_ratios(a, b, microphone=2, reference=1))
    for row in rows[:2]:
        assert row["before_ratio_real"] == 0 and row["before_ratio_imag"] == 1
        assert row["change_db"] == 0 and row["phase_deg"] == -90
    for row, db in zip(rows[2:], [-24000, 24000]):
        assert row["before_ratio_real"] is row["after_ratio_imag"] is None
        assert row["change_db"] == pytest.approx(db)
        assert row["phase_deg"] == 90 and row["status"] == "observed"


def test_exact_phase_reversal_and_identical_pressures():
    rng = np.random.default_rng(102)
    p, q = rng.standard_normal((2, 10)) + 1j * rng.standard_normal((2, 10))
    same = list(pressure_ratios(sample(p, p), microphone=2, reference=1))
    assert all(r["phase_deg"] == 0. and r["before_ratio_imag"] == 0. for r in same)
    reverse = list(pressure_ratios(sample(p, q), sample(-p, q), microphone=2, reference=1))
    assert all(r["phase_deg"] == -180. and r["change_db"] == 0. for r in reverse)


def test_receiver_order_shifts_and_original_rows():
    table = sample(2, origin_shift=[.1, .2, .3])
    table.requested_positions = table.positions + .001
    a = table.select(receivers=[1, 0])
    b = table.select(receivers=[1, 0])
    b.positions[:, 2] += [.0001, .0002]
    with pytest.raises(ValueError, match="positions differ"):
        list(pressure_ratios(a, b, microphone=1, reference=2))
    with pytest.raises(ValueError, match="positions differ"):
        list(pressure_ratios(a, table, microphone=1, reference=2))
    row, = pressure_ratios(a, b, microphone=1, reference=2, max_shift=.0003)
    assert row["original_microphone"] == 2 and row["original_reference"] == 1
    assert row["mic_x_m"] == -.01 and row["reference_x_m"] == .01
    assert row["mic_requested_x_m"] == pytest.approx(-.009)
    assert row["reference_requested_x_m"] == pytest.approx(.011)
    assert row["mic_shift_m"] == .0001 and row["reference_shift_m"] == .0002
    assert row["origin_shift_z_m"] == .3
    assert row["before_ratio_real"] == row["after_ratio_real"] == 2


@pytest.mark.parametrize("options", [dict(microphone=1), dict(reference=0), dict(reference=True),
                                     dict(microphone=2.), dict(microphone=3), dict(floor=-1.),
                                     dict(max_shift=np.nan), dict(frequency=np.inf),
                                     dict(floor=np.ma.masked), dict(frequency=1000),
                                     dict(threshold_db=.5), dict(checks=[(sample(1), sample(2))])])
def test_invalid_arguments(options):
    args = {"microphone": 2, "reference": 1, **options}
    with pytest.raises(ValueError):
        list(pressure_ratios(sample(1), **args))


def test_mismatched_tables():
    a = sample([1, 2])
    for attrs in (dict(origin_shift=[.1, 0, 0]), dict(receiver_mode="field"), dict(c_sound=330)):
        with pytest.raises(ValueError):
            list(pressure_ratios(a, sample([1, 2], **attrs), microphone=2, reference=1))
    for b in (a.select(doa=[1, 0]), a.select(doa=[1, 1]), sample([1, np.nan])):
        with pytest.raises(ValueError):
            list(pressure_ratios(a, b, microphone=2, reference=1))
    with pytest.raises(ValueError, match="different table"):
        list(pressure_ratios(a, sample([1, 2]), microphone=2, reference=1,
                             checks=[(sample([1, 2]), a)]))
    with pytest.raises(ValueError, match="same mesh"):
        list(pressure_ratios(sample(1, mesh_sha256="a"), sample(2), microphone=2, reference=1,
                             checks=[(sample(1, mesh_sha256="a"), sample(2))]))


def test_csv_preserves_inputs_and_existing_output_on_failure(tmp_path, capsys):
    path = tmp_path / "input.h5"
    write_free_field([[.01, 0, 0], [-.01, 0, 0]], direction_grid([0, 90]),
                     [500, 1000], path, verbose=False)
    output = tmp_path / "ratios.csv"
    command = ["ratio", str(path), "--mic", "2", "--reference", "1", "--csv", str(output)]
    with h5py.File(path, "r+") as f:
        f["freq_done"][1] = 0
    with pytest.raises(SystemExit, match="incomplete"):
        main(command)
    assert not output.exists()
    with h5py.File(path, "r+") as f:
        f["freq_done"][1] = 1
        f["p"][1, 1, 1] = np.nan
    with pytest.raises(SystemExit, match="non-finite pressure"):
        main(command)
    assert list(tmp_path.iterdir()) == [path]
    selected = command + ["--frequency", "500"]
    assert main(selected) == 0
    assert "observed 2" in capsys.readouterr().out
    with output.open() as stream:
        first, second = csv.DictReader(stream)
    assert first["after_db"] == first["change_db"] == ""
    assert float(second["before_ratio_real"]) == pytest.approx(1.)
    saved = output.read_bytes()
    with pytest.raises(SystemExit, match="already exists"):
        main(selected)
    assert output.read_bytes() == saved


def test_point_source_summary_and_checks(tmp_path, capsys):
    paths = [tmp_path / f"table-{i}.h5" for i in range(6)]
    for i, path in enumerate(paths):
        write_free_field([[.01, 0, 0], [-.01, 0, 0]], None, [500], path,
                         sources=[[.1, 0, 0], [.2, 0, 0]], verbose=False)
        with h5py.File(path, "r+") as f:
            f.attrs["mesh_sha256"] = str(i)
            if i % 2:
                f["p"][1, 1, :] *= 2j
    a, b, c, d, e, f = map(str, paths)
    output = tmp_path / "ratio.csv"
    assert main(["ratio", a, b, "--mic", "2", "--reference", "1", "--check", c, d,
                 "--check", e, f, "--threshold-db", "1", "--max-shift", "0",
                 "--csv", str(output)]) == 0
    summary = capsys.readouterr().out
    assert "source 2" in summary and "distance 0.2 m" in summary
    assert "Finer meshes" in summary and "3 pairs" in summary
    assert "before ratio" in summary and "after ratio" in summary
    with output.open() as stream:
        first, second = csv.DictReader(stream)
    assert first["status"] == "sampled_within" and second["status"] == "sampled_increase"
    assert float(second["phase_deg"]) == pytest.approx(90.)
    assert float(second["change_db"]) == pytest.approx(20 * np.log10(2))
