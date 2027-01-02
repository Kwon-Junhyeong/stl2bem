"""One-sided pressure limits across multiple meshes."""
import json

import h5py
import numpy as np
import pytest

from stl2bem import Table, check_limits, design_changes, direction_grid, write_free_field
from stl2bem.run import main


def table(p, tag):
    data = np.asarray(p, dtype=complex)
    rows, cols, n = data.shape
    pos = np.zeros((rows, 3))
    pos[:, 0] = np.arange(rows)
    attrs = dict(setup_sha256=str(tag), mesh_sha256=str(tag))
    return Table(data, direction_grid(np.arange(cols) * 15), 100 * np.arange(1, n + 1), pos, attrs)


def check(before, after, finer, **options):
    return check_limits(table(before, 0), table(after, 1),
                        checks=[(table(finer[0], 2), table(finer[1], 3))], **options)


def test_limit_is_one_sided_and_inclusive():
    first = np.ones((3, 1, 2))
    second = np.array([[[.1, 1]], [[1, 10]], [[.5, 1]]])
    finer = second.copy()
    finer[2, 0, 1] = 1.1
    result = check(first, second, (first, finer), limit_db=0)
    assert result["complete"] and result["finished"]
    assert result["status"] == "violation"
    a, b, c = result["microphones"]
    assert a["status"] == "within"
    assert a["checked_counts"]["within"] == 2
    assert b["witness"]["frequency_hz"] == 200
    assert b["witness"]["lower_db"] == 20
    assert c["status"] == "unresolved"
    assert c["ambiguity"]["lower_db"] < 0 < c["ambiguity"]["upper_db"]
    assert c["largest_increase"]["max_db"] == pytest.approx(20 * np.log10(1.1))
    assert check(first, second, (first, finer), limit_db=20)["status"] == "within"
    json.dumps(result, allow_nan=False)


def test_cannot_combine_peaks_from_different_sources():
    a = [[[1], [1]]]
    b = [[[2], [1]]]
    c = [[[1], [2]]]
    result = check(a, b, (a, c), limit_db=1)
    assert result["status"] == "unresolved"
    assert result["microphones"][0]["witness"] is None


def test_weak_sample_cannot_pass_or_obscure_a_violation():
    a = [[[1, 1]]]
    b = [[[.01, 2]]]
    options = dict(floor=.01)
    result = check(a, b, (a, b), limit_db=1, **options)
    row = result["microphones"][0]
    assert row["status"] == "violation"
    assert row["ambiguity"]["weak"]
    assert row["largest_increase"] is None
    assert row["checked_counts"] == dict(within=0, weak=1, uncertain=0, violation=1)
    assert check(a, b, (a, b), limit_db=100, **options)["status"] == "unresolved"
    json.dumps(result, allow_nan=False)


def test_counts_agree_with_individual_changes():
    rng = np.random.default_rng(341)
    tables = [table(np.exp(rng.normal(0, .1, (4, 8, 13))), j) for j in range(6)]
    checks = [tables[2:4], tables[4:]]
    tables[4].p[0, 0, 3] = 0
    rows = list(design_changes(*tables[:2], checks=checks, threshold_db=.3))
    result = check_limits(*tables[:2], checks=iter(checks), limit_db=.3)
    for item in result["microphones"]:
        group = [r for r in rows if r["microphone"] == item["microphone"]]
        counts = item["checked_counts"]
        assert counts["violation"] == sum(r["status"] == "sampled_increase" for r in group)
        assert counts["weak"] == sum(r["status"] == "weak" for r in group)
        assert sum(counts.values()) == len(group)


def test_fixed_receiver_default_and_validation():
    a, b, c, d = [table([[[1.]]], i) for i in range(4)]
    with pytest.raises(ValueError, match="additional"):
        check_limits(a, b, checks=[], limit_db=0)
    invalid = table([[[1.]]], 5)
    invalid.attrs["receiver_mode"] = np.array([1, 2])
    with pytest.raises(ValueError, match="receiver_mode"):
        check_limits(a, invalid, checks=[(c, d)], limit_db=0)
    with pytest.raises(ValueError, match="different table"):
        check_limits(a, b, checks=[(c, b)], limit_db=0)
    c.positions[0, 0] += .0001
    with pytest.raises(ValueError, match="positions differ"):
        check_limits(a, b, checks=[(c, d)], limit_db=0)
    result = check_limits(a, b, checks=[(c, d)], limit_db=0, max_shift=.001)
    assert result["microphones"][0]["max_shift_m"] == pytest.approx(.0001)
    d.p[0, 0, 0] = np.inf
    with pytest.raises(ValueError, match="non-finite pressure"):
        check_limits(a, b, checks=[(c, d)], limit_db=0, max_shift=.001)


def test_limits_command(tmp_path, capsys):
    paths = [tmp_path / f"{i}.h5" for i in range(4)]
    for i, path in enumerate(paths):
        write_free_field([[0, 0, 0]], direction_grid([90]), [600, 1200], path, verbose=False)
        with h5py.File(path, "r+") as f:
            f.attrs.update(setup_sha256=str(i), mesh_sha256=str(i))
            f["p"][0, 0, 1] = 2 if i % 2 else 1
    args = ["limits", *map(str, paths[:2]), "--check", *map(str, paths[2:]), "--limit-db", "1"]
    assert main(args) == 0
    text = capsys.readouterr().out
    assert "Mic 1: violation at 1200 Hz, source 1" in text
    assert "azimuth 90 deg" in text and "1 source per frequency" in text
    assert main(args + ["--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["microphones"][0]["witness"]["source"] == 1
    with h5py.File(paths[-1], "r+") as f:
        f["freq_done"][1] = 0
    with pytest.raises(SystemExit, match="incomplete"):
        main(args)
    with pytest.raises(SystemExit):
        main(args + ["--max-checks", "0"])


def test_reference_changes_the_answer():
    a = [[[1]], [[2]]]
    b = [[[2]], [[6]]]
    c = [[[10]], [[20]]]
    d = [[[20]], [[60]]]
    single = check(a, b, (c, d), limit_db=3, microphone=2)
    assert single["status"] == "unresolved"
    ratios = check(a, b, (c, d), limit_db=3, reference=1)
    assert ratios["status"] == "violation"
    assert ratios["reference"] == 1
    assert ratios["reference_position_m"] == [0, 0, 0]
    row, = ratios["microphones"]
    assert row["microphone"] == 2
    assert row["witness"]["lower_db"] == pytest.approx(20 * np.log10(1.5))
    assert check(a, b, (c, d), limit_db=3, reference=2)["status"] == "within"
    assert check(a, b, (c, d), limit_db=3, reference=1, floor=1)["status"] == "unresolved"


@pytest.mark.parametrize("problem", ["missing", "text", "group"])
def test_bad_pressure_dataset(tmp_path, problem, capsys):
    paths = [tmp_path / f"{i}.h5" for i in range(4)]
    for path in paths:
        write_free_field([[0, 0, 0], [.1, 0, 0]], direction_grid([45]), [600], path, verbose=False)
    with h5py.File(paths[0], "r+") as f:
        del f["p"]
        if problem == "text":
            f["p"] = np.full((2, 1, 1), b"1.0")
        elif problem == "group":
            f.create_group("p")
    args = [*map(str, paths[:2]), "--check", *map(str, paths[2:])]
    csv = tmp_path / "bad.csv"
    with pytest.raises(SystemExit, match="pressure"):
        main(["limits", *args, "--limit-db", ".5", "--json"])
    with pytest.raises(SystemExit, match="pressure"):
        main(["ratio", *args, "--mic", "1", "--reference", "2", "--csv", str(csv)])
    with pytest.raises(SystemExit, match="pressure"):
        main(["changes", *args, "--csv", str(csv)])
    assert not csv.exists() and not capsys.readouterr().out


def test_select_one_of_many():
    a = np.ones((4, 2, 2))
    b = a.copy()
    b[3, 1, 0] = .25
    b[1, 1, 0] = 2
    b[0, 0, 0] = 0
    output = check(a, b, (a, b), limit_db=10, reference=4)
    assert [x["status"] for x in output["microphones"]] == ["violation"] * 3
    target = check(a, b, (a, b), limit_db=15, reference=4, microphone=3)
    assert target["status"] == "within"
    assert target["microphones"][0]["position_m"] == [2., 0., 0.]
    for values in (dict(reference=0), dict(microphone=5), dict(microphone=2, reference=2)):
        with pytest.raises(ValueError):
            check(a, b, (a, b), limit_db=5, **values)


def test_many_ratios_match_individual_samples():
    from stl2bem import pressure_ratios

    rng = np.random.default_rng(46)
    shape = (4, 420, 20, 1)
    p = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    p[0, 2, 1] = 0
    p[3, -1, 2] = .01
    p[2, 411, 3] = 0
    p[:, 410, 1] = 1e280
    data = [table(v, i) for i, v in enumerate(p)]
    result = check_limits(*data[:2], checks=[data[2:]], reference=3, floor=.01, limit_db=.1)
    for mic in (1, 4, 410, 411, 412, 420):
        rows = pressure_ratios(*data[:2], checks=[data[2:]], microphone=mic, reference=3,
                               floor=.01, threshold_db=.1)
        counts = dict(within=0, violation=0, uncertain=0, weak=0)
        for row in rows:
            high, low = row["max_db"], row["min_db"]
            if row["status"] == "weak":
                counts["weak"] += 1
            elif row["status"] == "sampled_increase":
                counts["violation"] += 1
            elif high + (high - low) <= .1:
                counts["within"] += 1
            else:
                counts["uncertain"] += 1
        record = result["microphones"][mic - 1 - int(mic > 3)]
        assert record["microphone"] == mic
        assert record["checked_counts"] == counts


def test_magnitude_boundaries():
    from stl2bem import Table, check_limits, design_changes, direction_grid

    def table(p, mesh):
        return Table(np.array([[[p]]], complex), direction_grid([0]), np.array([800.]),
                     np.zeros((1, 3)), dict(mesh_sha256=mesh))

    for a, b, floor, limit, expected in [(21 + 220j, 42 + 440j, 221., 1., "weak"),
                                         (450, 432 + 126j, 0., 0., "within"),
                                         (7, 70, 0., 20., "within")]:
        inputs = table(a, "first"), table(b, "first")
        options = dict(checks=[(table(a, "next"), table(b, "next"))], floor=floor)
        out = check_limits(*inputs, limit_db=limit, **options)
        assert out["microphones"][0]["checked_counts"][expected] == 1
        row, = design_changes(*inputs, threshold_db=limit, **options)
        assert row["status"] == ("weak" if expected == "weak" else "sampled_within")
