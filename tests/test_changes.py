"""Signed differences at the same receiver and source."""
import csv

import h5py
import numpy as np
import pytest

from stl2bem import Table, design_changes, direction_grid, write_free_field
from stl2bem.run import main


def sample(values, **attrs):
    p = np.array(values, dtype=complex).reshape(1, -1, 1)
    return Table(p, direction_grid(np.arange(p.shape[1])*30), np.array([500.]),
                 np.array([[.01, 0., 0.]]), attrs)


def test_changes_across_grids():
    a = sample([1, 1, 1, 1, 1, 1])
    b = sample([2j, .5, .99, 1.1, 1, 2])
    controls = [(sample([1, 1, 1, 1.1, 0, 1.5]), sample([2, .6, 1, 1.2, 1, 1.8]))]
    rows = list(design_changes(a, b, checks=controls, threshold_db=.5))
    assert [row["status"] for row in rows] == [
        "sampled_increase", "sampled_decrease", "sampled_within", "recheck", "weak", "recheck"]
    assert rows[0]["change_real"] == -1
    assert rows[0]["change_imag"] == 2
    assert rows[0]["phase_deg"] == 90
    assert rows[0]["change_db"] == pytest.approx(20*np.log10(2))
    assert rows[3]["min_db"] == pytest.approx(0)
    assert rows[3]["max_db"] == pytest.approx(20*np.log10(1.2))
    assert np.isnan(rows[4]["phase_deg"])
    assert rows[5]["min_db"] == pytest.approx(20*np.log10(1.8/1.5))


def test_phase_and_floor():
    a = sample([1e-8, -1+.001j, 0])
    b = sample([.1, -1-.001j, 1])
    rows = list(design_changes(a, b, floor=1e-8))
    assert rows[1]["status"] == "observed"
    assert rows[1]["phase_deg"] == pytest.approx(2*np.rad2deg(np.arctan(.001)))
    assert np.isnan(rows[0]["change_db"]) and np.isnan(rows[2]["phase_deg"])
    assert rows[2]["change_real"] == 1


@pytest.mark.parametrize("options", [dict(floor=np.nan), dict(max_shift=-1),
                                     dict(threshold_db=1), dict(frequency=1000)])
def test_invalid_inputs(options):
    with pytest.raises(ValueError):
        list(design_changes(sample([1]), sample([1]), **options))


def test_positions_and_modes():
    a, b = sample([1]), sample([1])
    b.positions += .001
    with pytest.raises(ValueError, match="positions differ"):
        list(design_changes(a, b))
    for attrs in (dict(origin_shift=[.1, 0, 0]), dict(receiver_mode="surface"),
                  dict(rigid_plane_z=-.01), dict(c_sound=344)):
        with pytest.raises(ValueError):
            list(design_changes(a, sample([1], **attrs)))


def test_changes_cli(tmp_path, capsys):
    a, b = [tmp_path / name for name in ("before.h5", "after.h5")]
    for path in (a, b):
        write_free_field([[.01, 0, 0]], direction_grid([0, 90]), [500, 1000], path,
                         verbose=False)
    with h5py.File(b, "r+") as f:
        f["p"][...] = 2j * f["p"][:]
        f["freq_done"][1] = 0
    output = tmp_path / "rows.csv"
    command = ["changes", str(a), str(b), "--csv", str(output)]
    with pytest.raises(SystemExit, match="incomplete"):
        main(command)
    assert not output.exists()
    assert main(command + ["--frequency", "500"]) == 0
    assert "observed 2" in capsys.readouterr().out
    with output.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert float(rows[0]["phase_deg"]) == pytest.approx(90)
    assert float(rows[1]["change_db"]) == pytest.approx(20*np.log10(2))


def test_check_identity_and_metadata(tmp_path):
    a, b = sample([1]), sample([2])
    with pytest.raises(ValueError, match="different table"):
        list(design_changes(a, b, checks=[(a, b)], threshold_db=.5))
    for attrs in (dict(c_sound=0.), dict(origin_shift=[np.inf, 0, 0])):
        with pytest.raises(ValueError):
            list(design_changes(sample([1], **attrs), sample([2], **attrs)))
    path = tmp_path / "duplicate.h5"
    with h5py.File(path, "w"):
        pass
    with pytest.raises(SystemExit, match="invalid pressure table"):
        main(["changes", str(path), str(path)])
    table = Table(np.ones((1, 1, 2)), a.doa, np.array([100., 100.]), a.positions)
    with pytest.raises(ValueError, match="unique frequencies"):
        list(design_changes(table, table))


def test_checks_require_distinct_tables_across_both_designs(tmp_path):
    a, b, c, d = [sample([v]) for v in (1., 1.01, 1., 1.02)]
    for pairs in ([(b, a)], [(c, c)], [(c, a)], [(c, d), (d, sample([1.]))]):
        with pytest.raises(ValueError, match="different table"):
            list(design_changes(a, b, checks=pairs, threshold_db=.25))
    with pytest.warns(RuntimeWarning, match="Missing mesh identifiers"):
        row, = design_changes(a, b, checks=[(c, d)], threshold_db=.25)
    assert row["pairs"] == 2
    assert row["status"] == "recheck"
    paths = [tmp_path / f"table-{i}.h5" for i in range(3)]
    for path in paths:
        write_free_field([[.01, 0, 0]], direction_grid([0]), [660], path, verbose=False)
    output = tmp_path / "rows.csv"
    x, y, z = map(str, paths)
    for check in ((y, x), (z, z), (z, x)):
        with pytest.raises(SystemExit, match="different table"):
            main(["changes", x, y, "--check", *check, "--threshold-db", ".25",
                  "--csv", str(output)])
        assert not output.exists()


def test_check_rejects_setup_reused_across_designs():
    a, b = sample([1]), sample([1.01], setup_sha256="repeated")
    check = sample([1.01], setup_sha256=b"repeated"), sample([1.03])
    with pytest.raises(ValueError, match="same solver setup"):
        list(design_changes(a, b, checks=[check]))


def test_material_changes_share_geometry_within_a_pair():
    def pair(mesh):
        return sample([1], mesh_sha256=mesh), sample([2], mesh_sha256=mesh)
    row, = design_changes(*pair("coarse"), checks=[pair("fine")], threshold_db=.25)
    assert row["status"] == "sampled_increase"
    with pytest.raises(ValueError, match="same mesh"):
        list(design_changes(*pair("coarse"), checks=[pair("fine"), pair(b"coarse")]))


def test_near_threshold_is_inconclusive():
    a, b = sample([1]), sample([10**(-.51/20)])
    check = sample([1]), sample([10**(-.54/20)])
    row, = design_changes(a, b, checks=[check], threshold_db=.5)
    assert row["status"] == "recheck"
    assert row["max_db"] == pytest.approx(-.51)



def test_distinct_sources_and_solver_setups():
    table = sample([1, 1])
    table.doa[1] = table.doa[0]
    with pytest.raises(ValueError, match="unique point sources"):
        list(design_changes(table, table))
    a, b = sample([1], setup_sha256="abc"), sample([2])
    checks = [(sample([1], setup_sha256=b"abc"), sample([1.1]))]
    with pytest.raises(ValueError, match="same solver setup"):
        list(design_changes(a, b, checks=checks, threshold_db=.1))



def test_refinement_can_reverse_a_sampled_change():
    def pair(db):
        return sample([1.]), sample([10**(db/20)])

    initial = pair(-.0327)
    checks = [pair(-.0216)]
    row, = design_changes(*initial, checks=checks, threshold_db=0)
    assert row["status"] == "sampled_decrease"
    assert row["pairs"] == 2
    checks.append(pair(.00566))
    row, = design_changes(*initial, checks=checks, threshold_db=0)
    assert row["status"] == "recheck"
    assert row["pairs"] == 3 and row["threshold_db"] == 0
    assert row["min_db"] < 0 < row["max_db"]


def test_pole_is_one_direction():
    table = sample([1, 2])
    table.doa = direction_grid([0, 90], [90])
    with pytest.raises(ValueError, match="unique point sources"):
        list(design_changes(table, table))


def test_point_source_distance_in_summary(tmp_path, capsys):
    paths = [tmp_path / f"case-{i}.h5" for i in range(4)]
    for i, path in enumerate(paths):
        write_free_field([[.01, 0, 0]], None, [1000], path,
                         sources=[[.1, 0, 0], [.2, 0, 0]], verbose=False)
        if i % 2:
            with h5py.File(path, "r+") as f:
                f["p"][:, 1] *= .5
    output = tmp_path / "comparison.csv"
    a, b, c, d = map(str, paths)
    assert main(["changes", a, b, "--check", c, d, "--threshold-db", "1",
                 "--csv", str(output)]) == 0
    summary = capsys.readouterr().out
    assert "source 2" in summary and "distance 0.2 m" in summary
    assert "Finer meshes" in summary
    with output.open() as stream:
        first, second = csv.DictReader(stream)
    assert first["status"] == "sampled_within"
    assert second["status"] == "sampled_decrease"
    assert second["pairs"] == "2"
    assert float(second["threshold_db"]) == 1.
