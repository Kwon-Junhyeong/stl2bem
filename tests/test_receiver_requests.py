"""Requested microphone coordinates and projected evaluation points."""

import h5py
import numpy as np
import pytest

import stl2bem as bem
from stl2bem.shapes import box
from stl2bem.run import main


@pytest.fixture
def cube(tmp_path):
    v, t = box(40, 40, 40, 2, center=(0, 0, 20))
    return bem.write_stl(tmp_path / "cube.stl", v[t])


def solve(model, **settings):
    return bem.simulate(model, [[4, 0, 2], [-4, 0, 2]], units="mm", mic_units="cm",
                        freqs=[500, 4000], azimuths=[0, 180], backend="numpy", **settings)


@pytest.mark.parametrize("mode", ["surface", "snap"])
def test_shift_and_subset(cube, tmp_path, mode):
    path = tmp_path / "shift.h5"
    with pytest.warns(UserWarning, match=r"microphone 1 .*mm.*field"):
        table = solve(cube, receivers=mode, out=path)
    requested = np.array([[.04, 0, 0], [-.04, 0, 0]])
    np.testing.assert_allclose(table.requested_positions, requested, atol=1e-10)
    np.testing.assert_allclose(abs(table.positions[:, 0]), .02, atol=2e-9)
    for subset in (bem.load_table(path, receivers=[1, 0, 1]), table.select(receivers=[1, 0, 1])):
        np.testing.assert_array_equal(subset.requested_positions,
                                      table.requested_positions[[1, 0, 1]])
    with pytest.raises(ValueError, match="requested"):
        bem.simulate(cube, [[20, 0, 20], [-20, 0, 20]], units="mm", freqs=[500, 4000],
                     azimuths=[0, 180], receivers=mode, backend="numpy", out=path, resume=True)
    np.testing.assert_array_equal(table.p, bem.load_table(path).p)


def test_field_and_old_tables(cube, tmp_path):
    path = tmp_path / "air.h5"
    table = solve(cube, receivers="field", out=path)
    np.testing.assert_array_equal(table.requested_positions, table.positions)
    with h5py.File(path, "r+") as f:
        f["requested_positions"][1, 2] = np.nan
    with pytest.raises(ValueError, match="requested"):
        bem.load_table(path)
    with h5py.File(path, "r+") as f:
        del f["requested_positions"]
    assert bem.load_table(path).requested_positions is None
    with pytest.warns(UserWarning, match="requested"):
        resumed = solve(cube, receivers="field", out=path, resume=True)
    assert resumed.requested_positions is None


def test_cli_request(cube, tmp_path, monkeypatch):
    csv = tmp_path / "microphones.csv"
    csv.write_text("x,y,z\n40,0,20\n-40,0,20\n", encoding="utf8")
    dest = tmp_path / "table.h5"
    monkeypatch.setattr("sys.argv", ["stl2bem", "--stl", str(cube), "--units", "mm",
                                    "--mics", str(csv), "--backend", "numpy", "--fs", "8000",
                                    "--nfft", "4", "--n_az", "4", "--n_el", "3",
                                    "--out", str(dest)])
    main()
    table = bem.load_table(dest)
    np.testing.assert_allclose(table.requested_positions[:, 0], [.04, -.04])
    np.testing.assert_allclose(abs(table.positions[:, 0]), .02, atol=2e-9)

def test_request_with_new_directions(cube, tmp_path):
    path = tmp_path / "saved.h5"
    table = solve(cube, receivers="field", out=path, save_adjoint=True)
    for band in (None, (500., 500.)):
        more = bem.evaluate_directions(path, [45, 90], band=band)
        np.testing.assert_array_equal(more.requested_positions, table.requested_positions)
    with h5py.File(path, "r+") as f:
        del f["requested_positions"]
    assert bem.evaluate_directions(path, [90]).requested_positions is None


def test_request_comparison_and_join(cube, tmp_path):
    path = tmp_path / "all.h5"
    with pytest.warns(UserWarning, match="microphone 1"):
        table = solve(cube, receivers="surface", out=path)
    first = bem.load_table(path, band=(500., 500.))
    second = bem.load_table(path, band=(4000., 4000.))
    joined = bem.join_frequencies(first, second)
    np.testing.assert_array_equal(joined.requested_positions, table.requested_positions)
    joined.requested_positions[0, 0] += .01
    with pytest.warns(UserWarning, match="Requested positions differ for microphone 1"):
        rows = list(bem.design_changes(path, joined))
    assert all(row["max_shift_m"] == 0 for row in rows)
    second.requested_positions = None
    assert bem.join_frequencies(first, second).requested_positions is None
