"""SOFA transfer functions and impulse responses from pressure tables."""
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest

from stl2bem import sofa
from stl2bem.analysis import Table, free_field
from stl2bem.sofa import main, to_sofa, write_sofa

sf = pytest.importorskip("sofar")


@pytest.fixture
def table():
    p = np.ones((2, 3, 2), dtype=np.complex64)
    return Table(p, np.eye(3), np.array([0., 500.]), np.eye(3)[:2] * .02)


def test_missing_pressure(table, tmp_path):
    table.p = np.ma.array(table.p, mask=False)
    table.p[1, 0, 1] = np.ma.masked
    with pytest.raises(ValueError, match="masked"):
        to_sofa(table)
    target = tmp_path / "missing.sofa"
    with pytest.raises(ValueError, match="masked"):
        write_sofa(table, target)
    assert not target.exists()


def test_transfer_function_description(table):
    assert "boundary element" not in to_sofa(table).GLOBAL_Comment
    comment = to_sofa(free_field(table)).GLOBAL_Comment
    assert "Free-field" in comment and "boundary element" not in comment
    table.attrs["setup_sha256"] = "model"
    assert "boundary element" in to_sofa(table).GLOBAL_Comment


@pytest.mark.parametrize("value", [np.nan, complex(0, np.inf)])
def test_invalid_pressure_preserves_file(tmp_path, table, value):
    path = tmp_path / "test.sofa"
    path.write_bytes(b"original")
    table.p[0, 0, 0] = value
    with pytest.raises(ValueError, match="finite"):
        write_sofa(table, path)
    assert path.read_bytes() == b"original"


@pytest.mark.parametrize("field,value", [
    ("p", np.ones((3, 2, 2))),
    ("p", np.ones((2, 3))),
    ("freqs", np.array([0., -1.])),
    ("freqs", np.array([0., np.nan])),
    ("freqs", np.array([500.])),
    ("positions", np.zeros((2, 2))),
    ("positions", np.full((2, 3), np.inf)),
    ("doa", np.eye(3) * 2),
    ("sources", np.eye(3)[:1]),
    ("sources", np.zeros((3, 3))),
    ("sources", np.full((3, 3), np.nan)),
    ("sources", -np.eye(3)),
    ("sources", .02 * np.eye(3)),
    ("attrs", {"incidence": "point"}),
])
def test_invalid_table_axes(table, field, value):
    with pytest.raises(ValueError):
        to_sofa(replace(table, **{field: value}))


@pytest.mark.parametrize("name", ["array", "array.h5", "array.sofa"])
def test_output_path_and_source_distances(tmp_path, table, name):
    table.sources = np.diag([2., 3., 4.])
    written = write_sofa(table, tmp_path / name)
    assert written == tmp_path / "array.sofa"
    sofa = sf.read_sofa(str(written))
    np.testing.assert_allclose(sofa.SourcePosition, [[0, 0, 2], [90, 0, 3], [0, 90, 4]])


@pytest.mark.parametrize("level", [-1, 10, 4.5, True, np.bool_(False), "5"])
def test_invalid_compression(tmp_path, table, level):
    dest = write_sofa(table, tmp_path / "output", np.int32(0), sample_rate=2000)
    original = dest.read_bytes()
    with pytest.raises(ValueError, match="compression"):
        write_sofa(table, dest, compression=level)
    assert dest.read_bytes() == original


@pytest.mark.parametrize("existing", [False, True])
def test_incomplete_sofa_write(tmp_path, table, existing, monkeypatch):
    dest = tmp_path / "output.sofa"
    if existing:
        write_sofa(table, dest, compression=9)
        original = dest.read_bytes()

    def fail(path, *args, **kwargs):
        Path(path).write_bytes(b"partial")
        raise OSError("write failed")

    monkeypatch.setattr(sf, "write_sofa", fail)
    with pytest.raises(OSError, match="write failed"):
        write_sofa(table, dest, sample_rate=2000)
    if existing:
        assert dest.read_bytes() == original
        assert list(tmp_path.iterdir()) == [dest]
    else:
        assert not list(tmp_path.iterdir())


def test_export_preserves_input_table(tmp_path):
    source = tmp_path / "pressure.h5"
    source.write_bytes(b"input")
    (tmp_path / "pressure.sofa").hardlink_to(source)
    with pytest.raises(ValueError, match="input table"):
        write_sofa(source, source)
    with pytest.raises(SystemExit, match="input table"):
        main([str(source), "--overwrite"])
    assert source.read_bytes() == b"input"


@pytest.mark.parametrize("rate", [None, 2000])
def test_unicode_output_directory(tmp_path, table, rate):
    folder = tmp_path / "마이크 응답"
    folder.mkdir()
    path = folder / "배열.sofa"
    path.write_bytes(b"old")
    write_sofa(table, path, sample_rate=rate, title="음압")
    with h5py.File(path) as f:
        assert np.asarray(f.attrs["Title"]).item() in ("음압", "음압".encode())
        if rate is None:
            np.testing.assert_array_equal(f["Data.Real"][:], table.p.real.transpose(1, 0, 2))
        else:
            assert f["Data.IR"].shape == (3, 2, 4)
    assert list(folder.iterdir()) == [path]


def _spectrum(sofa):
    """Apply the SOFA delay to the spectrum at each receiver."""
    n = sofa.Data_IR.shape[-1]
    phase = -2j * np.pi * np.asarray(sofa.Data_Delay)[..., None] * np.fft.rfftfreq(n)
    return np.fft.rfft(sofa.Data_IR) * np.exp(phase)


@pytest.mark.parametrize("n", [8, 9])
def test_plane_wave_impulse_times(tmp_path, n):
    rate = n * 500
    positions = np.array([[1, 0, 0], [-2, 0, 0]]) * (343 / rate)
    grid = Table(None, np.array([[1., 0, 0], [-1., 0, 0], [0, 0, 1.]]), np.arange(5) * 500,
                 positions)
    table = free_field(grid, c=343)
    path = tmp_path / "waves.sofa"
    path.write_bytes(b"old")
    write_sofa(table, path, 0, sample_rate=rate, title="Waves")
    sofa = sf.read_sofa(str(path))
    assert sofa.GLOBAL_SOFAConventions == "GeneralFIR"
    assert sofa.GLOBAL_SOFAConventionsVersion == "1.0"
    assert sofa.GLOBAL_Title == "Waves"
    assert "Data.Delay" in sofa.GLOBAL_Comment
    assert sofa.Data_SamplingRate == rate
    assert sofa.Data_SamplingRate_Units == "hertz"
    np.testing.assert_array_equal(sofa.ReceiverPosition, positions)
    np.testing.assert_allclose(sofa.SourcePosition, [[0, 0, 1], [180, 0, 1], [0, 90, 1]])
    np.testing.assert_array_equal(sofa.Data_Delay, [[-4, -4]])
    arrivals = np.array([[-1, 2], [1, -2], [0, 0]])
    np.testing.assert_allclose(sofa.Data_IR, np.eye(n)[4 + arrivals], atol=1e-14)
    np.testing.assert_allclose(_spectrum(sofa), table.p.transpose(1, 0, 2), atol=1e-14)


def test_padded_response(table):
    table.p[0, 2, 1] = 1j
    sofa = to_sofa(table, "Array", "Contact", "Lab", "License", sample_rate=2500)
    assert sofa.GLOBAL_Title == "Array"
    assert sofa.GLOBAL_AuthorContact == "Contact"
    assert sofa.GLOBAL_Organization == "Lab"
    assert sofa.GLOBAL_License == "License"
    assert sofa.Data_IR.shape == (3, 2, 5)
    padded = np.pad(table.p.transpose(1, 0, 2), ((0, 0), (0, 0), (0, 1)))
    np.testing.assert_allclose(_spectrum(sofa), padded, atol=1e-14)


def test_point_source_command(tmp_path):
    grid = Table(None, np.array([[1., 0, 0]]), np.arange(4) * 500., np.array([[.1, 0, 0]]),
                 sources=np.array([[.2, 0, 0]]))
    table = free_field(grid)
    src = tmp_path / "source.h5"
    with h5py.File(src, "w") as f:
        f["p"] = table.p
        f["positions"] = table.positions
        f["doa_grid"] = table.doa
        f["source_positions"] = table.sources
        f["freqs"] = table.freqs
        f["freq_done"] = np.ones(len(table.freqs), dtype="u1")
    assert main([str(src)]) == 0
    dst = src.with_suffix(".sofa")
    assert sf.read_sofa(str(dst)).GLOBAL_SOFAConventions == "GeneralTF"
    original = dst.read_bytes()
    args = [str(src), str(src.with_suffix(".out")), "--sample-rate", "3000"]
    with pytest.raises(SystemExit, match="--overwrite"):
        main(args)
    with pytest.raises(SystemExit, match="Nyquist"):
        main(args + ["--overwrite"])
    assert dst.read_bytes() == original
    assert main(args + ["--overwrite", "--taper-from", "500"]) == 0
    sofa = sf.read_sofa(str(dst))
    assert sofa.Data_IR.shape == (1, 1, 6)
    assert "last_frequency_hz=1500" in sofa.GLOBAL_History
    assert "taper_from_hz=500" in sofa.GLOBAL_History
    np.testing.assert_allclose(sofa.SourcePosition, [[0, 0, .2]])
    np.testing.assert_allclose(_spectrum(sofa), table.p * [1, 1, .5, 0], atol=1e-14)
    with h5py.File(dst) as f:
        assert f["Data.Delay"].shape == (1, 1)
        assert f["Data.SamplingRate"].shape == (1,)


@pytest.mark.parametrize("freqs", [[0.], [500., 1000.], [0., 500., 1500.]])
def test_impulse_grid(table, freqs):
    table.freqs = np.array(freqs)
    table.p = np.ones((2, 3, len(freqs)))
    with pytest.raises(ValueError, match="frequencies"):
        to_sofa(table, sample_rate=4000)


def test_impulse_options(table):
    with pytest.raises(ValueError, match="taper_from requires sample_rate"):
        to_sofa(table, taper_from=0)
    with pytest.raises(ValueError, match="sample_rate"):
        to_sofa(table, sample_rate=1200)
    with pytest.raises(ValueError, match="taper_from"):
        to_sofa(table, sample_rate=2000, taper_from=500)
    table.p[0, 0, 0] = 1j
    with pytest.raises(ValueError, match="0 Hz"):
        to_sofa(table, sample_rate=2000)


@pytest.mark.parametrize("args", [
    [], ["in.h5", "--sample-rate"], ["in.h5", "--taper-from", "0"],
    ["in.h5", "out.sofa", "extra"], ["in.h5", "--over"],
])
def test_invalid_command_arguments(args):
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2


@pytest.fixture
def pressure(tmp_path, monkeypatch):
    if not hasattr(getattr(sf, "SofaStream", None), "verify"):
        pytest.skip("sofar lacks stream verification")
    path = tmp_path / "input.h5"
    p = np.arange(30).reshape(2, 3, 5).astype("complex64")
    p.imag = -p.real
    p[:, :, 1] = 1.
    with h5py.File(path, "w") as f:
        f["p"] = p
        f["positions"] = np.eye(3)[:2] * .02
        f["doa_grid"] = np.eye(3)
        f["freqs"] = np.array([100., 0., 300., 200., 100.])
        f["freq_done"] = np.ones(5, "u1")
        f.attrs.update(setup_sha256="model", incidence="plane")
    monkeypatch.setattr(sofa, "_TF_BLOCK", 12)
    return path


@pytest.mark.parametrize("compression", [0, 4])
def test_frequency_blocks(tmp_path, pressure, compression, monkeypatch):
    with h5py.File(pressure) as f:
        expected = f["p"][:].transpose(1, 0, 2)
        hz = f["freqs"][:]
    widths = []
    getitem = h5py.Dataset.__getitem__

    def read(dataset, key, *args, **kwargs):
        data = getitem(dataset, key, *args, **kwargs)
        if dataset.name == "/p":
            widths.append(data.shape[-1])
        return data

    with monkeypatch.context() as patch:
        patch.setattr(h5py.Dataset, "__getitem__", read)
        path = sofa.write_sofa(pressure, tmp_path / "response", compression, title="Array")
    assert widths == [2, 2, 1]
    s = sf.read_sofa(str(path))
    assert s.GLOBAL_Title == "Array"
    np.testing.assert_array_equal(s.N, hz)
    np.testing.assert_array_equal(s.Data_Real, expected.real)
    np.testing.assert_array_equal(s.Data_Imag, expected.imag)


@pytest.mark.parametrize("failure", ["pressure", "convention"])
def test_partial_export_preserves_files(tmp_path, pressure, failure, monkeypatch):
    if failure == "pressure":
        with h5py.File(pressure, "a") as f:
            f["p"][-1, -1, -1] = complex(0, np.nan)
        match = "non-finite"
    else:
        def fail(self):
            raise ValueError("invalid convention")

        monkeypatch.setattr(sf.SofaStream, "verify", fail)
        match = "invalid convention"
    original = pressure.read_bytes()
    dst = tmp_path / "out.sofa"
    dst.write_bytes(b"old")
    with pytest.raises(ValueError, match=match):
        sofa.write_sofa(pressure, dst)
    assert dst.read_bytes() == b"old"
    assert pressure.read_bytes() == original
    assert set(tmp_path.iterdir()) == {pressure, dst}


@pytest.mark.parametrize("n, taper", [(8, 200.), (9, None), (15, 100.)])
@pytest.mark.parametrize("chunked", [False, True])
def test_impulse_blocks(tmp_path, pressure, n, taper, chunked, monkeypatch):
    with h5py.File(pressure, "r+") as f:
        f["freqs"][:] = np.arange(5) * 100.
        f["p"][:, :, 0] = np.ones((2, 3), complex)
        f.attrs["body_id"] = "마이크"
        data = f["p"][:]
        if chunked:
            del f["p"]
            f.create_dataset("p", data=data, chunks=(1, 3, 1))
        expected = data.transpose(1, 0, 2)
    monkeypatch.setattr(sofa, "_FIR_BLOCK", 2 * n)
    blocks = []
    getitem = h5py.Dataset.__getitem__

    def read(dataset, key, *args, **kwargs):
        data = getitem(dataset, key, *args, **kwargs)
        if dataset.name == "/p":
            blocks.append(data.shape)
        return data

    with monkeypatch.context() as patch:
        patch.setattr(h5py.Dataset, "__getitem__", read)
        dst = sofa.write_sofa(pressure, tmp_path / "out", sample_rate=n * 100., taper_from=taper)
    if chunked:
        assert blocks == [(1, 3, 5)] * 2
    else:
        assert blocks == [(2, 1, 5)] * 3
    s = sf.read_sofa(str(dst))
    assert s.GLOBAL_Title == "마이크"
    assert s.Data_IR.shape == (3, 2, n)
    np.testing.assert_array_equal(s.Data_Delay, [[-(n // 2)] * 2])
    if taper is not None:
        x = np.maximum(np.arange(5) * 100. - taper, 0) / (400. - taper)
        expected = expected * np.cos(np.pi * x / 2)**2
    spectrum = _spectrum(s)
    np.testing.assert_allclose(spectrum[..., :5], expected, atol=1e-12)
    np.testing.assert_allclose(spectrum[..., 5:], 0., atol=1e-12)


@pytest.mark.parametrize("error", ["Nyquist", "non-finite"])
def test_invalid_final_impulse_block(tmp_path, pressure, monkeypatch, error):
    with h5py.File(pressure, "r+") as f:
        f["freqs"][:] = np.arange(5) * 100.
        f["p"][:, :, 0] = np.ones((2, 3), complex)
        f["p"][:, :, -1] = np.ones((2, 3), complex)
        f["p"][-1, -1, -1] = 1j if error == "Nyquist" else np.nan
    monkeypatch.setattr(sofa, "_FIR_BLOCK", 16)
    dst = tmp_path / "out.sofa"
    dst.write_bytes(b"old")
    original = pressure.read_bytes()
    with pytest.raises(ValueError, match=error):
        sofa.write_sofa(pressure, dst, sample_rate=800)
    assert dst.read_bytes() == b"old"
    assert pressure.read_bytes() == original
    assert set(tmp_path.iterdir()) == {pressure, dst}
