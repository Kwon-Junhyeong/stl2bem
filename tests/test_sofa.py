"""SOFA export of in-memory pressure tables."""
from dataclasses import replace

import numpy as np
import pytest

from stl2bem.analysis import Table, free_field
from stl2bem.sofa import to_sofa, write_sofa

sf = pytest.importorskip("sofar")


@pytest.fixture
def table():
    p = np.ones((2, 3, 2), dtype=np.complex64)
    return Table(p, np.eye(3), np.array([0., 500.]), np.eye(3)[:2] * .02)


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


def test_export_preserves_input_table(tmp_path):
    source = tmp_path / "pressure.h5"
    source.write_bytes(b"input")
    (tmp_path / "pressure.sofa").hardlink_to(source)
    with pytest.raises(ValueError, match="input table"):
        write_sofa(source, source)
    assert source.read_bytes() == b"input"
