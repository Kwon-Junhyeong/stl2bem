"""Coupling of the exterior field to a port and a closed-end cavity."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from stl2bem import direction_grid, load_table, simulate_vented
from stl2bem._duct import port_modes
from stl2bem._port_coupling import _receiver_map
from stl2bem.vented import _elements, _single


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "array"


def housing(**options):
    settings = dict(units="mm", freqs=[0., 500., 1300.], azimuths=[0., 90.],
                    max_edge=25., section_edge=12., port_layers=2)
    settings.update(options)
    model = settings.pop("model", EXAMPLE / "housing.stl")
    mics = settings.pop("mics", EXAMPLE / "mics.csv")
    return simulate_vented(model, mics, **settings)


def admittance(k, cavity, port, depth, length):
    size = len(port[2])
    load = np.zeros((size, size), dtype=complex)
    return _receiver_map(k, cavity, port, depth, length, load, np.eye(size), 4096)


@pytest.mark.parametrize("depth,length,k", [
    (.012, .004, 80.), (.012, .030, np.pi / .030),
    (.012, .030, np.pi / .030 + 1e-12), (.012, .007, np.pi / .012),
    (.012, .007, np.pi / .024), (.012, .004, .0002 / .004),
])
def test_uniform_column(depth, length, k):
    # For equal sections, the plane mode sees a single duct closed at the bottom.
    mode = (np.array([0.]), np.ones((1, 1)), np.ones(1))
    actual = 1 / admittance(k, mode, mode, depth, length)
    expected = -1 / (k * np.tan(k * (length + depth)))
    np.testing.assert_allclose(actual, [[expected]], rtol=2e-10, atol=1e-13)


def test_pressure_driven_column():
    mode = (np.zeros(1), np.ones((1, 1)), np.ones(1))
    for k in (1e-6, 1e-3, .02):
        flux = admittance(k, mode, mode, .012, .004)
        expected = -k * np.tan(k * .016)
        np.testing.assert_allclose(flux, [[expected]], rtol=2e-10, atol=1e-24)


@pytest.mark.parametrize("depth,length", [(.032, .032), (.032, .064), (.064, .032)])
def test_pressure_driven_resonance(depth, length):
    mode = (np.zeros(1), np.ones((1, 1)), np.ones(1))
    for k in np.pi / .032 + np.array([-.001, 0., .001]):
        flux = admittance(k, mode, mode, depth, length)
        expected = -k * np.tan(k * (depth + length))
        np.testing.assert_allclose(flux, [[expected]], rtol=2e-10, atol=1e-12)


def test_low_frequency_limit():
    table = housing(freqs=[0., .0001, .01, .1])
    np.testing.assert_array_equal(table.p[..., 0], 1.)
    slopes = table.p[..., 1:].imag / table.freqs[1:]
    assert abs(slopes).max() > 1e-5
    np.testing.assert_allclose(slopes[..., 0], slopes[..., 2], atol=1e-9)


def test_radiation_loaded_column():
    # A matched end load gives p(z) = exp(-ikH) cos(kz) for a unit incident term.
    mode = np.zeros(1), np.ones((1, 1)) / .003, np.array([.003**2])
    depth, length = .012, .006
    total = depth + length
    for k in (1e-11, .01, np.pi / total, np.pi / depth, np.pi / length):
        load = np.array([[-1j / k]])
        h = _receiver_map(k, mode, mode, depth, length, load, load, 6)
        expected = np.exp(-1j * k * total) * np.cos(k * total)
        np.testing.assert_allclose(1 - h, [[expected]], atol=1e-12)


def test_thin_section_below_cutoff():
    # For one decaying mode the combined column has impedance coth(q H) / q.
    k, q, depth, length = 2., 3., .01, .02
    mode = np.array([q**2 + k**2]), np.ones((1, 1)), np.ones(1)
    load = np.array([[.5j]])
    h = _receiver_map(k, mode, mode, depth, length, load, np.eye(1), 2)
    expected = 1 / (1 / (q * np.tanh(q * (depth + length))) + load)
    np.testing.assert_allclose(h, expected, rtol=1e-12)
    with pytest.raises(ValueError, match="4 rows.*max_order=2"):
        _receiver_map(k, mode, mode, depth / 10, length / 10, load, np.eye(1), 2)


def test_closed_cavity_and_port_mode():
    # The isolated two-column problem has a pole near this frequency.
    samples = 2702.870395659443 + np.array([-1e-8, 0., 1e-8])
    p = housing(freqs=samples).p
    assert np.isfinite(p).all()
    np.testing.assert_allclose(p[:, :, 0], p[:, :, 1], rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(p[:, :, 2], p[:, :, 1], rtol=2e-6, atol=2e-6)


def test_rectangular_modes():
    square = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
    cap, room, neck = port_modes(square * .012, square * .006, .003, 4, 1024)
    np.testing.assert_allclose(neck[2].sum(), .012**2)
    np.testing.assert_array_equal(neck[2], room[2])
    np.testing.assert_allclose(abs(room[1][:, 0]), 1 / .024, rtol=1e-9)
    np.testing.assert_allclose(abs(neck[1][:, 0]), 1 / .012, rtol=1e-9)
    np.testing.assert_allclose(neck[0][1:3], (np.pi / .012)**2, rtol=.005)
    trace = admittance(np.pi / .030, room, neck, .012, .030)
    assert trace.shape == (len(cap), len(cap))
    weighted = neck[2][:, None] * trace
    np.testing.assert_allclose(weighted, weighted.T, atol=1e-16)


@pytest.mark.parametrize("angle", [0., .25])
def test_subdivided_port_edges(angle):
    cavity = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]]) * .012
    theta = np.arange(8) * (2 * np.pi / 8) + angle
    port = .005 * np.column_stack((np.cos(theta), np.sin(theta))) + [.004, .001]
    cap, room, neck = port_modes(cavity, port, .003, 2, 1024)
    area = 4 * .005**2 * np.sin(np.pi / 4)
    np.testing.assert_allclose(neck[2].sum(), area)
    np.testing.assert_array_equal(neck[2], room[2])
    np.testing.assert_allclose(abs(neck[1][:, 0]), 1 / np.sqrt(area), rtol=1e-9)
    np.testing.assert_allclose(abs(room[1][:, 0]), 1 / .024, rtol=1e-9)
    assert len(cap) == 48
    assert neck[2].min() > 0


def test_single_layer_at_quadrature_points():
    from stl2bem.kernels import add_single_layer

    patch = _elements(np.array([[[0., 0., 0.], [.004, 0., 0.], [0., .003, 0.]]]))
    targets = np.vstack([patch.qp[:, 0], [.1, .1, 0.]])
    layer = _single(targets, patch)
    for k in (0., 1e-6, 120.):
        direct = np.zeros((len(targets), 1), dtype=complex)
        add_single_layer(direct, k, targets, patch, 1., 32)
        np.testing.assert_allclose(layer(k), direct, rtol=1e-13, atol=1e-17)


def test_microphone_near_rim():
    with pytest.warns(RuntimeWarning, match="Microphone 2.*port rim"):
        housing(mics=[[23., 11., 20.], [17.2, 0., 20.]], freqs=[1000.])


def test_discarded_triangle_does_not_limit_frequency(tmp_path):
    from stl2bem.stl_io import read_stl, write_stl

    vertices, _ = read_stl(EXAMPLE / "housing.stl")
    path = tmp_path / "housing.stl"
    write_stl(path, np.vstack((vertices, np.full((1, 3, 3), 300.))))
    expected = housing(freqs=[4000.])
    actual = housing(model=path, freqs=[4000.])
    np.testing.assert_array_equal(actual.positions, expected.positions)
    np.testing.assert_allclose(actual.p, expected.p, rtol=2e-6, atol=2e-6)


def test_saved_housing(tmp_path):
    path = tmp_path / "table.h5"
    table = housing(out=path, elevations=[0., 45.])
    assert table.p.shape == (4, 4, 3)
    np.testing.assert_array_equal(table.p[:, :, 0], 1.)
    assert np.all(np.isfinite(table.p))
    np.testing.assert_array_equal(table.doa, direction_grid([0, 90], [0, 45]))
    xyz = np.loadtxt(EXAMPLE / "mics.csv", delimiter=",")
    np.testing.assert_allclose(table.positions + table.attrs["origin_shift"], xyz * .001)
    assert table.attrs["formulation"] == "vented"
    assert table.attrs["aperture_panels"] > 0
    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["freq_done"][:], 1)
    partial = load_table(path, receivers=[2, 0, 2])
    np.testing.assert_array_equal(partial.p, table.p[[2, 0, 2]])
    np.testing.assert_array_equal(partial.original_microphones, [3, 1, 3])
    memory = housing(mics=xyz, elevations=[0., 45.])
    np.testing.assert_allclose(memory.p, table.p, atol=1e-7)
    with pytest.raises(FileExistsError):
        housing(out=path)
    np.testing.assert_array_equal(load_table(path).p, table.p)


@pytest.mark.parametrize("change,reason", [
    (dict(max_edge=0.), "max_edge"),
    (dict(section_edge=np.inf), "section_edge"),
    (dict(section_edge=1e-100), "max_order"),
    (dict(port_layers=1e12), "port_layers"),
    (dict(port_layers=10**9), "max_order"),
    (dict(max_order=True), "max_order"),
    (dict(freqs=[10000.]), "interior"),
    (dict(mics=[[0., 0., 20.], [12., 0., 20.]]), "microphone 2"),
])
def test_invalid_inputs(tmp_path, change, reason):
    path = tmp_path / "unused.h5"
    with pytest.raises(ValueError, match=reason):
        housing(out=path, **change)
    assert not path.exists()


def test_incomplete_calculation(tmp_path, monkeypatch):
    from stl2bem import vented

    def reject(*args, **kwargs):
        raise ArithmeticError("failed interface solve")

    monkeypatch.setattr(vented, "_receiver_map", reject)
    path = tmp_path / "unused.h5"
    with pytest.raises(ArithmeticError, match="interface"):
        housing(out=path)
    assert not path.exists()
