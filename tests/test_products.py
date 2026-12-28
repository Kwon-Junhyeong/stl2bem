"""Forward and adjoint double-layer products for strided and empty arrays."""

import numpy as np
import pytest

from stl2bem import cpu_kernels, mesh_from_arrays
from stl2bem.backend import Backend, gpu_available
from stl2bem.iterative import double_layer_apply
from stl2bem.kernels import Elements, double_layer
from stl2bem.shapes import box


@pytest.fixture(params=["numpy", "cupy"])
def backend(request):
    if request.param == "cupy" and not gpu_available()[0]:
        pytest.skip("no usable GPU")
    return Backend(request.param)


def _elements(backend, real, order):
    mesh = mesh_from_arrays(*box(0.1, 0.1, 0.1, 1, center=(0., 0., 0.05)))
    return Elements(backend, mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                    dyn_quad=order, real_dtype=real)


def test_phase_shift_limits():
    backend = Backend("numpy")
    el = _elements(backend, np.float64, 3)
    spread = np.linalg.norm(el.qp[1:] - el.qp[0], axis=2).max()
    assert cpu_kernels._use_phase_shift(.12499 / spread, el.centroids, el)
    assert not cpu_kernels._use_phase_shift(.12501 / spread, el.centroids, el)
    assert not cpu_kernels._use_phase_shift(1., el.centroids + 2.**21, el)
    assert not cpu_kernels._use_phase_shift(2.**-310, el.centroids, el)
    for real, rule in ((np.float32, 3), (np.float64, 1), (np.float64, 7)):
        other = _elements(backend, real, rule)
        assert not cpu_kernels._use_phase_shift(.5, other.centroids, other)


@pytest.mark.parametrize("k, shifted", [(1.7, True), (1.8, False)])
def test_three_point_paired_products(k, shifted, monkeypatch):
    pytest.importorskip("numba")
    el = _elements(Backend("numpy"), np.float64, 3)
    points = np.vstack((el.centroids, el.qp[:, 0], el.qp[:, 0] + 1.e-12 * el.normals[0]))
    assert cpu_kernels._use_phase_shift(k, points, el) == shifted
    x = np.eye(el.n, dtype=np.complex128)
    args = k, points, el, x, None, None, 1., None, 1.
    forward, reverse = cpu_kernels.lsqr_products(*args)
    monkeypatch.setattr(cpu_kernels, "_use_phase_shift", lambda *args: False)
    ref, ref_h = cpu_kernels.lsqr_products(*args)
    for actual, expected in ((forward, ref), (reverse, ref_h)):
        assert np.isfinite(actual).all()
        if shifted:
            np.testing.assert_allclose(actual, expected, rtol=1.e-13, atol=1.e-14)
        else:
            np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("columns", [2, 17])
def test_adjoint_array_blocks(backend, columns):
    el = _elements(backend, np.float64, 3)
    xp = backend.xp
    extra = backend.asarray([[0., 0., .05], [.01, 0., .03]])
    x = xp.vstack((el.centroids, extra))
    rng = np.random.default_rng(68)
    values = rng.normal(size=(len(x), columns * 4)).view(complex)
    rhs = backend.asarray(values)[:, 1::2]
    before = rhs.copy()
    matrix = double_layer(12., x, el, np.complex128, fused=False)
    idx = xp.arange(el.n)
    matrix[idx, idx] = .5
    expected = matrix.conj().T @ rhs
    actual = double_layer_apply(12., x, el, rhs, np.complex128, n_self=el.n, diag=.5,
                                adjoint=True, budget_mb=.001, fused=False)
    np.testing.assert_allclose(backend.asnumpy(actual), backend.asnumpy(expected), atol=2e-13)
    np.testing.assert_array_equal(backend.asnumpy(rhs), backend.asnumpy(before))


@pytest.mark.parametrize("order, columns", [(1, 17), (7, 33)])
@pytest.mark.parametrize("real, tiny, tol", [(np.float32, 2.**-71, 3e-6),
                                             (np.float64, 2.**-530, 1e-13)])
def test_strided_products_near_quadrature_points(backend, order, columns, real, tiny, tol):
    host = _elements(Backend("numpy"), real, order)
    el = _elements(backend, real, order)
    cdt = np.result_type(real, np.complex64)
    bottom = np.flatnonzero(host.centroids[:, 2] == 0)
    points = np.empty((3, 3), dtype=real)
    points[:2] = host.qp[[0, -1], bottom]
    # The squared distance to each node is subnormal and exactly representable.
    points[:2, 2] = -tiny
    points[2] = [0.01, -0.02, 0.03]
    assert cpu_kernels.phase_in_range(10., points, host)
    ref = double_layer(10., points, host, cdt, fused=False)
    assert np.isfinite(ref).all()
    targets = backend.xp.empty((len(points), 6), dtype=real)[:, ::-2]
    targets[:] = backend.asarray(points)
    if backend.gpu:
        matrix = double_layer(10., targets, el, cdt)
        np.testing.assert_allclose(backend.asnumpy(matrix), ref, rtol=tol, atol=tol)

    rng = np.random.default_rng(42)
    for adjoint, matrix in ((False, ref), (True, ref.conj().T)):
        values = rng.standard_normal((matrix.shape[1], 4 * columns)).view(complex)
        rhs = backend.asarray(values, dtype=cdt)[:, ::-2]
        result = double_layer_apply(10., targets, el, rhs, cdt, adjoint=adjoint)
        assert result.dtype == cdt
        expected = matrix @ backend.asnumpy(rhs)
        np.testing.assert_allclose(backend.asnumpy(result), expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("count, columns", [(0, 3), (2, 0)])
def test_empty_products(backend, count, columns):
    el = _elements(backend, np.float32, 1)
    targets = el.centroids[:count]
    for adjoint, rows, out_rows in ((False, el.n, count), (True, count, el.n)):
        rhs = backend.xp.ones((rows, columns), np.complex64)
        result = double_layer_apply(10., targets, el, rhs, np.complex64, adjoint=adjoint)
        assert result.dtype == np.complex64
        np.testing.assert_array_equal(backend.asnumpy(result), np.zeros((out_rows, columns)))


@pytest.mark.parametrize("real, distance, tol", [(np.float32, 500., 3e-6),
                                                 (np.float64, 50000., 1e-13)])
def test_large_phase_products(real, distance, tol):
    el = _elements(Backend("numpy"), real, 1)
    cdt = np.result_type(real, np.complex64)
    targets = np.array([[0., 0., distance]], dtype=real)
    assert not cpu_kernels.phase_in_range(300., targets, el)
    ref = double_layer(300., targets, el, cdt)
    for adjoint, matrix in ((False, ref), (True, ref.conj().T)):
        rhs = np.eye(matrix.shape[1], dtype=cdt)
        result = double_layer_apply(300., targets, el, rhs, cdt, adjoint=adjoint)
        assert np.max(np.abs(result - matrix)) < tol * np.max(np.abs(matrix))


@pytest.mark.parametrize("fused", [True, False])
def test_product_inputs(fused):
    el = _elements(Backend("numpy"), np.float32, 1)
    targets = el.centroids[:2]
    rhs = np.ones((el.n, 3), np.complex64)

    def apply(points, x, **kwargs):
        return double_layer_apply(10., points, el, x, np.complex64, fused=fused, **kwargs)

    with pytest.raises(ValueError, match="targets"):
        apply(targets[:, :2], rhs)
    with pytest.raises(ValueError, match="X"):
        apply(targets, rhs[:, 0])
    with pytest.raises(ValueError, match="X"):
        apply(targets, rhs[:2])
    with pytest.raises(ValueError, match="X"):
        apply(targets, rhs, adjoint=True)
    with pytest.raises(ValueError, match="n_self"):
        apply(targets, rhs, n_self=3)
    with pytest.raises(ValueError, match="n_self"):
        apply(targets, rhs, n_self=-1)
    with pytest.raises(ValueError, match="n_self"):
        apply(targets, rhs, n_self=1.5)
    with pytest.raises(ValueError, match="integration"):
        apply(targets, rhs, integration="unknown")


@pytest.mark.parametrize("tilt", [0., 1.e-9])
def test_planar_products(monkeypatch, tilt):
    pytest.importorskip("numba")
    vertices, triangles = box(.2, .16, .12, 10)
    vertices += tilt * np.roll(vertices, 1, axis=1)
    mesh = mesh_from_arrays(vertices, triangles)
    el = Elements(Backend("numpy"), mesh.verts, mesh.tris, mesh.centroids, mesh.normals,
                  mesh.areas, dyn_quad=3, real_dtype=np.float64)
    targets = np.vstack((el.centroids, [[0., 0., .06 - 1.e-8]]))
    _, width = cpu_kernels._plane_runs(el)
    assert bool(len(width)) == (tilt == 0.)
    assert cpu_kernels._use_phase_shift(7., targets, el)
    rng = np.random.default_rng(3)
    x = rng.normal(size=(el.n, 2)) + 1j * rng.normal(size=(el.n, 2))
    previous = rng.normal(size=(len(targets), 2)) + 1j * rng.normal(size=(len(targets), 2))
    args = 7., targets, el, x, previous, np.array([.2, .7]), .71, None, 16.
    actual = cpu_kernels.lsqr_products(*args)
    monkeypatch.setattr(cpu_kernels, "_use_phase_shift", lambda *args: False)
    for product, ref in zip(actual, cpu_kernels.lsqr_products(*args)):
        np.testing.assert_allclose(product, ref, rtol=1.e-12, atol=1.e-13)
