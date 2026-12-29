"""Compare cached CPU band assembly with independent matrix and table solves."""

from importlib.util import find_spec

import h5py
import numpy as np
import pytest

import stl2bem as bem
from stl2bem import _band, backend, kernels
from stl2bem.shapes import box, icosphere


available = find_spec("stl2bem._native_band") is not None
native = pytest.mark.skipif(not available, reason="C++ band extension is optional")


def _sphere():
    return bem.mesh_from_arrays(*icosphere(.043, 1), recenter="none")


def _elements(q, n=33):
    mesh = _sphere()
    return kernels.Elements(bem.Backend("numpy"), mesh.verts, mesh.tris[:n],
                            mesh.centroids[:n], mesh.normals[:n], mesh.areas[:n], q, np.float64)


def _inputs():
    mesh = _sphere()
    return dict(verts=mesh.verts, tris=mesh.tris, centroids=mesh.centroids, normals=mesh.normals,
                areas=mesh.areas, panel_indices=[2, 37, 74],
                freqs=np.r_[0., 31.25, 62.5, 93.75, 125., 440., 500., 555., 4100., 24000.],
                doa_grid=bem.direction_grid(np.arange(15., 360., 30.), [-20., 15.]),
                chief_points=np.random.default_rng(323).uniform(-.01, .01, size=(6, 3)),
                use_chief=True, chief_band=True, backend="numpy", precision="double",
                solver="direct", dyn_quad=3, integration="near", adjoint=True, verbose=False)


def test_invalid_request_preserves_file(tmp_path):
    target = tmp_path / "existing.h5"
    target.write_bytes(b"keep")
    for case in ({"cpu_band_threads": 65}, {"cpu_band_threads": True}, {"cpu_band_threads": 0},
                 {"dyn_quad": 7}, {"precision": "single"}, {"frequency_workers": 2},
                 {"normalized_admittance": .01}, {"solver": "iterative"},
                 {"integration": "centroid"}):
        opts = {**_inputs(), "cpu_band_threads": 1, **case}
        with pytest.raises(ValueError):
            bem.solve_table(**opts, out_h5_path=target, overwrite=True)
        assert target.read_bytes() == b"keep"
    if available:
        with pytest.raises(MemoryError):
            bem.solve_table(**_inputs(), out_h5_path=target, cpu_band_threads=2,
                            budget_mb=.001, overwrite=True)
    else:
        with pytest.raises(RuntimeError, match="STL2BEM_BUILD_BAND"):
            bem.solve_table(**_inputs(), out_h5_path=target, cpu_band_threads=2, overwrite=True)
    assert target.read_bytes() == b"keep"


@native
@pytest.mark.parametrize("n", [1, 31, 32, 33, 65])
@pytest.mark.parametrize("quad", [1, 3])
@pytest.mark.parametrize("near", [False, True])
def test_band_matrices(n, quad, near):
    el = _elements(quad, n)
    axis = np.array([0., .5, 1., 1.5, 2., 3., 25., 100., 440.])
    schedule = _band.Schedule(el, axis, 8 << 20, threads=2)
    for k in axis:
        matrix = schedule.matrix(k, near)
        assert not matrix.flags.writeable
        reference = kernels.double_layer(
            k, el.centroids, el, np.complex128, "near" if near else "analytic",
            exclude_self=True, threads=1, fused=False)
        np.fill_diagonal(reference, .5)
        np.testing.assert_allclose(matrix, reference, atol=2.e-12, rtol=1.e-12)
    with pytest.raises(ValueError, match="next entry"):
        schedule.matrix(axis[-1], near)


@native
def test_cached_matrix_count():
    el = _elements(3)
    size = _band._extension().required(el.n, 3)
    budget = size + 2 * 16 * el.n ** 2
    schedule = _band.Schedule(el, [2., 3., 5.], budget)
    assert schedule.slots == 2
    assert _band.Schedule(el, [2.], budget).slots == 1
    with pytest.raises(ValueError, match="next entry"):
        schedule.matrix(3., True)
    schedule.matrix(2., True)
    with pytest.raises(ValueError, match="Integration"):
        schedule.matrix(3., False)
    schedule.matrix(3., True)
    schedule.matrix(5., False)
    with pytest.raises(ValueError, match="precision limit"):
        _band.Schedule(el, [2.e8], budget)


@native
def test_band_buffers():
    ext = _band._extension()
    el = _elements(3)
    n = el.n
    tri = np.stack((el.v0, el.v1, el.v2), axis=1)
    quad = np.ascontiguousarray(el.qp.transpose(1, 0, 2))
    args = [tri, quad, el.centroids, el.normals, el.areas]
    size = ext.required(n, 3)
    state = ext.prepare(n, 3, 1, size, *args)
    with pytest.raises(MemoryError):
        ext.prepare(n, 3, 1, size - 1, *args)
    for bad in (tri[:-1], tri.astype("f4"), tri.astype(">f8"), tri[:, ::-1],
                np.full_like(tri, np.inf)):
        with pytest.raises((BufferError, ValueError)):
            ext.prepare(n, 3, 1, size, bad, *args[1:])
    k = np.arange(4, dtype=np.float64)
    sentinel = 7. - 2.j
    out = np.full((n + 3, n, 4), sentinel, order="F")
    for bad in (out[:, :, :3], out[:, :, ::-1], out.astype("c8"), out.copy(),
                np.empty((n - 1, n, 4), dtype=complex, order="F")):
        with pytest.raises((ValueError, BufferError)):
            ext.fill(state, k, 1, bad, 1)
    assert (out == sentinel).all()
    ext.fill(state, k, 1, out, 1)
    assert (out[n:] == sentinel).all()


@native
def test_band_resume(tmp_path):
    path, reference = tmp_path / "table.h5", tmp_path / "reference.h5"
    args = _inputs()
    bem.solve_table(**args, out_h5_path=reference)
    with pytest.raises(bem.FrequencyLimitReached):
        bem.solve_table(**args, out_h5_path=path, cpu_band_threads=1, max_frequencies=2)
    bem.solve_table(**args, out_h5_path=path, cpu_band_threads=2, resume=True)
    with h5py.File(path) as data, h5py.File(reference) as truth:
        assert data["freq_done"][:].all()
        np.testing.assert_allclose(data["p"][:], truth["p"][:], rtol=2.e-6, atol=2.e-6)
    bem.solve_table(**args, out_h5_path=path, cpu_band_threads=1, resume=True, budget_mb=.001)


@native
def test_qr_reuses_current_matrix(monkeypatch, tmp_path):
    mesh = bem.mesh_from_arrays(*box(.1, .1, .1, 7))
    path, reference = tmp_path / "qr.h5", tmp_path / "reference.h5"
    args = dict(verts=mesh.verts, tris=mesh.tris, centroids=mesh.centroids, normals=mesh.normals,
                areas=mesh.areas, freqs=[2965., 2965.], doa_grid=np.eye(3), panel_indices=[0],
                backend="numpy", precision="double", verbose=False)
    bem.solve_table(**args, out_h5_path=reference)
    attempts = []

    def fallback(boundary, extra, **kwargs):
        attempts.append(len(extra))
        boundary[:] = np.nan
        return None

    monkeypatch.setattr(backend, "_cpu_chief", fallback)
    bem.solve_table(**args, out_h5_path=path, cpu_band_threads=2)
    assert len(attempts) == 2
    with h5py.File(path) as data, h5py.File(reference) as truth:
        assert data["freq_done"][:].all()
        np.testing.assert_allclose(data["p"][:], truth["p"][:], rtol=2.e-6, atol=2.e-6)
