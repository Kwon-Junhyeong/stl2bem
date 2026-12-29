"""GPU paths (skipped without a usable GPU): the fused double-layer kernel, the in-place QR with
blocked application of Q, and the solves per receiver and per direction against the CPU.
"""
import numpy as np
import pytest

from stl2bem.backend import Backend, gpu_available

pytestmark = pytest.mark.skipif(not gpu_available()[0], reason="no usable GPU")


def _box(n=8):
    from stl2bem import mesh_from_arrays
    from stl2bem.shapes import box
    return mesh_from_arrays(*box(0.3, 0.2, 0.15, n))


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("k", [0., 2 * np.pi * 20000 / 343.])
def test_point_source_distance_and_phase(dtype, k):
    """Check the near-source amplitude and the far-source phase in the same block."""
    import cupy as cp
    from stl2bem.kernels import point_sources

    rng = np.random.default_rng(73)
    x = rng.normal(size=(33, 3)) * .1
    n = rng.normal(size=x.shape)
    n /= np.linalg.norm(n, axis=1)[:, None]
    s = rng.normal(size=(19, 3))
    s[0] = x[0] + [0., 1e-9, 0.]
    s[1] *= 1e10
    points = cp.asarray(x)[::-1]
    sources = cp.asarray(s)[::2]
    for normal in (None, n):
        normals = cp.asarray(normal)[::-1] if normal is not None else None
        for src, host in [(sources, s[::2]), (cp.asarray(s[1:2]), s[1:2])]:
            expected = point_sources(k, host, x, dtype, np, bm_normals=normal)[::-1]
            result = point_sources(k, src, points, dtype, cp, bm_normals=normals)
            assert result.dtype == dtype
            tol = 5e-6 if dtype == np.complex64 else 1e-12
            np.testing.assert_allclose(result.get(), expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("real, cdt", [(np.float32, np.complex64), (np.float64, np.complex64),
                                       (np.float64, np.complex128)])
@pytest.mark.parametrize("order", [1, 3, 7])
def test_impedance_gpu_products(real, cdt, order):
    """Check the assembly, self terms, ILU entries and both products against CPU quadrature."""
    import cupy as cp
    from stl2bem import mesh_from_arrays
    from stl2bem.iterative import IterativeSystem
    from stl2bem.kernels import Elements, add_single_layer, double_layer, single_layer_pairs
    from stl2bem.shapes import icosphere
    m = mesh_from_arrays(*icosphere(.1, 2))
    n = len(m.tris)
    k = 20.
    d = 1j * k * np.choose(np.arange(n) % 3, [0, .6 + .2j, .2 - .4j])
    pts = np.array([[0., 0., 0.], [.02, 0., 0.]])
    targets = np.vstack((m.centroids, pts))
    args = m.verts, m.tris, m.centroids, m.normals, m.areas, order
    cpu = Elements(Backend("numpy"), *args, np.float64)
    gpu = Elements(Backend("cupy"), *args, real)
    tol = 3e-6 if cdt == np.complex64 else 1e-12
    ref = double_layer(k, targets, cpu, np.complex128)
    np.fill_diagonal(ref, .5)
    add_single_layer(ref, k, targets, cpu, d, 16)
    a = cp.empty(ref.shape, cdt, order="F")
    for part in (slice(0, n), slice(n, None)):
        double_layer(k, targets[part], gpu, cdt, out=a[part], exclude_self=part.start == 0)
        add_single_layer(a[part], k, targets[part], gpu, d, 16)
    a[cp.arange(n), cp.arange(n)] += .5
    np.testing.assert_allclose(cp.asnumpy(a), ref, rtol=tol, atol=tol)
    j = np.arange(n)
    for i in (j, np.roll(j, 1)):
        got = single_layer_pairs(k, gpu.centroids, gpu, i, j)
        expected = single_layer_pairs(k, cpu.centroids, cpu, i, j)
        np.testing.assert_allclose(got, expected, rtol=tol, atol=tol)
    system = IterativeSystem(k, gpu, pts, cdt, coefficient=d)
    rng = np.random.default_rng(42)
    for cols in ((8, 9, 16, 17, 21) if order == 1 else (3,)):
        x = rng.normal(size=(n, 2 * cols)).view(complex)
        y = rng.normal(size=(len(targets), 2 * cols)).view(complex)
        ax = cp.asnumpy(system.A(x))
        ahy = cp.asnumpy(system.AH(y))
        np.testing.assert_allclose(ax, ref @ x, rtol=tol, atol=tol)
        np.testing.assert_allclose(ahy, ref.conj().T @ y, rtol=tol, atol=tol)
        assert abs(np.vdot(ax, y) - np.vdot(x, ahy)) < tol * np.linalg.norm(ax) * np.linalg.norm(y)
        assert system.chief_residual(x, ref @ x) < 10 * tol


@pytest.mark.parametrize("real, cdt", [(np.float32, np.complex64), (np.float64, np.complex64),
                                       (np.float64, np.complex128)])
@pytest.mark.parametrize("k", [0., 2.5, 88.])
def test_gpu_hypersingular(real, cdt, k):
    import cupy as cp
    from stl2bem.kernels import Elements, _assemble_hypersingular, hypersingular

    m = _box(3)
    n = len(m.tris)
    gpu = Elements(Backend("cupy"), m.verts, m.tris, m.centroids, m.normals, m.areas,
                   real_dtype=real)
    # An explicit tile size uses the array implementation.
    ref = cp.asnumpy(hypersingular(k, gpu, cdt, tile=13))
    tol = 2e-5 if cdt == np.complex64 else 1e-12
    np.testing.assert_allclose(cp.asnumpy(hypersingular(k, gpu, cdt)), ref, atol=tol, rtol=tol)
    a = cp.full((n + 3, n), 2j, dtype=cdt, order="F")
    alpha = -.25j
    _assemble_hypersingular(a[:n], k, gpu, alpha)
    np.testing.assert_allclose(cp.asnumpy(a[:n]), 2j + alpha * ref, atol=tol, rtol=tol)
    np.testing.assert_array_equal(cp.asnumpy(a[n:]), 2j)
    factors = cp.linspace(.1, .5, 2 * n, dtype=real)[::2] * 1j
    a[:n].fill(0)
    _assemble_hypersingular(a[:n], k, gpu, factors)
    np.testing.assert_allclose(cp.asnumpy(a[:n]), cp.asnumpy(factors)[:, None] * ref,
                               atol=tol, rtol=tol)
    with pytest.raises(ValueError):
        _assemble_hypersingular(a[:n], k, gpu, factors[:-1])


@pytest.mark.parametrize("precision", ["single", "double"])
@pytest.mark.parametrize("quad", [1, 3, 7])
def test_near_burton_miller(tmp_path, precision, quad):
    import h5py
    from stl2bem import direction_grid, load_table, solve_table

    m = _box(3)
    d = direction_grid([0, 33, 77, 128], [-18., 0.])
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [0., 415., 931.], d)
    options = dict(formulation="burton-miller", integration="near", dyn_quad=quad,
                   receivers=.24 * np.eye(3), verbose=False)
    cpu, gpu = tmp_path / "cpu.h5", tmp_path / "gpu.h5"
    solve_table(*args, cpu, backend="numpy", precision="double", adjoint=False, **options)
    solve_table(*args, gpu, backend="cupy", precision=precision, adjoint=True, **options)
    with h5py.File(gpu) as f:
        assert f["near_setup_seconds"][1] > 0
        assert f["near_setup_seconds"][2] == 0
    tol = 1e-4 if precision == "single" else 1e-7
    np.testing.assert_allclose(load_table(gpu).p, load_table(cpu).p, atol=tol, rtol=tol)


@pytest.mark.parametrize("precision", ["single", "double"])
@pytest.mark.parametrize("point", [False, True])
def test_impedance_gpu_tables(tmp_path, precision, point):
    import h5py
    from stl2bem import mesh_from_arrays, solve_table, surface_receivers
    from stl2bem.shapes import icosphere
    m = mesh_from_arrays(*icosphere(.1, 1))
    rec, weights, _ = surface_receivers(m.verts[:3], m, verbose=False)
    doa = np.vstack((np.eye(3), -np.eye(3)))
    opts = dict(receivers=rec, receiver_elements=weights, use_chief=not point,
                chief_points=np.vstack((np.zeros(3), .03 * np.eye(3))))
    if point:
        opts.update(sources=.5 * doa, normalized_admittance=.6 + .2j)
    else:
        opts.update(rho=1.2, impedance=[500., 450 - 80j, 620 + 110j],
                    material_ids=(m.centroids[:, 2] > 0).astype(int))
    path = tmp_path / "impedance.h5"

    def run(backend, prec, solver, adjoint):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [0., 1000., 1715.],
                    None if point else doa, path, precision=prec, backend=backend, solver=solver,
                    adjoint=adjoint, tol=1e-5 if prec == "single" else 1e-10, verbose=False,
                    **opts)
        with h5py.File(path) as f:
            assert f.attrs["backend"] == backend
            if solver == "iterative":
                assert f["solver_converged"][:][f["solver_iterations"][:] >= 0].all()
            return f["p"][:]

    ref = run("numpy", "double", "direct", False)
    tol = 1e-4 if precision == "single" else 1e-6
    for solver in ("direct", "iterative"):
        for adjoint in (False, True):
            got = run("cupy", precision, solver, adjoint)
            np.testing.assert_allclose(got, ref, atol=tol, rtol=tol)


@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("integration", ["analytic", "near"])
def test_gmres_impedance_correction(tmp_path, adjoint, integration):
    import h5py
    from stl2bem import load_table, solve_table, surface_receivers

    m = _box(3)
    rec, weights, _ = surface_receivers(m.verts[[0, 9, 22]], m, verbose=False)
    panels = [3, 41]
    src = m.centroids[panels] + .025 * m.normals[panels]
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [2100.], None)
    opts = dict(receivers=rec, receiver_elements=weights, sources=src, use_chief=False,
                impedance=[[510. - 100j], [750. + 250j]], rho=1.2,
                material_ids=np.arange(len(m.tris)) % 3, integration=integration, verbose=False)
    ref, out = tmp_path / "direct.h5", tmp_path / "iterative.h5"
    solve_table(*args, ref, backend="numpy", precision="double", adjoint=False, **opts)
    solve_table(*args, out, backend="cupy", precision="single", solver="iterative",
                adjoint=adjoint, **opts)
    with h5py.File(out) as f:
        assert f.attrs["backend"] == "cupy"
        assert f["solver_refined_columns"][0] == (len(rec) if adjoint else len(src))
        assert f["solver_correction_residual"][0] <= f.attrs["gmres_correction_tol"]
    np.testing.assert_allclose(load_table(out).p, load_table(ref).p, atol=1.e-5, rtol=1.e-3)


@pytest.mark.parametrize("real,dtype", [(np.float32, np.complex64), (np.float64, np.complex128),
                                         (np.float64, np.complex64), (np.float32, np.complex128)])
def test_ordered_near_products(real, dtype):
    import cupy as cp
    from stl2bem.kernels import Elements, _NearCorrection

    m = _box(3)
    el = Elements(Backend("cupy"), m.verts, m.tris, m.centroids, m.normals, m.areas,
                  real_dtype=real)
    targets = np.vstack([m.centroids[::3] * 1.02, [[9., 8., 7.]]])
    correction = _NearCorrection(targets, el, 0)
    rng = np.random.default_rng(83)
    for adjoint in (False, True):
        a = correction.host.T if adjoint else correction.host
        a = a.astype(dtype).tocsr()
        for width in (1, 3, 8, 17, 32, 33, 65):
            shape = (a.shape[1], width)
            values = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)
            ref = a @ values
            x = cp.asarray(values)
            # Each view represents the same input with a different storage order.
            y = cp.asfortranarray(x)
            z = cp.ascontiguousarray(x[::-1, ::-1])[::-1, ::-1]
            first = correction.apply(x, adjoint)
            for view in (x, y, z):
                cp.testing.assert_array_equal(correction.apply(view, adjoint), first)
            scale = np.max(abs(ref))
            assert np.max(abs(cp.asnumpy(first) - ref)) <= 16 * np.finfo(dtype).eps * scale
    with pytest.raises(ValueError, match="dimensions"):
        correction.apply(x[:-1], True)
    with pytest.raises(ValueError, match="complex"):
        correction.apply(x.real, True)


def test_gpu_impedance_thin_box(tmp_path):
    """With a thin wall the probe can switch the solver back to CHIEF least squares."""
    import h5py
    from stl2bem import mesh_from_arrays, solve_table, surface_receivers
    from stl2bem.shapes import box
    m = mesh_from_arrays(*box(.2, .1, .003, (8, 4, 1)))
    rec, weights, _ = surface_receivers(m.verts[[1, 13, 20]], m, verbose=False)
    path = tmp_path / "thin.h5"

    def run(gpu):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500., 2000.],
                    np.vstack((np.eye(3), -np.eye(3))), path, receivers=rec,
                    receiver_elements=weights, backend="cupy" if gpu else "numpy",
                    chief_points=[[0., 0., 0.], [.021, .012, 0.], [-.017, .017, 0.]],
                    solver="iterative" if gpu else "direct", adjoint=False, tol=1e-6,
                    precision="single" if gpu else "double", rho=1.2, verbose=False,
                    impedance=1.2 * 343 / (.6 + .2j),
                    material_ids=(m.centroids[:, 2] > 0).astype(int))
        with h5py.File(path) as f:
            if gpu:
                assert f["solver_converged"][:].all()
                assert (f["solver_krylov"][:] == b"lsqr").all()
            return f["p"][:]

    ref, got = run(False), run(True)
    assert np.all(np.linalg.norm(got - ref, axis=(0, 1)) < 1e-4 * np.linalg.norm(ref, axis=(0, 1)))


@pytest.mark.parametrize("real, integration, dyn_quad", [(np.float32, "analytic", 3),
                                                         (np.float64, "analytic", 7),
                                                         (np.float32, "centroid", 1)])
def test_fused_double_layer_matches_array_path(real, integration, dyn_quad):
    import cupy as cp
    from stl2bem.kernels import Elements, double_layer
    m = _box()
    bk = Backend("cupy")
    el = Elements(bk, m.verts, m.tris, m.centroids, m.normals, m.areas, dyn_quad=dyn_quad,
                  real_dtype=real)
    cdt = np.complex64 if real == np.float32 else np.complex128
    k = 2 * np.pi * 2000 / 343
    ref = double_layer(k, m.centroids, el, cdt, integration, exclude_self=True, fused=False)
    # rows written in place, with offset
    A = cp.empty((len(m.tris) + 5, len(m.tris)), cdt, order="F")
    double_layer(k, m.centroids, el, cdt, integration, exclude_self=True, out=A[:len(m.tris)])
    pts = np.array([[0.0, 0.0, 0.0], [0.05, 0.02, 0.01], [-0.1, 0.05, 0.0], [0.0, -0.05, 0.03],
                    [0.1, 0.0, -0.04]])
    double_layer(k, pts, el, cdt, integration, out=A[len(m.tris):])
    tol = 1e-6 if real == np.float32 else 1e-13
    scale = float(cp.abs(ref).max())
    assert float(cp.abs(A[:len(m.tris)] - ref).max()) < tol * scale
    assert float(cp.abs(A[len(m.tris):] - double_layer(k, pts, el, cdt, integration,
                                                       fused=False)).max()) < tol * scale


def test_slender_box_gpu():
    import cupy as cp
    from stl2bem import mesh_from_arrays
    from stl2bem.iterative import double_layer_apply
    from stl2bem.kernels import Elements, double_layer
    from stl2bem.shapes import box

    mesh = mesh_from_arrays(*box(.3, 1e-6, .76e-6, 2))
    el = Elements(Backend("cupy"), mesh.verts, mesh.tris, mesh.centroids,
                  mesh.normals, mesh.areas, dyn_quad=3, real_dtype=np.float64)
    x = cp.arange(3 * el.n).reshape(el.n, 3).astype(cp.complex128) / el.n
    x += .2j
    for k in (0., 22.):
        a = double_layer(k, mesh.centroids, el, np.complex128,
                         exclude_self=True, fused=False)
        b = double_layer(k, mesh.centroids, el, np.complex128, exclude_self=True)
        cp.testing.assert_allclose(b, a, rtol=0., atol=1e-12)
        if not k:
            cp.testing.assert_allclose(b.sum(axis=1), .5, rtol=0., atol=1e-12)
        for adjoint, ref in ((False, a @ x), (True, a.conj().T @ x)):
            y = double_layer_apply(k, mesh.centroids, el, x, np.complex128,
                                   n_self=el.n, adjoint=adjoint)
            cp.testing.assert_allclose(y, ref, rtol=0., atol=1e-12)


def test_in_place_qr_applies_q_in_blocks():
    import cupy as cp
    from stl2bem import backend as B
    rng = np.random.default_rng(0)
    m, n = 700, 600  # three blocks of reflectors
    a0 = (rng.standard_normal((m, n)) + 1j * rng.standard_normal((m, n))).astype(np.complex128)
    q, r = np.linalg.qr(a0)
    a = cp.asarray(a0, order="F")
    tau = B._geqrf(a)
    assert np.allclose(np.abs(np.diag(cp.asnumpy(a)[:n])), np.abs(np.diag(r)))
    c0 = rng.standard_normal((m, 3)) + 1j * rng.standard_normal((m, 3))
    c = cp.asarray(c0, order="F")
    B._apply_q(a, tau, c, adjoint=True)  # Q^H c, then Q back
    qhc = cp.asnumpy(c)
    assert (np.allclose(np.abs(qhc[:n]), np.abs(q.conj().T @ c0))
            and np.allclose(np.linalg.norm(qhc), np.linalg.norm(c0)))
    B._apply_q(a, tau, c, adjoint=False)
    assert np.allclose(cp.asnumpy(c), c0)
    bk = Backend("cupy")  # least squares against NumPy
    a = cp.asarray(a0, order="F")
    fac = bk.lstsq_factor(a)
    b0 = rng.standard_normal((m, 4)) + 1j * rng.standard_normal((m, 4))
    x = cp.asnumpy(bk.lstsq_solve(fac, cp.asarray(b0)))
    assert np.allclose(x, np.linalg.lstsq(a0, b0, rcond=None)[0])
    t0 = rng.standard_normal((2, n)) + 1j * rng.standard_normal((2, n))
    w = cp.asnumpy(bk.lstsq_adjoint(fac, cp.asarray(t0)))
    assert np.allclose(w @ b0, t0 @ x)


@pytest.mark.parametrize("formulation", ["chief", "burton-miller"])
def test_gpu_tables_match_cpu(tmp_path, formulation):
    from stl2bem import chief_points, solve_table, spherical_doa_grid, surface_receivers
    from stl2bem.analysis import load_table
    m = _box()
    pts = np.vstack([m.verts[[0, 7, 30, 55]], m.centroids[[4, 16]]])
    rec, w, _ = surface_receivers(pts, m, verbose=False)
    doa = spherical_doa_grid(12, 5)[0]
    kw = dict(receivers=rec, receiver_elements=w, precision="double", verbose=False,
              formulation=formulation,
              chief_points=chief_points(m, n=8, seed=0, use_gpu=False, verbose=False))
    p = {}
    for be, adj in (("numpy", False), ("cupy", True), ("cupy", False)):
        fn = tmp_path / f"{be}{adj}.h5"
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0, 1500.0], doa, str(fn),
                    backend=be, adjoint=adj, **kw)
        p[be, adj] = load_table(fn).p
    ref = p["numpy", False]
    for key in (("cupy", True), ("cupy", False)):
        assert np.abs(p[key] - ref).max() < 1e-6 * np.abs(ref).max()


def test_gpu_single_precision_against_cpu_double(tmp_path):
    """The default GPU path (single precision, analytic one-point rule, solves per microphone and
    per direction) against a double-precision CPU table.
    """
    from stl2bem import chief_points, solve_table, spherical_doa_grid, surface_receivers
    from stl2bem.analysis import load_table
    m = _box()
    pts = np.vstack([m.verts[[0, 7, 30, 55]], m.centroids[[4, 16]]])
    rec, w, _ = surface_receivers(pts, m, verbose=False)
    doa = spherical_doa_grid(24, 7)[0]
    kw = dict(receivers=rec, receiver_elements=w, verbose=False,
              doa_chunk=50,  # several direction blocks
              chief_points=chief_points(m, n=8, seed=0, use_gpu=False, verbose=False))
    ref_fn = tmp_path / "ref.h5"
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0, 1500.0], doa, str(ref_fn),
                backend="numpy", precision="double", adjoint=False, **kw)
    ref = load_table(ref_fn).p
    for adj in (True, False):
        fn = tmp_path / f"gpu{adj}.h5"
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0, 1500.0], doa, str(fn),
                    backend="cupy", adjoint=adj, **kw)
        assert np.abs(load_table(fn).p - ref).max() < 1e-4 * np.abs(ref).max()


def test_in_place_qr_solves_a_vector():
    import cupy as cp
    rng = np.random.default_rng(1)
    a0 = (rng.standard_normal((40, 30)) + 1j * rng.standard_normal((40, 30))).astype(np.complex128)
    b0 = rng.standard_normal(40) + 1j * rng.standard_normal(40)
    bk = Backend("cupy")
    x = cp.asnumpy(bk.lstsq_solve(bk.lstsq_factor(cp.asarray(a0, order="F")), cp.asarray(b0)))
    assert x.shape == (30,) and np.allclose(x, np.linalg.lstsq(a0, b0, rcond=None)[0])


@pytest.mark.parametrize("real, integration, dyn_quad", [(np.float32, "analytic", 1),
                                                         (np.float32, "analytic", 7),
                                                         (np.float64, "analytic", 3),
                                                         (np.float32, "near", 1),
                                                         (np.float64, "near", 3),
                                                         (np.float32, "centroid", 1)])
def test_fused_products_match_the_assembled_matrix(real, integration, dyn_quad):
    """Compare forward, adjoint and receiver products with assembled matrices."""
    import cupy as cp
    from stl2bem import chief_points
    from stl2bem.iterative import double_layer_apply
    from stl2bem.kernels import Elements, double_layer
    m = _box()
    N = len(m.tris)
    pts = chief_points(m, n=6, seed=0, use_gpu=False, verbose=False)
    bk = Backend("cupy")
    el = Elements(bk, m.verts, m.tris, m.centroids, m.normals, m.areas, dyn_quad=dyn_quad,
                  real_dtype=real)
    cdt = np.complex64 if real == np.float32 else np.complex128
    k = 2 * np.pi * 2500 / 343
    A = cp.empty((N + len(pts), N), cdt, order="F")
    double_layer(k, m.centroids, el, cdt, integration, exclude_self=True, out=A[:N])
    A[cp.arange(N), cp.arange(N)] += 0.5
    double_layer(k, pts, el, cdt, integration, out=A[N:])
    A = A.astype(cp.complex128)
    rec = m.centroids[[0, 5, 9]] + 0.01 * m.normals[[0, 5, 9]]
    Mr = double_layer(k, rec, el, cdt, integration).astype(cp.complex128)
    tg = np.vstack([m.centroids, pts])
    rng = np.random.default_rng(0)
    tol = 2e-6 if real == np.float32 else 1e-13
    for cols in (1, 7, 8, 9, 10, 15, 16, 17, 18, 21, 26, 32, 33, 34, 35, 43, 65):
        X = cp.asarray(rng.standard_normal((N, cols))
                       + 1j * rng.standard_normal((N, cols)), dtype=cdt)
        Y = cp.asarray(rng.standard_normal((len(tg), cols))
                       + 1j * rng.standard_normal((len(tg), cols)), dtype=cdt)
        for got, ref in ((double_layer_apply(k, tg, el, X, cdt, integration, n_self=N, diag=0.5),
                          A @ X),
                         (double_layer_apply(k, tg, el, Y, cdt, integration, n_self=N, diag=0.5,
                                             adjoint=True),
                          A.conj().T @ Y),
                         (double_layer_apply(k, rec, el, X, cdt, integration), Mr @ X)):
            assert float(cp.abs(got - ref).max()) < tol * float(cp.abs(ref).max()), cols


@pytest.mark.parametrize("integration,quad", [("analytic", 3), ("near", 1)])
def test_lsqr_row_products(integration, quad):
    import cupy as cp
    from stl2bem import mesh_from_arrays
    from stl2bem.iterative import IterativeSystem
    from stl2bem.kernels import Elements
    from stl2bem.shapes import icosphere

    mesh = mesh_from_arrays(*icosphere(.1, 3))
    el = Elements(Backend("cupy"), mesh.verts, mesh.tris, mesh.centroids,
                  mesh.normals, mesh.areas, dyn_quad=quad, real_dtype=np.float64)
    system = IterativeSystem(22., el, .02 * np.eye(3), np.complex128, integration,
                             chief_weight=.37, budget_mb=32.)
    n, m = system.N, system.M
    step = system._lsqr_pair(18)
    assert step is not None
    rng = np.random.default_rng(73)
    x = cp.asarray(rng.normal(size=(n, 72)).view(complex)[:, ::2], order="F")
    prev = cp.asarray(rng.normal(size=(m, 72)).view(complex))[:, 1::2]
    for count, first in [(18, True), (18, False), (7, False), (1, False)]:
        a = rng.uniform(.1, .7, size=count)
        y = system.A(x[:, :count])
        if first:
            u, norms, h = step(x[:, :count], None, None)
        else:
            y -= prev[:, :count] * cp.asarray(a)
            u, norms, h = step(x[:, :count], prev[:, :count], a)
        reference = cp.linalg.norm(y, axis=0)
        y /= reference
        np.testing.assert_allclose(norms, cp.asnumpy(reference), rtol=2e-13)
        for got, ref in ((u, y), (h, system.AH(y))):
            assert cp.linalg.norm(got - ref) < 2e-13 * cp.linalg.norm(ref)
    with pytest.raises(ValueError, match="dimensions"):
        step(x[:-1], None, None)
    with pytest.raises(ValueError, match="recurrence"):
        step(x, prev, np.ones(2))
    system.budget_mb = 1.
    assert system._lsqr_pair(18) is None


def test_lsqr_receiver_history(tmp_path):
    import h5py
    import stl2bem as bem
    from stl2bem.shapes import icosphere

    m = bem.mesh_from_arrays(*icosphere(.1, 3))
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, np.arange(900., 950., 10.),
            bem.direction_grid([17., 53., 152.], [-30., 40.]))
    opts = dict(panel_indices=[0, 13, 71, 249], backend="cupy", precision="double",
                chief_points=.01 * np.eye(3), save_adjoint=True, integration="near",
                dyn_quad=3, budget_mb=64., verbose=False)
    path, ref = tmp_path / "history.h5", tmp_path / "direct.h5"
    bem.solve_table(*args, ref, **opts)
    bem.solve_table(*args, path, solver="iterative", reuse_adjoint=True, krylov="lsqr", **opts)
    with h5py.File(path) as a, h5py.File(ref) as b:
        expected = b["adjoint/rows"][:]
        diff = np.linalg.norm(a["adjoint/rows"][:] - expected, axis=-1)
        assert np.max(diff / np.linalg.norm(expected, axis=-1)) < 1.e-6
        np.testing.assert_array_equal(a["solver_history_size"][:], [0, 1, 2, 3, 3])
        np.testing.assert_array_equal(a["solver_reused_receivers"][:], [0, 4, 4, 4, 4])
    np.testing.assert_allclose(bem.load_table(path).p, bem.load_table(ref).p,
                               rtol=1.e-3, atol=1.e-5)


@pytest.mark.parametrize("precision", ["single", "double"])
def test_exterior_field_blocks(tmp_path, precision):
    import stl2bem as bem
    from stl2bem.shapes import icosphere

    m = bem.mesh_from_arrays(*icosphere(.1, 1))
    az = np.arange(0., 360., 10.)
    rng = np.random.default_rng(839)
    rec = rng.uniform(1., 2., size=(267, 3))
    rec[::7] = m.centroids[:len(rec[::7])] + .005 * m.normals[:len(rec[::7])]
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [650., 720.],
            bem.direction_grid(az, [0.]))
    opts = dict(receivers=rec, adjoint=False, use_chief=False, integration="near",
                dyn_quad=3, verbose=False)
    path, ref = tmp_path / "field.h5", tmp_path / "direct.h5"
    bem.solve_table(*args, ref, backend="numpy", precision="double", **opts)
    bem.solve_table(*args, path, backend="cupy", precision=precision, solver="iterative",
                    doa_chunk=17, budget_mb=4., **opts)
    np.testing.assert_allclose(bem.load_table(path).p, bem.load_table(ref).p,
                               rtol=1.e-3, atol=1.e-5)


def test_iterative_matches_direct_on_the_gpu(tmp_path):
    """solver="iterative" on the GPU: a gallery body with sharp edges (star, 3,800 elements) in
    single precision, tol 1e-5, against the direct solver (agreement 1e-4), per receiver and per
    direction; a sphere in double precision, tol 1e-10 (agreement 1e-6); and the CPU iterative
    table.
    """
    import h5py
    from pathlib import Path
    from stl2bem import (auto_panel_targets, build_mesh, chief_points, mesh_from_arrays,
                         solve_table, spherical_doa_grid, surface_receivers)
    from stl2bem.analysis import load_table
    from stl2bem.shapes import icosphere
    stl = Path(__file__).resolve().parents[1] / "examples" / "gallery" / "models" / "star.stl"
    if not stl.exists():
        pytest.skip("examples/gallery/models/star.stl not found")
    star = build_mesh(stl, units="mm", verbose=False)
    sphere = mesh_from_arrays(*icosphere(0.1, 3))
    doa = spherical_doa_grid(12, 5)[0]
    for m, freqs, precision, tol, agree, adjs in ((star, [800.0, 9000.0], "single", 1e-5, 1e-4,
                                                   (True, False)),
                                                  (sphere, [1200.0], "double", 1e-10, 1e-6,
                                                   (True,))):
        rec, w, _ = surface_receivers(auto_panel_targets(m, n=8), m, verbose=False)
        kw = dict(receivers=rec, receiver_elements=w, precision=precision, verbose=False,
                  chief_points=chief_points(m, n=20, seed=0, use_gpu=True, verbose=False))
        ref_fn = tmp_path / "direct.h5"
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, freqs, doa, str(ref_fn),
                    backend="cupy", **kw)
        ref = load_table(ref_fn).p
        for adj in adjs:
            fn = tmp_path / f"iter{adj}.h5"
            solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, freqs, doa, str(fn),
                        backend="cupy", solver="iterative", tol=tol, adjoint=adj, **kw)
            assert (np.abs(load_table(fn).p - ref).max()
                    < agree * np.abs(ref).max()), (precision, adj)
            with h5py.File(fn) as f:
                assert f["solver_converged"][:].all()
        if precision == "double":
            cpu = tmp_path / "cpu.h5"
            solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, freqs, doa, str(cpu),
                        backend="numpy", solver="iterative", tol=tol, **kw)
            assert np.abs(load_table(cpu).p - ref).max() < agree * np.abs(ref).max()


@pytest.mark.parametrize("n, columns, steps", [(5, 1, 2), (257, 17, 9), (8193, 3, 21)])
def test_gmres_orthogonalization(n, columns, steps):
    import cupy as cp
    from stl2bem.iterative import _orthogonalize

    rng = np.random.default_rng(87)
    values = rng.standard_normal((2, columns, steps + 4, n))
    vectors = (values[0] + 1j * values[1]) / np.sqrt(2*n)
    start = rng.standard_normal((n, columns)) + 1j * rng.standard_normal((n, columns))
    start[:, 0] *= 1.e-6
    basis = vectors[:, :steps]
    w = start.copy()
    h = np.zeros((steps, columns), dtype=complex)
    for _ in range(2):
        dot = np.einsum("cin,nc->ic", basis.conj(), w)
        h += dot
        w -= np.einsum("cin,ic->nc", basis, dot)
    output, coeff = _orthogonalize(cp.asarray(vectors)[:, :steps], cp.asarray(start), cp)
    np.testing.assert_allclose(coeff, h, rtol=5e-12, atol=5e-13)
    np.testing.assert_allclose(cp.asnumpy(output), w, rtol=5e-12, atol=5e-13)


def test_gmres_on_the_gpu_matches_the_direct_cbie(tmp_path):
    """krylov="gmres" solves the square CBIE (the CHIEF points only feed the probe): on the gallery
    star it returns the table of the direct solver with the CBIE alone, per receiver and per
    direction, and records the probe residual.
    """
    import h5py
    from pathlib import Path
    from stl2bem import (auto_panel_targets, build_mesh, chief_points, solve_table,
                         spherical_doa_grid)
    from stl2bem import surface_receivers
    from stl2bem.analysis import load_table
    stl = Path(__file__).resolve().parents[1] / "examples" / "gallery" / "models" / "star.stl"
    if not stl.exists():
        pytest.skip("examples/gallery/models/star.stl not found")
    m = build_mesh(stl, units="mm", verbose=False)
    rec, w, _ = surface_receivers(auto_panel_targets(m, n=8), m, verbose=False)
    doa = spherical_doa_grid(12, 5)[0]
    kw = dict(receivers=rec, receiver_elements=w, verbose=False, backend="cupy")
    ref_fn = tmp_path / "cbie.h5"
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [800.0, 6000.0], doa, str(ref_fn),
                use_chief=False, **kw)
    ref = load_table(ref_fn).p
    pts = chief_points(m, n=20, seed=0, use_gpu=False, verbose=False)
    for adj in (True, False):
        fn = tmp_path / f"gmres{adj}.h5"
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [800.0, 6000.0], doa, str(fn),
                    chief_points=pts, solver="iterative", krylov="gmres", adjoint=adj, **kw)
        assert np.abs(load_table(fn).p - ref).max() < 1e-4 * np.abs(ref).max()
        with h5py.File(fn) as f:
            assert ((f["solver_krylov"][:] == b"gmres").all()
                    and (f["solver_chief_residual"][:] < 1e-2).all())


def test_mixed_precision_adjoint():
    import cupy as cp
    rng = np.random.default_rng(78)
    a = rng.standard_normal((90, 90, 2)).view(complex)[:, :, 0] + 12 * np.eye(90)
    t = rng.standard_normal((3, 90, 2)).view(complex)[:, :, 0]
    t[0] *= 1e-6
    w, steps, ratio = Backend("cupy")._refine_adjoint(cp.asarray(a, order="F"), cp.asarray(t))
    assert 0 < steps <= 6 and ratio <= 1e-11
    residual = np.linalg.norm(cp.asnumpy(w) @ a - t, axis=1) / np.linalg.norm(t, axis=1)
    assert residual.max() <= 1.01e-11


@pytest.mark.parametrize("extra", [1, 17, 128])
def test_qr_refinement_minimum_norm(extra):
    import cupy as cp

    rng = np.random.default_rng(32)
    a = rng.normal(size=(64 + extra, 64, 2)).view(complex)[:, :, 0]
    t = rng.normal(size=(4, 64, 2)).view(complex)[:, :, 0]
    t[0] = 0
    t[1] *= 1e-6
    original = cp.asarray(a, order="F")
    w, steps, ratio = Backend("cupy")._refine_adjoint(original, cp.asarray(t))
    assert w is not None and 0 < steps <= 6 and ratio <= 1e-11
    np.testing.assert_array_equal(cp.asnumpy(original), a)
    target = np.linalg.lstsq(a.T, t.T, rcond=None)[0].T
    actual = cp.asnumpy(w)
    np.testing.assert_array_equal(actual[0], np.zeros(len(a)))
    error = np.linalg.norm(actual[1:] - target[1:], axis=1)
    assert np.all(error < 1e-9 * np.linalg.norm(target[1:], axis=1))


@pytest.mark.parametrize("method", [b"qr", b"qr_retry", b"double"])
def test_gpu_thin_gap_refinement(tmp_path, monkeypatch, method):
    import h5py
    import stl2bem as bem
    from stl2bem import bem_core, cuda_kernels
    from stl2bem.shapes import box

    v, t = box(.2, .1, .03, (18, 9, 3))
    pts = np.array([[0., 0., -.01525], [0., 0., .01525]])
    m = bem.mesh_from_arrays(np.vstack([v + c for c in pts]), np.vstack([t, t + len(v)]))
    az, el = np.arange(-180, 180, 30), [0., 27.]
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas,
            [0., 897.5, 1900., 2700.], bem.direction_grid(az, el))
    opts = dict(backend="cupy", receivers=[[.04, 0., .04], [-.011, -.015, .1], [.16, .02, .1]],
                chief_band=True, chief_points=pts, verbose=False)
    ref = tmp_path / "reference.h5"
    path = tmp_path / "gap.h5"
    bem.solve_table(*args, ref, adjoint=False, precision="double", **opts)
    if method == b"qr_retry":
        products = cuda_kernels.lsqr_products

        def inaccurate(*args):
            y, h = products(*args)
            return y, 3 * h

        monkeypatch.setattr(cuda_kernels, "lsqr_products", inaccurate)
    calls = []
    if method == b"double":
        opts["budget_mb"] = 1.
        layer = bem_core.double_layer

        def count_receivers(k, targets, *args, **kwargs):
            if len(targets) == len(opts["receivers"]):
                calls.append(k)
            return layer(k, targets, *args, **kwargs)

        monkeypatch.setattr(bem_core, "double_layer", count_receivers)
    opts.update(adjoint=True, precision="single", save_adjoint=True)
    bem.solve_table(*args, path, **opts)
    if method == b"double":
        assert len(calls) == len(set(calls)) == 3
    expected = bem.load_table(ref).p
    np.testing.assert_allclose(bem.load_table(path).p, expected, rtol=1e-5, atol=1e-6)
    again = bem.evaluate_directions(path, az, el)
    np.testing.assert_allclose(again.p, expected, rtol=1e-5, atol=1e-6)
    with h5py.File(path) as f:
        assert 0 < f["chief_weight"][2] < 1
        assert list(f["direct_method"]) == [b"dc", b"double", method, method]
        times = f["frequency_seconds"][:]
    bem.solve_table(*args, path, resume=True, **opts)
    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["frequency_seconds"][:], times)


@pytest.mark.parametrize("retry", [True, False])
def test_mixed_gpu_chief_transition(tmp_path, monkeypatch, retry):
    import h5py
    from stl2bem import load_table, mesh_from_arrays, solve_table
    from stl2bem.shapes import icosphere

    mesh = mesh_from_arrays(*icosphere(.1, 2))
    args = (mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
            [0, 500, 900, 1715], np.eye(3))
    options = dict(backend="cupy", panel_indices=[0, 20], adjoint=True, verbose=False,
                   chief_band=True, chief_points=[[0., 0., 0.], [.02, 0., .01]])
    ref = tmp_path / "double.h5"
    path = tmp_path / "mixed.h5"
    solve_table(*args, ref, precision="double", **options)
    if retry:
        trial = Backend._refine_adjoint

        def fail_qr(self, a, t):
            if a.shape[0] > a.shape[1]:
                return None, 1, np.inf
            return trial(self, a, t)

        monkeypatch.setattr(Backend, "_refine_adjoint", fail_qr)
    solve_table(*args, path, precision="mixed", **options)
    method = b"qr_retry" if retry else b"qr"
    with h5py.File(path) as f:
        assert list(f["direct_method"]) == [b"dc", b"refined", method, method]
        assert 0 < f["chief_weight"][2] < 1 and f["chief_weight"][3] == 1
        times = f["frequency_seconds"][:]
    np.testing.assert_allclose(load_table(path).p, load_table(ref).p, rtol=1e-6, atol=1e-7)
    solve_table(*args, path, precision="mixed", resume=True, **options)
    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["frequency_seconds"][:], times)


@pytest.mark.parametrize("adjoint", [False, True])
def test_mixed_gmres_residual(tmp_path, adjoint):
    import h5py
    from stl2bem import load_table, solve_table

    m = _box(5)
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [550, 725], np.eye(3))
    options = dict(backend="cupy", solver="iterative", adjoint=adjoint, tol=1e-9,
                   integration="near", dyn_quad=3, panel_indices=[4, 19], use_chief=False,
                   verbose=False)
    path, ref = tmp_path / "mixed.h5", tmp_path / "double.h5"
    solve_table(*args, ref, precision="double", **options)
    solve_table(*args, path, precision="mixed", **options)
    with h5py.File(path) as f:
        assert np.all(f["solver_single_products"][:] > 0)
        assert np.all(f["solver_residual"][:] <= options["tol"])
        assert np.all(f["solver_krylov"][:] == b"gmres")
    np.testing.assert_allclose(load_table(path).p, load_table(ref).p, rtol=2e-6, atol=2e-7)


@pytest.mark.parametrize("solver, precision", [
    ("direct", "single"), ("direct", "double"), ("direct", "mixed"), ("iterative", "mixed"),
])
def test_saved_receiver_rows(tmp_path, solver, precision):
    import stl2bem as bem

    mesh = _box(3)
    args = (mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas, [0, 500, 980])
    settings = dict(panel_indices=[0, 4, 11], precision=precision, solver=solver,
                    integration="near", dyn_quad=3, backend="cupy", verbose=False, tol=1e-8,
                    chief_points=np.array([[.02, .01, 0.]]), use_chief=solver == "direct")
    cached, separate = tmp_path / "saved.h5", tmp_path / "separate.h5"
    az, el = [12, 47, 161], [-20, 60]
    bem.solve_table(*args, np.eye(3)[:1], cached, save_adjoint=True, **settings)
    bem.solve_table(*args, bem.direction_grid(az, el), separate, adjoint=True, **settings)
    reference = bem.load_table(separate)
    for backend in ("cupy", "numpy"):
        actual = bem.evaluate_directions(cached, az, el, backend=backend, doa_chunk=2)
        atol = 3e-6 if precision == "single" else 2e-7
        np.testing.assert_allclose(actual.p, reference.p, rtol=0, atol=atol)


def test_checked_receiver_rows_on_thin_body(tmp_path):
    import h5py
    import stl2bem as bem
    from stl2bem.shapes import box, icosphere

    v, t = box(.2, .2, .00055, 3)
    u, s = icosphere(.1, 1, center=(.27, 0., 0.))
    m = bem.mesh_from_arrays(np.vstack([v, u]), np.vstack([t, s + len(v)]))
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [3430 / (2 * np.pi)],
            bem.direction_grid([0], [0, 90]))
    options = dict(precision="double", panel_indices=[0, 1, 16], verbose=False, doa_chunk=1)
    path, ref = tmp_path / "checked.h5", tmp_path / "reference.h5"
    bem.solve_table(*args, ref, backend="numpy", **options)
    bem.solve_table(*args, path, backend="cupy", solver="iterative", check_pressure=True,
                    save_adjoint=True, **options)
    p = bem.load_table(path).p
    np.testing.assert_allclose(p, bem.load_table(ref).p, rtol=1e-3, atol=1e-5)
    saved = bem.evaluate_directions(path, [0], [0, 90], backend="cupy", doa_chunk=1)
    np.testing.assert_allclose(p, saved.p, rtol=1e-6, atol=1e-6)
    with h5py.File(path) as f:
        assert f["solver_row_residual"][0] <= 1e-5
        assert f["solver_pressure_ratio"][0] <= 1


def test_chief_receiver_rows_against_qr(tmp_path, monkeypatch):
    import h5py
    import stl2bem as bem
    from stl2bem.shapes import icosphere

    mesh = bem.mesh_from_arrays(*icosphere(.1, 3))
    args = (mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
            [0., 450., 1714., 1715., 1716.], bem.direction_grid(np.arange(0, 360, 20)))
    opts = dict(panel_indices=[3, 41, 180], precision="double", dyn_quad=3, backend="cupy",
                chief_points=np.zeros((1, 3)), verbose=False, adjoint=True, save_adjoint=True)
    regular, reference = tmp_path / "result.h5", tmp_path / "qr.h5"
    calls = []
    original = Backend._chief_adjoint

    def observe(*args):
        rows = original(*args)
        calls.append(rows is not None)
        return rows

    monkeypatch.setattr(Backend, "_chief_adjoint", observe)
    bem.solve_table(*args, regular, **opts)
    assert len(calls) == 4 and any(calls)
    monkeypatch.setattr(Backend, "_chief_adjoint", lambda *args: None)
    bem.solve_table(*args, reference, **opts)
    with h5py.File(regular) as a, h5py.File(reference) as b:
        np.testing.assert_allclose(a["adjoint/rows"][1:], b["adjoint/rows"][1:], atol=1e-10,
                                   rtol=1e-9)
        np.testing.assert_allclose(a["p"][:], b["p"][:], atol=1e-7, rtol=1e-6)
