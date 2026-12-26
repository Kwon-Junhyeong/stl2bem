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


@pytest.mark.parametrize("real", [np.float32, np.float64])
@pytest.mark.parametrize("order", [1, 3, 7])
def test_impedance_gpu_products(real, order):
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
    cdt = np.complex64 if real == np.float32 else np.complex128
    tol = 3e-6 if real == np.float32 else 1e-12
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
    """The matrix-free kernels (A X and A^H Y, entries evaluated on the fly) against the matrix of
    the assembly kernel, for 1 to 21 columns (two passes of the kernel), CBIE and CHIEF rows and
    receivers.
    """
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
    for cols in (1, 7, 8, 9, 10, 15, 16, 17, 18, 21, 32):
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
