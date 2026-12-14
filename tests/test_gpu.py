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
    B._apply_q(a, tau, c, adjoint=True)                                        # Q^H c, then Q back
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
    rec, w, _ = surface_receivers(m.verts[[0, 7, 30, 55]] * 1.0, m, verbose=False)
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
    rec, w, _ = surface_receivers(m.verts[[0, 7, 30, 55]] * 1.0, m, verbose=False)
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
