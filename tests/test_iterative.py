"""Matrix-free iterative solver (solver="iterative") on the CPU: products, LSQR, tables against the direct solver and
the rigid-sphere series. The GPU kernels are tested in test_gpu.py."""
import h5py
import numpy as np
import pytest

from stl2bem import chief_points, estimate_cost, mesh_from_arrays, rigid_sphere, solve_table, spherical_doa_grid
from stl2bem import surface_receivers
from stl2bem.analysis import load_table
from stl2bem.backend import Backend
from stl2bem.iterative import (IterativeSystem, NearFieldILU, double_layer_apply, lsqr, mean_edge,
                               nearfield_pairs, pair_entries)
from stl2bem.kernels import Elements, double_layer
from stl2bem.shapes import box, icosphere

BK = Backend("numpy")


def _box():
    return mesh_from_arrays(*box(0.2, 0.1, 0.05, 4))


def _system_matrix(m, el, pts, k, cdt):
    N = len(m.tris)
    A = np.empty((N + len(pts), N), cdt)
    double_layer(k, m.centroids, el, cdt, "analytic", exclude_self=True, out=A[:N])
    A[np.arange(N), np.arange(N)] += 0.5
    double_layer(k, pts, el, cdt, "analytic", out=A[N:])
    return A


def test_products_and_near_field_entries_match_the_matrix():
    m = _box()
    N = len(m.tris)
    pts = chief_points(m, n=6, seed=0, use_gpu=False, verbose=False)
    el = Elements(BK, m.verts, m.tris, m.centroids, m.normals, m.areas, dyn_quad=3, real_dtype=np.float64)
    k = 2 * np.pi * 1800 / 343
    A = _system_matrix(m, el, pts, k, np.complex128)
    rng = np.random.default_rng(0)
    X = rng.standard_normal((N, 3)) + 1j * rng.standard_normal((N, 3))
    Y = rng.standard_normal((len(A), 2)) + 1j * rng.standard_normal((len(A), 2))
    tg = np.vstack([m.centroids, pts])
    for budget in (0.05, 256.0):                                       # several row tiles, one tile
        ax = double_layer_apply(k, tg, el, X, np.complex128, n_self=N, diag=0.5, budget_mb=budget)
        ahy = double_layer_apply(k, tg, el, Y, np.complex128, n_self=N, diag=0.5, adjoint=True, budget_mb=budget)
        assert np.allclose(ax, A @ X, rtol=1e-12, atol=1e-13)
        assert np.allclose(ahy, A.conj().T @ Y, rtol=1e-12, atol=1e-13)
    rows, cols = nearfield_pairs(m.centroids, 2 * mean_edge(m.verts, m.tris))
    assert len(rows) > 10 * N and not (rows == cols).any()
    assert np.allclose(pair_entries(k, el, rows, cols, np.complex128), A[rows, cols], rtol=1e-12, atol=1e-14)


def test_lsqr_least_squares_and_minimum_norm():
    """Forward: the least-squares solution of an inconsistent tall system (stopping on the normal-equation
    residual); adjoint: the minimum-norm solution of the consistent wide system A^H w = t^H, i.e. w = (t A^+)^H."""
    rng = np.random.default_rng(1)
    A = rng.standard_normal((60, 40)) + 1j * rng.standard_normal((60, 40)) + 8 * np.eye(60, 40)
    b = rng.standard_normal((60, 3)) + 1j * rng.standard_normal((60, 3))
    b[:, 2] = 0                                                         # a zero right-hand side stays zero
    x, its, res, prods = lsqr(lambda v: A @ v, lambda u: A.conj().T @ u, b, 40, 1e-12, 500, False, np)
    assert np.allclose(x, np.linalg.lstsq(A, b, rcond=None)[0], rtol=1e-9, atol=1e-12)
    assert (res <= 1e-12).all() and its[2] == 0 and prods == 1 + 2 * its.max()
    t = rng.standard_normal((2, 40)) + 1j * rng.standard_normal((2, 40))
    w, its, res, _ = lsqr(lambda v: A.conj().T @ v, lambda u: A @ u, t.conj().T, 60, 1e-12, 500, True, np)
    assert np.allclose(w.conj().T, t @ np.linalg.pinv(A), rtol=1e-9, atol=1e-12)


def test_preconditioner_is_the_near_field_matrix():
    """Without dropping, the ILU of the near-field matrix is exact: P^-1 S v = v and P^-H S^H v = v."""
    m = _box()
    el = Elements(BK, m.verts, m.tris, m.centroids, m.normals, m.areas, real_dtype=np.float64)
    k = 2 * np.pi * 900 / 343
    pairs = nearfield_pairs(m.centroids, 2 * mean_edge(m.verts, m.tris))
    P = NearFieldILU(k, el, pairs, np.complex128, drop_tol=0.0, fill_factor=50)
    N = len(m.tris)
    S = np.zeros((N, N), complex)
    S[pairs] = pair_entries(k, el, *pairs, np.complex128)
    S[np.arange(N), np.arange(N)] = 0.5
    v = np.random.default_rng(2).standard_normal((N, 2)) + 0j
    assert np.allclose(P.solve(S @ v), v) and np.allclose(P.solve_h(S.conj().T @ v), v)


@pytest.mark.parametrize("case", ["surface", "cbie", "field", "element", "point sources"])
def test_iterative_matches_direct(tmp_path, case):
    """Tables of the iterative solver against the direct one, solves per receiver and per direction: in double
    precision (tol 1e-10) to the rounding of the stored complex64 table, in single precision (tol 1e-5) to 1e-4."""
    m = _box()
    rec, w, _ = surface_receivers(m.verts[[0, 7, 30, 55]] * 1.0, m, verbose=False)
    doa = spherical_doa_grid(12, 5)[0]
    pts = chief_points(m, n=8, seed=0, use_gpu=False, verbose=False)
    kw = {"surface": dict(receivers=rec, receiver_elements=w, chief_points=pts),
          "cbie": dict(receivers=rec, receiver_elements=w, use_chief=False),
          "field": dict(receivers=np.array([[0.2, 0.05, 0.0], [0.0, 0.0, 0.15]]), chief_points=pts),
          "element": dict(panel_indices=np.array([0, 25, 90]), chief_points=pts),
          "point sources": dict(receivers=rec, receiver_elements=w, chief_points=pts, sources=doa[:20] * 0.4)}[case]
    d = None if case == "point sources" else doa
    for precision, tol, agree in (("double", 1e-10, 1e-6), ("single", 1e-5, 1e-4)):
        fn = tmp_path / f"direct_{precision}.h5"
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [0.0, 600.0, 1400.0], d, str(fn),
                    backend="numpy", precision=precision, verbose=False, **kw)
        ref = load_table(fn).p
        for adj in (True, False):
            fn = tmp_path / f"iter_{precision}_{adj}.h5"
            solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [0.0, 600.0, 1400.0], d, str(fn),
                        backend="numpy", precision=precision, verbose=False, adjoint=adj, solver="iterative", tol=tol,
                        **kw)
            p = load_table(fn).p
            assert np.abs(p - ref).max() < agree * np.abs(ref).max(), (precision, adj)
            with h5py.File(fn) as f:
                assert f.attrs["solver"] == "iterative" and f.attrs["solver_tol"] == tol
                assert f["solver_converged"][1:].all() and (f["solver_residual"][1:] <= tol).all()
                assert (f["solver_iterations"][1:] > 0).all() and (f["solver_products"][1:] > 0).all()
                if case != "point sources":                    # 0 Hz plane waves are not solved
                    assert f["solver_iterations"][0] == -1


def test_iterative_rigid_sphere(tmp_path):
    """Surface microphones on a 1280-element sphere against the series solution (single precision, tol 1e-5): the
    error of the element size, as with the direct solver (< 0.8 %)."""
    a = 0.1
    m = mesh_from_arrays(*icosphere(a, 3))
    rng = np.random.default_rng(0)
    mics = rng.normal(size=(6, 3))
    mics = a * mics / np.linalg.norm(mics, axis=1, keepdims=True)
    doa = np.array([[1.0, 0, 0], [0, 0, 1.0], [0.6, 0.8, 0]])
    rec, elem, _ = surface_receivers(mics, m, verbose=False)
    fn = tmp_path / "s.h5"
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [1500.0], doa, str(fn), receivers=rec,
                receiver_elements=elem, chief_points=chief_points(m, n=12, seed=0, use_gpu=False, verbose=False),
                backend="numpy", verbose=False, solver="iterative")
    ref = rigid_sphere(2 * np.pi * 1500 / 343, a, mics, doa)
    err = np.abs(load_table(fn).p[:, :, 0] - ref).mean() / np.abs(ref).mean()
    assert err < 0.008, err


def test_iterative_system_without_preconditioner_agrees():
    m = _box()
    pts = chief_points(m, n=8, seed=0, use_gpu=False, verbose=False)
    el = Elements(BK, m.verts, m.tris, m.centroids, m.normals, m.areas, real_dtype=np.float64)
    k = 2 * np.pi * 1200 / 343
    A = _system_matrix(m, el, pts, k, np.complex128)
    b = np.exp(1j * k * np.vstack([m.centroids, pts]) @ np.array([0.6, 0.0, 0.8]))[:, None]
    ref = np.linalg.lstsq(A, b, rcond=None)[0]
    pairs = nearfield_pairs(m.centroids, 2 * mean_edge(m.verts, m.tris))
    its = {}
    for name, pr in (("none", None), ("near", pairs)):
        S = IterativeSystem(k, el, pts, np.complex128, pairs=pr, tol=1e-11)
        assert np.allclose(S.solve(b), ref, rtol=1e-8, atol=1e-10)
        its[name] = S.stats["iterations"]
    assert its["near"] < its["none"]


def test_iterative_settings_are_checked_and_fingerprinted(tmp_path):
    m = mesh_from_arrays(*icosphere(0.05, 1))
    rec, doa = np.array([[0.1, 0.0, 0.0]]), np.array([[1.0, 0, 0], [0, 1.0, 0]])
    kw = dict(receivers=rec, use_chief=False, backend="numpy", verbose=False)
    fn = str(tmp_path / "t.h5")
    with pytest.raises(ValueError, match="Burton-Miller"):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0], doa, fn, solver="iterative",
                    formulation="burton-miller", **kw)
    with pytest.raises(ValueError, match="solver"):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0], doa, fn, solver="gmres", **kw)
    with pytest.raises(ValueError, match="tol"):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0], doa, fn, solver="iterative", tol=0.0,
                    **kw)
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0, 700.0], doa, fn, **kw)
    with pytest.raises(ValueError, match="iterative"):                 # a direct table is not continued iteratively
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0, 700.0], doa, fn, resume=True,
                    solver="iterative", **kw)


def test_estimate_cost_of_the_iterative_solver():
    """Memory O(N k) (linear in N) instead of O(N^2); the iterations are an estimate that grows with ka."""
    kw = dict(n_chief=20, n_doa=6840, n_freq=10, n_panel=8, doa_chunk=4096, gpu=True)
    it = [estimate_cost(n, solver="iterative", ka_max=10.0, **kw) for n in (20000, 40000, 80000)]
    assert it[0]["iterations_estimated"] and it[0]["adjoint"] and it[0]["columns"] == 8
    grow = [b["memory_gb"] - a["memory_gb"] for a, b in zip(it, it[1:])]
    assert grow[1] == pytest.approx(2 * grow[0], rel=0.05)              # linear in N
    assert it[2]["memory_gb"] < 1.0 < estimate_cost(20000, **kw)["memory_gb"]
    assert it[1]["seconds"] > 3 * it[0]["seconds"]                     # products cost N^2
    assert (estimate_cost(20000, solver="iterative", ka_max=20.0, **kw)["iterations"]
            > it[0]["iterations"])
    per_dir = estimate_cost(20000, solver="iterative", ka_max=10.0, adjoint=False, **kw)
    assert not per_dir["adjoint"] and per_dir["seconds"] > it[0]["seconds"]
    with pytest.raises(ValueError, match="solver"):
        estimate_cost(20000, solver="gmres", **kw)


def test_command_line_iterative(tmp_path, capsys):
    from stl2bem import write_stl
    from stl2bem.run import main
    v, t = icosphere(0.05, 2)
    stl, mics = tmp_path / "s.stl", tmp_path / "mics.csv"
    write_stl(stl, 1000 * v[t])
    np.savetxt(mics, [[50.0, 0, 0], [0, 50.0, 0]], delimiter=",")
    args = ["--stl", str(stl), "--mics", str(mics), "--units", "mm", "--out", str(tmp_path / "out"), "--backend",
            "numpy", "--fs", "4000", "--nfft", "4", "--n_az", "6", "--n_el", "3", "--n_chief", "4"]
    main(args + ["--solver", "iterative", "--dry_run"])
    out = capsys.readouterr().out
    assert "iterative solver" in out and "estimate" in out
    main(args + ["--solver", "iterative", "--tol", "1e-6", "--precision", "double", "--out",
                 str(tmp_path / "it.h5")])
    main(args + ["--out", str(tmp_path / "direct.h5"), "--precision", "double"])
    p_it, p_dir = load_table(tmp_path / "it.h5").p, load_table(tmp_path / "direct.h5").p
    assert np.abs(p_it - p_dir).max() < 1e-5 * np.abs(p_dir).max()
    with pytest.raises(SystemExit):
        main(args + ["--solver", "iterative", "--formulation", "burton-miller", "--dry_run"])
