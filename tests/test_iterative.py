"""Matrix-free iterative solver (solver="iterative") on the CPU: products, LSQR, tables against the
direct solver and the rigid-sphere series. The GPU kernels are tested in test_gpu.py.
"""
import h5py
import numpy as np
import pytest

from stl2bem import (chief_points, estimate_cost, mesh_from_arrays, rigid_sphere, solve_table,
                     spherical_doa_grid)
from stl2bem import cpu_kernels, surface_receivers
from stl2bem.analysis import load_table
from stl2bem.backend import Backend
from stl2bem.iterative import (IterativeSystem, NearFieldILU, double_layer_apply, gmres, lsqr,
                               mean_edge, nearfield_pairs, pair_entries)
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
    el = Elements(BK, m.verts, m.tris, m.centroids, m.normals, m.areas, dyn_quad=3,
                  real_dtype=np.float64)
    k = 2 * np.pi * 1800 / 343
    A = _system_matrix(m, el, pts, k, np.complex128)
    rng = np.random.default_rng(0)
    X = rng.standard_normal((N, 3)) + 1j * rng.standard_normal((N, 3))
    Y = rng.standard_normal((len(A), 2)) + 1j * rng.standard_normal((len(A), 2))
    tg = np.vstack([m.centroids, pts])
    for budget in (0.05, 256.0):                                       # several row tiles, one tile
        ax = double_layer_apply(k, tg, el, X, np.complex128, n_self=N, diag=0.5, budget_mb=budget)
        ahy = double_layer_apply(k, tg, el, Y, np.complex128, n_self=N, diag=0.5, adjoint=True,
                                 budget_mb=budget)
        assert np.allclose(ax, A @ X, rtol=1e-12, atol=1e-13)
        assert np.allclose(ahy, A.conj().T @ Y, rtol=1e-12, atol=1e-13)
    rows, cols = nearfield_pairs(m.centroids, 2 * mean_edge(m.verts, m.tris))
    assert len(rows) > 10 * N and not (rows == cols).any()
    assert np.allclose(pair_entries(k, el, rows, cols, np.complex128), A[rows, cols],
                       rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("dyn_quad", [1, 3, 7])
def test_compiled_cpu_products_match_the_tiles(dyn_quad):
    pytest.importorskip("numba")
    m = _box()
    N = len(m.tris)
    pts = chief_points(m, n=6, seed=0, use_gpu=False, verbose=False)
    tg = np.vstack([m.centroids, pts])
    k = 2 * np.pi * 3000 / 343
    rng = np.random.default_rng(1)
    X = rng.standard_normal((N, 5)) + 1j * rng.standard_normal((N, 5))
    Y = rng.standard_normal((len(tg), 5)) + 1j * rng.standard_normal((len(tg), 5))
    for rdt, cdt, tol in ((np.float64, np.complex128, 1e-12), (np.float32, np.complex64, 2e-6)):
        el = Elements(BK, m.verts, m.tris, m.centroids, m.normals, m.areas, dyn_quad=dyn_quad,
                      real_dtype=rdt)
        for budget in (0.01, 256.0):                                   # tiles of 1 row, of 64 rows
            for adj, V in ((False, X), (True, Y)):
                kw = dict(n_self=N, diag=0.5, adjoint=adj, budget_mb=budget)
                ref = double_layer_apply(k, tg, el, V, cdt, fused=False, **kw)
                got = double_layer_apply(k, tg, el, V, cdt, **kw)
                assert got.dtype == cdt
                assert np.linalg.norm(got - ref) <= tol * np.linalg.norm(ref)


def test_lsqr_least_squares_and_minimum_norm():
    """Forward: the least-squares solution of an inconsistent tall system (stopping on the
    normal-equation residual); adjoint: the minimum-norm solution of the consistent wide system
    A^H w = t^H, i.e. w = (t A^+)^H.
    """
    rng = np.random.default_rng(1)
    A = rng.standard_normal((60, 40)) + 1j * rng.standard_normal((60, 40)) + 8 * np.eye(60, 40)
    b = rng.standard_normal((60, 3)) + 1j * rng.standard_normal((60, 3))
    b[:, 2] = 0  # a zero right-hand side stays zero
    x, its, res, prods = lsqr(lambda v: A @ v, lambda u: A.conj().T @ u,
                              b, 40, 1e-12, 500, False, np)
    assert np.allclose(x, np.linalg.lstsq(A, b, rcond=None)[0], rtol=1e-9, atol=1e-12)
    assert (res <= 1e-12).all() and its[2] == 0 and prods == 1 + 2 * its.max()
    t = rng.standard_normal((2, 40)) + 1j * rng.standard_normal((2, 40))
    w, its, res, _ = lsqr(lambda v: A.conj().T @ v, lambda u: A @ u,
                          t.conj().T, 60, 1e-12, 500, True, np)
    assert np.allclose(w.conj().T, t @ np.linalg.pinv(A), rtol=1e-9, atol=1e-12)


def test_preconditioner_is_the_near_field_matrix():
    """Without dropping, the ILU of the near-field matrix is exact: P^-1 S v = v and P^-H S^H v = v.
    """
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


@pytest.mark.parametrize("krylov", ["lsqr", "gmres"])
@pytest.mark.parametrize("case", ["surface", "cbie", "field", "element", "point sources"])
def test_iterative_matches_direct(tmp_path, case, krylov):
    """Tables of the iterative solver against the direct one, solves per receiver and per direction:
    in double precision (tol 1e-10) to the rounding of the stored complex64 table, in single
    precision (tol 1e-5) to 1e-4. LSQR solves the CHIEF least squares, GMRES the square CBIE: its
    reference is the direct CBIE alone.
    """
    m = _box()
    rec, w, _ = surface_receivers(m.verts[[0, 7, 30, 55]] * 1.0, m, verbose=False)
    doa = spherical_doa_grid(12, 5)[0]
    pts = chief_points(m, n=8, seed=0, use_gpu=False, verbose=False)
    kw = {"surface": dict(receivers=rec, receiver_elements=w, chief_points=pts),
          "cbie": dict(receivers=rec, receiver_elements=w, use_chief=False),
          "field": dict(receivers=np.array([[0.2, 0.05, 0.0], [0.0, 0.0, 0.15]]), chief_points=pts),
          "element": dict(panel_indices=np.array([0, 25, 90]), chief_points=pts),
          "point sources": dict(receivers=rec, receiver_elements=w, chief_points=pts,
                                sources=doa[:20] * 0.4)}[case]
    d = None if case == "point sources" else doa
    ref_kw = dict(kw, use_chief=False, chief_points=None) if krylov == "gmres" else kw
    for precision, tol, agree in (("double", 1e-10, 1e-6), ("single", 1e-5, 1e-4)):
        fn = tmp_path / f"direct_{precision}.h5"
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [0.0, 600.0, 1400.0], d,
                    str(fn), backend="numpy", precision=precision, verbose=False, **ref_kw)
        ref = load_table(fn).p
        for adj in (True, False):
            fn = tmp_path / f"iter_{precision}_{adj}.h5"
            solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [0.0, 600.0, 1400.0], d,
                        str(fn), backend="numpy", precision=precision, verbose=False, adjoint=adj,
                        solver="iterative", tol=tol, krylov=krylov, **kw)
            p = load_table(fn).p
            assert np.abs(p - ref).max() < agree * np.abs(ref).max(), (precision, adj)
            with h5py.File(fn) as f:
                assert f.attrs["solver"] == "iterative" and f.attrs["solver_tol"] == tol
                assert f.attrs["solver_method"] == krylov.upper()
                assert f.attrs["solver_kernels"] == ("numba" if cpu_kernels.available() else "numpy")
                assert f["solver_converged"][1:].all() and (f["solver_residual"][1:] <= tol).all()
                assert ((f["solver_iterations"][1:] > 0).all()
                        and (f["solver_products"][1:] > 0).all())
                if case != "point sources":                    # 0 Hz plane waves are not solved
                    assert f["solver_iterations"][0] == -1
                assert (f["solver_krylov"][1:] == krylov.encode()).all()
                assert np.isnan(f["solver_chief_residual"][1:]).all() == (krylov == "lsqr"
                                                                          or case == "cbie")


def test_gmres_solves_square_systems():
    rng = np.random.default_rng(3)
    A = rng.standard_normal((80, 80)) + 1j * rng.standard_normal((80, 80)) + 20 * np.eye(80)
    b = rng.standard_normal((80, 3)) + 1j * rng.standard_normal((80, 3))
    b[:, 1] = 0
    for restart in (5, 100):                                            # restarted and not
        x, its, res, prods = gmres(lambda V: A @ V, b, 1e-12, 500, restart, np)
        assert np.allclose(x, np.linalg.solve(A, b), rtol=1e-10, atol=1e-12)
        assert its[1] == 0 and (res <= 1e-12).all()


def test_automatic_krylov_choice(tmp_path, monkeypatch):
    """auto: LSQR for a body without thin walls, GMRES without CHIEF points; with thin walls and
    CHIEF points GMRES, except where the probe solution misses the CHIEF rows (here forced on a
    sphere at its first interior resonance, ka = pi, where the CBIE alone is wrong): LSQR there, and
    the table matches the direct CHIEF solution.
    """
    from stl2bem import iterative
    a = 0.1
    m = mesh_from_arrays(*icosphere(a, 3))
    rec, w, _ = surface_receivers(m.verts[[0, 40, 300]] * 1.0, m, verbose=False)
    doa = spherical_doa_grid(12, 5)[0]
    pts = chief_points(m, n=12, seed=0, use_gpu=False, verbose=False)
    freqs = [k * 343 / (2 * np.pi * a) for k in (1.0, np.pi)]
    kw = dict(receivers=rec, receiver_elements=w, backend="numpy", precision="double",
              verbose=False)

    def run(name, **extra):
        fn = tmp_path / f"{name}.h5"
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, freqs, doa, str(fn),
                    **kw, **extra)
        with h5py.File(fn) as f:
            return (load_table(fn).p, f["solver_krylov"][:] if "solver_krylov" in f else None,
                    dict(f.attrs))

    p, used, attrs = run("auto", chief_points=pts, solver="iterative", tol=1e-10)
    assert attrs["thin_fraction"] == 0 and (used == b"lsqr").all()
    _, used, _ = run("cbie", use_chief=False, solver="iterative", tol=1e-10)
    assert (used == b"gmres").all()
    monkeypatch.setattr(iterative, "THIN_FRACTION", 0.0)  # treat the sphere as thin-walled
    p, used, _ = run("thin", chief_points=pts, solver="iterative", tol=1e-10)
    assert list(used) == [b"gmres", b"lsqr"]
    ref, _, _ = run("direct", chief_points=pts)
    # LSQR at the resonance
    assert np.abs(p[:, :, 1] - ref[:, :, 1]).max() < 1e-6 * np.abs(ref).max()
    # CBIE close to CHIEF
    assert np.abs(p[:, :, 0] - ref[:, :, 0]).max() < 1e-4 * np.abs(ref).max()


def test_surface_receivers_do_not_depend_on_the_evaluation_height(tmp_path):
    """The corrected surface value holds at zero height; with the receiver rows in double precision
    a nanometre height works in single precision too, and the table no longer depends on it.
    """
    a = 0.1
    m = mesh_from_arrays(*icosphere(a, 2))
    mics = np.random.default_rng(0).normal(size=(4, 3))
    mics = a * mics / np.linalg.norm(mics, axis=1, keepdims=True)
    doa = spherical_doa_grid(12, 5)[0]
    pts = chief_points(m, n=8, seed=0, use_gpu=False, verbose=False)
    p = {}
    for precision, offset in (("double", 1e-11), ("double", 1e-9), ("single", 1e-9),
                              ("double", 1e-6)):
        rec, w, _ = surface_receivers(mics, m, offset=offset, verbose=False)
        fn = tmp_path / f"{precision}{offset}.h5"
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [3000.0], doa, str(fn),
                    receivers=rec, receiver_elements=w, chief_points=pts, backend="numpy",
                    precision=precision, verbose=False)
        p[precision, offset] = load_table(fn).p
    ref = p["double", 1e-11]
    scale = np.abs(ref).max()
    # the error grows linearly with the height
    assert np.abs(p["double", 1e-9] - ref).max() < 1e-5 * scale
    assert np.abs(p["single", 1e-9] - ref).max() < 3e-5 * scale
    # the old default height: visibly off
    assert np.abs(p["double", 1e-6] - ref).max() > 1e-4 * scale


def test_iterative_rigid_sphere(tmp_path):
    """Surface microphones on a 1280-element sphere against the series solution (single precision,
    tol 1e-5): the error of the element size, as with the direct solver (< 0.8 %).
    """
    a = 0.1
    m = mesh_from_arrays(*icosphere(a, 3))
    rng = np.random.default_rng(0)
    mics = rng.normal(size=(6, 3))
    mics = a * mics / np.linalg.norm(mics, axis=1, keepdims=True)
    doa = np.array([[1.0, 0, 0], [0, 0, 1.0], [0.6, 0.8, 0]])
    rec, elem, _ = surface_receivers(mics, m, verbose=False)
    fn = tmp_path / "s.h5"
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [1500.0], doa, str(fn),
                receivers=rec, receiver_elements=elem,
                chief_points=chief_points(m, n=12, seed=0, use_gpu=False, verbose=False),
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
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0], doa, fn,
                    solver="iterative", formulation="burton-miller", **kw)
    with pytest.raises(ValueError, match="solver"):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0], doa, fn,
                    solver="gmres", **kw)
    with pytest.raises(ValueError, match="tol"):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0], doa, fn,
                    solver="iterative", tol=0.0, **kw)
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0, 700.0], doa, fn, **kw)
    # a direct table is not continued iteratively
    with pytest.raises(ValueError, match="iterative"):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0, 700.0], doa, fn,
                    resume=True, solver="iterative", **kw)


def test_resume_retries_unconverged_frequencies(tmp_path):
    m = mesh_from_arrays(*box(.1, .1, .1, 1))
    path = tmp_path / "response.h5"

    def run(limit, resume=False, tol=1e-11):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas,
                    [0., 1300., 1800.], np.eye(3), path, panel_indices=np.array([1]),
                    chief_points=np.zeros((1, 3)), backend="numpy", precision="double",
                    solver="iterative", krylov="lsqr", adjoint=True, verbose=False,
                    maxiter=limit, tol=tol, resume=resume)

    run(1)
    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["solver_iterations"][:], [-1, 1, 1])
        np.testing.assert_array_equal(f["freq_done"][:], [1, 0, 0])
        assert not f["solver_converged"][:].any()
        original = f.attrs["setup_sha256"]
    with pytest.raises(ValueError, match="did not converge.*1300"):
        load_table(path)
    assert np.all(load_table(path, band=(0, 0)).p == 1)
    with h5py.File(path, "r+") as f:
        f["freq_done"][1] = 1
    with pytest.raises(ValueError, match="did not converge"):
        load_table(path, band=(1300, 1300))
    with pytest.raises(ValueError, match="cannot resume"):
        run(100, resume=True, tol=1e-9)
    with h5py.File(path) as f:
        assert f.attrs["setup_sha256"] == original and f.attrs["solver_maxiter"] == 1
    run(100, resume=True)
    reference = load_table(path).p
    with h5py.File(path, "r+") as f:
        assert f["freq_done"][:].all() and f["solver_converged"][1:].all()
        assert f.attrs["solver_maxiter"] == 100
        assert f.attrs["setup_sha256"] != original
        f["solver_products"][1] = 12345
        f["solver_converged"][2] = 0
        f["p"][:, :, 2] = 0
    run(100, resume=True)
    with h5py.File(path) as f:
        assert f["solver_products"][1] == 12345
    np.testing.assert_array_equal(load_table(path).p, reference)
    with pytest.raises(ValueError, match="cannot resume"):
        run(10, resume=True)


def test_cli_stops_before_export_and_can_resume(tmp_path, capsys):
    from stl2bem import write_stl
    from stl2bem.run import main

    v, t = box(.1, .1, .1, 1)
    path = tmp_path / "box.stl"
    write_stl(path, v[t])
    out = tmp_path / "response.h5"
    args = ["--stl", str(path), "--units", "m", "--out", str(out),
            "--n_receivers", "1", "--n_az", "4", "--n_el", "3", "--n_chief", "1",
            "--fs", "2600", "--nfft", "2", "--backend", "numpy", "--precision", "double",
            "--solver", "iterative", "--krylov", "lsqr", "--tol", "1e-11"]
    with pytest.raises(SystemExit, match="did not converge.*--resume"):
        main(args + ["--maxiter", "1", "--free_field"])
    assert not (tmp_path / "response_free_field.h5").exists()
    with h5py.File(out) as f:
        np.testing.assert_array_equal(f["freq_done"][:], [1, 0])
    assert main(args + ["--resume", "--maxiter", "100"]) == 0
    assert np.isfinite(load_table(out).p).all()
    assert "mesh valid up to" not in capsys.readouterr().out


def test_resumed_table_records_every_product_implementation(tmp_path, monkeypatch):
    pytest.importorskip("numba")
    m = _box()
    doa = spherical_doa_grid(12, 5)[0]
    fn = tmp_path / "t.h5"
    kw = dict(receivers=np.array([[0.2, 0.05, 0.0]]), use_chief=False, backend="numpy",
              verbose=False, solver="iterative")

    def run(**extra):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [600.0, 1400.0], doa,
                    str(fn), **kw, **extra)
        with h5py.File(fn, "a") as f:
            kernels = f.attrs["solver_kernels"]
            f["freq_done"][1] = 0
        return kernels

    monkeypatch.setattr(cpu_kernels, "nb", None)
    assert run() == "numpy"
    monkeypatch.undo()
    assert run(resume=True) == "numpy+numba"
    assert run(resume=True) == "numpy+numba"


def test_estimate_cost_follows_the_products_that_run(monkeypatch):
    """The compiled CPU products run only with the analytic integration."""
    kw = dict(n_chief=20, n_doa=1000, n_freq=1, n_panel=8, doa_chunk=4096, gpu=False,
              solver="iterative", ka_max=6.0)
    compiled = cpu_kernels.available()
    analytic = estimate_cost(5120, **kw)["seconds"]
    centroid = estimate_cost(5120, integration="centroid", **kw)["seconds"]
    monkeypatch.setattr(cpu_kernels, "nb", None)
    numpy = estimate_cost(5120, **kw)["seconds"]
    assert centroid == numpy
    assert (analytic < 0.2 * numpy) == compiled


def test_gpu_product_width_and_estimate():
    """The 17-column product takes a single pass only for the specialized kernel."""
    from stl2bem.cuda_kernels import fixed_product_width
    for k in (8, 9, 16, 17):
        assert fixed_product_width(k, 8, "analytic", 1) == k
        assert fixed_product_width(k, 16, "analytic", 1) is None
        assert fixed_product_width(k, 8, "centroid", 1) is None
        assert fixed_product_width(k, 8, "analytic", 3) is None
    for k in (1, 7, 10, 15, 18, 21, 32):
        assert fixed_product_width(k, 8, "analytic", 1) is None
    kw = dict(n_elem=24300, n_chief=20, n_doa=360, n_freq=1, doa_chunk=4096,
              solver="iterative", gpu=True, iterations=9)
    single = estimate_cost(n_panel=17, **kw)
    generic = estimate_cost(n_panel=17, dyn_quad=3, **kw)
    assert single["seconds"] < generic["seconds"]
    assert generic == estimate_cost(n_panel=17, integration="centroid", **kw)
    assert single["gpu_gb"] - generic["gpu_gb"] == pytest.approx(8 * 3e5 / 1e9)
    assert (estimate_cost(n_panel=18, **kw)["seconds"]
            == estimate_cost(n_panel=18, dyn_quad=7, **kw)["seconds"])


def test_estimate_cost_of_the_iterative_solver():
    """Memory O(N k) (linear in N) instead of O(N^2); the iterations are an estimate that grows with
    ka.
    """
    kw = dict(n_chief=20, n_doa=6840, n_freq=10, n_panel=8, doa_chunk=4096, gpu=True)
    it = [estimate_cost(n, solver="iterative", ka_max=10.0, **kw) for n in (20000, 40000, 80000)]
    assert it[0]["iterations_estimated"] and it[0]["adjoint"] and it[0]["columns"] == 8
    grow = [b["memory_gb"] - a["memory_gb"] for a, b in zip(it, it[1:])]
    assert grow[1] == pytest.approx(2 * grow[0], rel=0.05)              # linear in N
    # the block of directions (budget_mb of W b inputs, about three times that with the plane-wave
    # temporaries) and the Krylov vectors stay well below the dense matrix
    assert it[2]["memory_gb"] < 1.5 < estimate_cost(20000, **kw)["memory_gb"]
    assert it[1]["seconds"] > 3 * it[0]["seconds"]                     # products cost N^2
    assert (estimate_cost(20000, solver="iterative", ka_max=20.0, **kw)["iterations"]
            > it[0]["iterations"])
    per_dir = estimate_cost(20000, solver="iterative", ka_max=10.0, adjoint=False, **kw)
    assert not per_dir["adjoint"] and per_dir["seconds"] > it[0]["seconds"]
    gm = estimate_cost(20000, solver="iterative", ka_max=10.0, krylov="gmres", **kw)
    # one product per iteration, not two
    assert gm["krylov"] == "gmres" and gm["seconds"] < it[0]["seconds"]
    with pytest.raises(ValueError, match="solver"):
        estimate_cost(20000, solver="gmres", **kw)


def test_estimate_cost_iterative_blocks_and_known_iterations():
    """Per direction a block never has more columns than there are directions (the estimate used to
    count a full block of hundreds of columns for 10 directions); a measured iteration count
    replaces the estimated one.
    """
    kw = dict(n_chief=20, n_freq=1, n_panel=2, doa_chunk=4096, gpu=True, solver="iterative",
              ka_max=6.0)
    few = estimate_cost(5120, n_doa=10, adjoint=False, **kw)
    many = estimate_cost(5120, n_doa=1000, adjoint=False, **kw)
    assert few["columns"] == 10 and many["columns"] > 100
    assert few["seconds"] < 0.2 * many["seconds"]
    est = estimate_cost(5120, n_doa=1000, **kw)
    known = estimate_cost(5120, n_doa=1000, iterations=10, **kw)
    assert (est["iterations_estimated"] and not known["iterations_estimated"]
            and known["iterations"] == 10)
    assert known["seconds"] < est["seconds"]  # 12 + 3 ka = 21 estimated at ka = 3


def test_command_line_iterative(tmp_path, capsys):
    from stl2bem import write_stl
    from stl2bem.run import main
    v, t = icosphere(0.05, 2)
    stl, mics = tmp_path / "s.stl", tmp_path / "mics.csv"
    write_stl(stl, 1000 * v[t])
    np.savetxt(mics, [[50.0, 0, 0], [0, 50.0, 0]], delimiter=",")
    args = ["--stl", str(stl), "--mics", str(mics), "--units", "mm", "--out", str(tmp_path / "out"),
            "--backend", "numpy", "--fs", "4000", "--nfft", "4", "--n_az", "6", "--n_el", "3",
            "--n_chief", "4"]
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


@pytest.mark.parametrize("adjoint", [True, False])
def test_iterative_edge_and_vertex_receivers_match_direct(tmp_path, adjoint):
    """Receivers on an edge and a vertex of a box (corrected value with S = 1/4 and 1/8): the
    iterative solver uses the same weights as the direct one, per receiver and per direction.
    """
    m = mesh_from_arrays(*box(0.2, 0.1, 0.05, 4))
    pts_in = np.array([[0.0213, 0.0117, 0.025], [0.0213, -0.05, 0.025], [0.1, -0.05, 0.025]])
    rec, w, _ = surface_receivers(pts_in, m, verbose=False)
    doa = np.random.default_rng(1).normal(size=(6, 3))
    doa /= np.linalg.norm(doa, axis=1, keepdims=True)
    pts = chief_points(m, n=8, seed=0, use_gpu=False, verbose=False)
    out = {}
    for solver in ("direct", "iterative"):
        fn = tmp_path / f"{solver}.h5"
        kw = dict(solver="iterative", tol=1e-10) if solver == "iterative" else {}
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [1500.0], doa, str(fn),
                    receivers=rec, receiver_elements=w, chief_points=pts, backend="numpy",
                    precision="double", adjoint=adjoint, verbose=False, **kw)
        out[solver] = load_table(fn).p
    assert np.abs(out["iterative"] - out["direct"]).max() < 1e-6 * np.abs(out["direct"]).max()
