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


def _box_points(mesh, count):
    # Half the thickness is 25 mm. The default clearance on this coarse mesh is 25.9 mm.
    points = chief_points(mesh, n=count, min_clearance=.020, use_gpu=False, verbose=False)
    assert len(points) == count
    return points


def _system_matrix(m, el, pts, k, cdt, integration="analytic"):
    N = len(m.tris)
    A = np.empty((N + len(pts), N), cdt)
    double_layer(k, m.centroids, el, cdt, integration, exclude_self=True, out=A[:N])
    A[np.arange(N), np.arange(N)] += 0.5
    double_layer(k, pts, el, cdt, integration, out=A[N:])
    return A


@pytest.mark.parametrize("integration", ["analytic", "near"])
def test_products_and_near_field_entries_match_the_matrix(integration):
    m = _box()
    N = len(m.tris)
    pts = _box_points(m, 6)
    el = Elements(BK, m.verts, m.tris, m.centroids, m.normals, m.areas, dyn_quad=3,
                  real_dtype=np.float64)
    k = 2 * np.pi * 1800 / 343
    A = _system_matrix(m, el, pts, k, np.complex128, integration)
    rng = np.random.default_rng(0)
    X = rng.standard_normal((N, 3)) + 1j * rng.standard_normal((N, 3))
    Y = rng.standard_normal((len(A), 2)) + 1j * rng.standard_normal((len(A), 2))
    tg = np.vstack([m.centroids, pts])
    for budget in (0.05, 256.0):  # several row tiles, one tile
        ax = double_layer_apply(k, tg, el, X, np.complex128, integration, n_self=N, diag=0.5,
                                budget_mb=budget)
        ahy = double_layer_apply(k, tg, el, Y, np.complex128, integration, n_self=N, diag=0.5,
                                 adjoint=True, budget_mb=budget)
        assert np.allclose(ax, A @ X, rtol=1e-12, atol=1e-13)
        assert np.allclose(ahy, A.conj().T @ Y, rtol=1e-12, atol=1e-13)
    rows, cols = nearfield_pairs(m.centroids, 2 * mean_edge(m.verts, m.tris))
    assert len(rows) > 10 * N and not (rows == cols).any()
    assert np.allclose(pair_entries(k, el, rows, cols, np.complex128, integration), A[rows, cols],
                       rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("dyn_quad", [1, 3, 7])
def test_compiled_cpu_products_match_the_tiles(dyn_quad):
    pytest.importorskip("numba")
    m = _box()
    N = len(m.tris)
    pts = _box_points(m, 6)
    tg = np.vstack([m.centroids, pts])
    k = 2 * np.pi * 3000 / 343
    rng = np.random.default_rng(1)
    X = rng.standard_normal((N, 5)) + 1j * rng.standard_normal((N, 5))
    Y = rng.standard_normal((len(tg), 5)) + 1j * rng.standard_normal((len(tg), 5))
    for rdt, cdt, tol in ((np.float64, np.complex128, 1e-12), (np.float32, np.complex64, 2e-6)):
        el = Elements(BK, m.verts, m.tris, m.centroids, m.normals, m.areas, dyn_quad=dyn_quad,
                      real_dtype=rdt)
        for budget in (0.01, 256.0):  # tiles of 1 row, of 64 rows
            for adj, V in ((False, X), (True, Y)):
                kw = dict(n_self=N, diag=0.5, adjoint=adj, budget_mb=budget)
                ref = double_layer_apply(k, tg, el, V, cdt, fused=False, **kw)
                got = double_layer_apply(k, tg, el, V, cdt, **kw)
                assert got.dtype == cdt
                assert np.linalg.norm(got - ref) <= tol * np.linalg.norm(ref)


@pytest.mark.parametrize("solver", ["lsqr", "gmres"])
@pytest.mark.parametrize("where", ["rhs", "product"])
def test_nonfinite_krylov_column(solver, where):
    b = np.eye(3)
    b[:, 1] = 0.
    if where == "rhs":
        b[0, 2] = np.nan

    def op(x):
        y = x.copy()
        if where == "product":
            y[0, -1] = np.nan
        return y

    with pytest.raises(FloatingPointError, match="nonfinite"):
        if solver == "lsqr":
            lsqr(op, op, b, 3, 1e-6, 5, False, np)
        else:
            gmres(op, b, 1e-6, 5, 3, np)


@pytest.mark.parametrize("consistent", [True, False])
def test_lsqr_checks_only_unfinished_columns(consistent):
    matrix = np.diag([1., 1.01])
    rhs = np.array([[1., 1.], [0., 1.]])
    calls = []

    def check(x, columns):
        calls.append(columns.tolist())
        error = matrix @ x[:, columns] - rhs[:, columns]
        return np.linalg.norm(error, axis=0) < 1.e-10

    x, its, _, _ = lsqr(matrix.dot, matrix.dot, rhs, 2, .1, 2, consistent, np, accept=check)
    assert calls == [[0, 1], [1]]
    np.testing.assert_array_equal(its, [1, 2])
    np.testing.assert_allclose(matrix @ x, rhs, atol=1.e-12)


def test_lsqr_original_rows_and_resume(tmp_path):
    mesh = mesh_from_arrays(*box(.2, .16, .12, 2))
    geometry = mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas
    points = np.array([[.01, .02, .03], [-.03, .02, -.015]])
    panels = np.array([2, 43])
    hz = np.array([0., 1715.])
    path = tmp_path / "rows.h5"

    def solve(resume):
        return solve_table(*geometry, hz, np.array([[1., 0., 0.]]), path,
                           panel_indices=panels, chief_points=points, backend="numpy",
                           precision="double", solver="iterative", adjoint=True,
                           krylov="lsqr", integration="near", dyn_quad=3, tol=1.e-7,
                           save_adjoint=True, c=343., resume=resume, verbose=False)

    solve(False)
    el = Elements(BK, *geometry, dyn_quad=3, real_dtype=np.float64)
    matrix = _system_matrix(mesh, el, points, 2 * np.pi * hz[1] / 343, np.complex128, "near")
    with h5py.File(path, "r+") as table:
        rows = table["adjoint/rows"][1]
        residual = np.linalg.norm(rows @ matrix - np.eye(len(mesh.tris))[panels], axis=1)
        assert residual.max() <= table.attrs["lsqr_row_tol"] == 1.e-7
        assert table["solver_equation_residual"][1] == pytest.approx(residual.max(), abs=1.e-14)
        table["solver_equation_residual"][1] = 2.e-7
    assert solve("check")[1] != "complete"
    with h5py.File(path, "r+") as table:
        table["solver_krylov"][1] = b"gmres"
    assert solve("check")[1] != "complete"
    with h5py.File(path, "r+") as table:
        table["solver_krylov"][1] = b"lsqr"
        table.attrs["lsqr_probe"] = False
    with pytest.raises(ValueError, match="incomplete LSQR"):
        load_table(path)
    with h5py.File(path, "r+") as table:
        table.attrs["lsqr_probe"] = True
        del table.attrs["lsqr_row_tol"]
        table["solver_equation_residual"][1] = np.nan
    with pytest.warns(RuntimeWarning, match="original receiver rows"):
        load_table(path)
    np.testing.assert_array_equal(solve("check"), ["complete", "recheck"])
    solve(True)
    np.testing.assert_array_equal(solve("check"), ["complete", "complete"])


def test_lsqr_forward_equations_and_resume(tmp_path, monkeypatch):
    mesh = mesh_from_arrays(*box(.2, .16, .12, 2))
    geometry = mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas
    points = np.array([[.01, .02, .03], [-.03, .02, -.015]])
    path = tmp_path / "forward.h5"
    check = []
    original = IterativeSystem.solve
    el = Elements(BK, *geometry, dyn_quad=3, real_dtype=np.float64)
    matrix = _system_matrix(mesh, el, points, 10 * np.pi, np.complex128, "near")

    def capture(system, b):
        x = original(system, b)
        rhs = np.linalg.norm(matrix.conj().T @ b, axis=0)
        residual = np.linalg.norm(matrix.conj().T @ (matrix @ x - b), axis=0)
        check.extend(residual / rhs)
        return x

    monkeypatch.setattr(IterativeSystem, "solve", capture)

    def solve(resume):
        return solve_table(*geometry, [0., 1715.], np.eye(3), path,
                           panel_indices=[2, 43], chief_points=points, backend="numpy",
                           precision="double", solver="iterative", adjoint=False, doa_chunk=2,
                           krylov="lsqr", integration="near", dyn_quad=3, tol=1.e-7,
                           c=343., resume=resume, verbose=False)

    solve(False)
    assert len(check) == 3
    with h5py.File(path, "r+") as table:
        assert max(check) <= table.attrs["lsqr_normal_tol"] == 1.e-7
        assert table["solver_equation_residual"][1] == pytest.approx(max(check), abs=1.e-14)
        table["solver_equation_residual"][1] = 2.e-7
    assert solve("check")[1] != "complete"
    with h5py.File(path, "r+") as table:
        del table.attrs["lsqr_normal_tol"]
        table["solver_equation_residual"][1] = np.nan
    with pytest.warns(RuntimeWarning, match="original forward equations"):
        load_table(path)
    np.testing.assert_array_equal(solve("check"), ["complete", "recheck"])
    solve(True)
    np.testing.assert_array_equal(solve("check"), ["complete", "complete"])


@pytest.mark.parametrize("magnitude", [1e-200, 1e160])
def test_lsqr_nonzero_rhs_outside_square_range(magnitude):
    b = np.array([[0., magnitude], [0., 0.]], dtype=complex)
    x, its, res, _ = lsqr(np.copy, np.copy, b, 2, 1e-8, 2, True, np)
    np.testing.assert_allclose(x, b, atol=0)
    np.testing.assert_array_equal(its, [0, 1])
    np.testing.assert_array_equal(res, 0.)


def test_lsqr_rhs_in_left_nullspace():
    a = np.full((2, 2), .5)
    b = np.array([[1, 0], [-1, 0]], complex)
    x, its, res, _ = lsqr(lambda v: a @ v, lambda u: a.T @ u, b, 2, 1e-8, 5, True, np)
    np.testing.assert_array_equal(x, np.zeros_like(b))
    np.testing.assert_array_equal(its, [0, 0])
    np.testing.assert_array_equal(res, [1., 0.])


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("steps", [1, 5])
def test_lsqr_paired_active_columns(reverse, steps):
    a = np.diag([1., 2., 3.])
    b = np.array([[1, 0, 0, 0], [0, 0, 1, 1], [0, 0, 1, 0]], complex)

    calls = []

    def pair(v, previous, scale):
        calls.append(v.shape[1])
        y = a @ v
        if previous is not None:
            y -= previous * scale
        norms = np.linalg.norm(y, axis=0)
        y /= np.where(norms > 0, norms, 1.)
        return y, norms, a.T @ y

    args = a.dot, a.T.dot, b, 3, 1e-12, steps, True, np
    x, its, res, products = lsqr(*args)
    options = {"pair_h": pair} if reverse else {"pair": pair}
    paired, counts, residuals, cost = lsqr(*args, **options)
    np.testing.assert_allclose(paired, x, atol=1e-14)
    np.testing.assert_allclose(residuals, res, atol=1e-14)
    np.testing.assert_array_equal(counts, its)
    assert products == 2 * its.max()
    assert cost == products + int(not reverse)
    assert len(calls) == its.max()


@pytest.mark.parametrize("integration, quad, budget", [("analytic", 1, .01), ("near", 3, .04)])
def test_lsqr_row_products(integration, quad, budget):
    pytest.importorskip("numba")
    m = mesh_from_arrays(*icosphere(.1, 1))
    el = Elements(BK, m.verts, m.tris, m.centroids, m.normals, m.areas,
                  real_dtype=np.float64, dyn_quad=quad)
    pts = np.array([[0., 0., 0.], [.088, 0., 0.], [0., -.087, 0.]])
    system = IterativeSystem(18., el, pts, np.complex128, integration, chief_weight=.37)
    rng = np.random.default_rng(22)
    x = rng.normal(size=(system.N, 3)) + 1j * rng.normal(size=(system.N, 3))
    prev = rng.normal(size=(system.M, 3)) + 1j * rng.normal(size=(system.M, 3))
    scale = np.array([.3, .7, 1.4])
    expected = system.A(x) - prev * scale
    u, h = cpu_kernels.lsqr_products(system.k, system.targets, el, x, prev, scale,
                                    system.chief_weight, system.corrections, budget)
    np.testing.assert_allclose(u, expected, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(h, system.AH(expected), rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("k", [3., 18.])
def test_lsqr_saved_rows_with_fewer_columns(monkeypatch, k):
    pytest.importorskip("numba")
    monkeypatch.setattr(cpu_kernels.nb, "get_num_threads", lambda: 2)
    mesh = mesh_from_arrays(*icosphere(.1, 2))
    el = Elements(BK, mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                  dyn_quad=3, real_dtype=np.float64)
    points = np.array([[0., 0., 0.], [.088, 0., 0.], [0., -.087, 0.]])
    system = IterativeSystem(k, el, points, np.complex128, "near", chief_weight=.37)
    assert cpu_kernels._use_phase_shift(k, system.targets, el) == (k == 3.)
    saved = cpu_kernels._saved_rows(el.n, 8, 4.)
    assert saved is not None and 0 < saved.size <= el.n**2 // 2
    saved.fill(np.nan)
    rng = np.random.default_rng(18)
    for width in (8, 3, 1):
        x = rng.normal(size=(el.n, 2 * width)).view(complex)
        p = rng.normal(size=(system.M, 2 * width)).view(complex)
        scale = rng.random(width)
        args = (system.k, system.targets, el, x, p, scale, .37, system.corrections, 4.)
        u, h = cpu_kernels.lsqr_products(*args, saved=saved, reuse=width != 8)
        assert np.isfinite(saved).all()
        actual = system.A(x) - p * scale
        np.testing.assert_allclose(u, actual, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(h, system.AH(actual), rtol=1e-12, atol=1e-13)
        if width == 8:
            original = saved.copy()
        else:
            np.testing.assert_array_equal(saved, original)


def test_lsqr_row_storage_limit(monkeypatch):
    pytest.importorskip("numba")
    monkeypatch.setattr(cpu_kernels.nb, "get_num_threads", lambda: 8)
    assert cpu_kernels._saved_rows(5120, 24, 16.) is None
    assert cpu_kernels._saved_rows(5120, 1, 16.) is None
    assert cpu_kernels._saved_rows(20480, 8, 256.) is None
    groups, tile = cpu_kernels.paired_layout(1280, 8, 32.)
    saved = cpu_kernels._saved_rows(1280, 8, 32.)
    workspace = 16 * groups * (17 * 1280 + tile * (1280 + 8))
    assert saved is not None and saved.nbytes + workspace <= 32 * 2**20


def test_lsqr_storage_with_two_workers(monkeypatch):
    pytest.importorskip("numba")
    monkeypatch.setattr(cpu_kernels.nb, "get_num_threads", lambda: 2)
    assert cpu_kernels._saved_shape(5120, 8, 256.) == (2, 1280, 5120)
    groups, rows, n = cpu_kernels._saved_shape(5120, 8, 64.)
    workspace = 17 * n + 64 * (n + 8)
    assert 16 * groups * (workspace + rows * n) <= 64 * 2**20
    assert 16 * groups * (workspace + (rows + 64) * n) > 64 * 2**20


def test_resume_with_more_lsqr_storage(tmp_path, monkeypatch):
    pytest.importorskip("numba")
    from stl2bem import FrequencyLimitReached

    monkeypatch.setattr(cpu_kernels.nb, "get_num_threads", lambda: 2)
    mesh = mesh_from_arrays(*icosphere(.1, 3))
    args = (mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
            [450., 690.], np.eye(3))
    options = dict(solver="iterative", krylov="lsqr", adjoint=True, panel_indices=[2, 19],
                   chief_points=np.zeros((1, 3)), precision="double", backend="numpy",
                   verbose=False)
    path, reference = tmp_path / "resume.h5", tmp_path / "full.h5"
    allocations = []
    allocate = cpu_kernels._saved_rows

    def track(*params):
        rows = allocate(*params)
        allocations.append(0 if rows is None else rows.shape[0] * rows.shape[1])
        return rows

    monkeypatch.setattr(cpu_kernels, "_saved_rows", track)
    with pytest.raises(FrequencyLimitReached):
        solve_table(*args, path, **options, budget_mb=1., max_frequencies=1)
    assert allocations == [0]
    with h5py.File(path) as f:
        first = f["p"][:, :, 0]
        seconds = f["frequency_seconds"][0]
    solve_table(*args, path, **options, budget_mb=64., resume=True)
    assert allocations == [0, 640]
    solve_table(*args, reference, **options, budget_mb=64.)
    with h5py.File(path) as f, h5py.File(reference) as g:
        assert f["frequency_seconds"][0] == seconds
        np.testing.assert_array_equal(f["p"][:, :, 0], first)
        np.testing.assert_array_equal(f["p"][:, :, 1], g["p"][:, :, 1])
        np.testing.assert_array_equal(f["solver_converged"][:], [1, 1])
        np.testing.assert_allclose(f["p"][:], g["p"][:], rtol=1e-6, atol=1e-7)


def test_lsqr_phase_shift_across_frequencies(tmp_path, monkeypatch):
    pytest.importorskip("numba")
    if not cpu_kernels.available():
        pytest.skip("Numba is disabled")
    mesh = mesh_from_arrays(*icosphere(.1, 3))
    args = (mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
            [450., 1715.], np.eye(3))
    options = dict(solver="iterative", krylov="lsqr", adjoint=True, panel_indices=[2, 19],
                   chief_points=np.eye(3) * .02, precision="double", backend="numpy",
                   dyn_quad=3, integration="near", tol=1.e-7, save_adjoint=True, verbose=False)
    selected = {}
    choose = cpu_kernels._use_phase_shift

    def track(k, targets, el):
        value = choose(k, targets, el)
        selected.setdefault(k, set()).add(value)
        return value

    path, ref = tmp_path / "sweep.h5", tmp_path / "reference.h5"
    monkeypatch.setattr(cpu_kernels, "_use_phase_shift", track)
    solve_table(*args, path, **options)
    assert [selected[k] for k in sorted(selected)] == [{True}, {False}]
    monkeypatch.setattr(cpu_kernels, "_use_phase_shift", lambda *args: False)
    solve_table(*args, ref, **options)
    with h5py.File(path) as a, h5py.File(ref) as b:
        np.testing.assert_array_equal(a["freq_done"][:], [1, 1])
        np.testing.assert_array_equal(a["solver_iterations"][:], b["solver_iterations"][:])
        assert np.all(a["solver_equation_residual"][:] <= 1.e-7)
        np.testing.assert_allclose(a["adjoint/rows"][:], b["adjoint/rows"][:], atol=1.e-12,
                                   rtol=1.e-10)
        np.testing.assert_allclose(a["p"][:], b["p"][:], atol=1.e-7, rtol=1.e-6)


def test_lsqr_pair_workspace_and_dimensions():
    pytest.importorskip("numba")
    mesh = mesh_from_arrays(*icosphere(.1, 3))
    el = Elements(BK, mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                  real_dtype=np.float64)
    n = el.n
    system = IterativeSystem(16., el, None, np.complex128, budget_mb=16 * n * 8 / 2**20)
    assert system._lsqr_pair(8) is None
    system.budget_mb = 1.
    groups, tile = cpu_kernels.paired_layout(n, 8, system.budget_mb)
    assert system._lsqr_pair(8) is not None
    assert 16 * groups * (17 * n + tile * (n + 8)) <= 2**20
    with pytest.raises(ValueError, match="dimensions"):
        system.adjoint(np.ones((1, n - 1)))
    single = Elements(BK, mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas)
    mixed = IterativeSystem(16., single, None, np.complex128)
    assert mixed._lsqr_pair(8) is None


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
    w, its, res, cost = lsqr(lambda v: A.conj().T @ v, lambda u: A @ u,
                             t.conj().T, 60, 1e-12, 500, True, np)
    assert cost == 2 * its.max()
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
    pts = _box_points(m, 8)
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
                assert bool(f.attrs["use_chief"]) == (case != "cbie")
                assert f.attrs["solver_kernels"] == (
                    "numba" if cpu_kernels.available() else "numpy")
                assert f["solver_converged"][1:].all() and (f["solver_residual"][1:] <= tol).all()
                assert ((f["solver_iterations"][1:] > 0).all()
                        and (f["solver_products"][1:] > 0).all())
                if case != "point sources":  # 0 Hz plane waves are not solved
                    assert f["solver_iterations"][0] == -1
                assert (f["solver_krylov"][1:] == krylov.encode()).all()
                assert np.isnan(f["solver_chief_residual"][1:]).all() == (krylov == "lsqr"
                                                                          or case == "cbie")


def test_gmres_solves_square_systems():
    rng = np.random.default_rng(3)
    A = rng.standard_normal((80, 80)) + 1j * rng.standard_normal((80, 80)) + 20 * np.eye(80)
    b = rng.standard_normal((80, 3)) + 1j * rng.standard_normal((80, 3))
    b[:, 1] = 0
    for restart in (5, 100):  # with and without restarts
        x, its, res, prods = gmres(lambda V: A @ V, b, 1e-12, 500, restart, np)
        assert np.allclose(x, np.linalg.solve(A, b), rtol=1e-10, atol=1e-12)
        assert its[1] == 0 and (res <= 1e-12).all()


@pytest.mark.parametrize("scale", [1.e-166, 1.e155])
def test_gmres_rotation_scale(scale):
    b = np.eye(3, dtype=complex)
    x, _, res, _ = gmres(lambda v: scale * v, b, 1e-8, 4, 3, np)
    np.testing.assert_allclose(x * scale, b, atol=1e-12)
    assert res.max() <= 1e-8


@pytest.mark.parametrize("scale", [1.e-166, 1.e155])
def test_gmres_complex_triangular_solve(scale):
    a = np.array([[2 + 1j, 1 - 1j], [1j, 3 - 2j]])
    b = np.eye(2, dtype=complex)
    x, steps, res, _ = gmres(lambda v: scale * (a @ v), b, 1e-8, 4, 2, np)
    np.testing.assert_allclose(a @ (scale * x), b, rtol=0., atol=1e-12)
    assert np.all(steps == 2) and res.max() <= 1e-8


@pytest.mark.parametrize("mixed", [False, True])
def test_gmres_initial_solution(mixed):
    rng = np.random.default_rng(31)
    a = rng.normal(size=(28, 28)) + 1j * rng.normal(size=(28, 28))
    a += (21. + 17.j) * np.eye(28)
    p = np.diag(a)[:, None]
    x = rng.normal(size=(28, 5)) + 1j * rng.normal(size=(28, 5))
    x[:, 2] = 0.
    b = a @ x
    initial = x.copy()
    initial[:, 1] *= 1.00001
    initial[:, 2] = 1.
    initial[:, 3] *= -2.
    initial[:, 4] = np.nan
    saved = initial.copy()
    calls = []

    def product(v):
        calls.append(v.shape[1])
        return a @ v

    def inner(v):
        return product(v / p).astype(np.complex64).astype(np.complex128)

    y, steps, res, products = gmres(product, b, 1e-10, 90, 6, np, x0=initial,
                                    right=lambda v: v / p, inner=inner if mixed else None)
    np.testing.assert_array_equal(saved, initial)
    assert products == len(calls) and calls[:2] == [5, 3]
    assert steps[0] == steps[2] == 0 and steps[1] < steps[3]
    original = np.linalg.norm(a @ y - b, axis=0) / np.maximum(1., np.linalg.norm(b, axis=0))
    np.testing.assert_allclose(res, original, atol=2e-15)
    assert np.max(res) <= 1e-10
    np.testing.assert_allclose(x, y, atol=2e-9)


def test_gmres_nonfinite_inner_product():
    def inner(v):
        value = v.copy()
        value[0, 0] = np.inf
        return value

    b = np.eye(4)
    with np.errstate(invalid="raise", over="raise"):
        x, _, res, _ = gmres(lambda v: v.copy(), b, 1e-8, 4, 3, np, inner=inner)
    np.testing.assert_allclose(x, b)
    assert res.max() <= 1e-8


def test_gmres_slow_restarts(monkeypatch):
    from stl2bem import iterative

    n = 20
    b = np.eye(n, 4, dtype=complex)
    b[:, 1] = 0

    def shift(v):
        return np.roll(v, 1, axis=0)

    def solve(limit, budget):
        return gmres(shift, b, 1.e-10, limit, 10, np, basis_mb=budget)

    _, _, residual, _ = solve(40, None)
    assert residual.max() == 1.
    shapes = []
    orthogonalize = iterative._orthogonalize

    def record(basis, w, xp):
        shapes.append(basis.base.shape)
        return orthogonalize(basis, w, xp)

    monkeypatch.setattr(iterative, "_orthogonalize", record)
    budget = 44 * n * 16 / 2**20
    x, its, residual, _ = solve(40, budget)
    assert max(np.prod(shape) for shape in shapes) <= 44 * n
    assert (3, 11, n) in shapes and any(shape[1] > n for shape in shapes)
    np.testing.assert_allclose(shift(x), b, atol=1.e-12)
    np.testing.assert_array_equal(its, [30, 0, 30, 30])
    assert residual.max() <= 1.e-10
    _, its, residual, _ = solve(24, budget)
    assert its.max() == 24 and residual.max() > 1.e-10


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_gmres_adjoint_blocks(dtype, monkeypatch):
    mesh = mesh_from_arrays(*icosphere(.1, 1))
    n = len(mesh.tris)
    el = Elements(BK, mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                  real_dtype=np.float64)
    budget = 16 * n * 11 * 3 / 2**20
    system = IterativeSystem(14., el, np.zeros((1, 3)), np.complex128,
                             krylov="gmres", tol=1.e-10, budget_mb=budget)
    rng = np.random.default_rng(71)
    receiver = rng.normal(size=(8, n)) + 1j * rng.normal(size=(8, n))
    receiver[1] = 0
    matrix = system.A_sq(np.eye(n, dtype=complex))
    expected = np.linalg.solve(matrix.T, receiver.T).T
    widths = []
    restart = system.restart

    def record(columns):
        widths.append(columns)
        return restart(columns)

    monkeypatch.setattr(system, "restart", record)
    w = system.adjoint(receiver, dtype=dtype)
    assert widths == [3, 3, 2] and w.dtype == dtype
    assert system.stats["converged"]
    np.testing.assert_array_equal(w[:, n:], 0.)
    tol = 2.e-6 if dtype == np.complex64 else 1.e-9
    np.testing.assert_allclose(w[:, :n], expected, rtol=tol, atol=tol)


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
    pts = _box_points(m, 8)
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


@pytest.mark.parametrize("key,value", [
    ("solver_iterations", -1), ("solver_residual", np.nan), ("solver_residual", -1.),
    ("solver_residual", 0.05), ("solver_converged", 2), ("freq_done", 2),
])
def test_resume_recomputes_invalid_status(tmp_path, key, value):
    m = mesh_from_arrays(*box(.1, .1, .1, 1))
    path = tmp_path / "status.h5"

    def run(resume):
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas,
                    [0., 1300., 1800.], np.eye(3), path, panel_indices=np.array([1]),
                    chief_points=np.zeros((1, 3)), backend="numpy", precision="double",
                    solver="iterative", krylov="lsqr", adjoint=True, verbose=False,
                    maxiter=100, tol=1e-11, resume=resume)

    run(False)
    reference = load_table(path).p
    with h5py.File(path, "r+") as f:
        f[key][1] = value
        f["p"][:, :, 1] = 0
        if key == "solver_iterations":
            f["solver_converged"][1] = 0
        f["solver_products"][2] = 12345
    with pytest.raises(ValueError, match="1300 Hz"):
        load_table(path)
    np.testing.assert_array_equal(load_table(path, band=(0., 0.)).p, reference[:, :, :1])
    np.testing.assert_array_equal(load_table(path, band=(1800., 1800.)).p, reference[:, :, 2:])
    run(True)
    np.testing.assert_array_equal(load_table(path).p, reference)
    with h5py.File(path) as f:
        assert f["solver_products"][2] == 12345
        np.testing.assert_array_equal(f["freq_done"][:], [1, 1, 1])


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


def test_inexact_gmres_rejects_increasing_residuals():
    b = np.array([[1., 0., 0.], [0., 2., 0.]])
    calls = []

    def inner(v):
        calls.append(v.shape)
        return v * np.array([[1.], [-1.]])

    x, its, residual, products = gmres(lambda v: v.copy(), b, 1e-10, 4, 3, np, inner=inner)
    np.testing.assert_allclose(x, b)
    np.testing.assert_array_equal(its, [1, 2, 0])
    assert calls == [(2, 2)] and products == 4 and np.max(residual) <= 1e-10


def test_inexact_gmres_iteration_limit():
    b = np.eye(3)
    x, its, residual, products = gmres(lambda v: v.copy(), b, 1e-10, 1, 8, np,
                                       inner=lambda v: .9 * v)
    np.testing.assert_allclose(residual, np.linalg.norm(b - x, axis=0))
    assert np.min(residual) > .1 and np.max(its) == 1 and products == 2


@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("integration", ["analytic", "near", "centroid"])
def test_mixed_gmres_table(tmp_path, adjoint, integration):
    mesh = _box()
    args = (mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
            [0, 500, 1500], np.eye(3))
    kw = dict(solver="iterative", adjoint=adjoint, backend="numpy", panel_indices=[4, 17],
              use_chief=False, tol=1e-9, integration=integration, dyn_quad=3, verbose=False)
    ref, path = tmp_path / "double.h5", tmp_path / "mixed.h5"
    solve_table(*args, ref, precision="double", **kw)
    solve_table(*args, path, precision="mixed", **kw)
    np.testing.assert_allclose(load_table(path).p, load_table(ref).p, rtol=2e-6, atol=2e-7)
    with h5py.File(path) as f:
        assert "direct_method" not in f
        assert np.all(f["solver_converged"][1:])
        assert np.max(f["solver_residual"][1:]) <= kw["tol"]
        low = f["solver_single_products"][1:]
        assert np.all(low > 0) and np.all(low < f["solver_products"][1:])
        measured = f["frequency_seconds"][:]
    solve_table(*args, path, precision="mixed", resume=True, **kw)
    with h5py.File(path) as f:
        np.testing.assert_array_equal(measured, f["frequency_seconds"][:])
    with pytest.raises(ValueError, match="cannot resume"):
        solve_table(*args, path, precision="double", resume=True, **kw)


def test_mixed_resume_and_counts(tmp_path, capsys):
    import csv
    from stl2bem import FrequencyLimitReached
    from stl2bem.run import main

    mesh = _box()
    path = tmp_path / "resume.h5"
    args = (mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
            [0, 640, 720], np.eye(3))
    kw = dict(solver="iterative", backend="numpy", precision="mixed", panel_indices=[0],
              tol=1e-8, use_chief=False, verbose=False)
    with pytest.raises(FrequencyLimitReached):
        solve_table(*args, path, max_frequencies=1, **kw)
    csv_path = tmp_path / "counts.csv"
    assert main(["inspect", str(path), "--progress", "--csv", str(csv_path)]) == 0
    assert "Products" in capsys.readouterr().out
    with csv_path.open(encoding="utf-8-sig") as data:
        dc, done, pending = list(csv.DictReader(data))
    assert not dc["products"] and not pending["single_products"]
    assert 0 < int(done["single_products"]) < int(done["products"])
    with h5py.File(path) as f:
        first = f["frequency_seconds"][1]
    solve_table(*args, path, resume=True, **kw)
    expected = load_table(path).p
    with h5py.File(path, "r+") as f:
        assert f["frequency_seconds"][1] == first
        f["solver_single_products"][2] = f["solver_products"][2] + 1
        f["p"][:, :, 2] = 0
    solve_table(*args, path, resume=True, **kw)
    np.testing.assert_array_equal(load_table(path).p, expected)
    with h5py.File(path, "r+") as f:
        del f["solver_single_products"]
    with pytest.raises(ValueError, match="solver_single_products"):
        solve_table(*args, path, resume=True, **kw)


def test_mixed_gmres_translated_mesh(tmp_path):
    mesh = mesh_from_arrays(*box(.1, .1, .1, 1, center=(0., 0., 2.**22)))
    args = (mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
            [500, 800], np.eye(3))
    kw = dict(solver="iterative", panel_indices=[0], backend="numpy", use_chief=False,
              verbose=False, tol=1e-8)
    a, b = tmp_path / "mixed.h5", tmp_path / "double.h5"
    solve_table(*args, a, precision="mixed", **kw)
    solve_table(*args, b, precision="double", **kw)
    with h5py.File(a) as f, h5py.File(b) as g:
        assert (f["solver_single_products"][:] > 0).all()
        assert f["solver_converged"][:].all()
        np.testing.assert_allclose(f["p"][:], g["p"][:], rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("width, reason", [
    (.001, "triangle collapses"),
    (.1, "High aspect ratio"),
])
def test_mixed_gmres_thin_boxes(tmp_path, width, reason):
    v, t = box(width, width, 1e-5, 1)
    shift = np.array([0., 0., 256.])
    mesh = mesh_from_arrays(np.vstack([v - shift, v + shift]), np.vstack([t, t + len(v)]))
    args = (mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
            [500, 800], np.eye(3))
    kw = dict(solver="iterative", panel_indices=[0], backend="numpy", use_chief=False,
              verbose=False, tol=1e-8)
    a, b = tmp_path / "mixed.h5", tmp_path / "double.h5"
    with pytest.warns(RuntimeWarning, match=reason) as caught:
        solve_table(*args, a, precision="mixed", **kw)
    assert len(caught) == 1
    solve_table(*args, b, precision="double", **kw)
    with h5py.File(a) as f, h5py.File(b) as g:
        assert (f["solver_single_products"][:] == 0).all()
        assert f["solver_converged"][:].all()
        np.testing.assert_array_equal(f["p"][:], g["p"][:])


def test_mixed_auto_lsqr(tmp_path):
    mesh = mesh_from_arrays(*icosphere(.1, 1))
    path = tmp_path / "auto.h5"
    kw = dict(solver="iterative", backend="numpy", adjoint=True, panel_indices=[0, 7],
              chief_points=[[0., 0., 0.]], chief_band=True, verbose=False, tol=1e-8)
    args = (mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
            [500, 1715], np.eye(3))
    solve_table(*args, path, precision="mixed", **kw)
    with h5py.File(path) as f:
        assert list(f["solver_krylov"][:]) == [b"gmres", b"lsqr"]
        assert f["solver_single_products"][0] > 0 and f["solver_single_products"][1] == 0
    ref = tmp_path / "double.h5"
    solve_table(*args, ref, precision="double", **kw)
    np.testing.assert_array_equal(load_table(path).p[..., 1], load_table(ref).p[..., 1])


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


def test_gpu_product_passes():
    from stl2bem.cuda_kernels import _product_blocks, product_passes

    for columns in range(1, 257):
        for args, cap in [((8, "analytic", 1), 17), ((16, "analytic", 1), 16),
                          ((8, "analytic", 7), 16), ((8, "centroid", 1), 16)]:
            parts = list(_product_blocks(columns, *args))
            assert len(parts) == product_passes(columns, *args) == (columns + cap - 1) // cap
            assert sum(width for width, _ in parts) == columns
            for width, fixed in parts:
                assert 1 <= width <= cap
                assert fixed == (cap == 17 and width in (8, 9, 16, 17))
    for columns, widths in [(26, [17, 9]), (32, [16, 16]), (33, [17, 16]), (34, [17, 17]),
                            (43, [17, 17, 9]), (49, [17, 16, 16])]:
        assert list(_product_blocks(columns, 8, "analytic", 1)) == [(w, True) for w in widths]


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
    centroid = estimate_cost(n_panel=17, integration="centroid", **kw)
    assert centroid["gpu_gb"] == generic["gpu_gb"]
    assert centroid["seconds"] < generic["seconds"]
    assert single["gpu_gb"] - generic["gpu_gb"] == pytest.approx(8 * 3e5 / 1e9)
    assert (estimate_cost(n_panel=18, **kw)["seconds"]
            < estimate_cost(n_panel=18, dyn_quad=7, **kw)["seconds"])


def test_estimate_cost_of_the_iterative_solver():
    """Memory O(N k) (linear in N) instead of O(N^2); the iterations are an estimate that grows with
    ka.
    """
    kw = dict(n_chief=20, n_doa=6840, n_freq=10, n_panel=8, doa_chunk=4096, gpu=True)
    it = [estimate_cost(n, solver="iterative", ka_max=10.0, **kw) for n in (20000, 40000, 80000)]
    assert it[0]["iterations_estimated"] and it[0]["adjoint"] and it[0]["columns"] == 8
    grow = [b["memory_gb"] - a["memory_gb"] for a, b in zip(it, it[1:])]
    assert grow[1] == pytest.approx(2 * grow[0], rel=0.05)  # linear in N
    # the block of directions (budget_mb of W b inputs, about three times that with the plane-wave
    # temporaries) and the Krylov vectors stay well below the dense matrix
    assert it[2]["memory_gb"] < 1.5 < estimate_cost(20000, **kw)["memory_gb"]
    assert it[1]["seconds"] > 3 * it[0]["seconds"]  # products cost N^2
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
    """Cap the block size at the direction count and use the supplied iteration count."""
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
    pts = _box_points(m, 8)
    out = {}
    for solver in ("direct", "iterative"):
        fn = tmp_path / f"{solver}.h5"
        kw = dict(solver="iterative", tol=1e-10) if solver == "iterative" else {}
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [1500.0], doa, str(fn),
                    receivers=rec, receiver_elements=w, chief_points=pts, backend="numpy",
                    precision="double", adjoint=adjoint, verbose=False, **kw)
        out[solver] = load_table(fn).p
    assert np.abs(out["iterative"] - out["direct"]).max() < 1e-6 * np.abs(out["direct"]).max()


@pytest.mark.parametrize("budget", [.001, 1.])
def test_surface_direction_chunks(tmp_path, monkeypatch, budget):
    """Receiver blocks and incident direction blocks have independent sizes."""
    m = mesh_from_arrays(*box(.1, .1, .1, 2))
    rec, weights, _ = surface_receivers(m.centroids[:4], m, verbose=False)
    grid = spherical_doa_grid(7, 3)[0][1::3]
    args = (m.verts, m.tris, m.centroids, m.normals, m.areas, [800.], grid)
    opts = dict(backend="numpy", precision="double", verbose=False, use_chief=False,
                receivers=rec, receiver_elements=weights, adjoint=False)
    solve_table(*args, tmp_path / "direct.h5", **opts)
    sizes = []
    solve = IterativeSystem.solve

    def record(system, rhs):
        sizes.append(rhs.shape[1])
        return solve(system, rhs)

    monkeypatch.setattr(IterativeSystem, "solve", record)
    solve_table(*args, tmp_path / "forward.h5", **opts, solver="iterative", tol=1e-9,
                doa_chunk=2, budget_mb=budget)
    assert sizes == ([1] * 7 if budget < 1 else [2, 2, 2, 1])
    np.testing.assert_allclose(load_table(tmp_path / "forward.h5").p,
                               load_table(tmp_path / "direct.h5").p, atol=1e-6)
