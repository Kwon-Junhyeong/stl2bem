"""Resource estimates for boundary element solves."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from stl2bem import estimate_cost, mesh_from_arrays, solve_table, write_stl
from stl2bem.iterative import IterativeSystem
from stl2bem.run import main
from stl2bem.shapes import box, icosphere


@pytest.mark.parametrize("gpu", [False, True])
@pytest.mark.parametrize("chief", [0, 20])
def test_mixed_memory_comparison(gpu, chief):
    args = (10000, chief, 216, 4, 6, 256)
    opts = dict(gpu=gpu, itemsize=16, adjoint=True, integration="near")
    double = estimate_cost(*args, **opts)
    mixed = estimate_cost(*args, **opts, mixed=True)
    if gpu or not chief:
        assert mixed["double_memory_gb"] == double["memory_gb"]
        assert mixed["memory_gb"] > mixed["double_memory_gb"]
    else:
        assert mixed == double


@pytest.mark.parametrize("solver", ["direct", "iterative"])
@pytest.mark.parametrize("gpu", [False, True])
def test_near_memory_estimate(solver, gpu):
    from stl2bem.kernels import count_correction_pairs

    m = mesh_from_arrays(*box(.2, .1, .02, 2))
    probes = np.array([[0., 0., .011], [2., 0., 0.]])
    n = len(m.tris)
    count = count_correction_pairs(m, probes)
    assert 0 < count < n * (n + len(probes))
    options = dict(solver=solver, gpu=gpu, itemsize=16)
    plain = estimate_cost(n, 0, 80, 1, 2, 64, **options)
    near = estimate_cost(n, 0, 80, 1, 2, 64, integration="near", correction_nnz=count,
                         **options)
    assert near["memory_gb"] > plain["memory_gb"]
    assert (near["gpu_gb"] > plain["gpu_gb"]) == gpu
    with pytest.raises(ValueError, match="correction_nnz"):
        estimate_cost(n, 0, 80, 1, 2, 64, integration="near", correction_nnz=-1, **options)


@pytest.mark.parametrize("itemsize", [8, 16])
def test_gpu_product_time_by_quadrature(itemsize):
    def cost(order, method="analytic"):
        return estimate_cost(8112, 0, 216, 1, 6, 256, solver="iterative", krylov="gmres",
                             gpu=True, integration=method, dyn_quad=order, itemsize=itemsize)

    one, three, seven = (cost(q) for q in (1, 3, 7))
    assert one["seconds"] < three["seconds"] < seven["seconds"]
    assert one["gpu_gb"] == three["gpu_gb"] == seven["gpu_gb"]
    assert cost(3, "near")["seconds"] == three["seconds"]
    assert cost(7, "centroid") == cost(1, "centroid")
    with pytest.raises(ValueError, match="dyn_quad"):
        cost(2)


@pytest.mark.parametrize("gpu", [True, False])
def test_gmres_single_geometry(gpu):
    kw = dict(n_elem=4200, n_chief=0, n_doa=216, n_freq=7, n_panel=6, doa_chunk=256,
              solver="iterative", krylov="gmres", gpu=gpu, itemsize=16, dyn_quad=3)
    high = estimate_cost(**kw)
    mixed = estimate_cost(**kw, mixed=True)
    assert mixed["memory_gb"] > high["memory_gb"]
    assert mixed["seconds"] == high["seconds"]


def test_gmres_residual_product_per_cycle():
    kw = dict(n_elem=16592, n_chief=0, n_doa=216, n_freq=1, n_panel=6, doa_chunk=256,
              solver="iterative", krylov="gmres", gpu=True, itemsize=16, dyn_quad=3,
              budget_mb=256)
    end = IterativeSystem.restart(SimpleNamespace(N=kw["n_elem"], budget_mb=256), 6)
    before, at, after = [estimate_cost(iterations=n, **kw)["seconds"]
                         for n in (end - 1, end, end + 1)]
    assert after - at == pytest.approx(2 * (at - before))


@pytest.mark.parametrize("itemsize", [8, 16])
@pytest.mark.parametrize("budget, restart", [(128, 10), (256, 19), (512, 40), (1024, 60)])
@pytest.mark.parametrize("maxiter", [3, 1000])
def test_gmres_basis_and_conjugate(itemsize, budget, restart, maxiter):
    """GMRES allocates a full basis even when maxiter ends the first cycle early."""
    n, receivers = 100000, 8
    system = SimpleNamespace(N=n, budget_mb=budget)
    assert IterativeSystem.restart(system, receivers) == restart
    kw = dict(n_elem=n, n_chief=0, n_doa=180, n_freq=1, n_panel=receivers, doa_chunk=8,
              itemsize=itemsize, solver="iterative", budget_mb=budget, maxiter=maxiter)
    gmres = estimate_cost(krylov="gmres", **kw)
    lsqr = estimate_cost(krylov="lsqr", **kw)
    vector_bytes = 16 * n * receivers
    basis = (restart + 1) * vector_bytes
    conjugate = min(restart, maxiter) * vector_bytes
    assert gmres["gpu_gb"] * 1e9 >= basis
    assert (gmres["memory_gb"] - lsqr["memory_gb"]) * 1e9 == pytest.approx(basis + conjugate)


def test_gmres_last_block_can_use_more_memory():
    """Nine columns allow a longer restart than ten and can set the peak."""
    n = 65536
    kw = dict(n_elem=n, n_chief=0, n_doa=19, n_freq=1, n_panel=2, doa_chunk=10,
              itemsize=8, solver="iterative", adjoint=False, budget_mb=219)
    gmres = estimate_cost(krylov="gmres", **kw)
    lsqr = estimate_cost(krylov="lsqr", **kw)
    assert gmres["columns"] == lsqr["columns"] == 10
    # Each vector occupies 1 MiB. The restart lengths are 20 and 23 respectively.
    first = 10 * (21 + 20) * 16 * n
    last = 9 * (24 + 23) * 16 * n - (160 * n + 32)
    assert last > first
    assert (gmres["memory_gb"] - lsqr["memory_gb"]) * 1e9 == pytest.approx(last)


@pytest.mark.parametrize("gpu, integration", [(True, "analytic"), (False, "centroid")])
def test_estimate_without_cpu_kernels(gpu, integration, monkeypatch):
    monkeypatch.setitem(sys.modules, "stl2bem.cpu_kernels", None)
    estimate_cost(512, 0, 90, 1, 4, 8, solver="iterative", gpu=gpu, integration=integration)


@pytest.mark.parametrize("precision, columns", [("single", 3), ("double", 2)])
def test_cli_reports_gmres_block_width(tmp_path, monkeypatch, capsys, precision, columns):
    v, t = box(.1, .1, .1, 1)
    path = tmp_path / "box.stl"
    write_stl(path, v[t])
    widths = []
    solve = IterativeSystem.solve

    def record_width(system, rhs):
        assert system.krylov == "gmres"
        widths.append(rhs.shape[1])
        return solve(system, rhs)

    monkeypatch.setattr(IterativeSystem, "solve", record_width)
    # A block of three columns needs 12192 bytes in single precision and 13440 in double.
    args = ["--stl", str(path), "--units", "m", "--n_receivers", "2", "--receivers", "snap",
            "--n_az", "5", "--n_el", "3", "--fs", "2000", "--nfft", "2", "--no_chief",
            "--solver", "iterative", "--integration", "centroid", "--backend", "numpy",
            "--precision", precision, "--budget_mb", str(12600 / 2 ** 20), "--doa_chunk", "10",
            "--solve_per", "direction", "--out", str(tmp_path / "table.h5")]
    assert main(args) == 0
    assert f"{columns} column(s) per solve" in capsys.readouterr().out
    assert widths == [min(columns, 15 - start) for start in range(0, 15, columns)]


def test_estimate_cost_picks_the_solve_like_solve_table():
    from stl2bem import estimate_cost
    # 8 receivers, 6,840 directions: per receiver; 8 x 10,800 rows over a 0.5 MB budget, or more
    # receivers than directions: per direction
    assert estimate_cost(10800, 20, 6840, 2, 8, 4096, gpu=True)["adjoint"]
    assert not estimate_cost(10800, 20, 6840, 2, 8, 4096, gpu=True, budget_mb=0.5)["adjoint"]
    assert not estimate_cost(10800, 20, 6840, 2, 7000, 4096, gpu=True)["adjoint"]
    # blocks of 256 directions: the matrix phase sets the peak for both formulations
    chief = estimate_cost(10800, 20, 6840, 2, 8, 256, gpu=True)["memory_gb"]
    bm = estimate_cost(10800, 20, 6840, 2, 8, 256, gpu=True,
                       formulation="burton-miller")["memory_gb"]
    N = 10800  # Burton-Miller: + 8 N^2 (hypersingular matrix), no CHIEF rows, no QR workspace
    assert np.isclose(bm - chief, (8 * N * N - 8 * 20 * N - 4096 * (N + 20)) / 1e9)


def test_estimate_cost_per_receiver_is_the_larger_phase():
    """Per receiver, solve_table frees the factorized matrix before it evaluates the directions, so
    the memory estimate is the larger of the two phases, not their sum: at 24,000 elements and point
    sources in blocks of 256 or 1,024 the matrix phase (the same for both blocks), at 15,000
    elements and blocks of 4,096 point sources the direction phase (POINT_FIELD_BYTES per entry).
    Per direction both stay allocated together.
    """
    from stl2bem import estimate_cost
    from stl2bem.bem_core import POINT_FIELD_BYTES
    kw = dict(n_chief=20, n_doa=11950, n_freq=1, n_panel=2, gpu=True, adjoint=True,
              incidence="point")
    N, M = 24000, 24020
    a, b = (estimate_cost(N, doa_chunk=c, **kw)["memory_gb"] for c in (256, 1024))
    assert a == b == pytest.approx(0.7 + (8 * M * N + 4096 * M + 16 * 2 * N) / 1e9)
    N, M = 15000, 15020
    c = estimate_cost(N, doa_chunk=4096, **kw)["memory_gb"]
    assert c == pytest.approx(0.7 + (8 * 2 * M + POINT_FIELD_BYTES * N * 4096) / 1e9)
    per_dir = estimate_cost(N, doa_chunk=4096, **{**kw, "adjoint": False})["memory_gb"]
    assert per_dir > c + 8 * M * N / 1e9
    # CPU: the factorization (single-precision matrix, its double-precision copy and Gram matrix) or
    # the directions
    cpu = estimate_cost(N, doa_chunk=4096, **{**kw, "gpu": False})["memory_gb"]
    assert cpu == pytest.approx(0.5 + (8 * M * N + 32 * N * N + 16 * 2 * N + 8 * 2 * 11950) / 1e9)


def test_estimate_and_solve_table_agree_at_the_budget_boundary(tmp_path):
    """Per receiver while the R x N rows fit budget_mb, per direction just below it: estimate_cost
    and solve_table make the same choice.
    """
    import h5py
    from stl2bem import estimate_cost
    m = mesh_from_arrays(*icosphere(0.05, 1))
    rec = np.array([[0.1, 0.0, 0.0], [0.0, 0.1, 0.0]])
    doa = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    need_mb = len(rec) * len(m.tris) * 8 / 2 ** 20
    for budget, expect in ((need_mb, True), (need_mb * (1 - 1e-6), False)):
        fn = tmp_path / f"b{expect}.h5"
        solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, [500.0], doa, str(fn),
                    receivers=rec, use_chief=False, backend="numpy", verbose=False,
                    budget_mb=budget)
        with h5py.File(fn) as f:
            assert bool(f.attrs["adjoint"]) == expect
        assert estimate_cost(len(m.tris), 0, len(doa), 1, len(rec), 4096, gpu=False,
                             budget_mb=budget)["adjoint"] == expect


@pytest.mark.parametrize("gpu", [True, False])
def test_mixed_precision_storage(gpu):
    n = 4200
    args = n, 0, 48, 10, 4, 8
    with pytest.raises(ValueError, match="itemsize"):
        estimate_cost(*args, gpu=gpu, itemsize=8, mixed=True)
    with pytest.raises(ValueError, match="check_pressure"):
        estimate_cost(*args, gpu=gpu, itemsize=16, solver="iterative", mixed=True,
                      check_pressure=True)
    base = estimate_cost(*args, gpu=gpu, itemsize=16)
    cost = estimate_cost(*args, gpu=gpu, itemsize=16, mixed=True)
    assert cost["memory_gb"] * 1e9 >= (.7e9 if gpu else .5e9) + 24 * n**2
    assert cost["seconds"] == base["seconds"]
    assert cost["file_mb"] == base["file_mb"]


@pytest.mark.parametrize("gpu", [True, False])
def test_qr_refinement_storage(gpu):
    n, nc = 5800, 80
    args = n, nc, 180, 1, 4, 8
    full = estimate_cost(*args, itemsize=16, gpu=gpu, adjoint=True)
    refined = estimate_cost(*args, itemsize=16, gpu=gpu, adjoint=True, mixed=True)
    if gpu:
        assert refined["memory_gb"] * 1e9 >= .7e9 + 24 * (n + nc) * n
    else:
        assert refined == full
