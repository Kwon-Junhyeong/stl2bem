"""Resource estimates for boundary element solves."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from stl2bem import estimate_cost, mesh_from_arrays, solve_table, write_stl
from stl2bem.iterative import IterativeSystem
from stl2bem.run import main
from stl2bem.shapes import box, icosphere


@pytest.mark.parametrize("integration", ["auto", "unknown", None])
def test_cost_needs_explicit_integration(integration):
    with pytest.raises(ValueError, match="--dry_run"):
        estimate_cost(1280, 20, 256, 3, 2, 256, integration=integration)


@pytest.mark.parametrize("budget", [0., -1024., np.inf, np.nan, True, 1.e308])
def test_workspace_budget(tmp_path, budget):
    mesh = mesh_from_arrays(*icosphere(.1, 0))
    out = tmp_path / "table.h5"
    opts = dict(budget_mb=budget, solver="iterative", reuse_adjoint=True)
    with pytest.raises(ValueError, match="budget_mb"):
        estimate_cost(20, 0, 8, 2, 2, 64, itemsize=16, **opts)
    with pytest.raises(ValueError, match="budget_mb"):
        solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                    [900., 910.], np.eye(3), out, precision="double", **opts)
    if budget is not True:
        with pytest.raises(SystemExit, match="budget_mb"):
            main(["--stl", str(tmp_path / "mesh.stl"), "--units", "m", "--dry_run",
                  "--budget_mb", str(budget)])
    assert not out.exists()


def test_mixed_lsqr_estimates():
    opts = dict(solver="iterative", itemsize=16, reuse_adjoint=True, mixed=True)
    args = (1280, 20, 72, 8, 6, 64)
    with pytest.raises(ValueError, match="mixed precision"):
        estimate_cost(*args, krylov="lsqr", **opts)
    auto = estimate_cost(*args, krylov="auto", **opts)
    gmres = estimate_cost(*args, krylov="gmres", **opts)
    assert auto["nearfield_gb"] > gmres["nearfield_gb"]
    assert auto["history_bytes"] >= gmres["history_bytes"]


def test_gpu_workspace_by_device():
    from stl2bem.cuda_kernels import lsqr_layout, product_splits

    n, m = 20480, 20500
    assert product_splits(n, m, 128) == (52, 394)
    kw = dict(n_elem=n, n_chief=m-n, n_doa=65, n_freq=1, doa_chunk=4, adjoint=True,
              solver="iterative", gpu=True, krylov="lsqr")
    large = estimate_cost(**kw, n_panel=33, gpu_multiprocessors=128)
    small = estimate_cost(**kw, n_panel=33, gpu_multiprocessors=34)
    assert large["gpu_gb"] - small["gpu_gb"] == pytest.approx(8 * 17 * (52 - 14) * m / 1e9)
    with pytest.raises(ValueError, match="gpu_multiprocessors"):
        estimate_cost(**kw, n_panel=33, gpu_multiprocessors=0)
    tile, workspace = lsqr_layout(n, 8, 256.)
    assert tile == 768 and 16 * n * tile <= workspace <= 256 * 2**20
    assert lsqr_layout(n, 8, 8.) == (0, 0)
    paired = estimate_cost(**kw, n_panel=8, itemsize=16, budget_mb=256.)
    plain = estimate_cost(**kw, n_panel=8, itemsize=16, budget_mb=8.)
    assert paired["gpu_gb"] - plain["gpu_gb"] == pytest.approx((workspace - 16*16*3e5) / 1e9)


@pytest.mark.parametrize("solver, check", [("direct", False), ("iterative", False),
                                         ("iterative", True)])
@pytest.mark.parametrize("gpu", [False, True])
def test_pressure_buffer_in_host_memory(solver, check, gpu):
    def cost(directions):
        return estimate_cost(512, 20, directions, 1, 512, 128, itemsize=16, gpu=gpu,
                             solver=solver, check_pressure=check)

    small, large = cost(65160), cost(260281)
    extra = 8 * 512 * (260281 - 65160) / 1e9
    assert large["pressure_buffer_gb"] - small["pressure_buffer_gb"] == pytest.approx(extra)
    assert large["memory_gb"] - small["memory_gb"] == pytest.approx(0 if gpu else extra)
    assert large["gpu_gb"] == small["gpu_gb"]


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
    if solver == "direct":
        opts = dict(**options, formulation="burton-miller", correction_nnz=count)
        bm = estimate_cost(n, 0, 80, 1, 2, 64, **opts)
        corrected = estimate_cost(n, 0, 80, 1, 2, 64, integration="near", **opts)
        assert corrected["memory_gb"] - bm["memory_gb"] > near["memory_gb"] - plain["memory_gb"]
    with pytest.raises(ValueError, match="correction_nnz"):
        estimate_cost(n, 0, 80, 1, 2, 64, integration="near", correction_nnz=-1, **options)


@pytest.mark.parametrize("itemsize", [8, 16])
def test_gpu_product_time_by_quadrature(itemsize):
    def cost(order, method="analytic"):
        return estimate_cost(8112, 0, 216, 1, 6, 256, solver="iterative", krylov="gmres",
                             gpu=True, integration=method, dyn_quad=order, itemsize=itemsize)

    one, three, seven = (cost(q) for q in (1, 3, 7))
    assert one["seconds"] < three["seconds"] < seven["seconds"]
    extra = 8 * 8112 * 3 if itemsize == 8 else 0
    assert (three["gpu_gb"] - one["gpu_gb"]) * 1e9 == pytest.approx(2 * extra)
    assert (seven["gpu_gb"] - one["gpu_gb"]) * 1e9 == pytest.approx(6 * extra)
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


@pytest.mark.parametrize("gpu", [True, False])
def test_forward_correction_workspace(gpu):
    opts = dict(n_elem=5104, n_chief=0, n_doa=12, n_freq=1, n_panel=16, doa_chunk=8,
                solver="iterative", krylov="gmres", gpu=gpu, itemsize=8)
    plain = estimate_cost(**opts)
    assert not plain["adjoint"]
    assert plain["seconds"] == estimate_cost(**opts, tol=1.e-6)["seconds"]
    high = estimate_cost(**opts, dyn_quad=7)
    assert (high["memory_gb"] - plain["memory_gb"]) * 1e9 == pytest.approx(8 * 5104 * 18)
    near = estimate_cost(**opts, integration="near", correction_nnz=4500)
    assert (near["memory_gb"] - plain["memory_gb"]) * 1e9 == pytest.approx(4500 * (32 + 48))


@pytest.mark.parametrize("itemsize", [8, 16])
@pytest.mark.parametrize("receivers", [50000, 4000000])
def test_large_exterior_field(itemsize, receivers):
    from stl2bem.cuda_kernels import product_splits

    estimate = estimate_cost(80, 0, 16, 1, receivers, 16, itemsize=itemsize, solver="iterative",
                             adjoint=False, krylov="gmres", integration="near", correction_nnz=3600,
                             gpu=True, gpu_multiprocessors=34)
    k = estimate["columns"]
    split = product_splits(80, receivers, 34)[0]
    product = 16 * k * receivers
    partial = split * product if split > 1 else 0
    held = 24 * receivers + (itemsize + 16) * receivers * k
    assert estimate["gpu_gb"] * 1e9 >= 0.3e9 + held + max(partial, product)


def test_gmres_residual_product_per_cycle():
    kw = dict(n_elem=16592, n_chief=0, n_doa=216, n_freq=1, n_panel=6, doa_chunk=256,
              solver="iterative", krylov="gmres", gpu=True, itemsize=16, dyn_quad=3,
              budget_mb=256)
    end = IterativeSystem.restart(SimpleNamespace(N=kw["n_elem"], budget_mb=256), 6)
    before, at, after = [estimate_cost(iterations=n, **kw)["seconds"]
                         for n in (end - 1, end, end + 1)]
    assert after - at == pytest.approx(2 * (at - before))


@pytest.mark.parametrize("itemsize", [8, 16])
@pytest.mark.parametrize("budget, restart", [(140, 10), (256, 19), (512, 40), (1024, 60)])
@pytest.mark.parametrize("maxiter", [3, 1000])
def test_gmres_basis_and_conjugate(itemsize, budget, restart, maxiter):
    """Only the current vectors need conjugation, even for a full restart."""
    n, receivers = 100000, 8
    system = SimpleNamespace(N=n, budget_mb=budget)
    assert IterativeSystem.restart(system, receivers) == restart
    # Centroid products have no near blocks or quadrature corrections.
    kw = dict(n_elem=n, n_chief=0, n_doa=180, n_freq=1, n_panel=receivers, doa_chunk=8,
              itemsize=itemsize, solver="iterative", budget_mb=budget, maxiter=maxiter,
              integration="centroid")
    gmres = estimate_cost(krylov="gmres", **kw)
    lsqr = estimate_cost(krylov="lsqr", **kw)
    vector_bytes = 16 * n * receivers
    if maxiter < restart:
        basis = (maxiter + 1) * vector_bytes
    else:
        # A slow restart can use the remaining vectors for fewer receivers.
        capacity = int(budget * 2**20 // (16 * n))
        basis = min(61 * receivers, capacity) * 16 * n
    conjugate = vector_bytes
    assert gmres["gpu_gb"] * 1e9 >= basis
    correction = 0
    if itemsize == 8:
        geometry = 8 * 22 * n
        products = (16 - 8) * 16 * 300000
        phase = 8 * (3 * (n + 180 + receivers) + receivers)
        correction = geometry + 3 * vector_bytes + products + phase
    extra = (gmres["memory_gb"] - lsqr["memory_gb"]) * 1e9
    assert extra - correction == pytest.approx(basis + conjugate)


@pytest.mark.parametrize("gpu", [True, False])
@pytest.mark.parametrize("check_pressure", [True, False])
def test_estimate_automatic_krylov(gpu, check_pressure):
    kw = dict(n_elem=100000, n_doa=720, n_freq=1, n_panel=8, doa_chunk=64, itemsize=16,
              budget_mb=1024, solver="iterative", integration="centroid", gpu=gpu,
              check_pressure=check_pressure, adjoint="auto")
    auto = estimate_cost(**kw, n_chief=0, krylov="auto")
    assert auto == estimate_cost(**kw, n_chief=0, krylov="gmres")
    automatic = estimate_cost(**kw, n_chief=10, krylov="auto")
    both = [estimate_cost(**kw, n_chief=10, krylov=key) for key in ["gmres", "lsqr"]]
    for field in ("seconds", "gpu_gb", "memory_gb", "columns", "nearfield_gb"):
        assert automatic[field] == max(x[field] for x in both)
    with pytest.raises(ValueError, match="krylov"):
        estimate_cost(**kw, n_chief=0, krylov="gmeres")


@pytest.mark.parametrize("itemsize, receivers", [(8, 256), (16, 128)])
def test_gmres_receiver_blocks(itemsize, receivers):
    from stl2bem._cost import gmres_columns, gmres_restart

    n = 100000
    kw = dict(n_elem=n, n_chief=0, n_doa=1440, n_freq=1, n_panel=receivers, doa_chunk=256,
              itemsize=itemsize, solver="iterative", krylov="gmres", budget_mb=256)
    limited = estimate_cost(**kw)
    width = gmres_columns(n, receivers, 256, 1000)
    assert limited["adjoint"] and limited["columns"] == width == 15
    for start in range(0, receivers, width):
        k = min(width, receivers-start)
        assert 16 * n * k * (1 + gmres_restart(n, k, 256)) <= 256 * 2**20
    one = estimate_cost(**dict(kw, n_panel=width))
    assert limited["seconds"] > one["seconds"] * (receivers // width - 1)
    short = estimate_cost(**kw, maxiter=3)
    assert short["columns"] == (34 if itemsize == 8 else 32)


@pytest.mark.parametrize("gpu", [True, False])
def test_gmres_last_block_can_use_more_memory(gpu):
    """The final block can fit a longer restart and set the peak."""
    n = 65536
    kw = dict(n_elem=n, n_chief=0, n_doa=25, n_freq=1, n_panel=2, doa_chunk=13,
              itemsize=8, solver="iterative", adjoint=False, budget_mb=324, maxiter=38, gpu=gpu)
    gmres = estimate_cost(krylov="gmres", **kw)
    lsqr = estimate_cost(krylov="lsqr", **kw)
    assert gmres["columns"] == lsqr["columns"] == 13
    # Each vector occupies 1 MiB. The restart lengths are 23 and 26 respectively.
    first = 13 * (24 + 1) * 16 * n
    last = 12 * (27 + 1) * 16 * n - (160 * n + 32)
    assert last > first
    # Correction geometry and the working columns can outlive a restart.
    correction = 8 * n * 22 + 16 * 13 * (3 * n + 2)
    if gpu:
        # Double precision partial sums replace the single precision buffer.
        correction += (16 - 8) * 16 * 300000
    assert (gmres["memory_gb"] - lsqr["memory_gb"]) * 1e9 == pytest.approx(last + correction)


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


def test_cli_reports_gmres_receiver_blocks(tmp_path, capsys):
    v, t = icosphere(.1, 1)
    path = tmp_path / "sphere.stl"
    write_stl(path, v[t])
    basis = 16 * len(t) * 11
    args = ["--stl", str(path), "--units", "m", "--n_receivers", "8", "--receivers", "snap",
            "--solver", "iterative", "--backend", "numpy", "--no_chief", "--n_az", "24",
            "--n_el", "1", "--budget_mb", str(3 * basis / 2**20), "--fs", "2000",
            "--nfft", "2", "--solve_per", "receiver", "--dry_run"]
    assert main(args) == 0
    assert "8 receivers into 3 blocks of up to 3" in capsys.readouterr().out


def test_cli_includes_lsqr_after_probe(tmp_path, monkeypatch, capsys):
    from stl2bem import iterative, run

    v, t = icosphere(.1, 1)
    path = tmp_path / "sphere.stl"
    write_stl(path, v[t])
    methods = []

    def estimate(*args, **kw):
        info = estimate_cost(*args, **kw)
        methods.append(kw["krylov"])
        info["memory_gb"] = 3.5 if kw["krylov"] == "lsqr" else 1.
        return info

    monkeypatch.setattr(run, "estimate_cost", estimate)
    monkeypatch.setattr(iterative, "THIN_FRACTION", 0.)
    args = ["--stl", str(path), "--units", "m", "--solver", "iterative",
            "--n_chief", "3", "--backend", "numpy", "--fs", "6000", "--nfft", "2", "--dry_run"]
    assert main(args) == 0
    message = capsys.readouterr().out
    assert methods == ["gmres", "lsqr"]
    assert "RAM ~ 3.5 GB" in message and "includes LSQR" in message
    methods.clear()
    assert main(args + ["--krylov", "gmres"]) == 0
    assert methods == ["gmres"] and "RAM ~ 1.0 GB" in capsys.readouterr().out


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
    N = 10800
    fixed = (7 * 3 + 2) * 4 * N + 7 * 4 + 64 * N
    assert bm == pytest.approx(0.7 + (8 * N**2 + fixed + 1024 * N) / 1e9)
    assert 0.7 + 8 * N**2 / 1e9 < bm < chief


def test_estimate_cost_per_receiver_is_the_larger_phase():
    """The GPU releases the factors before applying the receiver rows to the source fields."""
    from stl2bem import estimate_cost
    kw = dict(n_chief=20, n_doa=11950, n_freq=1, n_panel=2, gpu=True, adjoint=True,
              incidence="point")
    N, M = 24000, 24020
    a, b = (estimate_cost(N, doa_chunk=c, **kw)["memory_gb"] for c in (256, 1024))

    def matrix_phase(n, m):
        qr = 4096 * (m + 256 + 2)
        geometry = 24 * (11950 + m + 2) + 12 * 22 * n
        return 0.7 + (8 * m * n + qr + 16 * 2 * n + geometry) / 1e9

    assert a == b == pytest.approx(matrix_phase(N, M))
    N, M = 15000, 15020
    c = estimate_cost(N, doa_chunk=4096, **kw)["memory_gb"]
    assert c == pytest.approx(matrix_phase(N, M))
    per_dir = estimate_cost(N, doa_chunk=4096, **{**kw, "adjoint": False})["memory_gb"]
    assert per_dir > c + 8 * M * 4096 / 1e9
    # A wide block on a smaller mesh can still exceed the space for factorization.
    small = estimate_cost(1000, doa_chunk=4096, **kw)["memory_gb"]
    fixed = 8 * 2 * 1020 + 24 * (1020 + 2 + 11950) + 12 * 22 * 1000
    block = 4096 * (8 * (1020 + 3 * 2) + 64)
    assert small == pytest.approx(0.7 + (fixed + block) / 1e9)
    cpu = estimate_cost(N, doa_chunk=4096, **{**kw, "gpu": False})["memory_gb"]
    factors = 16 * (M * N + 20**2)
    workspace = 16 * (64 * M + 20**2)
    assert cpu == pytest.approx(0.5 + (factors + workspace + 8 * 2 * 11950) / 1e9)


def test_gpu_point_source_block_budget():
    from stl2bem._cost import incident_columns

    kw = dict(n=4096, rows=4100, receivers=5, itemsize=16, budget_mb=16,
              limit=4096, incidence="point")
    columns = incident_columns(**kw, gpu=True)
    assert columns > incident_columns(**kw)
    room = 16 * 2**20 - 24 * (4100 + 5)
    assert columns == room // (16 * (4100 + 15) + 64)


@pytest.mark.parametrize("solver, check", [("direct", False), ("iterative", False),
                                           ("iterative", True)])
def test_point_source_check_once(solver, check):
    def cost(n):
        return estimate_cost(512, 3, 360, n, 2, 64, itemsize=16, gpu=False, adjoint=True,
                             incidence="point", solver=solver, check_pressure=check)

    one, two = cost(1), cost(2)
    assert one["source_check_seconds"] == two["source_check_seconds"] > 0.
    assert two["seconds"] == pytest.approx(2 * one["seconds"] - one["source_check_seconds"])


@pytest.mark.parametrize("size", [8, 16])
def test_cpu_direct_matrix_storage(size):
    n = 10000

    def peak(chief, formulation="chief"):
        cost = estimate_cost(n, chief, 32, 1, 2, 8, gpu=False, adjoint=True,
                             itemsize=size, formulation=formulation)
        return cost["memory_gb"] * 1e9 - 0.5e9 - 8 * 2 * 32

    assert peak(0) == pytest.approx((size + 1) * n**2)
    assert peak(0) <= peak(0, "burton-miller") <= size * n**2 + 256 * 2**20
    assert 16 * n * (n + 7) <= peak(7) < 17 * n**2
    assert peak(64) < 17 * n**2
    assert peak(65) >= 16 * n * (2 * n + 65)
    assert 64 * n**2 <= peak(2 * n) < 65 * n**2


@pytest.mark.parametrize("size", [8, 16])
def test_cpu_adjoint_field_storage(size):
    n, m, r, d = 640, 660, 640, 641
    cost = estimate_cost(n, m - n, d, 1, r, 2, gpu=False, adjoint=True, itemsize=size)
    factor = 16 * (n * m + (m - n)**2)
    rows = size * r * n + 32 * r * m
    assert cost["memory_gb"] == pytest.approx(0.5 + (factor + rows + 8 * r * d) / 1e9)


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


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32])
def test_quadrature_count_in_memory_estimate(dtype):
    def memory(q):
        return estimate_cost(944, 0, 216, 4, 4, 216, itemsize=16, gpu=False,
                             budget_mb=256, dyn_quad=q)["memory_gb"]

    assert memory(dtype(1)) == memory(1)


@pytest.mark.parametrize("solver", ["direct", "iterative"])
@pytest.mark.parametrize("dtype, pairs", [(np.int8, 100), (np.uint16, 4000)])
def test_small_integer_cost_inputs(solver, dtype, pairs):
    def cost(cast):
        return estimate_cost(80, 3, 10, 200, 3, 10, n_free=cast(1), itemsize=16, gpu=False,
                             integration="near", correction_nnz=cast(pairs), solver=solver,
                             krylov="gmres", maxiter=cast(10), nearfield_nnz=cast(pairs))

    assert cost(dtype) == cost(int)


@pytest.mark.parametrize("limit", [0, -1, 1.9, True, np.bool_(True)])
def test_cost_rejects_invalid_iteration_limit(limit):
    with pytest.raises(ValueError, match="maxiter"):
        estimate_cost(80, 2, 8, 2, 3, 8, solver="iterative", maxiter=limit)


@pytest.mark.parametrize("chief", [0, 20, 100])
def test_cpu_factor_memory(chief):
    def estimate(n, workers):
        return estimate_cost(1200, chief, 72, n, 4, 32, itemsize=16, gpu=False,
                             frequency_workers=workers, n_free=1)

    single = estimate(12, 1)
    triple = estimate(12, 3)
    assert triple["memory_gb"] >= single["memory_gb"] + 2 * 16 * 1200**2 / 1e9
    assert triple["seconds"] == single["seconds"]
    assert estimate(3, 3)["memory_gb"] == estimate(3, 1)["memory_gb"]
    with pytest.raises(ValueError, match="frequency_workers"):
        estimate_cost(1200, chief, 72, 12, 4, 32, gpu=True, frequency_workers=2)


@pytest.mark.parametrize("quad", [1, 3])
def test_cpu_band_memory(quad):
    n = 33
    matrix = 16 * n * n
    settings = dict(n_elem=n, n_chief=0, n_doa=8, n_panel=2, doa_chunk=8,
                    gpu=False, itemsize=16, dyn_quad=quad)
    single = estimate_cost(**settings, n_freq=1)
    assert "band_bytes" not in single
    full = estimate_cost(**settings, n_freq=5, cpu_band_threads=1)
    assert full["band_slots"] == 4
    assert full["memory_gb"] == pytest.approx(single["memory_gb"] + full["band_bytes"] / 1e9,
                                              abs=1e-12)
    minimum = full["band_bytes"] - 3 * matrix
    limited = estimate_cost(**settings, n_freq=5, cpu_band_threads=1, budget_mb=minimum / 2**20)
    assert limited["band_slots"] == 1
    assert limited["band_bytes"] == minimum
    assert limited["seconds"] == full["seconds"]
    with pytest.raises(ValueError, match="budget_mb"):
        estimate_cost(**settings, n_freq=5, cpu_band_threads=1, budget_mb=(minimum - 1) / 2**20)
    dc = estimate_cost(**settings, n_freq=1, n_free=1, cpu_band_threads=1, budget_mb=1e-6)
    assert dc["band_slots"] == dc["band_bytes"] == dc["seconds"] == 0


def test_band_estimate_without_extension(monkeypatch):
    monkeypatch.setitem(sys.modules, "stl2bem._native_band", None)
    for n in (31, 32, 33):
        cost = estimate_cost(n, 2, 4, 8, 2, 4, itemsize=16, gpu=False, cpu_band_threads=1,
                             dyn_quad=3)
        padded = 32 if n <= 32 else 64
        assert cost["band_bytes"] == 64 + 64 * n * padded + 4 * 16 * n**2


@pytest.mark.parametrize("options", [
    {"cpu_band_threads": 0}, {"cpu_band_threads": 65}, {"cpu_band_threads": np.bool_(True)},
    {"frequency_workers": 2}, {"gpu": True}, {"itemsize": 8}, {"mixed": True},
    {"incidence": "point"}, {"integration": "centroid"}, {"dyn_quad": 7},
    {"solver": "iterative"}, {"formulation": "burton-miller"},
])
def test_cpu_band_cost_options(options):
    settings = dict(gpu=False, itemsize=16, cpu_band_threads=1)
    settings.update(options)
    with pytest.raises(ValueError, match="cpu_band_threads"):
        estimate_cost(32, 0, 8, 3, 2, 8, **settings)
