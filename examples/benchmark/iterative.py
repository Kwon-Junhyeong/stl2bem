"""Benchmark of the iterative solver: time, memory and agreement against the direct solver, and
large meshes.

Bodies: a rigid sphere of radius 0.1 m meshed as a cube sphere (cs<n>: 12 n^2 triangles), or a
gallery model by name (star, boat, ...). 8 microphones on the surface (random points of the exact
sphere, projected; gallery: auto_panel_targets), 6,840 plane-wave directions (1 degree in azimuth x
10 degrees in elevation), 20 CHIEF points, single precision, solves per receiver, tol 1e-5. Every
mesh and solver runs in its own process. Times are per frequency (one solve_table call per frequency
after a warm-up), the near-field setup is timed separately. GPU memory is the peak of CuPy's memory
pool (arrays in use, without the CUDA context of the process).
Agreement: max |p_iterative - p_direct| / max |p_direct| over the table; sphere error:
mean |p - p_exact| / mean |p_exact| against the series solution at the exact microphone positions.

    python examples/benchmark/iterative.py --mesh cs20,cs29 --freqs 1000,1715,2453,4000
    python examples/benchmark/iterative.py --mesh star,boat --freqs 1000,4000,8000
    python examples/benchmark/iterative.py --mesh cs70,cs130 --freqs 1715,4000 --solvers iterative

(results_iterative.json: these runs with --pool_limit_gb 1.1 on an idle GPU.)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
A_SPHERE = 0.1


def cube_sphere(n, a=A_SPHERE):
    import numpy as np
    from stl2bem.shapes import box
    v, t = box(2.0, 2.0, 2.0, n)
    v = np.tan(np.pi / 4 * v)  # equiangular: more uniform elements
    return a * v / np.linalg.norm(v, axis=1, keepdims=True), t


def load(name):
    import numpy as np
    from stl2bem import auto_panel_targets, build_mesh, mesh_from_arrays
    if name.startswith("cs"):
        mesh = mesh_from_arrays(*cube_sphere(int(name[2:])))
        mics = np.random.default_rng(0).normal(size=(8, 3))
        return mesh, A_SPHERE * mics / np.linalg.norm(mics, axis=1, keepdims=True), True
    mesh = build_mesh(os.path.join(ROOT, "examples", "gallery", "models", f"{name}.stl"),
                      units="mm", verbose=False)
    return mesh, auto_panel_targets(mesh, n=8), False


def child(args):
    """One mesh and one solver: a table per frequency in args.tmp, timings in
    args.tmp/<solver>.json.
    """
    sys.path.insert(0, ROOT)
    import numpy as np
    import cupy as cp
    from stl2bem import (chief_points, mesh_from_arrays, rigid_sphere, solve_table,
                         spherical_doa_grid)
    from stl2bem import surface_receivers
    from stl2bem.analysis import load_table
    from stl2bem.backend import Backend
    from stl2bem.iterative import NEARFIELD_RADIUS, NearFieldILU, mean_edge, nearfield_pairs
    from stl2bem.kernels import Elements
    pool = cp.get_default_memory_pool()
    if args.pool_limit_gb:
        pool.set_limit(int(args.pool_limit_gb * 1e9))
    peak = [0]

    def malloc(size):                                                   # peak of the arrays in use
        mem = pool.malloc(size)
        peak[0] = max(peak[0], pool.used_bytes())
        return mem
    cp.cuda.set_allocator(malloc)
    doa, _, _ = spherical_doa_grid(360, 19)
    kw = dict(backend="cupy", verbose=False, solver=args.solver, tol=args.tol,
              doa_chunk=args.doa_chunk, budget_mb=args.budget_mb)
    small = mesh_from_arrays(*cube_sphere(6))  # warm-up: kernels compiled, libraries loaded
    rec, w, _ = surface_receivers(small.verts[:8] * 1.0, small, verbose=False)
    solve_table(small.verts, small.tris, small.centroids, small.normals, small.areas, [1000.0], doa,
                os.path.join(args.tmp, "warm.h5"), receivers=rec, receiver_elements=w,
                chief_points=chief_points(small, n=4, seed=0, use_gpu=False, verbose=False), **kw)
    mesh, mics, sphere = load(args.mesh)
    rec, w, _ = surface_receivers(mics, mesh, verbose=False)
    pts = chief_points(mesh, n=20, seed=0, use_gpu=False, verbose=False)
    out = []
    for f in args.freqs:
        fn = os.path.join(args.tmp, f"{args.solver}_{f:g}.h5")
        pool.free_all_blocks()
        peak[0] = pool.used_bytes()
        t0 = time.perf_counter()
        solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas, [f], doa, fn,
                    receivers=rec, receiver_elements=w, chief_points=pts, **kw)
        sec = time.perf_counter() - t0
        rec_out = dict(mesh=args.mesh, elements=len(mesh.tris), chief=len(pts), freq=f,
                       solver=args.solver, seconds=sec, gpu_pool_peak_gb=peak[0] / 1e9,
                       f_valid=343.0 / (6 * mesh.info["edge_max_m"]))
        k = 2 * np.pi * f / 343.0
        if sphere:
            rec_out["ka"] = k * A_SPHERE
            ref = rigid_sphere(k, A_SPHERE, mics, doa)
            rec_out["error_vs_exact"] = float(np.abs(load_table(fn).p[:, :, 0] - ref).mean()
                                              / np.abs(ref).mean())
        if args.solver == "iterative":
            import h5py
            with h5py.File(fn) as h:
                rec_out.update(iterations=int(h["solver_iterations"][0]),
                               residual=float(h["solver_residual"][0]),
                               products=int(h["solver_products"][0]),
                               converged=bool(h["solver_converged"][0]))
            bk = Backend("cupy")
            el = Elements(bk, mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                          real_dtype=np.float32)
            t0 = time.perf_counter()
            pairs = nearfield_pairs(mesh.centroids,
                                    NEARFIELD_RADIUS * mean_edge(mesh.verts, mesh.tris))
            P = NearFieldILU(k, el, pairs, np.complex64)
            rec_out.update(setup_seconds=time.perf_counter() - t0, nearfield_per_row=P.nnz_per_row,
                           ilu_fill=P.fill)
            del el, P
        out.append(rec_out)
        print(json.dumps(rec_out), flush=True)
    json.dump({"machine": machine(), "rows": out},
              open(os.path.join(args.tmp, f"{args.solver}.json"), "w"))


def machine():
    import cupy as cp
    cpu = platform.processor()
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return {"gpu": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), "cpu": cpu,
            "python": platform.python_version(), "cupy": cp.__version__}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", default="cs20,cs29")
    ap.add_argument("--freqs", default="1000,1715,2453,4000")
    ap.add_argument("--solvers", default="direct,iterative")
    ap.add_argument("--tol", type=float, default=1e-5)
    ap.add_argument("--doa_chunk", type=int, default=1024)
    ap.add_argument("--budget_mb", type=float, default=256.0)
    ap.add_argument("--pool_limit_gb", type=float, default=None,
                    help="limit of CuPy's memory pool (shared GPU)")
    ap.add_argument("--note", default="",
                    help="test conditions to record, e.g. other jobs on the GPU")
    ap.add_argument("--out", default=os.path.join(HERE, "results_iterative.json"))
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--solver", help=argparse.SUPPRESS)
    ap.add_argument("--tmp", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        args.freqs = [float(f) for f in args.freqs.split(",")]
        return child(args)
    sys.path.insert(0, ROOT)
    import numpy as np
    from stl2bem.analysis import load_table
    results = json.load(open(args.out)) if os.path.exists(args.out) else {"cases": []}
    if args.note:
        results["note"] = args.note
    for mesh in args.mesh.split(","):
        with tempfile.TemporaryDirectory() as tmp:
            rows = {}
            for solver in args.solvers.split(","):
                cmd = [sys.executable, os.path.abspath(__file__), "--child", "--mesh", mesh,
                       "--solver", solver, "--freqs", args.freqs, "--tol", str(args.tol),
                       "--doa_chunk", str(args.doa_chunk),
                       "--budget_mb", str(args.budget_mb),
                       "--tmp", tmp] + (["--pool_limit_gb", str(args.pool_limit_gb)]
                                        if args.pool_limit_gb else [])
                subprocess.run(cmd, check=True)                 # one GPU process at a time
                res = json.load(open(os.path.join(tmp, f"{solver}.json")))
                rows[solver] = res["rows"]
                results["machine"] = res["machine"]
            if "direct" in rows and "iterative" in rows:
                for r in rows["iterative"]:
                    a = load_table(os.path.join(tmp, f"iterative_{r['freq']:g}.h5")).p
                    b = load_table(os.path.join(tmp, f"direct_{r['freq']:g}.h5")).p
                    r["agreement_vs_direct"] = float(np.abs(a - b).max() / np.abs(b).max())
            for solver_rows in rows.values():
                results["cases"] += solver_rows
        json.dump(results, open(args.out, "w"), indent=1)
    print(f"saved {os.path.basename(args.out)}")


if __name__ == "__main__":
    main()
