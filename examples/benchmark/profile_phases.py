"""Where the time of one frequency goes: assembly, factorization, the solves for the directions, the
incident fields and the rest (receiver rows times the solution, copies, writing), on the body of the
benchmark.

Body: the 30 x 20 x 15 cm box of run.py with n x n squares per face (12 n^2 triangles),
8 microphones on the surface, 20 CHIEF points. The functions of each phase are wrapped with timers
(on the GPU with a device synchronization before and after every call); "rest" is the total minus
the timed phases. One frequency (1 kHz) after a warm-up.
"solves" are the solves per direction, or with one solve per receiver (--solve_per receiver, the
default "auto" here) the transposed solves; the products W b are then in "rest".

    python examples/benchmark/profile_phases.py --backend cupy --n 20,25,30 --directions 6840,65160
    python examples/benchmark/profile_phases.py --backend numpy --n 20,25 --directions 6840,65160
        --solve_per direction
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

import numpy as np  # noqa: E402

import stl2bem.backend as B  # noqa: E402
import stl2bem.bem_core as core  # noqa: E402
from stl2bem import (chief_points, mesh_from_arrays, spherical_doa_grid,  # noqa: E402
                     surface_receivers)
from stl2bem.shapes import box  # noqa: E402

GRIDS = {6840: (360, 19), 65160: (360, 181)}
T = {}
SYNC = [lambda: None]


def timed(name_of, fn):
    def wrap(*a, **k):
        SYNC[0]()
        t0 = time.perf_counter()
        out = fn(*a, **k)
        SYNC[0]()
        key = name_of(*a, **k)
        T[key] = T.get(key, 0.0) + time.perf_counter() - t0
        return out
    return wrap


def rows_kind(k, pts, *a, **kw):
    """double_layer(k, points, ...): the matrix (the only call with exclude_self), the 8 receiver
    rows or the CHIEF rows.
    """
    if kw.get("exclude_self"):
        return "assembly: matrix"
    return "assembly: receiver rows" if len(pts) == 8 else "assembly: CHIEF rows"


def install(backend):
    if backend == "cupy":
        import cupy
        SYNC[0] = cupy.cuda.runtime.deviceSynchronize
    core.double_layer = timed(rows_kind, core.double_layer)
    core.hypersingular = timed(lambda *a, **k: "assembly: matrix", core.hypersingular)
    core.plane_waves = timed(lambda *a, **k: "incident fields", core.plane_waves)
    core.plane_waves_dn = timed(lambda *a, **k: "incident fields", core.plane_waves_dn)
    for m in ("lstsq_factor", "lu_factor"):
        setattr(B.Backend, m, timed(lambda *a, **k: "factorization", getattr(B.Backend, m)))
    for m in ("lstsq_solve", "lu_solve", "lstsq_adjoint", "lu_adjoint"):
        setattr(B.Backend, m, timed(lambda *a, **k: "solves", getattr(B.Backend, m)))


def run(mesh, doa, freqs, backend, fn, adjoint="auto"):
    rng = np.random.default_rng(0)
    mics = mesh.verts[rng.choice(len(mesh.verts), 8, replace=False)] * 1.0
    rec, w, _ = surface_receivers(mics, mesh, verbose=False)
    pts = chief_points(mesh, n=20, seed=0, use_gpu=(backend == "cupy"), verbose=False)
    T.clear()
    SYNC[0]()
    t0 = time.perf_counter()
    core.solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas, freqs, doa,
                     fn, receivers=rec, receiver_elements=w, chief_points=pts, backend=backend,
                     verbose=False, adjoint=adjoint)
    SYNC[0]()
    total = time.perf_counter() - t0
    out = {k: v / len(freqs) for k, v in sorted(T.items())}
    out["rest"] = total / len(freqs) - sum(out.values())
    out["total"] = total / len(freqs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="numpy")
    ap.add_argument("--n", default="20,30")
    ap.add_argument("--directions", default="6840,65160")
    ap.add_argument("--solve_per", default="auto", choices=["auto", "receiver", "direction"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    adjoint = {"auto": "auto", "receiver": True, "direction": False}[args.solve_per]
    install(args.backend)
    res = []
    with tempfile.TemporaryDirectory() as tmp:
        run(mesh_from_arrays(*box(0.3, 0.2, 0.15, 4)), spherical_doa_grid(36, 5)[0], [500.0],
            args.backend, os.path.join(tmp, "w.h5"))  # warm-up
        for n in (int(v) for v in args.n.split(",")):
            mesh = mesh_from_arrays(*box(0.3, 0.2, 0.15, n))
            for d in (int(v) for v in args.directions.split(",")):
                doa = spherical_doa_grid(*GRIDS[d])[0]
                r = run(mesh, doa, [1000.0], args.backend, os.path.join(tmp, "p.h5"), adjoint)
                os.remove(os.path.join(tmp, "p.h5"))
                r.update(backend=args.backend, elements=len(mesh.tris), directions=len(doa),
                         solve_per=args.solve_per)
                res.append(r)
                print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                                  for k, v in r.items()}), flush=True)
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
