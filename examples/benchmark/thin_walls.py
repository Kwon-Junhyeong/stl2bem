"""Thin walls and the iterative solver: LSQR (CHIEF least squares) against GMRES (square CBIE) over
a frequency sweep.

For one gallery body: the iterative solver with krylov="lsqr" and krylov="gmres" (the GMRES run also
records the probe residual rho, how far its solution misses the CHIEF rows), and, unless
--no_direct, the direct solver with CHIEF points and with the CBIE alone. 8 surface receivers
(auto_panel_targets), 360 plane-wave directions, 20 CHIEF points requested, single precision, tol
1e-5, solves per receiver. Differences: max |p - p_ref| / max |p_ref| per frequency, p_ref the
direct CHIEF table (with --no_direct: the LSQR table). Appends to thin_walls.json.

    python examples/benchmark/thin_walls.py star 500:12500:2000
    python examples/benchmark/thin_walls.py mug 500:9500:500
    python examples/benchmark/thin_walls.py boat 500:9500:500
    python examples/benchmark/thin_walls.py bell 500:6500:500

(thin_walls.json: these runs on an idle GPU, with the direct solver as the reference on all four
bodies.)
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")


def main():
    sys.path.insert(0, ROOT)
    import h5py
    import numpy as np
    from stl2bem import (auto_panel_targets, build_mesh, chief_points, solve_table,
                         spherical_doa_grid)
    from stl2bem import surface_receivers
    from stl2bem.analysis import load_table

    name = sys.argv[1]
    f0, f1, df = (float(v) for v in sys.argv[2].split(":"))
    freqs = np.arange(f0, f1 + 1e-9, df)
    direct = "--no_direct" not in sys.argv
    m = build_mesh(os.path.join(ROOT, "examples", "gallery", "models", f"{name}.stl"),
                   units="mm", verbose=False)
    rec, w, _ = surface_receivers(auto_panel_targets(m, n=8), m, verbose=False)
    pts = chief_points(m, n=20, seed=0, use_gpu=False, verbose=False)
    doa = spherical_doa_grid(36, 10)[0]
    kw = dict(receivers=rec, receiver_elements=w, chief_points=pts, verbose=False, doa_chunk=360)
    runs = [("lsqr", dict(solver="iterative", krylov="lsqr")),
            ("gmres", dict(solver="iterative", krylov="gmres"))]
    if direct:
        runs = [("chief", {}), ("cbie", dict(use_chief=False, chief_points=None))] + runs
    tab, info = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for label, extra in runs:
            fn = os.path.join(tmp, f"{label}.h5")
            t0 = time.perf_counter()
            solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas, freqs, doa, fn,
                        **dict(kw, **extra))
            info[label] = {"seconds_total": time.perf_counter() - t0}
            tab[label] = load_table(fn).p
            if "solver" in extra:
                with h5py.File(fn) as f:
                    info[label].update(its=f["solver_iterations"][:].tolist(),
                                       rho=f["solver_chief_residual"][:].tolist(),
                                       thin=float(f.attrs["thin_fraction"]))
    ref = tab["chief"] if direct else tab["lsqr"]

    def d(a, b, i):
        return float(np.abs(a[:, :, i] - b[:, :, i]).max() / np.abs(b[:, :, i]).max())

    rows = []
    for i, f in enumerate(freqs):
        row = dict(body=name, N=len(m.tris), chief=len(pts), f=float(f), thin=info["gmres"]["thin"],
                   its_lsqr=info["lsqr"]["its"][i], its_gmres=info["gmres"]["its"][i],
                   rho=info["gmres"]["rho"][i], gmres_vs_chief=d(tab["gmres"], ref, i),
                   lsqr_vs_chief=d(tab["lsqr"], ref, i) if direct else 0.0)
        if direct:
            row.update(cbie_vs_chief=d(tab["cbie"], ref, i),
                       gmres_vs_cbie=d(tab["gmres"], tab["cbie"], i))
        rows.append(row)
        print(json.dumps(row), flush=True)
    path = os.path.join(HERE, "thin_walls.json")
    out = json.load(open(path)) if os.path.exists(path) else {"rows": [], "seconds_total": {}}
    out["rows"] = [r for r in out["rows"] if r["body"] != name] + rows
    out["seconds_total"][name] = {k: v["seconds_total"] for k, v in info.items()}
    json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
