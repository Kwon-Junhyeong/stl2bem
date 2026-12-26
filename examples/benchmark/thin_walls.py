"""Compare LSQR and GMRES over a frequency sweep on a thin-walled body.

The relative error is max |p - p_ref| / max |p_ref| at each frequency.
The reference is the direct CHIEF solution or LSQR when direct solves are disabled.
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

    def d(a, b, i):
        return float(np.abs(a[:, :, i] - b[:, :, i]).max() / np.abs(b[:, :, i]).max())

    rows = []
    for i, f in enumerate(freqs):
        row = dict(body=name, N=len(m.tris), chief=len(pts), f=float(f), thin=info["gmres"]["thin"],
                   its_lsqr=info["lsqr"]["its"][i], its_gmres=info["gmres"]["its"][i],
                   rho=info["gmres"]["rho"][i])
        if direct:
            row.update(gmres_vs_chief=d(tab["gmres"], tab["chief"], i),
                       lsqr_vs_chief=d(tab["lsqr"], tab["chief"], i),
                       cbie_vs_chief=d(tab["cbie"], tab["chief"], i),
                       gmres_vs_cbie=d(tab["gmres"], tab["cbie"], i))
        else:
            row["gmres_vs_lsqr"] = d(tab["gmres"], tab["lsqr"], i)
        rows.append(row)
        print(json.dumps(row), flush=True)
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    path = os.path.join(HERE, "data", "thin_walls.json")
    out = json.load(open(path)) if os.path.exists(path) else {"rows": [], "seconds_total": {}}
    out["rows"] = [r for r in out["rows"] if r["body"] != name] + rows
    out["seconds_total"][name] = {k: v["seconds_total"] for k, v in info.items()}
    json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
