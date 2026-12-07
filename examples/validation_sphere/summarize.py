"""Validation, step 2: the numbers quoted in the README and docs/validation.md (results.json,
results.md) from the data that run.py wrote.

    python examples/validation_sphere/summarize.py
"""
from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data")
RADIUS = 0.1                                       # sphere of run.py

# field map
f = np.load(os.path.join(D, "field.npz"))
bem, ex = f["bem"], f["exact"]
vmax = float(np.nanpercentile(np.abs(np.real(ex)), 99.5))
ok = np.isfinite(bem) & np.isfinite(ex)
d = np.abs(bem - ex)
half, n = float(f["half"]), bem.shape[0]
g = np.linspace(-half, half, n)
# distance of each point from the sphere
gap_mm = (np.hypot(*np.meshgrid(g, g, indexing="xy")) - RADIUS) * 1e3
near = ok & (gap_mm < 1.0)
vals = {"vmax": vmax, "ka": float(f["ka"]), "elements": int(f["elements"]), "points": int(ok.sum()),
        "median_err": float(np.median(d[ok])), "max_err": float(d[ok].max()),
        "frac_below_1e-2": float((d[ok] < 1e-2).mean()),
        "points_within_1mm": int(near.sum()),
        "max_err_from_2mm": float(d[ok & (gap_mm >= 2.0)].max())}

# surface ring
r = np.load(os.path.join(D, "ring.npz"))
idx_old = [int(np.argmin(np.abs(r["deg"] - d))) for d in r["old_deg"]]
vals["ring_err_new"] = [float(np.abs(r["new"][:, i] - r["exact"][:, i]).mean()
                              / np.abs(r["exact"][:, i]).mean())
                        for i in range(3)]
vals["ring_err_old"] = [float(np.abs(r["old"][:, i] - r["exact"][idx_old, i]).mean()
                              / np.abs(r["exact"][idx_old, i]).mean()) for i in range(3)]

# convergence
c = json.load(open(os.path.join(D, "convergence.json")))
vals["convergence"] = c
json.dump(vals, open(os.path.join(HERE, "results.json"), "w"), indent=1)
with open(os.path.join(HERE, "results.md"), "w") as fm:
    fm.write("# Validation: rigid sphere\n\n"
             f"Field map ({vals['elements']} elements, ka = {vals['ka']:.2f}, "
             f"{vals['points']} points): median |p - p_exact| {vals['median_err']:.1e}, "
             f"{100 * vals['frac_below_1e-2']:.1f} % below 1e-2; maximum {vals['max_err']:.2f} "
             f"on the surface itself ({vals['points_within_1mm']} points within 1 mm), "
             f"{vals['max_err_from_2mm']:.3f} from 2 mm outward.\n\n"
             "Surface ring (1280 elements), mean relative error: "
             + ", ".join(f"ka {ka}: stl2bem {100 * a:.2f} % / original {100 * b:.2f} %"
                         for ka, a, b in zip((1, 3, 6), vals["ring_err_new"],
                                             vals["ring_err_old"])) + "\n\n"
             "| elements | edge (mm) | method | 500 Hz | 2000 Hz |\n|---|---|---|---|---|\n"
             + "".join(f"| {x['elements']} | {x['edge_mm']:.1f} | {x['method']} | "
                       f"{100 * x['rel_error'][0]:.2f} % | {100 * x['rel_error'][1]:.2f} % |\n"
                       for x in c["rows"]))
print(json.dumps(vals, indent=1))
