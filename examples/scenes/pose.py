"""Compute surface pressures or six microphone responses as the head turns."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import stl2bem as bem


def compute(case, info, array):
    m = bem.mesh_from_arrays(np.array(info["verts"]), np.array(info["tris"], dtype=np.int32))
    if array:
        rec, weights, _ = bem.surface_receivers(np.array(info["target"]), m)
        output = dict(receivers=rec, receiver_elements=weights)
        az = np.arange(0, 360, 5).repeat(3)
        el = np.tile([-45, 0, 45], 72)
        frequencies = [500., 1000., 1500., 2000.]
    else:
        output = dict(panel_indices=np.arange(len(m.tris)))
        az = np.array([0, 90, 180, 270])
        el = np.zeros(4)
        frequencies = [2000.]
    a = np.deg2rad(az + info["angle"])
    e = np.deg2rad(el)
    directions = np.c_[np.cos(a)*np.cos(e), np.sin(a)*np.cos(e), np.sin(e)]
    with TemporaryDirectory(dir=".") as folder:
        path = str(Path(folder) / "pressure.h5")
        bem.solve_table(
            m.verts, m.tris, m.centroids, m.normals, m.areas, frequencies,
            directions, path, chief_points=np.array(info["pts"]),
            backend="numpy", precision="double", dyn_quad=1, integration="analytic",
            adjoint=array, budget_mb=48, **output,
        )
        pressure = bem.load_table(path).p
    assert np.isfinite(pressure).all()
    name = case + ("-array" if array else "-surface")
    np.savez(name + ".npz", p=pressure, d=directions, fr=frequencies,
             v=m.verts, f=m.tris, az=az, el=el)
    print(name, pressure.shape, flush=True)
    return pressure


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--array", action="store_true", help="Compare microphone responses")
    parser.add_argument("--pose", choices=["zero", "left", "right"])
    args = parser.parse_args()
    data = json.loads(Path("t1.json").read_text("utf-8"))
    responses = {}
    for name in ([args.pose] if args.pose else ["zero", "left", "right"]):
        start = time.perf_counter()
        responses[name] = compute(name, data[name], args.array)
        print("Seconds", round(time.perf_counter() - start, 2), flush=True)
    if args.array and not args.pose:
        for name in ["left", "right"]:
            p = responses[name]
            relative = np.linalg.norm(p - responses["zero"], axis=(0, 1))
            print(name, np.round(100 * relative / np.linalg.norm(p, axis=(0, 1)), 2))
