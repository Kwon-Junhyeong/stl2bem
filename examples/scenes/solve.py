"""Compute complex pressure on STL triangles for each source direction and frequency.

Run beside the example meshes. The STL coordinates use millimetres.
"""
import argparse
from pathlib import Path
import tempfile
import numpy as np
import stl2bem as bem


def run(model, freqs, directions, admittance=0., gpu=False, n_chief=16):
    mesh = bem.build_mesh(model + ".stl", units="mm", recenter="none", f_max=max(freqs))
    ch = bem.chief_points(mesh, n=n_chief, seed=0, use_gpu=gpu, verbose=False)
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        path = str(Path(tmp) / "response.h5")
        bem.solve_table(
            mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
            np.asarray(freqs, float), directions, path,
            panel_indices=np.arange(len(mesh.tris)), chief_points=ch,
            backend="cupy" if gpu else "numpy", precision="single" if gpu else "double",
            dyn_quad=3, integration="near", adjoint=False, budget_mb=64,
            normalized_admittance=admittance,
        )
        p = bem.load_table(path).p
    assert np.all(np.isfinite(p))
    return dict(v=mesh.verts, f=mesh.tris, p=p, fr=freqs, d=directions, ch=ch,
                beta=admittance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("frequencies", type=float, nargs="+")
    parser.add_argument("--direction", type=float, nargs=3, default=[-1., 0., 0.])
    parser.add_argument("--circle", type=int)
    parser.add_argument("--admittance", type=float, default=0.)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--out")
    args = parser.parse_args()
    d = np.array([args.direction], float)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    if args.circle:
        a = np.arange(args.circle) * (2 * np.pi / args.circle)
        d = np.c_[np.cos(a), np.sin(a), np.zeros_like(a)]
    result = run(args.model, args.frequencies, d, args.admittance, args.gpu)
    print("Pressure", result["p"].shape, np.max(np.abs(result["p"])))
    np.savez(args.out or args.model + ".npz", **result)
