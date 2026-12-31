"""Compute reflected plane waves and finite-distance source responses for a rigid ring."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import stl2bem as bem


def ring(n=40, m=16):
    a, b = np.meshgrid(np.arange(n)*2*np.pi/n, np.arange(m)*2*np.pi/m, indexing="ij")
    r = .046 + .014*np.cos(b)
    vertices = np.stack([r*np.cos(a), -.014*np.sin(b), r*np.sin(a)], axis=-1)
    i = np.arange(n*m).reshape(n, m)
    j = np.roll(i, -1, 0)
    k = np.roll(j, -1, 1)
    l = np.roll(i, -1, 1)
    faces = np.stack([i, j, k, i, k, l], axis=-1).reshape(-1, 3)
    return bem.mesh_from_arrays(vertices.reshape(-1, 3), faces)


def solve(mesh, name, freqs, floor=None, air=False):
    ch = bem.chief_points(mesh, n=12, seed=0, use_gpu=False, verbose=False)
    src = None if floor is not None else np.array([[-.18, 0., 0.], [-.72, 0., 0.]])
    direction = np.array([[-.8, 0., .6]]) if floor is not None else None
    args = dict(panel_indices=np.arange(len(mesh.tris)))
    extra = {}
    if air:
        x, z = np.meshgrid(np.linspace(-.16, .16, 169), np.linspace(.144, -.144, 153))
        valid = (abs(np.hypot(x, z) - .046) > .015)
        if floor is not None:
            valid &= z > floor
        xyz = np.stack([x, x*0, z], axis=-1)
        args = dict(receivers=xyz[valid])
        extra = dict(valid=valid, x=x, z=z)
    with TemporaryDirectory(dir=".") as tmp:
        path = str(Path(tmp)/"ring.h5")
        bem.solve_table(
            mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
            freqs, direction, path, sources=src, chief_points=ch,
            precision="double", backend="numpy", adjoint=False, integration="near",
            dyn_quad=3, budget_mb=48, rigid_plane_z=floor, **args,
        )
        p = bem.load_table(path).p
    assert np.isfinite(p).all()
    print(name, p.shape, flush=True)
    np.savez(name + ".npz", v=mesh.verts, f=mesh.tris, p=p, fr=freqs, **extra)
    return p


def pulse(mesh):
    f = np.arange(100., 5100., 100.)
    p = solve(mesh, "band", f)
    targets = np.array([[-.06, 0, 0], [.06, 0, 0]])
    indices = np.argmin(np.linalg.norm(mesh.centroids - targets[:, None], axis=2), axis=1)
    t = np.arange(-1500, 1501) * 1e-6
    weights = np.sin(np.pi*f/5100)**2
    wave = (p[indices, 0, :] * weights) @ np.exp(2j*np.pi*f[:, None]*t)
    wave = wave.real / weights.sum()
    np.savetxt("pulse.csv", np.column_stack((t*1000, wave.T)), delimiter=",",
               header="time_ms,near,far", comments="", fmt="%.8f")
    print("Triangle indices", indices, "centres", mesh.centroids[indices])
    print("Positive peaks (ms)", t[wave.argmax(axis=1)]*1000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["surface", "air", "pulse"])
    mode = parser.parse_args().mode
    model = ring()
    if mode == "pulse":
        pulse(model)
    else:
        for case, plane in [("low", -.09), ("high", -.135), ("points", None)]:
            solve(model, case + "-" + mode, [4000.], plane, mode == "air")
