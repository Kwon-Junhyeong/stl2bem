"""Sample exterior pressure on a plane or along seven wells for a unit plane wave.

The coordinates of the section and observation grid are in metres.
"""
from pathlib import Path
import tempfile
import argparse
import numpy as np
import stl2bem as bem
from stl2bem._field import field_masks


def view(az, el, tilt=0):
    a, e, t = np.radians([az, el, tilt])
    n = np.array([np.cos(a)*np.cos(e), np.sin(a)*np.cos(e), np.sin(e)])
    x = np.array([-np.sin(a), np.cos(a), 0.])
    u = np.cos(t)*x + np.sin(t)*np.cross(n, x)
    return np.array([u, np.cross(n, u), n])


def layout(name, v):
    if name == "wells":
        return view(-90, 0), [0, 0, .025], .246, .202, 203, 167
    if name == "impeller":
        r = view(-57, 49, -14)
        projected = v @ r.T
        center = (projected.min(0) + projected.max(0))/2 @ r
        return r, center, .405, .255, 233, 149
    if name == "lattice":
        return view(-90, 90), [0, 0, 0], .436, .324, 219, 163
    if name == "wing":
        return view(-90, 83, -22), [0, 0, 0], .46, .34, 201, 151
    raise ValueError(name)


def solve(name, fr, direction, probe, gpu):
    m = bem.build_mesh(name+".stl", units="mm", recenter="none", f_max=max(fr))
    v, f = m.verts, m.tris
    r, origin, width, height, nx, ny = layout(name, v)
    if probe:
        assert name == "wells"
        x = .027*np.arange(-3, 4)
        z = .068 - .01*np.array([4, 8, 12, 6, 10, 5, 9]) + .004
        xyz = np.c_[x, np.zeros_like(x), z]
        nx, ny = 7, 1
    else:
        xx, yy = np.meshgrid(np.linspace(-width/2, width/2, nx),
                             np.linspace(height/2, -height/2, ny))
        xyz = origin + xx.reshape(-1, 1)*r[0] + yy.reshape(-1, 1)*r[1]
    near, inside = field_masks(xyz, v, f, use_gpu=gpu, min_clearance=.00085)
    ok = ~(near | inside)
    print("air", ok.sum(), "solid", inside.sum(), "omitted", near.sum(), flush=True)
    ch = bem.chief_points(m, n=16, seed=0, use_gpu=gpu, verbose=False)
    d = np.array([direction], float)
    d /= np.linalg.norm(d)
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        path = str(Path(tmp)/"air.h5")
        bem.solve_table(v, f, m.centroids, m.normals, m.areas, np.array(fr, float), d, path,
                        receivers=xyz[ok], chief_points=ch, adjoint=False, dyn_quad=3,
                        backend="cupy" if gpu else "numpy", integration="near",
                        precision="single" if gpu else "double", budget_mb=128)
        p = bem.load_table(path).p[:, 0, :]
    assert np.isfinite(p).all()
    if probe:
        print("peak frequencies", np.array(fr)[np.argmax(abs(p), axis=1)])
        print("peak amplitude", np.max(abs(p), axis=1))
    return dict(p=p, fr=fr, d=d, ch=ch, xyz=xyz, ok=ok.reshape(ny, nx), r=r,
                inside=inside.reshape(ny, nx), origin=origin, span=[width, height])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("frequencies", type=float, nargs="+")
    parser.add_argument("--direction", type=float, nargs=3, required=True)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    values = solve(args.model, args.frequencies, args.direction, args.probe, args.gpu)
    print("Pressure", values["p"].shape, np.max(abs(values["p"])))
    np.savez(args.model + ("-probe" if args.probe else "-air") + ".npz", **values)
