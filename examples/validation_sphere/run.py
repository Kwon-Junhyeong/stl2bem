"""Compare the complex response of a rigid sphere with its exact solution up to 24 kHz."""
import argparse
from pathlib import Path

import numpy as np

import stl2bem as bem
from stl2bem.shapes import icosphere


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["auto", "numpy", "cupy"], default="auto")
    parser.add_argument("--out", type=Path, default=Path("sphere.h5"))
    args = parser.parse_args()

    radius = 0.010
    c = 343.
    mesh = bem.mesh_from_arrays(*icosphere(radius, subdivision=3))
    probes = .012 * np.array([[1., 0, 0], [0, 1., 0], [-1., 0, 0], [0, -1., 0]])
    directions = bem.direction_grid(np.arange(0, 360, 10))
    freqs = np.fft.rfftfreq(1536, 1 / 48000)
    interior = bem.chief_points(mesh, n=20, seed=0, use_gpu=False, verbose=False)
    bem.solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                    freqs, directions, args.out, receivers=probes, chief_points=interior,
                    c=c, precision="double", integration="near", dyn_quad=3,
                    backend=args.backend, overwrite=False)
    table = bem.load_table(args.out)
    exact = np.stack([bem.rigid_sphere(2 * np.pi * f / c, radius, probes, directions)
                      for f in freqs], axis=-1)
    error = np.linalg.norm(table.p - exact, axis=(0, 1)) / np.linalg.norm(exact, axis=(0, 1))
    peak = error.argmax()
    print(f"Maximum relative pressure error over {len(freqs)} frequencies "
          f"= {error[peak]:.3%} at {freqs[peak]:g} Hz")


if __name__ == "__main__":
    main()
