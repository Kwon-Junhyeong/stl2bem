"""Calculate boundary element errors at four probes around a rigid sphere."""
import numpy as np
import stl2bem as bem
from stl2bem.shapes import icosphere


if __name__ == "__main__":
    import sys
    radius = 0.010
    probes = .012 * np.array([[1., 0, 0], [0, 1., 0], [-1., 0, 0], [0, -1., 0]])
    dirs = bem.direction_grid(np.arange(0, 360, 10))
    freq = np.arange(500., 24001., 500.)
    exact = np.stack([bem.rigid_sphere(2*np.pi*f/343, radius, probes, dirs)
                      for f in freq], axis=-1)
    data = dict(freq=freq, exact=exact)
    for level in [2, 3]:
        mesh = bem.mesh_from_arrays(*icosphere(radius, subdivision=level))
        inside = bem.chief_points(mesh, n=20, seed=0, use_gpu=False, verbose=False)
        path = "sphere-" + str(level) + ".h5"
        bem.solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals,
                        mesh.areas, freq, dirs, path, receivers=probes,
                        chief_points=inside, c=343., precision="double",
                        integration="near", dyn_quad=3, overwrite=False,
                        backend="cupy" if "--gpu" in sys.argv else "numpy")
        p = bem.load_table(path).p
        err = np.linalg.norm(p-exact, axis=(0, 1)) / np.linalg.norm(exact, axis=(0, 1))
        data["p" + str(level)] = p
        data["error" + str(level)] = err
        print(len(mesh.tris), err.max(), freq[err.argmax()])
    np.savez("sphere.npz", **data)
