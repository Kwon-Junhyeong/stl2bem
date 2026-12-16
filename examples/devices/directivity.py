"""Compute horizontal plane-wave responses for the two microphone arrays.

Run python examples/devices/directivity.py from the repository root.
Angles start at the front of the robot (-y) and increase towards +x.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np

from stl2bem import build_mesh, chief_points, solve_table, surface_receivers


HERE = Path(__file__).resolve().parent
ANGLES = np.arange(0, 360, 2)
FREQUENCIES = np.array([500., 1000., 1500., 2000.])


def compute(name, output, backend, dense):
    folder = HERE / "dense" if dense else HERE
    mesh = build_mesh(folder / f"{name}.stl", units="mm", recenter="none", f_max=FREQUENCIES[-1])
    targets = np.loadtxt(HERE / f"{name}.csv", delimiter=",") * 0.001
    mics, weights, _ = surface_receivers(targets, mesh)
    theta = np.deg2rad(ANGLES)
    directions = np.column_stack((np.sin(theta), -np.cos(theta), np.zeros_like(theta)))
    points = chief_points(mesh, n=20, seed=0, use_gpu=(backend == "cupy"),
                          k_max=2 * np.pi * FREQUENCIES[-1] / 343)
    geometry = mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas
    options = dict(backend=backend, chief_points=points)
    if dense:
        options.update(solver="iterative", tol=1e-5, budget_mb=448, doa_chunk=8)
    mic_file = output / f"{name}_mics.h5"
    surface_file = output / f"{name}_surface.h5"
    solve_table(*geometry, FREQUENCIES, directions, mic_file,
                receivers=mics, receiver_elements=weights, **options)
    solve_table(*geometry, FREQUENCIES[-1:], directions[::3], surface_file,
                panel_indices=np.arange(len(mesh.tris)), **options)
    for path in (mic_file, surface_file):
        with h5py.File(path) as data:
            if not data["freq_done"][:].all() or not np.isfinite(data["p"][:]).all():
                raise RuntimeError(f"Incomplete pressure table in {path.name}")
            if dense and not data["solver_converged"][:].all():
                raise RuntimeError(f"Solver did not converge in {path.name}")
    export_levels(mic_file, output / f"{name}_levels.csv")


def export_levels(mic_file, csv_file):
    """Write one row per direction and frequency, relative to unit incident pressure."""
    with h5py.File(mic_file) as data:
        p = data["p"][:]
        angles, frequencies = np.meshgrid(ANGLES, data["freqs"][:], indexing="ij")
    levels = 20 * np.log10(np.abs(p.reshape(len(p), -1).T))
    rows = np.column_stack((angles.ravel(), frequencies.ravel(), levels))
    names = [f"mic_{i + 1}_dB" for i in range(len(p))]
    header = ",".join(["angle_deg", "frequency_Hz", *names])
    np.savetxt(csv_file, rows, delimiter=",", fmt="%.8g", header=header, comments="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["head", "speaker", "both"], default="both")
    parser.add_argument("--backend", choices=["numpy", "cupy"], default="numpy")
    parser.add_argument("--dense", action="store_true", help="use the finer meshes and iterative solver")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or HERE / "data" / ("dense" if args.dense else "standard")
    out.mkdir(parents=True, exist_ok=True)
    for model in (["speaker", "head"] if args.model == "both" else [args.model]):
        compute(model, out, args.backend, args.dense)
