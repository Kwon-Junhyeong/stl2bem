"""Compare a rigid enclosure with the same enclosure partly covered by a pad."""
import argparse
from pathlib import Path

import h5py
import numpy as np

from stl2bem import (build_mesh, chief_points, solve_table, spherical_doa_grid,
                     surface_receivers, write_stl)
from stl2bem.shapes import box


def main(out):
    for name in ("box.stl", "mics.csv", "pad.npz", "rigid.h5", "pad.h5", "changes.csv"):
        if (out / name).exists() or (out / name).is_symlink():
            raise FileExistsError(f"{name} already exists. Choose a new output directory.")
    out.mkdir(parents=True, exist_ok=True)
    verts, tris = box(0.16, 0.10, 0.05, (8, 5, 3))
    write_stl(out / "box.stl", verts[tris])
    mesh = build_mesh(out / "box.stl", units="m", f_max=2000)
    # Four microphones on each long side. The pad covers the +x half of the top.
    targets = [(x, y, 0.) for y in (-0.05, 0.05) for x in (-0.06, -0.02, 0.02, 0.06)]
    np.savetxt(out / "mics.csv", targets, delimiter=",")
    rec, weights, _ = surface_receivers(targets, mesh, resolve_seams=True)
    ids = ((mesh.normals[:, 2] > 0.99) & (mesh.centroids[:, 0] > 0)).astype(int)
    freqs = np.fft.rfftfreq(8, 1 / 4000)
    # Illustrative impedance in Pa s/m. The finite DC entry is a placeholder.
    z = np.array([800, 800 - 400j, 600 - 150j, 500 - 50j, 450 + 80j])
    np.savez(out / "pad.npz", freqs=freqs, impedance=z, material_ids=ids,
             centroids=mesh.centroids)
    grid, az, _ = spherical_doa_grid(360, 3)
    horizontal = grid[1::3]  # middle elevation in each (-90, 0, 90) degree triplet
    points = chief_points(mesh, use_gpu=False, k_max=2 * np.pi * freqs[-1] / 343)

    def relative_pressure(name, **material):
        path = out / f"{name}.h5"
        solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                    freqs, horizontal, path, receivers=rec, receiver_elements=weights,
                    chief_points=points, backend="numpy", precision="double", dyn_quad=7,
                    **material)
        with h5py.File(path) as f:
            p = f["p"][:, :, 1:]  # omit DC
        if np.any(np.abs(p) < 1e-12) or not np.isfinite(p).all():
            raise ValueError("undefined level or phase at a pressure null or invalid sample")
        return p[1:] / p[0]

    rigid = relative_pressure("rigid")
    pad = relative_pressure("pad", rho=1.2, impedance=z, material_ids=ids)
    change = pad / rigid
    level = 20 * np.log10(np.abs(change))
    phase = np.angle(change, deg=True)
    rows = np.meshgrid(np.arange(1, len(rec)), az, freqs[1:], indexing="ij")
    np.savetxt(out / "changes.csv", np.stack([*rows, level, phase], axis=-1).reshape(-1, 5),
               delimiter=",", fmt="%d,%d,%d,%.9g,%.9g", comments="",
               header="mic_relative_to_0,azimuth_deg,frequency_hz,delta_level_db,delta_phase_deg")
    print(f"Median absolute change over {change.size} comparisons: "
          f"{np.median(np.abs(level)):.3f} dB, {np.median(np.abs(phase)):.3f} degrees")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("data"))
    main(parser.parse_args().out)
