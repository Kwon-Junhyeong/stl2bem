"""Compare a vented housing with and without a rigid cover above the port."""
from pathlib import Path

import numpy as np

import stl2bem as bem
from stl2bem.shapes import box


def covered(body, gap_mm):
    """Add a separate plate above the port at x = 12 mm."""
    vertices, faces = box(.032, .024, .004, (5, 4, 1),
                          center=(.012, 0., .022 + gap_mm / 1000))
    return bem.mesh_from_arrays(np.vstack((body.verts, vertices)),
                                np.vstack((body.tris, faces + len(body.verts))))


def main():
    body = bem.build_mesh(Path(__file__).with_name("housing.stl"), units="mm",
                          recenter="none", verbose=False)
    models = [body, covered(body, 4), covered(body, 12)]
    paths = ["bare.h5", "cover-4.h5", "cover-12.h5"]
    receivers = [[.012, 0., .06], [-.055, 0., .01]]
    grid = bem.direction_grid(np.arange(0, 360, 10), [0, 30])
    bem.solve_variants(models, [500, 1000, 2000, 4000], grid, paths, receivers=receivers)
    for path in paths[1:]:
        rows = bem.design_changes(paths[0], path, floor=.01)
        valid = (row for row in rows if row["status"] != "weak")
        peak = max(valid, key=lambda row: abs(row["change_db"]))
        print(f"{path} relative to {paths[0]} at microphone {peak['microphone']}, "
              f"{peak['frequency_hz']:g} Hz, azimuth {peak['azimuth_deg']:g} degrees, "
              f"elevation {peak['elevation_deg']:g} degrees")
        print(f"{peak['change_db']:+.3f} dB, {peak['phase_deg']:+.3f} degrees")


if __name__ == "__main__":
    main()
