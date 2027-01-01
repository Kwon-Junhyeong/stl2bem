"""Compare the pressure at four fixed points for two gaps above a rigid box."""

from pathlib import Path

import numpy as np

import stl2bem as bem
from stl2bem.shapes import box


def assembly(n, gap):
    """Build a 120 mm housing and a separate plate, with gap in metres."""
    v, t = box(.12, .09, .06, (n, 3 * n // 4, n // 2))
    w, u = box(.047, .034, .007, (n // 3, n // 4, max(1, n // 9)),
               center=(.009, -.007, .0335 + gap))
    return bem.mesh_from_arrays(np.vstack((v, w)), np.vstack((t, u + len(v))))


def main():
    folder = Path("plate")
    folder.mkdir()
    points = np.array([[95, -16, 13], [-95, -34, 8], [9, -8, 85], [-26, 80, 6]])
    np.savetxt(folder / "points.csv", points, fmt="%d", delimiter=",", header="x,y,z", comments="")
    pairs = [(assembly(n, .004), assembly(n, .011)) for n in (8, 10, 14)]
    for model, name in zip(pairs[0], ("before.stl", "after.stl")):
        bem.write_stl(folder / name, 1000 * model.verts[model.tris])

    result = bem.check_design(
        pairs, [500, 1375, 2750, 4125, 5625, 6875, 8000],
        bem.direction_grid(np.arange(0, 360, 5), [-25, 0, 35]),
        folder / "study", receivers=points / 1000, threshold_db=.5, floor=.01,
        check_frequencies=[2750, 6875, 8000],
    )
    print(result.report)
    print(result.csv)
    for status, count in sorted(result.counts.items()):
        print(status, count)


if __name__ == "__main__":
    main()
