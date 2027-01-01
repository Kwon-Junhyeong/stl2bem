"""Check the change caused by a raised lid at two mesh resolutions."""

from collections import Counter

import numpy as np

import stl2bem as bem
from stl2bem.shapes import box


def enclosure(n, height):
    """Raise an elliptical patch while keeping the edges of the lid fixed."""
    vertices, faces = box(.12, .09, .06, (n, 3 * n // 4, n // 2))
    x, y, z = vertices.T
    top = z == z.max()
    radius_squared = (x[top] / .037)**2 + (y[top] / .032)**2
    z[top] += height * np.maximum(1 - radius_squared, 0)**2
    return bem.mesh_from_arrays(vertices, faces)


def main():
    paths = [("flat.h5", "raised.h5"), ("flat-fine.h5", "raised-fine.h5")]
    receivers = [[.025, .017, .109], [0, -.088, -.012]]
    grid = bem.direction_grid(np.arange(0, 360, 5))
    for n, pair in zip((12, 16), paths):
        models = [enclosure(n, 0.), enclosure(n, .016)]
        bem.solve_variants(models, [1375, 2750, 4125, 5625], grid, pair, receivers=receivers)

    counts = Counter()
    for row in bem.design_changes(*paths[0], checks=paths[1:], threshold_db=.5, floor=.01):
        counts[row["status"]] += 1
    for status, count in sorted(counts.items()):
        print(f"{status} {count}")


if __name__ == "__main__":
    main()
