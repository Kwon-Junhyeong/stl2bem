"""Reflection of plane waves and boundary integrals at a rigid horizontal plane."""

import warnings

import numpy as np

from ._inputs import longest_edges, unmasked
from .kernels import double_layer, plane_waves


def plane_height(z, vertices, directions=None, receivers=None):
    """Check the air gap and the incoming hemisphere in model coordinates."""
    height = np.asarray(unmasked(z, "rigid_plane_z"))
    if height.ndim or height.dtype.kind not in "iuf" or not np.isfinite(height):
        raise ValueError("rigid_plane_z must be a finite height in metres")
    height = float(height)
    if np.min(vertices[:, 2]) <= height:
        raise ValueError("the entire mesh must lie strictly above the rigid plane")
    if receivers is not None and np.min(receivers[:, 2]) <= height:
        raise ValueError("all receivers must lie strictly above the rigid plane")
    if directions is not None and (directions[:, 2] < 0).any():
        raise ValueError("source directions must have nonnegative elevation above the rigid plane")
    return 0. if height == 0 else height


def plane_options(point_source, iterative, formulation, coated, precision, integration):
    if (point_source or iterative or formulation != "chief" or coated
            or precision != "double" or integration == "centroid"):
        raise ValueError("rigid_plane_z requires plane waves, a rigid body, the direct solver, "
                         "double precision and the CHIEF formulation with auto, analytic or "
                         "near integration")


def plane_gap(vertices, triangles, z, *, warn=True):
    """Compare each triangle with its closest possible image across the plane."""
    gap = np.min(vertices[triangles, 2], axis=1) - z
    edge = longest_edges(vertices, triangles)
    i = np.argmin(gap / edge)
    if 2 * gap[i] >= edge[i]:
        return False
    if warn:
        warnings.warn(f"Rigid plane gap {gap[i] * 1e3:.4g} mm below a triangle with a "
                      f"{edge[i] * 1e3:.4g} mm edge. Pressure in the gap can be inaccurate "
                      "even with near integration. Refine the mesh facing the plane and "
                      "check convergence.", RuntimeWarning, stacklevel=3)
    return True


def _mirror(points, z):
    image = points.copy()
    image[:, 2] = z - (points[:, 2] - z)
    return image


def image_boundary(matrix, k, el, z, budget_mb):
    """Assemble both operators in place when compiled CPU columns fit."""
    from .kernels import _compiled_columns

    available = budget_mb - 48 * el.n / 2**20
    if el._frequency_workers > 1 or not _compiled_columns(el, matrix, available):
        return False
    from . import cpu_kernels

    reflected = _mirror(el.centroids, z)
    if not cpu_kernels.phase_in_range(k, reflected, el):
        return False
    cpu_kernels.image_columns(k, reflected, el, matrix)
    return True


def add_image(matrix, k, targets, elements, z, integration, budget_mb):
    """Accumulate the image double layer without a second dense matrix."""
    # Reflect targets so that source normals and triangle winding stay unchanged.
    # There is no surface jump at the reflected targets.
    limit = min(512, max(1, int(budget_mb * 2**18 / elements.n / matrix.itemsize)))
    for start in range(0, len(targets), limit):
        rows = slice(start, start + limit)
        image = _mirror(targets[rows], z)
        matrix[rows] += double_layer(k, image, elements, matrix.dtype, integration,
                                     budget_mb=budget_mb)


def reflected_wave(k, directions, points, z, dtype, xp, *, parallel=True):
    """Evaluate the reflected wave with phase referenced to the direct wave."""
    return plane_waves(k, directions, _mirror(points, z), dtype, xp, parallel=parallel)
