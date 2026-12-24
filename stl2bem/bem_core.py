"""Compute microphone transfer functions for rigid or locally reacting surfaces.

The time convention is exp(+jωt). For a unit vector d towards the source, the
incident plane wave is exp(+jk d·x). Point sources are normalized to unit
free-field pressure at the origin. Normals point out of the body.
"""
from __future__ import annotations

import math
import os
import time

import h5py
import numpy as np

from ._metadata import file_label, table_attribute
from .backend import Backend
from .kernels import (Elements, add_single_layer, double_layer, hypersingular, plane_waves,
                      plane_waves_dn, point_sources, point_sources_dn)

C_SOUND = 343.0
CONVENTION = ("engineering e^{+jwt}; p_inc = exp(+jk d.r), d = unit vector towards the source; "
              "G = exp(-jkr)/(4 pi r); normals out of the body. Positive-frequency STFT bins "
              "(e^{-jwt} kernel) have the same phase as this table. Point sources: "
              "p_inc = (r0/r) exp(-jk(r - r0)), relative to the free field at the origin.")


def spherical_doa_grid(n_az: int = 360, n_el: int = 181):
    """Uniform grid of azimuths in [0, 360) and elevations in [-90, 90] degrees.

    Parameters
    ----------
    n_az : int
        Number of azimuths.
    n_el : int
        Number of elevations, both poles included.

    Returns
    -------
    doa : ndarray, shape (n_az * n_el, 3)
        Unit vectors towards the sources. The row of azimuth i_az and elevation i_el is
        ``i_az * n_el + i_el``.
    az : ndarray, shape (n_az,)
        Azimuths [deg].
    el : ndarray, shape (n_el,)
        Elevations [deg].
    """
    az = np.linspace(0, 360, n_az, endpoint=False)
    el = np.linspace(-90, 90, n_el, endpoint=True)
    a, e = np.meshgrid(np.deg2rad(az), np.deg2rad(el), indexing="ij")
    a, e = a.ravel(), e.ravel()
    doa = np.column_stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    return doa, az, el


_RESERVED_ATTRS = {"c_sound", "use_chief", "layout", "n_panels", "n_full_mesh", "n_doa", "n_freq",
                   "receiver_mode", "integration", "dyn_quad", "precision", "backend", "convention",
                   "incidence", "formulation", "adjoint", "setup_sha256", "solve_seconds", "solver",
                   "solver_method", "solver_tol", "solver_maxiter", "preconditioner",
                   "nearfield_radius_m", "nearfield_nnz", "krylov", "thin_fraction",
                   "solver_kernels",
                   "check_pressure", "forward_tol", "adjoint_tol",
                   "normalized_admittance", "rho", "impedance", "material_ids"}


# GPU memory per (element, direction) of a block of incident fields with their temporaries: plane
# waves in single precision, and point sources, whose differences, distances and phases are
# computed in double precision
PLANE_FIELD_BYTES = 24
POINT_FIELD_BYTES = 104


def estimate_cost(n_elem, n_chief, n_doa, n_freq, n_panel, doa_chunk, itemsize=8, tile=1024,
                  gpu=True, adjoint=None, formulation="chief", budget_mb=256.0, n_free=0,
                  incidence="plane", solver="direct", ka_max=None, tol=1e-5, maxiter=1000,
                  krylov="lsqr", iterations=None, integration="analytic", dyn_quad=1, *,
                  nearfield_nnz=None, check_pressure=False):
    """Rough peak memory, solve time and file size of `solve_table`.

    Parameters
    ----------
    n_elem : int
        Number of elements N.
    n_chief : int
        Number of CHIEF points.
    n_doa : int
        Number of directions or sources D.
    n_freq : int
        Number of frequencies.
    n_panel : int
        Number of receivers R.
    doa_chunk : int
        Directions evaluated at once.
    itemsize : int
        Bytes of a complex number: 8 in single precision, 16 in double.
    tile : int
        Not used.
    gpu : bool
        Estimate for the GPU, or for the CPU.
    adjoint : bool, optional
        Solve per receiver. Default: as ``solve_table(adjoint="auto")`` chooses, per receiver when
        R < D and the R x N receiver rows fit `budget_mb`.
    formulation : {"chief", "burton-miller"}
        Formulation of the direct solver.
    budget_mb : float
        Memory budget of `solve_table` [MB].
    n_free : int
        Number of the frequencies that cost nothing (plane waves at 0 Hz).
    incidence : {"plane", "point"}
        Plane waves or point sources.
    solver : {"direct", "iterative"}
        Solver of `solve_table`.
    ka_max : float, optional
        Largest ka of the band, for the iteration count of the iterative solver. Default: 10.
    tol, maxiter : float, int
        Tolerance and iteration limit of the iterative solver.
    krylov : {"lsqr", "gmres"}
        Krylov method that the iterative solver would use.
    iterations : float, optional
        Iteration count of the iterative solver, for example ``solver_iterations`` of an earlier
        table of the same body. Default: `iterations_estimate`.
    integration : {"analytic", "centroid"}
        Integration of `solve_table`; the iterative solver on the CPU uses the compiled products
        only with the analytic integration.
    dyn_quad : {1, 3, 7}
        Quadrature points for the dynamic term. Determines the GPU product pass count.
    nearfield_nnz : int, optional
        Entries including the diagonal before ILU. Defaults to 38 per element.
    check_pressure : bool
        Include both solves for the iterative pressure check in double precision.

    Returns
    -------
    cost : dict
        ``"memory_gb"`` (peak memory, GB = 10^9 bytes), ``"gpu_gb"``, ``"seconds"``, ``"file_mb"``
        and ``"adjoint"`` (whether the solve is per receiver). The iterative solver adds
        ``"solver"``, ``"iterations"``, ``"iterations_estimated"``, ``"nearfield_gb"``,
        ``"nearfield_nnz"``, ``"columns"`` and ``"krylov"``.

    Notes
    -----
    Memory of the direct solver in bytes, in single precision (double precision doubles the
    single-precision arrays), with B = min(doa_chunk, D) directions at a time and M = N + n_chief
    rows. Per receiver `solve_table` frees the factorization before it evaluates the directions, so
    the peak is the larger of the two phases; per direction both are held together.

    GPU: 0.7 GB for the context, the libraries and the workspace of the solver, plus

    - per receiver, the larger of the matrix phase (the system matrix 8 M N, factorized in place,
      to which Burton-Miller adds 8 N^2; the QR workspace 4096 M; the receiver rows 16 R N) and
      the direction phase (W, 8 R M, and a block of incident fields with their temporaries,
      ``PLANE_FIELD_BYTES`` N B or ``POINT_FIELD_BYTES`` N B, twice with Burton-Miller);
    - per direction, the matrix, the QR workspace, the right-hand sides 24 M B, the receiver rows
      8 R N and the point-source fields.

    CPU: 0.5 GB and the table of one frequency 8 R D, plus

    - per receiver, the larger of the matrices with the receiver rows 16 R N and of W in double
      precision 16 R M with the right-hand sides 12 N B and the point-source fields 32 N B. The
      matrices take 8 M N + 32 N^2 with CHIEF points (A, and A^H A in double precision) and
      16 N^2 without;
    - per direction, the matrices, the right-hand sides (40 M B with CHIEF points, 16 N B
      without), the receiver rows and the point-source fields 32 N B.

    Small temporaries are not counted. The time per frequency is that of the assembly and the
    factorization plus a part per direction: a product of N terms per receiver when solving per
    receiver, a solve when solving per direction. Point sources add their fields and, once per
    table, the check that no source lies inside the body. The constants of the time were fitted to
    timing runs on one machine, and other machines scale accordingly; the runs and the accuracy of
    the estimate are given in docs/validation.md, "Accuracy of the resource estimate".
    """
    N, R, D = n_elem, n_panel, n_doa
    scale = itemsize / 8  # double precision: twice the single-precision arrays
    if adjoint is None:
        adjoint = R < D and R * N * itemsize <= budget_mb * 2 ** 20
    if check_pressure and (solver != "iterative" or itemsize != 16):
        raise ValueError("check_pressure requires the double-precision iterative solver")
    if solver == "iterative":
        if nearfield_nnz is not None and (not isinstance(nearfield_nnz, (int, np.integer))
                                          or not N <= nearfield_nnz <= N * N):
            raise ValueError("nearfield_nnz must include the diagonal and fit the matrix")

        def estimate(dual, target):
            return _estimate_iterative(N, n_chief, D, n_freq, R, doa_chunk, itemsize, gpu,
                                       dual, budget_mb, n_free, incidence, ka_max, target,
                                       maxiter, krylov, iterations, integration, dyn_quad,
                                       nearfield_nnz, shared=check_pressure and dual)

        if not check_pressure:
            return estimate(adjoint, tol)
        costs = [estimate(False, min(tol, 1e-10)), estimate(True, min(tol, 1e-8))]
        cost = costs[bool(adjoint)].copy()
        for key in ("memory_gb", "gpu_gb", "iterations", "columns"):
            cost[key] = max(row[key] for row in costs)
        cost["seconds"] = sum(row["seconds"] for row in costs)
        return cost
    if solver != "direct":
        raise ValueError(f"unknown solver {solver!r} (direct or iterative)")
    bm = formulation == "burton-miller"
    lsq = n_chief > 0 and not bm
    M = N + (n_chief if lsq else 0)
    B = min(doa_chunk, D)
    rec = (16 if adjoint else 8) * R * N
    fields = ((2 if bm else 1) if incidence == "point" else 0) * N * B  # point-source fields
    if gpu:
        mat = 8 * M * N + (8 * N * N if bm else 0)
        work = 4096 * M if lsq else 0
        if adjoint:
            # the factorization is freed, and returned to the device, before the directions are
            # evaluated, so the peak is the larger of the two phases. The direction phase holds W
            # and the incident fields of a block with their temporaries: 24 bytes per entry for
            # plane waves in single precision and 104 for point sources (88 bytes of arrays, the
            # rest pieces of the memory pool of CuPy)
            factor_phase = scale * (mat + work + rec)
            per_entry = POINT_FIELD_BYTES if incidence == "point" else PLANE_FIELD_BYTES * scale
            direction_phase = scale * 8 * R * M + (2 if bm else 1) * per_entry * N * B
            mem = 0.7e9 + max(factor_phase, direction_phase)
        else:
            mem = 0.7e9 + scale * (mat + 24 * M * B + rec + work) + POINT_FIELD_BYTES * fields
        per_freq = (3.6e-11 * N ** 2.57 * (20.0 if scale > 1 else 1.0)  # assembly and QR
                    + (2e-10 * N * D if adjoint else 1.2e-12 * N ** 2 * D))
    else:
        mat = scale * 8 * M * N + 32 * N * N if lsq else scale * 16 * N * N
        if adjoint:
            factor_phase = mat + scale * rec
            # W in double precision
            direction_phase = 16 * R * M + scale * 12 * N * B + 32 * fields
            mem = 0.5e9 + max(factor_phase, direction_phase) + 8 * R * D
        else:
            rhs = (scale * 8 + 32) * M * B if lsq else scale * 16 * N * B
            mem = 0.5e9 + mat + rhs + scale * rec + 8 * R * D + 32 * fields
        per_freq = 4.9e-11 * N ** 2.89 + (9e-9 * N * D if adjoint else 3.6e-10 * N ** 1.75 * D)
    per_freq += _point_field_seconds(N, D, gpu) if incidence == "point" else 0.0
    once = _inside_check_seconds(N, D, gpu) if incidence == "point" else 0.0
    return {"memory_gb": mem / 1e9, "gpu_gb": mem / 1e9,
            "seconds": per_freq * max(n_freq - n_free, 0) + once,
            "file_mb": R * D * n_freq * 8 / 1024 ** 2, "adjoint": bool(adjoint)}


def _point_field_seconds(N, D, gpu):
    """Time of the incident fields of D point sources at N elements, once per frequency."""
    return (1.2e-8 if gpu else 1.1e-8) * N * D


def _inside_check_seconds(N, D, gpu):
    """Time of the check that no point source lies inside the body, once per table.

    The check casts a ray per source against the N triangles.
    """
    return (1.0e-8 if gpu else 1.7e-7) * N * D


def iterations_estimate(ka: float, tol: float = 1e-5) -> float:
    """Rough number of LSQR iterations of one solve with the near-field preconditioner.

    The count is 12 + 3 ka at ``tol = 1e-5`` and proportional to log(1 / tol). It is a guide only:
    a sphere needs about half, and bodies with thin walls need several times more (docs/method.md,
    "Iterative solver").

    Parameters
    ----------
    ka : float
        Wavenumber times half the largest dimension of the body.
    tol : float
        Tolerance of the solve.

    Returns
    -------
    iterations : float
    """
    return (12.0 + 3.0 * max(float(ka), 0.0)) * math.log10(1.0 / tol) / 5.0


def _estimate_iterative(N, n_chief, D, n_freq, R, doa_chunk, itemsize, gpu, adjoint, budget_mb,
                        n_free, incidence, ka_max, tol, maxiter, krylov="lsqr", iterations=None,
                        integration="analytic", dyn_quad=1, nearfield_nnz=None, shared=False):
    """Memory and time of ``solve_table(solver="iterative")``, for `estimate_cost`.

    Memory in bytes, with M = N + n_chief rows, K columns per solve (R per receiver; per direction
    the block that fits `budget_mb`, as `solve_table` chooses it, at most D) and s = 1 in single
    and 2 in double precision:

    - Krylov vectors and products: 16 (3 M + 5 N) K + 16 s (M + N + R) K, and 176 N K more for
      GMRES;
    - partial sums on the GPU: 8 s times the pass width (16 or 17) times max(M, 3 * 10^5);
      on the CPU, tiles of rows of `budget_mb`;
    - per receiver, the receiver rows and W = t A^+: 8 s R (N + M);
    - per receiver, the directions at once: B (field + 8 s (n_chief + 2 R)), with B as
      `solve_table` sizes it and field = ``PLANE_FIELD_BYTES`` s N or ``POINT_FIELD_BYTES`` N;
    - 0.3 GB (GPU) or 0.5 GB (CPU) for the libraries.

    The near-field preconditioner is held in RAM on the CPU, about 2 kB per 38 entries
    (``"nearfield_gb"``). No N x N array is formed.

    The time per frequency is that of the setup (the near-field entries and their ILU), of the
    iterations (two products per iteration for LSQR; one for GMRES, with a probe solve of one
    column), each with an application of the preconditioner, summed over the blocks of directions,
    and of the products W b per direction as in the direct solve per receiver. The iterations are
    estimated by `iterations_estimate` at the mean ka of a band from 0 to `ka_max`, at most
    `maxiter`, unless `iterations` gives a count. The real count depends on the body and on the
    interior resonances; `solve_table` stores it (``solver_iterations``). The constants were
    fitted to timing runs on one machine (docs/validation.md, "Accuracy of the resource
    estimate"); those of the compiled CPU products (Numba installed, analytic integration) to
    runs on 20 threads.
    """
    from .cpu_kernels import available as compiled_cpu
    from .cuda_kernels import MF_COLUMNS, fixed_product_width
    s = itemsize / 8
    M = N + n_chief
    ka = 10.0 if ka_max is None else float(ka_max)
    estimated = iterations is None
    its = min(float(maxiter), iterations_estimate(ka / 2, tol) if estimated else float(iterations))
    per_column = 16 * (3 * M + 5 * N) + 16 * s * (M + N + R)
    if krylov == "gmres":
        # Krylov basis of at least 10 vectors, as solve_table sizes it
        per_column += 16 * 11 * N
    if adjoint:
        K, blocks = max(R, 1), [max(R, 1)]
    else:  # blocks of directions, never more columns than directions
        K = int(max(1, min(doa_chunk, D, budget_mb * 2 ** 20 // per_column)))
        blocks = [K] * (D // K) + ([D % K] if D % K else [])
    solves = len(blocks)
    # solve_table sizes the blocks of directions by the inputs of W b (and 88 N for point sources).
    # A block really holds the incident fields with their temporaries (PLANE_FIELD_BYTES s N per
    # plane wave, POINT_FIELD_BYTES N per point source), plus the CHIEF and receiver values.
    per_direction = 8 * s * (M + 2 * R) + (88 * N if incidence == "point" else 0)
    B = max(1, min(doa_chunk, D, budget_mb * 2 ** 20 // per_direction))
    held = ((POINT_FIELD_BYTES * N if incidence == "point" else PLANE_FIELD_BYTES * s * N)
            + 8 * s * (M - N + 2 * R))
    nnz = 38 * N if nearfield_nnz is None else int(nearfield_nnz)
    mem = per_column * K
    if adjoint:
        mem += 8 * s * R * (N + M) + held * B
    if gpu:
        # A wider solve may have 17 active columns after some columns converge.
        wide = K >= 17 and fixed_product_width(17, itemsize, integration, dyn_quad)
        mem += 0.3e9 + itemsize * (wide or MF_COLUMNS) * max(M, 3e5) + 100 * s * N
    else:
        mem += 0.5e9 + budget_mb * 2 ** 20

    compiled = not gpu and integration == "analytic" and compiled_cpu()

    def product(k):  # one product with k columns
        if compiled:  # Numba kernels, all cores
            return M * N * (8e-10 + 1e-11 * k) * (2.7 if s > 1 else 1.0)
        if not gpu:
            return M * N * (6e-8 + 1e-10 * k) * s
        width = fixed_product_width(k, itemsize, integration, dyn_quad) or MF_COLUMNS
        passes = [min(width, k - c) for c in range(0, k, width)]
        return M * N * sum(2.4e-11 + 3.6e-12 * kc for kc in passes) * (4.0 if s > 1 else 1.0)

    precond = lambda k: 1.1e-9 * nnz * k + 4e-4  # ILU solve, transfers
    setup = 0.0 if shared else 2.5e-7 * nnz
    if krylov == "gmres":  # one product per iteration, a probe solve of one column
        per_freq = (setup + sum(its * (product(k) + precond(k)) for k in blocks)
                    + (0.0 if shared or not n_chief else its * (product(1) + precond(1))))
    else:  # LSQR: two products per iteration
        per_freq = setup + sum(2 * its * (product(k) + precond(k)) for k in blocks)
    per_freq += (2e-10 if gpu else 9e-9) * N * D if adjoint else solves * R * N * 1e-10
    per_freq += _point_field_seconds(N, D, gpu) if incidence == "point" else 0.0
    once = _inside_check_seconds(N, D, gpu) if incidence == "point" and not shared else 0.0
    return {"memory_gb": mem / 1e9, "gpu_gb": mem / 1e9 if gpu else 0.0,
            "seconds": per_freq * max(n_freq - n_free, 0) + once,
            "file_mb": R * D * n_freq * 8 / 1024 ** 2, "adjoint": bool(adjoint),
            "solver": "iterative", "iterations": its, "iterations_estimated": estimated,
            "nearfield_gb": 2e3 * nnz / 38 / 1e9, "nearfield_nnz": nnz,
            "columns": K, "krylov": krylov}


def _source_positions(sources):
    """Return point-source positions and unit directions, both of shape (S, 3)."""
    sources = np.atleast_2d(np.asarray(sources, np.float64))
    if sources.ndim != 2 or sources.shape[1] != 3 or not np.isfinite(sources).all():
        raise ValueError("point sources must have three finite coordinates")
    r0 = np.linalg.norm(sources, axis=1)
    if (r0 <= 0).any():
        raise ValueError("a point source at the origin cannot be normalized (move the origin "
                         "or the source)")
    return sources, sources / r0[:, None]


def _check_source_distance(sources, positions):
    """Reject singular receiver pressures without forming the full distance matrix."""
    from scipy.spatial import cKDTree

    distances, _ = cKDTree(positions).query(sources)
    if (distances == 0).any():
        raise ValueError("point sources must not coincide with receivers")


def write_free_field(panel_pos, doa_grid, freqs, out_h5_path, c=C_SOUND,
                     extra_metadata=None, freq_chunk=16, verbose=True, sources=None):
    """Write the table of the incident field alone, without the body.

    Parameters
    ----------
    panel_pos : array_like, shape (R, 3)
        Receiver positions [m].
    doa_grid : array_like, shape (D, 3)
        Unit vectors towards the sources of plane waves, or None with `sources`.
    freqs : array_like, shape (F,)
        Frequencies [Hz].
    out_h5_path : str or Path
        HDF5 file to write, in the layout of `solve_table`.
    c : float
        Speed of sound [m/s].
    extra_metadata : dict, optional
        Attributes added to the file. Standard file labels omit directories.
    freq_chunk : int
        Frequencies computed at once.
    verbose : bool
        Print the name and size of the file.
    sources : array_like, shape (S, 3), optional
        Positions of point sources [m].

    Returns
    -------
    None
    """
    panel_pos = np.asarray(panel_pos, dtype=np.float64)
    if not np.isfinite(panel_pos).all():
        raise ValueError("receiver coordinates must be finite")
    if sources is not None:
        sources, doa_grid = _source_positions(sources)
        _check_source_distance(sources, panel_pos)
    doa_grid = np.asarray(doa_grid, np.float64)
    N, G, F = len(panel_pos), len(doa_grid), len(freqs)
    kk = 2.0 * np.pi * np.asarray(freqs, np.float64) / c
    with h5py.File(out_h5_path, "w") as f:
        p = f.create_dataset("p", shape=(N, G, F), dtype="complex64")
        for f0 in range(0, F, freq_chunk):
            f1 = min(f0 + freq_chunk, F)
            if sources is None:
                p[:, :, f0:f1] = np.exp(1j * (panel_pos @ doa_grid.T)[:, :, None]
                                        * kk[None, None, f0:f1]).astype(np.complex64)
            else:
                p[:, :, f0:f1] = np.stack([point_sources(k, sources, panel_pos, np.complex128, np)
                                           for k in kk[f0:f1]], axis=2).astype(np.complex64)
        f.create_dataset("doa_grid", data=doa_grid.astype("float32"))
        if sources is not None:
            f.create_dataset("source_positions", data=sources)
        f.create_dataset("freqs", data=np.asarray(freqs, "float32"))
        f.create_dataset("positions", data=panel_pos.astype("float32"))
        f.create_dataset("centroids", data=panel_pos.astype("float32"))
        f.create_dataset("areas", data=np.ones(N, "float32"))
        f.create_dataset("panel_indices_in_full_mesh", data=np.arange(N, dtype=np.int64))
        f.attrs.update({"mesh_type": "free_field", "layout": "panel_major", "use_chief": False,
                        "incidence": "plane" if sources is None else "point",
                        "n_panels": N, "n_doa": G, "n_freq": F, "c_sound": c,
                        "convention": CONVENTION + " Free field: p = p_inc (no body)."})
        for key, val in (extra_metadata or {}).items():
            f.attrs[key] = table_attribute(key, val)
    if verbose:
        print(f"[FF ] saved free-field table: {file_label(out_h5_path)} "
              f"({os.path.getsize(out_h5_path) / 1024 ** 2:.1f} MB)")


def _material_table(impedance, material_ids, rho, c, freqs, n):
    """Validate Z (M, F) and element IDs (N,), and tabulate jk beta (F, M+1) including rigid."""
    for name, value in (("rho", rho), ("c", c)):
        value = np.asarray(value)
        if (value.ndim or value.dtype.kind not in "iuf" or not np.isfinite(value)
                or value <= 0):
            raise ValueError(f"{name} must be a positive finite scalar")
    if (freqs.ndim != 1 or not freqs.size or not np.all(np.isfinite(freqs))
            or np.any(freqs < 0)):
        raise ValueError("impedance requires finite nonnegative frequencies")
    z = np.asarray(impedance)
    if z.dtype.kind not in "iufc":
        raise ValueError("impedance must contain numeric values in Pa s/m")
    if z.ndim == 0:
        z = np.full((1, len(freqs)), z, np.complex128)
    elif z.ndim == 1:
        z = z[None, :]
    if z.ndim != 2 or not len(z) or z.shape[1] != len(freqs):
        raise ValueError("impedance must be a scalar or have shape (F,) or (M, F)")
    z = np.asarray(z, np.complex128)
    if not np.isfinite(z).all() or (z.real < 0).any() or (z == 0).any():
        raise ValueError("impedance must be finite and nonzero with nonnegative real part")
    ids = np.ones(n, np.int64) if material_ids is None else np.asarray(material_ids)
    if ids.shape != (n,) or ids.dtype.kind not in "iu":
        raise ValueError("material_ids must give one integer per final triangle")
    if (ids < 0).any() or (ids > len(z)).any():
        raise ValueError(f"material_ids must be in [0, {len(z)}] (0 is rigid)")
    ids = np.array(ids, np.int64, copy=True)
    if not np.bincount(ids, minlength=len(z) + 1)[1:].all():
        raise ValueError("material_ids must use every row of impedance")
    coeff = np.zeros((len(freqs), len(z) + 1), np.complex128)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        coeff[:, 1:] = (2j * np.pi * freqs[:, None] * float(rho)) / z.T
    if not np.isfinite(coeff).all():
        raise ValueError("impedance gives a nonfinite boundary coefficient")
    return z, ids, coeff


def _pressure_ratio(forward, adjoint):
    """Largest complex pressure difference relative to the allowed difference."""
    worst = 0.
    for start in range(0, forward.shape[1], 1024):
        x = forward[:, start:start + 1024].astype(np.complex128)
        y = adjoint[:, start:start + 1024].astype(np.complex128)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            return np.inf
        ratio = np.abs(x - y) / (1e-5 + 1e-3 * np.abs(y))
        worst = max(worst, float(ratio.max(initial=0.)))
    return worst


def solve_table(verts, tris, centroids, normals, areas, freqs, doa_grid, out_h5_path,
                receivers=None, panel_indices=None, receiver_elements=None,
                chief_points=None, use_chief=True,
                c=C_SOUND, doa_chunk=4096, precision="single", backend="auto",
                integration="analytic", dyn_quad=1, budget_mb=256.0,
                extra_metadata=None, resume=False, verbose=True, sources=None, formulation="chief",
                adjoint="auto", solver="direct", tol=1e-5, maxiter=None, krylov="auto",
                chief_rule="depth", normalized_admittance=0.0, *, impedance=None,
                material_ids=None, rho=None, nearfield=None, check_pressure=False):
    """Compute the table of the total pressure and write it to an HDF5 file.

    Parameters
    ----------
    verts : array_like, shape (V, 3)
        Vertices of the surface [m].
    tris : array_like of int, shape (N, 3)
        Vertex indices of the triangles.
    centroids, normals : array_like, shape (N, 3)
        Element centroids [m] and outward unit normals.
    areas : array_like, shape (N,)
        Element areas [m^2].
    freqs : array_like, shape (F,)
        Frequencies [Hz].
    doa_grid : array_like, shape (D, 3)
        Unit vectors towards the sources of plane waves (far field), or None with `sources`.
    out_h5_path : str or Path
        HDF5 file to write.
    receivers : array_like, shape (R, 3), optional
        Receiver positions [m]. Alone they are exterior points, where p = p_inc - M p
        (``receiver_mode`` "representation"). With `receiver_elements` they are evaluation points
        just outside the surface ("surface").
    panel_indices : array_like of int, shape (R,), optional
        Elements whose constant value is the receiver value ("element"). Exactly one of
        `receivers` and `panel_indices` is given.
    receiver_elements : array_like of int or tuple, optional
        For receivers on the surface: the element under each receiver, shape (R,), or the pair
        ``(index, weight)`` of `surface_receivers`, both of shape (R, K).
    chief_points : array_like, shape (m, 3), optional
        CHIEF points [m]. Default: chosen by `stl2bem.chief_points` for the highest frequency.
    use_chief : bool
        Add the CHIEF rows. A thin-walled body that has no admissible interior point is solved
        with the CBIE alone.
    c : float
        Speed of sound [m/s].
    doa_chunk : int
        Directions evaluated at once. It changes the memory, not the table.
    precision : {"single", "double"}
        Floating-point precision.
    backend : {"auto", "cupy", "numpy"}
        GPU if one can be used, GPU, or CPU.
    integration : {"analytic", "centroid"}
        Integration of the kernel (see kernels.py).
    dyn_quad : {1, 3, 7}
        Points of the triangle rule for the dynamic part of the kernel.
    budget_mb : float
        Memory for the temporaries of the assembly and for the blocks of the iterative solver [MB].
    extra_metadata : dict, optional
        Attributes added to the file. Standard file labels omit directories.
        The attributes of the solver are not replaced.
    resume : bool
        Retry unfinished frequencies, including those with unconverged or non-finite
        pressures. Keep the same problem settings. The iteration limit may be increased.
    verbose : bool
        Print the setup and show the progress.
    sources : array_like, shape (S, 3), optional
        Positions of point sources [m] (near field), given with ``doa_grid=None``.
    formulation : {"chief", "burton-miller"}
        ``"chief"`` solves the CBIE with CHIEF rows by least squares. ``"burton-miller"`` adds
        alpha = -j/k times the normal-derivative equation, a square system that is unique at
        every frequency without interior points; the CHIEF settings are then ignored.
    adjoint : {"auto", True, False}
        Solve per receiver (True) or per direction (False). ``"auto"`` solves per receiver when
        there are fewer receivers than directions and the R x N receiver rows fit `budget_mb`.
    solver : {"direct", "iterative"}
        ``"direct"`` assembles and factorizes the matrix. ``"iterative"`` is the matrix-free
        solver of `stl2bem.iterative`, for the CHIEF formulation or the CBIE alone.
    tol : float
        Tolerance on the iterative solver's relative residual estimate.
    maxiter : int, optional
        Iteration limit of the iterative solver. Default: 1000.
    krylov : {"auto", "lsqr", "gmres"}
        Krylov method of the iterative solver. ``"lsqr"`` solves the least-squares system with the
        CHIEF rows, ``"gmres"`` the square CBIE rows. ``"auto"`` uses GMRES without CHIEF points
        or when at least ``THIN_FRACTION`` of the elements lie in thin walls, and LSQR otherwise
        and at the frequencies whose probe solution misses the CHIEF rows by more than
        ``CHIEF_RESIDUAL_MAX``.
    chief_rule : {"depth", "parts"}
        Rule for the number of automatic CHIEF points (see `stl2bem.chief_points`).
    normalized_admittance : complex
        Uniform, frequency-independent beta = rho*c/Z, with Z defined using velocity into
        the body. Zero gives the rigid boundary. Nonzero beta requires analytic integration
        and either double precision on NumPy or single or double precision on CuPy.
    impedance : complex or array_like, shape (F,) or (M, F), optional
        Surface impedance Z [Pa s/m] for velocity into the body. A scalar applies at all
        frequencies. Each row gives one material in the exact order of `freqs`, without
        interpolation. Values must be finite, nonzero and have nonnegative real part.
        Requires `rho` and the same solver settings as nonzero `normalized_admittance`.
        Supply only one of these two boundary descriptions.
    material_ids : array_like of int, shape (N,), optional
        One ID per final triangle in `tris`. Zero denotes rigid, 1 through M select rows
        of `impedance` in order. All rows must be used. Defaults to 1 for a single material.
    rho : float, optional
        Positive fluid density [kg/m^3] for `impedance`.
    nearfield : stl2bem.iterative.NearField, optional
        Reuse the near-field pairs computed for this mesh.
    check_pressure : bool
        Compare forward and adjoint pressures for every receiver and direction.
        Requires the iterative solver in double precision. The residual tolerances
        are at most 1e-10 for the forward solve and 1e-8 for the adjoint solve.
        A frequency stays incomplete if either solve fails or any pressure differs
        by more than 1e-5 plus 0.001 times the adjoint pressure magnitude.

    Returns
    -------
    out_h5_path : str or Path
        The file, with the datasets ``p`` (complex64, shape (R, D, F)), ``doa_grid``, ``freqs``
        and ``positions``, and ``source_positions`` for point sources. The settings are stored
        as attributes. The iterative solver adds, for every frequency, ``solver_krylov``,
        ``solver_iterations``, ``solver_residual``, ``solver_products``, ``solver_converged``
        and ``solver_chief_residual``. With `check_pressure`, ``solver_pressure_ratio``
        gives the largest difference divided by its allowed value at each frequency.

    Raises
    ------
    ValueError
        If the inputs are inconsistent or the settings differ from the file to resume.
        A point source cannot lie inside the body, at the origin or at a receiver.
    FloatingPointError
        If a direct solve produces a non-finite pressure.

    Notes
    -----
    Point sources are normalized to the free-field pressure that each produces at the origin. The
    table then stores the direction of every source in ``doa_grid``.

    Just outside an element the representation formula returns, up to second-order terms, the
    mean of the true pressure and the constant value of the element, so the plain representation
    is first-order accurate on the surface. For receivers on the surface the elements j that
    touch the point subtend the fractions s_j of the full solid angle, S = sum_j s_j, and the
    value is (p_inc - M p)(x) / (1 - S) - sum_j s_j p_j / (1 - S), which is second-order accurate
    at smooth points. With the weights w_j = s_j / (1 - S) of `surface_receivers` it reads
    (1 + sum_j w_j) (p_inc - M p)(x) - sum_j w_j p_j; one element per receiver means weight 1.
    With surface impedance, M here includes the single layer V diag(jk beta). This term
    is continuous through the surface, so only the double layer supplies the jump weights.

    The receiver values are linear in the surface solution, t x with t (R, N) and x = A^+ b. Per
    direction every right-hand side b is solved, O(N^2) each. Per receiver the transposed system
    is solved once for the R rows of t, W = t A^+, and every direction then costs the product
    W b, O(R N). The results agree up to rounding.

    See docs/method.md for the formulation, the CHIEF points and the iterative solver.
    """
    if np.ndim(normalized_admittance) != 0:
        raise ValueError("normalized_admittance must be a scalar")
    try:
        beta = complex(normalized_admittance)
    except (ValueError, TypeError) as exc:
        raise ValueError("normalized_admittance must be a complex scalar") from exc
    if not np.isfinite(beta) or beta.real < 0:
        raise ValueError("normalized_admittance must be finite with nonnegative real part")
    if impedance is not None and np.iscomplexobj(freqs):
        raise ValueError("impedance requires real frequencies")
    freqs = np.asarray(freqs, np.float64)
    if impedance is not None:
        if beta:
            raise ValueError("give impedance or normalized_admittance, not both")
        z, ids, coeff = _material_table(impedance, material_ids, rho, c, freqs, len(tris))
        uniform = np.all(ids == 1)
    elif material_ids is not None or rho is not None:
        raise ValueError("material_ids and rho require impedance")
    if beta or impedance is not None:
        if (backend not in ("numpy", "auto", "cupy") or precision not in ("single", "double")
                or (precision != "double" and backend != "cupy")
                or formulation != "chief" or integration != "analytic"):
            raise ValueError("impedance or normalized_admittance requires CBIE, analytic "
                             "integration and double precision unless backend='cupy'")
        if backend == "auto":
            backend = "numpy"
    if int(doa_chunk) < 1:
        raise ValueError(f"doa_chunk must be a positive integer, not {doa_chunk!r}")
    if (receivers is None) == (panel_indices is None):
        raise ValueError("give exactly one of receivers= or panel_indices=")
    if receiver_elements is not None and receivers is None:
        raise ValueError("receiver_elements requires receivers")
    if formulation not in ("chief", "burton-miller"):
        raise ValueError(f"unknown formulation {formulation!r} (chief or burton-miller)")
    if solver not in ("direct", "iterative"):
        raise ValueError(f"unknown solver {solver!r} (direct or iterative)")
    iterative = solver == "iterative"
    if check_pressure and (not iterative or precision != "double"):
        raise ValueError("check_pressure requires solver='iterative' and precision='double'")
    if nearfield is not None and not iterative:
        raise ValueError("nearfield requires solver='iterative'")
    if iterative:
        if formulation != "chief":
            raise ValueError("solver='iterative' solves the CHIEF formulation (or the CBIE alone), "
                             "not Burton-Miller")
        maxiter = 1000 if maxiter is None else int(maxiter)
        if krylov not in ("auto", "lsqr", "gmres"):
            raise ValueError(f"unknown krylov {krylov!r} (auto, lsqr or gmres)")
        if not (0 < float(tol) < 1) or maxiter < 1:
            raise ValueError(f"tol must lie in (0, 1) and maxiter be positive, not tol={tol!r}, "
                             f"maxiter={maxiter!r}")
    bm = formulation == "burton-miller"
    if bm:
        use_chief = False  # Burton-Miller needs no interior points
    if use_chief and chief_points is None:  # automatic, as on the command line
        from .chief import chief_points as _find_chief_points
        from .stl_io import mesh_from_arrays
        chief_points = _find_chief_points(mesh_from_arrays(verts, tris), n=20, seed=0,
                                          use_gpu=(backend != "numpy"), verbose=verbose,
                                          k_max=2 * math.pi * float(np.max(freqs)) / c,
                                          rule=chief_rule)
    if use_chief and len(chief_points) == 0:  # thin-walled body, see chief.chief_points
        use_chief = False
    from tqdm import tqdm

    bk = Backend(backend)
    xp = bk.xp
    rdt, cdt = (np.float32, np.complex64) if precision == "single" else (np.float64, np.complex128)
    if sources is not None:
        sources, doa_grid = _source_positions(sources)
        from .chief import points_inside
        inside = points_inside(sources, np.asarray(verts, np.float64), np.asarray(tris),
                               use_gpu=bk.gpu)
        if inside.any():
            raise ValueError("point sources inside the body: indices "
                             f"{np.nonzero(inside)[0][:10].tolist()}")
        incidence = "point"
    elif doa_grid is None:
        raise ValueError("give doa_grid (plane waves) or sources (point sources)")
    else:
        incidence = "plane"
    doa_grid = np.asarray(doa_grid, np.float64)
    N, n_doa, n_freq = len(tris), len(doa_grid), len(freqs)
    if receivers is not None:
        positions = np.asarray(receivers, np.float64)
        if not np.isfinite(positions).all():
            raise ValueError("receiver coordinates must be finite")
        if receiver_elements is not None:
            mode = "surface"  # corrected representation, see the Notes of the docstring
            if isinstance(receiver_elements, tuple):
                # (index (R, K), weight (R, K)) of panels.surface_receivers
                r_idx = np.asarray(receiver_elements[0])
                r_w = np.asarray(receiver_elements[1], np.float64)
            else:  # one element per receiver
                r_idx = np.asarray(receiver_elements)[..., None]
                r_w = np.ones(r_idx.shape)
            if (r_idx.ndim != 2 or r_idx.shape[0] != len(positions) or r_idx.shape[1] == 0
                    or r_idx.shape != r_w.shape):
                raise ValueError("receiver_elements: one element index (or index/weight row) per "
                                 "receiver")
            if r_idx.dtype.kind not in "iu" or (r_idx < 0).any() or (r_idx >= N).any():
                raise ValueError(f"receiver_elements out of range [0, {N})")
            r_idx = r_idx.astype(np.int64, copy=False)
            # 1 / (1 - S): 2 on a face, more on an edge or a vertex
            r_scale = 1.0 + r_w.sum(axis=1)
            if not np.all(np.isfinite(r_scale)) or (r_scale < 1).any():
                raise ValueError("receiver_elements: the weights of a receiver must be finite with "
                                 "a non-negative sum")
        else:
            mode = "representation"
    else:
        panel_indices = np.asarray(panel_indices, np.int64)
        if (panel_indices < 0).any() or (panel_indices >= N).any():
            raise ValueError(f"panel_indices out of range [0, {N})")
        positions = np.asarray(centroids, np.float64)[panel_indices]
        mode = "element"
    R = len(positions)
    if incidence == "point":
        _check_source_distance(sources, positions)
        if rdt == np.float32:
            _check_source_distance(sources, positions.astype(rdt))
    if adjoint == "auto":
        adjoint = R < n_doa and R * N * np.dtype(cdt).itemsize <= budget_mb * 2 ** 20
    elif not isinstance(adjoint, bool):
        raise ValueError(f"adjoint must be 'auto', True or False, not {adjoint!r}")
    c_inc = {"element": 0, "representation": 1, "surface": 2}[mode]

    scheme = "BM" if bm else ("CHIEF" if use_chief else "CBIE")
    if verbose:
        print(f"[BEM-{scheme}] {n_freq} freq x {n_doa} "
              f"{'point sources' if incidence == 'point' else 'DOA'}, "
              f"mesh {N} elements -> {R} receivers "
              f"({mode}){f' + {len(chief_points)} CHIEF points' if use_chief else ''}")
        if bk.fallback_reason:
            print(f"          GPU not used: {bk.fallback_reason}")
        print(f"          backend={bk.name}, precision={precision}, integration={integration}"
              f"{f' (dynamic part {dyn_quad}-point)' if integration == 'analytic' else ''}, "
              f"solves per {'receiver' if adjoint else 'direction'}, "
              f"file ~ {R * n_doa * n_freq * 8 / 1024 ** 2:.0f} MB")
        if iterative:
            print(f"          solver=iterative (near-field ILU), tol={tol:g}, "
                  f"maxiter={maxiter}")
            if precision == "single" and tol < 1e-6:
                print("          warning: single-precision products level off near a residual of "
                      "1e-6; use precision='double' for smaller tolerances")

    el = Elements(bk, verts, tris, centroids, normals, areas, dyn_quad=dyn_quad, real_dtype=rdt)
    if iterative:  # element pairs of the near-field preconditioner (geometry only)
        from .iterative import (CHIEF_RESIDUAL_MAX, NEARFIELD_RADIUS, PROBE_MAXITER, THIN_FRACTION,
                                IterativeSystem, double_layer_apply, mean_edge, nearfield_pairs,
                                probe_field, product_kernels, thin_fraction)
        nf_radius = NEARFIELD_RADIUS * mean_edge(verts, tris)
        if nearfield is None:
            nf_pairs = nearfield_pairs(centroids, nf_radius)
            thin = thin_fraction(normals, centroids, nf_pairs)
        else:
            nf_pairs = nearfield._for_mesh(centroids, normals, nf_radius)
            thin = nearfield.thin_fraction
        forward_tol = min(tol, 1e-10) if check_pressure else tol
        adjoint_tol = min(tol, 1e-8) if check_pressure else tol
        if krylov == "auto":  # GMRES on the square CBIE where LSQR is slow (stl2bem.iterative)
            krylov_used = "gmres" if (not use_chief or thin >= THIN_FRACTION) else "lsqr"
        else:
            krylov_used = krylov
    doa_g = bk.asarray(doa_grid, dtype=rdt)
    src_g = bk.asarray(sources, dtype=np.float64) if incidence == "point" else None
    if incidence == "point" and verbose:
        edge = float(np.sqrt(2 * np.mean(areas)))
        cen = np.asarray(centroids, np.float64)
        step = max(1, int(2 ** 22 // max(1, len(cen))))  # about 100 MB of differences at a time
        near = np.concatenate(
            [np.linalg.norm(cen[None] - sources[s:s + step, None], axis=2).min(axis=1)
             for s in range(0, len(sources), step)])
        if (near < 2 * edge).any():
            print(f"          warning: {(near < 2 * edge).sum()} source(s) within two element "
                  f"sizes of the surface; the incident field varies across elements there (refine "
                  f"the mesh near them)")

    def incident(k, pts, d0, d1):
        """Incident field of the directions d0:d1 at the points."""
        if incidence == "plane":
            return plane_waves(k, doa_g[d0:d1], pts, cdt, xp)
        return point_sources(k, src_g[d0:d1], pts, cdt, xp)

    def incident_dn(k, d0, d1):
        """Normal derivative of the incident field at the element centroids."""
        if incidence == "plane":
            return plane_waves_dn(k, doa_g[d0:d1], el.centroids, el.normals, cdt, xp)
        return point_sources_dn(k, src_g[d0:d1], el.centroids, el.normals, cdt, xp)
    cen_g = el.centroids
    rec_g = bk.asarray(positions, dtype=rdt)
    chief_g = bk.asarray(chief_points, dtype=rdt) if use_chief else None
    pidx_g = bk.asarray(panel_indices) if mode == "element" else None
    ridx_g = bk.asarray(r_idx) if mode == "surface" else None
    rw_g = bk.asarray(r_w, dtype=rdt) if mode == "surface" else None
    # 1 + sum of the weights
    scale_g = bk.asarray(r_scale, dtype=rdt) if mode == "surface" else None
    # The receiver rows are computed from double-precision geometry: a surface receiver is evaluated
    # a nanometre above its element (panels.surface_receivers), far below the rounding of
    # single-precision coordinates, and the corrected surface value
    # (1 + sum w) (p_inc - M p) - sum w p_j holds in the limit of zero height, with an error that
    # grows linearly with the height. These are only R x N entries; in double precision they are
    # the arrays of the system.
    if mode != "element" and rdt != np.float64:
        el_rec = Elements(bk, verts, tris, centroids, normals, areas, dyn_quad=dyn_quad,
                          real_dtype=np.float64)
    else:
        el_rec = el
    rec64 = bk.asarray(positions, dtype=np.float64)

    def receiver_matrix(k, coefficient, r0=0, r1=None):
        """Rows r0:r1 of the boundary operator at the receivers."""
        rows = double_layer(k, rec64[r0:r1], el_rec, np.complex128 if el_rec is not el else cdt,
                            integration, budget_mb=budget_mb)
        if coefficient is not None:
            add_single_layer(rows, k, rec64[r0:r1], el_rec, coefficient, budget_mb)
        return rows.astype(cdt, copy=False)

    buf = np.empty((R, n_doa), dtype=np.complex64)

    def save_direct(index):
        """Mark a frequency complete only after writing finite pressures."""
        if not np.isfinite(buf).all():
            raise FloatingPointError(f"non-finite pressure at {freqs[index]:g} Hz")
        p_dset[:, :, index] = buf
        f["freq_done"][index] = 1
        f.flush()

    def receiver_rows(k, coefficient=None):
        """Rows t (R, N): the receiver values are c_inc * p_inc(receivers) + t @ solution."""
        if mode == "element":
            t = xp.zeros((R, N), dtype=cdt)
            t[xp.arange(R), pidx_g] = 1
        else:
            t = -receiver_matrix(k, coefficient)
            if mode == "surface":
                t *= scale_g[:, None]
                for kk in range(ridx_g.shape[1]):
                    t[xp.arange(R), ridx_g[:, kk]] -= rw_g[:, kk]
        return t

    def directions_from_rows(k, W, alpha, chunk=doa_chunk):
        """Fill buf with c_inc * p_inc(receivers) + W b for every direction.

        W = t A^+ has the shape (R, rows of the system). `chunk` directions are evaluated at a
        time.
        """
        for d0 in range(0, n_doa, chunk):
            d1 = min(d0 + chunk, n_doa)
            b = incident(k, cen_g, d0, d1)
            if alpha is not None:
                b = b + alpha * incident_dn(k, d0, d1)
            out = W[:, :N] @ b
            del b
            if use_chief:
                out += W[:, N:] @ incident(k, chief_g, d0, d1)
            if mode == "surface":
                out += scale_g[:, None] * incident(k, rec_g, d0, d1)
            elif c_inc:
                out += c_inc * incident(k, rec_g, d0, d1)
            buf[:, d0:d1] = bk.asnumpy(out).astype(np.complex64)
            del out

    def solve_iterative(k, coefficient):
        """Solve one frequency with the matrix-free solver, fill buf and return the statistics.

        GMRES solves the square CBIE rows. With CHIEF points it first solves a probe field and
        measures how far the solution misses the CHIEF rows. With ``krylov="auto"`` a frequency
        whose probe misses them by more than CHIEF_RESIDUAL_MAX, which indicates an interior
        resonance close by, is solved by LSQR with the CHIEF rows.
        """
        method = krylov_used
        system = IterativeSystem(k, el, chief_g if use_chief else None, cdt, integration,
                                 pairs=nf_pairs, tol=tol, maxiter=maxiter, budget_mb=budget_mb,
                                 krylov=method, coefficient=coefficient)
        chief_res = float("nan")
        if method == "gmres" and use_chief:
            bp = probe_field(k, el.centroids, chief_g, cdt, xp)
            system.maxiter = min(maxiter, PROBE_MAXITER)  # GMRES slows down close to a resonance
            chief_res = system.chief_residual(system.solve(bp), bp)
            system.maxiter = maxiter
            probe_ok = system.stats["converged"]
            # the products of the probe stay counted
            system.stats.update(iterations=0, residual=0.0, converged=True)
            if krylov == "auto" and (chief_res > CHIEF_RESIDUAL_MAX or not probe_ok):
                method = system.krylov = "lsqr"
        system.stats.update(krylov=method, chief_residual=chief_res)
        if adjoint or check_pressure:
            system.tol = adjoint_tol
            W = system.adjoint(receiver_rows(k, coefficient)).astype(cdt, copy=False)
            # directions at a time: their incident fields (N + N_c + R values each, and 88 bytes per
            # element for the double-precision differences of point sources) fit budget_mb, so that
            # the memory stays O(N)
            per_direction = (np.dtype(cdt).itemsize * (system.M + 2 * R)
                             + (88 * N if incidence == "point" else 0))
            directions_from_rows(
                k, W, None, int(max(1, min(doa_chunk, budget_mb * 2 ** 20 // per_direction))))
            del W
            if not check_pressure:
                return system.stats
            witness = buf.copy()
        system.tol = forward_tol
        # per direction: blocks of directions whose Krylov vectors (complex128) and products fit
        # budget_mb
        per_column = 16 * (3 * system.M + 5 * N) + 2 * np.dtype(cdt).itemsize * (system.M + N + R)
        if method == "gmres":
            per_column += 16 * 11 * N  # Krylov basis of at least 10 vectors
        step = int(max(1, min(doa_chunk, budget_mb * 2 ** 20 // per_column)))
        for d0 in range(0, n_doa, step):
            d1 = min(d0 + step, n_doa)
            b = incident(k, cen_g, d0, d1)
            if use_chief:
                b = xp.vstack([b, incident(k, chief_g, d0, d1)])
            sol = system.solve(b)
            if method == "gmres" and use_chief:
                system.stats["chief_residual"] = max(system.stats["chief_residual"],
                                                     system.chief_residual(sol, b))
            del b
            if mode == "element":
                out = sol[pidx_g, :]
            else:
                # the receiver rows from double-precision geometry, as for the direct solver
                rdl = double_layer_apply(k, rec64, el_rec, sol,
                                         np.complex128 if el_rec is not el else cdt, integration,
                                         budget_mb=budget_mb, coefficient=coefficient)
                out = incident(k, rec_g, d0, d1) - rdl.astype(cdt, copy=False)
                del rdl
                if mode == "surface":
                    out = scale_g[:, None] * out
                    for kk in range(ridx_g.shape[1]):
                        out -= rw_g[:, kk, None] * sol[ridx_g[:, kk], :]
            buf[:, d0:d1] = bk.asnumpy(out).astype(np.complex64)
            del sol, out
        if check_pressure:
            ratio = _pressure_ratio(buf, witness)
            system.stats["pressure_ratio"] = ratio
            if adjoint:
                buf[:] = witness
        return system.stats

    # fingerprint of everything that decides the table, each array in the precision in which the
    # solver uses it, with its name, dtype and shape: a resumed file must come from exactly the same
    # problem
    import hashlib
    sha = hashlib.sha256()
    geom = rdt if mode == "element" else np.float64
    arrays = [("verts", verts, np.float64), ("tris", tris, np.int64),
              ("centroids", centroids, geom), ("normals", normals, geom), ("areas", areas, geom),
              ("freqs", freqs, np.float64), ("positions", positions, geom)]
    arrays.append(("sources", sources, np.float64) if incidence == "point"
                  else ("doa_grid", doa_grid, rdt))
    if use_chief:
        arrays.append(("chief_points", chief_points, rdt))
    if mode == "surface":
        arrays += [("receiver_index", r_idx, np.int64), ("receiver_weight", r_w, np.float64)]
    if mode == "element":
        arrays.append(("panel_indices", panel_indices, np.int64))
    if impedance is not None:
        arrays += [("rho", rho, np.float64), ("impedance", z, np.complex128),
                   ("material_ids", ids, np.int64)]
    for name, a, dt in arrays:
        a = np.ascontiguousarray(np.asarray(a, dtype=dt), dtype=np.dtype(dt).newbyteorder("<"))
        sha.update(f"{name}:{a.dtype.str}:{a.shape};".encode())
        sha.update(a.tobytes())
    sha.update(repr((float(c), bool(use_chief),
                     int(dyn_quad) if integration == "analytic" else None, integration,
                     formulation, precision, mode, incidence, bool(adjoint))).encode())

    if check_pressure:
        sha.update(b"check_pressure:1")

    def fingerprint(limit):
        digest = sha.copy()
        if iterative:
            digest.update(repr(("iterative", float(tol), int(limit), krylov)).encode())
        if beta:
            digest.update(b"normalized_admittance:" + np.asarray(beta, dtype="<c16").tobytes())
        return digest.hexdigest()

    setup_sha = fingerprint(maxiter)

    fmode = "a" if (resume and os.path.exists(out_h5_path)) else "w"
    t_start = time.time()
    with h5py.File(out_h5_path, fmode) as f:
        if fmode == "w":
            # Each flush commits one frequency. Keep large slices contiguous on disk
            # in blocks of at most 512 KiB, balancing the last block to limit padding.
            chunks = None
            if n_freq > 1 and R * n_doa >= 4096:
                groups = (n_doa + 65535) // 65536
                width = (n_doa + groups - 1) // groups
                rows = 65536 // width
                blocks = (R + rows - 1) // rows
                chunks = ((R + blocks - 1) // blocks, width, 1)
            f.create_dataset("p", shape=(R, n_doa, n_freq), dtype="complex64", chunks=chunks)
            f.create_dataset("freq_done", data=np.zeros(n_freq, dtype="u1"))
            f.create_dataset("doa_grid", data=doa_grid.astype("float32"))
            if incidence == "point":
                f.create_dataset("source_positions", data=sources)
            f.create_dataset("freqs", data=freqs if impedance is not None else freqs.astype("f4"))
            f.create_dataset("positions", data=positions.astype("float32"))
            # older name of "positions"
            f.create_dataset("centroids", data=positions.astype("float32"))
            if mode == "element":
                f.create_dataset("normals",
                                 data=np.asarray(normals)[panel_indices].astype("float32"))
                f.create_dataset("areas", data=np.asarray(areas)[panel_indices].astype("float32"))
                f.create_dataset("panel_indices_in_full_mesh", data=panel_indices)
            if use_chief:
                f.create_dataset("chief_points", data=np.asarray(chief_points, "float32"))
            for key, val in (extra_metadata or {}).items():
                if key not in _RESERVED_ATTRS:  # the attributes of the solver are never replaced
                    f.attrs[key] = table_attribute(key, val)
            f.attrs.update({
                "c_sound": c, "use_chief": use_chief, "layout": "panel_major",
                "n_panels": R, "n_full_mesh": N, "n_doa": n_doa, "n_freq": n_freq,
                "receiver_mode": mode, "integration": integration, "dyn_quad": dyn_quad,
                "precision": precision, "backend": bk.name, "convention": CONVENTION,
                "incidence": incidence, "formulation": formulation, "adjoint": bool(adjoint),
                "setup_sha256": setup_sha,
            })
            if beta:
                f.attrs["normalized_admittance"] = beta
            if impedance is not None:
                f.attrs["rho"] = float(rho)
                f.create_dataset("impedance", data=z).attrs["units"] = "Pa s/m"
                f.create_dataset("material_ids", data=ids)
            if iterative:
                f.attrs.update({"solver": "iterative", "solver_method": krylov_used.upper(),
                                "solver_tol": float(tol), "solver_maxiter": maxiter,
                                "preconditioner": "near-field ILU", "nearfield_radius_m": nf_radius,
                                "krylov": krylov, "thin_fraction": thin,
                                "solver_kernels": product_kernels(el, integration)})
                f.attrs["nearfield_nnz"] = N + len(nf_pairs[0])
                if check_pressure:
                    f.attrs.update(check_pressure=True, forward_tol=forward_tol,
                                   adjoint_tol=adjoint_tol)
                    f.create_dataset("solver_pressure_ratio", data=np.full(n_freq, np.nan))
                f.create_dataset("solver_iterations", data=np.full(n_freq, -1, dtype=np.int32))
                f.create_dataset("solver_residual", data=np.full(n_freq, np.nan))
                f.create_dataset("solver_products", data=np.zeros(n_freq, dtype=np.int64))
                f.create_dataset("solver_converged", data=np.zeros(n_freq, dtype="u1"))
                f.create_dataset("solver_krylov", data=np.zeros(n_freq, dtype="S5"))
                f.create_dataset("solver_chief_residual", data=np.full(n_freq, np.nan))
        else:  # resume only the same problem, never mix two tables
            if f["p"].shape != (R, n_doa, n_freq):
                raise ValueError(f"cannot resume: existing table has shape {f['p'].shape}")
            same = [("freqs", freqs), ("doa_grid", doa_grid), ("positions", positions)]
            if incidence == "point":
                same.append(("source_positions", sources))
            for key, val in same:
                if key not in f or not np.allclose(f[key][:], val, rtol=1e-5, atol=1e-7):
                    raise ValueError(f"cannot resume: {key} differs from the existing table")
            for key, val in (("formulation", formulation), ("integration", integration),
                             ("precision", precision), ("receiver_mode", mode),
                             ("incidence", incidence), ("n_full_mesh", N)):
                old = f.attrs.get(key)
                old = old.decode() if isinstance(old, bytes) else old
                if old is not None and old != val:
                    raise ValueError(f"cannot resume: {key} is {old!r} in the existing table, "
                                     f"{val!r} now")
            old = f.attrs.get("setup_sha256")
            old = old.decode() if isinstance(old, bytes) else old
            if old is None:
                raise ValueError("cannot resume: the existing table has no setup fingerprint "
                                 "(written by an earlier version), so its mesh, CHIEF points and "
                                 "receivers cannot be checked; start a new file")
            if check_pressure and "solver_pressure_ratio" not in f:
                raise ValueError("cannot resume: missing pressure check results")
            previous = f.attrs.get("solver_maxiter", maxiter) if iterative else maxiter
            if iterative and maxiter < previous:
                raise ValueError(f"cannot resume: maxiter must be at least {previous}")
            if old != fingerprint(previous):
                raise ValueError("cannot resume: the mesh, CHIEF points, receivers, frequencies, "
                                 "directions or sources, speed of sound, materials or settings "
                                 "(dyn_quad, solves per receiver or direction, direct or iterative "
                                 "solver and its tolerance) differ from the existing table")
            if iterative and maxiter > previous:
                f.attrs["solver_maxiter"] = maxiter
                f.attrs["setup_sha256"] = setup_sha
            if verbose and any(isinstance(v, (str, bytes)) and table_attribute(k, v) != v
                               for k, v in f.attrs.items()):
                print("  [WARN] existing table contains directory names. Before sharing, "
                      "make a copy with python -m stl2bem.clean_paths INPUT OUTPUT")
            backends = str(f.attrs.get("backend", ""))
            if bk.name not in backends.split("+"):
                # record that the table was finished on another backend
                f.attrs["backend"] = f"{backends}+{bk.name}" if backends else bk.name
            if iterative and "solver_kernels" in f.attrs:
                kernels, now = f.attrs["solver_kernels"], product_kernels(el, integration)
                kernels = kernels.decode() if isinstance(kernels, bytes) else str(kernels)
                if now not in kernels.split("+"):
                    f.attrs["solver_kernels"] = f"{kernels}+{now}"

        p_dset, done = f["p"], f["freq_done"][:]
        if iterative and fmode == "a":
            # Plane-wave DC has no iterations and no convergence flag.
            failed = (f["solver_iterations"][:] >= 0) & (f["solver_converged"][:] == 0)
            if check_pressure:
                ratio = f["solver_pressure_ratio"][:]
                failed |= ~np.isfinite(ratio) | (ratio < 0) | (ratio > 1)
            if failed.any():
                done[failed] = 0
                f["freq_done"][:] = done
                f.flush()
        if fmode == "a":
            for i in np.flatnonzero(done):
                p_dset.read_direct(buf, source_sel=np.s_[:, :, i])
                if not np.isfinite(buf).all():
                    done[i] = 0
                    f["freq_done"][i] = 0
            f.flush()
        if verbose and done.sum():
            print(f"          resume: {int(done.sum())}/{n_freq} frequencies already done")
        it = enumerate(freqs)
        if verbose:
            it = tqdm(it, total=n_freq, desc=f"[{scheme}] p_total")

        for i, freq in it:
            if done[i]:
                continue
            if freq < 1e-10 and incidence == "plane":  # DC plane wave: uniform field, p = 1
                p_dset[:, :, i] = 1.0 + 0j
                if check_pressure:
                    f["solver_pressure_ratio"][i] = 0.
                f["freq_done"][i] = 1
                continue
            k = 2.0 * np.pi * freq / c
            coefficient = 1j * k * beta if beta else None
            if impedance is not None:
                coefficient = coeff[i, 1] if uniform else coeff[i, ids]
            if iterative:
                stats = solve_iterative(k, coefficient)
                p_dset[:, :, i] = buf
                for key in ("iterations", "residual", "products", "converged", "krylov",
                            "chief_residual"):
                    f[f"solver_{key}"][i] = stats[key].encode() if key == "krylov" else stats[key]
                complete = stats["converged"] and np.isfinite(buf).all()
                if check_pressure:
                    ratio = stats["pressure_ratio"]
                    f["solver_pressure_ratio"][i] = ratio
                    complete = complete and 0 <= ratio <= 1
                    if verbose and ratio > 1:
                        tqdm.write(f"          {freq:.1f} Hz failed the pressure check "
                                   f"(maximum ratio {ratio:.3g})")
                f["freq_done"][i] = int(complete)
                f.flush()
                bk.free()
                if verbose:
                    it.set_postfix(krylov=stats["krylov"], iterations=stats["iterations"],
                                   residual=f"{stats['residual']:.1e}")
                    if not stats["converged"]:
                        tqdm.write(f"          warning: {freq:.1f} Hz did not reach tol={tol:g} in "
                                   f"{maxiter} iterations (residual {stats['residual']:.1e})")
                continue
            # system matrix [1/2 I + M; CHIEF rows], assembled in place (column-major on the GPU,
            # where it is factorized)
            A = bk.matrix(N + (len(chief_g) if use_chief else 0), N, cdt)
            double_layer(k, cen_g, el, cdt, integration, exclude_self=True, budget_mb=budget_mb,
                         out=A[:N])
            A[xp.arange(N), xp.arange(N)] += 0.5
            if coefficient is not None:
                add_single_layer(A[:N], k, cen_g, el, coefficient, budget_mb)
            # k = 0 (point source, DC): the CBIE is unique
            alpha = (-1j / k) if (bm and k > 0) else None
            if alpha is not None:
                H = hypersingular(k, el, cdt, budget_mb=budget_mb)
                H *= alpha
                A += H
                del H
            if use_chief:
                double_layer(k, chief_g, el, cdt, integration, budget_mb=budget_mb, out=A[N:])
                if coefficient is not None:
                    add_single_layer(A[N:], k, chief_g, el, coefficient, budget_mb)
                fac = bk.lstsq_factor(A)
                del A
            else:
                lu = bk.lu_factor(A)
                del A
            if adjoint:
                # receiver values = c_inc * p_inc(receivers) + t @ solution with t (R, N), so with
                # W = t A^+ (t A^-1 for the square system) every direction costs a product W b and
                # not a solve
                t = receiver_rows(k, coefficient)
                if use_chief:
                    W = bk.lstsq_adjoint(fac, t).astype(cdt, copy=False)
                    del fac
                else:
                    W = bk.lu_adjoint(lu, t).astype(cdt, copy=False)
                    del lu
                del t
                # return the factorized matrix to the device: the memory pool of CuPy would keep its
                # block, and the incident fields of the directions could reuse it only in pieces
                # that fit, so that both would add up
                bk.free()
                directions_from_rows(k, W, alpha)
                del W
                save_direct(i)
                bk.free()
                continue
            # receiver rows of M: all at once if they fit the budget, else in chunks (field maps
            # have many points)
            needs_m = mode in ("representation", "surface")
            # rows in complex128
            r_step = max(1, int(budget_mb * 2 ** 20 // (N * 16))) if needs_m else R
            r_chunks = [(r0, min(r0 + r_step, R)) for r0 in range(0, R, r_step)]
            Mrec = receiver_matrix(k, coefficient) if needs_m and len(r_chunks) == 1 else None

            for d0 in range(0, n_doa, doa_chunk):
                d1 = min(d0 + doa_chunk, n_doa)
                b = incident(k, cen_g, d0, d1)
                if alpha is not None:
                    b = b + alpha * incident_dn(k, d0, d1)
                if use_chief:
                    b = xp.vstack([b, incident(k, chief_g, d0, d1)])
                    sol = bk.lstsq_solve(fac, b)
                else:
                    sol = bk.lu_solve(lu, b)
                del b
                if not needs_m:
                    buf[:, d0:d1] = bk.asnumpy(sol[pidx_g, :]).astype(np.complex64)
                for r0, r1 in (r_chunks if needs_m else []):
                    Mc = Mrec if Mrec is not None else receiver_matrix(k, coefficient, r0, r1)
                    out = incident(k, rec_g[r0:r1], d0, d1) - Mc @ sol
                    if mode == "surface":
                        out = scale_g[r0:r1, None] * out
                        for kk in range(ridx_g.shape[1]):
                            out -= rw_g[r0:r1, kk, None] * sol[ridx_g[r0:r1, kk], :]
                    buf[r0:r1, d0:d1] = bk.asnumpy(out).astype(np.complex64)
                    del out
                    if Mrec is None:
                        del Mc
                del sol

            save_direct(i)
            if use_chief:
                del fac
            else:
                del lu
            del Mrec
            bk.free()
        f.attrs["solve_seconds"] = (float(f.attrs.get("solve_seconds", 0.0))
                                    + (time.time() - t_start))

    if verbose:
        print(f"[BEM] saved table: {file_label(out_h5_path)} "
              f"({os.path.getsize(out_h5_path) / 1024 ** 2:.1f} MB)")
    return out_h5_path


def compute_p_total_panel_major(freqs, doa_grid, centroids, normals, areas, panel_indices,
                                out_h5_path, chief_points=None, use_chief=True, c=C_SOUND,
                                doa_chunk=4096, dtype=None, tile=None, extra_metadata=None,
                                resume=False, verbose=True, verts=None, tris=None, integration=None,
                                backend="auto"):
    """Compute the table of the element values at `panel_indices`.

    New code calls `solve_table`; the arguments of the same names have the same meaning.

    Parameters
    ----------
    dtype : dtype, optional
        ``numpy.complex128`` selects double precision. Default: single.
    tile : int, optional
        Not used.
    verts, tris : array_like, optional
        Vertices and triangles. Without them only the one-point centroid rule is possible,
        because the analytic static part needs the vertices of the triangles.
    integration : {"analytic", "centroid"}, optional
        Default: ``"analytic"`` with `verts` and `tris`, ``"centroid"`` without.

    Returns
    -------
    out_h5_path : str or Path
    """
    if verts is None or tris is None:
        if integration not in (None, "centroid"):
            raise ValueError("integration='analytic' needs verts= and tris=")
        integration = "centroid"
        n = len(centroids)
        # placeholders, unused by the centroid rule
        verts = np.repeat(np.asarray(centroids), 3, axis=0)
        tris = np.arange(3 * n).reshape(n, 3)
    precision = "double" if (dtype is not None and np.dtype(dtype) == np.complex128) else "single"
    return solve_table(verts, tris, centroids, normals, areas, freqs, doa_grid, out_h5_path,
                       panel_indices=panel_indices, chief_points=chief_points, use_chief=use_chief,
                       c=c, doa_chunk=doa_chunk, precision=precision, backend=backend,
                       integration=integration or "analytic", extra_metadata=extra_metadata,
                       resume=resume, verbose=verbose)
