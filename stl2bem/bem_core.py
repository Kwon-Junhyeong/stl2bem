"""Compute microphone transfer functions for rigid or locally reacting surfaces.

The time convention is exp(+jωt). For a unit vector d towards the source, the
incident plane wave is exp(+jk d·x). Point sources are normalized to unit
free-field pressure at the origin. Normals point out of the body.
"""
from __future__ import annotations

import math
import os
import time
import warnings
from contextlib import ExitStack, closing
from functools import partial

import h5py
import numpy as np

from .adjoint import _apply_rows, _prepare_rows, _restore_phase, _store_rows
from ._cost import (PLANE_FIELD_BYTES, POINT_FIELD_BYTES, adjoint_capacity, estimate_cost,
                    forward_columns, gmres_tolerance, incident_columns, iterations_estimate,
                    krylov_limit, use_adjoint)
from ._field import check_field_points, interior_coordinates, warn_resolution
from ._inputs import (axis_value, bm_lengths, check_source_distance, coordinates, directions,
                      element_arrays, frequencies, material_table, operator_frame,
                      panel_integration, point_solve_precision, positive_count,
                      source_positions, surface_vertices, unit_directions, workspace_mb)
from ._metadata import file_label
from ._table_io import (CONVENTION, NORMAL_TOL, ROW_TOL, check_previous_solve, create_table,
                        krylov_failure, pressure_tile, rebuilt_matrices, resume_table,
                        setup_fingerprint, table_axes, write_frequency)
from ._plane import (add_image, image_boundary, plane_gap, plane_height, plane_options,
                     reflected_wave)
from .backend import Backend
from .panels import _contact_angles
from .kernels import (Elements, _CollapsedTriangle, _assemble_hypersingular, _bm_terms,
                      _correct_burton_miller, _free_field_spectrum, _quadrature_rule,
                      add_single_layer, double_layer, hypersingular, plane_waves, point_sources)

C_SOUND = 343.0


def _format_size(nbytes):
    """Format a file or array size in binary units."""
    if nbytes < 1024:
        return f"{nbytes:.0f} B"
    for unit in ("KiB", "MiB", "GiB", "TiB"):
        nbytes /= 1024
        if nbytes < 1024 or unit == "TiB":
            return f"{nbytes:.1f} {unit}"


def _frequency_times(table, n):
    """Return the optional vector of solve times, in seconds."""
    times = table.get("frequency_seconds")
    if isinstance(times, h5py.Dataset) and times.shape == (n,) and times.dtype.kind == "f":
        return times
    return None


class TimeLimitReached(TimeoutError):
    """A frequency sweep paused at a frequency boundary.

    Attributes
    ----------
    completed, reused, failed, pending : int
        Total complete frequencies, results reused from previous runs, failed
        attempts in this run and frequencies still to attempt.
    next_frequency : float
        First pending frequency in Hz.
    elapsed : float
        Wall time in seconds, including preparation.
    """

    def __init__(self, freq, completed, reused, failed, pending, elapsed, *, opened=True):
        self.completed = int(completed)
        self.reused = int(reused)
        self.failed = int(failed)
        self.pending = int(pending)
        self.next_frequency = float(freq)
        self.elapsed = float(elapsed)
        message = (f"Time limit reached after {elapsed:.3g} s. "
                   f"{completed} complete ({reused} reused), {failed} failed, "
                   f"{pending} pending. Paused before {axis_value(freq)} Hz.")
        if completed == reused and not failed:
            message += " Preparation used the entire time allowance. Increase the time limit."
        if not opened:
            message += " No output was written."
        super().__init__(message)


class FrequencyLimitReached(RuntimeError):
    """A sweep paused after the requested number of new frequency solves.

    Attributes
    ----------
    completed, reused, failed, pending : int
        Total complete frequencies, results reused from previous runs, failed
        attempts in this run and frequencies still to attempt.
    next_frequency : float
        First pending frequency in Hz.
    """

    def __init__(self, freq, completed, reused, failed, pending):
        self.completed = int(completed)
        self.reused = int(reused)
        self.failed = int(failed)
        self.pending = int(pending)
        self.next_frequency = float(freq)
        super().__init__(f"Frequency limit reached. {completed} complete ({reused} reused), "
                         f"{failed} failed, {pending} pending. "
                         f"Paused before {axis_value(freq)} Hz.")


class _SolveBudget:
    """Wall-clock limit shared by the input processing and the frequency sweep."""

    def __init__(self, seconds):
        self.start = time.perf_counter()
        value = np.asarray(seconds)
        if (value.ndim or value.dtype.kind not in "iuf" or not np.isfinite(value)
                or value <= 0):
            raise ValueError("time_limit must be positive and finite in seconds")
        self.seconds = float(seconds)

    @classmethod
    def begin(cls, seconds):
        if seconds is None or isinstance(seconds, cls):
            return seconds
        return cls(seconds)

    def elapsed(self):
        return time.perf_counter() - self.start

    def expired(self):
        return self.elapsed() >= self.seconds


def spherical_doa_grid(n_az: int = 360, n_el: int = 181):
    """Uniform grid of azimuths in [0, 360) and elevations in [-90, 90] degrees.

    Parameters
    ----------
    n_az : int
        Number of azimuths.
    n_el : int
        Number of elevations including both poles. One elevation selects the horizontal plane.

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
    n_az = positive_count(n_az, "n_az")
    n_el = positive_count(n_el, "n_el")
    az = np.linspace(0, 360, n_az, endpoint=False)
    el = np.linspace(-90, 90, n_el) if n_el > 1 else np.zeros(1)
    return direction_grid(az, el), az, el


def direction_grid(azimuths, elevations=0):
    """Unit vectors towards sources at all combinations of the given angles.

    Parameters
    ----------
    azimuths : float or array_like
        Angles in degrees from +x towards +y.
    elevations : float or array_like
        Angles in degrees above the xy plane, from -90 to 90.

    Returns
    -------
    ndarray of shape (n_az * n_el, 3)
        Unit vectors in input order with elevation varying fastest.
    """
    axes = []
    for name, values in (("azimuths", azimuths), ("elevations", elevations)):
        angles = np.atleast_1d(values)
        if (angles.ndim != 1 or not angles.size or angles.dtype.kind not in "iuf"
                or not np.isfinite(angles).all()):
            raise ValueError(f"{name} must contain finite angles in degrees")
        axes.append(angles.astype(np.float64, copy=False))
    az, el = axes
    if np.any(abs(el) > 90):
        raise ValueError("elevations must lie between -90 and 90 degrees")
    az = np.fmod(az, 360.)
    # Use the same coordinates for equivalent angles without rounding a
    # small negative azimuth to a full turn.
    az = np.where((az < 0) & ((az + 360.) - 360. == az), az + 360., az)
    a, e = np.meshgrid(np.deg2rad(az), np.deg2rad(el), indexing="ij")
    a, e = a.ravel(), e.ravel()
    doa = np.column_stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    return doa


def _check_metadata(extra):
    for name in extra or ():
        if not isinstance(name, str) or not name or "\0" in name:
            raise ValueError("extra_metadata requires nonempty string keys without null bytes")
        if name == "rigid_plane_z":
            raise ValueError("set rigid_plane_z as a solver option")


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
        Nonnegative frequencies [Hz].
    out_h5_path : str or Path
        HDF5 file to write, in the layout of `solve_table`.
    c : float
        Speed of sound [m/s].
    extra_metadata : dict, optional
        Attributes added to the file. Standard file labels omit directories.
    freq_chunk : int
        Upper bound on the number of frequencies per block.
    verbose : bool
        Print the name and size of the file.
    sources : array_like, shape (S, 3), optional
        Positions of point sources [m].

    Returns
    -------
    None
    """
    freqs = frequencies(freqs, c)
    _check_metadata(extra_metadata)
    panel_pos = coordinates(panel_pos, "receivers")
    freq_chunk = positive_count(freq_chunk, "freq_chunk")
    if sources is not None:
        sources, doa_grid = source_positions(sources)
        check_source_distance(sources, panel_pos)
    doa_grid = directions(doa_grid)
    wave_grid = unit_directions(doa_grid) if sources is None else doa_grid
    N, G, F = len(panel_pos), len(doa_grid), len(freqs)
    kk = 2.0 * np.pi * freqs / c
    with h5py.File(out_h5_path, "w") as f:
        data = table_axes(freqs, doa_grid, panel_pos, sources)
        data.update(areas=np.ones(N, "float32"),
                    panel_indices_in_full_mesh=np.arange(N, dtype=np.int64))
        attrs = dict(mesh_type="free_field", use_chief=False, c_sound=c,
                     incidence="plane" if sources is None else "point",
                     convention=CONVENTION + " Free field: p = p_inc (no body).")
        if wave_grid is not doa_grid:
            attrs["normalized_directions"] = True
        p = create_table(f, data, attrs, extra_metadata)
        rows, width, _ = pressure_tile(N, G)
        step = min(freq_chunk, 524288 // (rows * width))
        for f0 in range(0, F, step):
            f1 = min(f0 + step, F)
            for r in range(0, N, rows):
                receivers = panel_pos[r:r + rows]
                for d in range(0, G, width):
                    grid = wave_grid[d:d + width]
                    src = None if sources is None else sources[d:d + width]
                    block = np.empty((len(receivers), len(grid), f1 - f0), np.complex128)
                    _free_field_spectrum(block, kk[f0:f1], receivers, grid, src)
                    block = block.astype(np.complex64)
                    if not np.isfinite(block).all():
                        raise FloatingPointError("non-finite free-field pressure")
                    p[r:r + rows, d:d + width, f0:f1] = block
            f["freq_done"][f0:f1] = 1
    if verbose:
        print(f"[FF ] saved free-field table: {file_label(out_h5_path)} "
              f"({_format_size(os.path.getsize(out_h5_path))})")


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


def _surface_entries(positions, indices, weights, verts, tris):
    """Signed solid angles for distinct receiver and triangle pairs with nonzero weights."""
    ordered = np.sort(np.where(weights != 0, indices, -1), axis=1)
    rows, slots = np.nonzero(np.diff(ordered, axis=1, prepend=-1))
    cols = ordered[rows, slots]
    vertices = np.asarray(verts, np.float64)[np.asarray(tris)[cols]]
    angles = _contact_angles(positions[rows], *vertices.transpose(1, 0, 2))
    return rows, cols, angles / (4 * math.pi)


def _single_columns(n, quad, freqs, incidence):
    """Estimate whether column assembly can recover the initial compilation cost."""
    # Count the full request so resuming a table does not change the choice.
    count = len(freqs) if incidence == "point" else np.count_nonzero(freqs)
    # Each extra quadrature point repeats only the dynamic part of the kernel.
    return n * n * count * (1 + (quad - 1) / 4) >= 128_000_000


def _assemble_direct(k, el, interior, weight, coefficient, alpha, integration, budget_mb,
                     boundary, extra, *, fused=True, plane=None):
    dtype = boundary.dtype
    near_bm = alpha is not None and integration == "near"
    rule = "analytic" if near_bm else integration
    combined = (plane is not None and rule == "analytic" and fused
                and image_boundary(boundary, k, el, plane, budget_mb))
    if not combined:
        double_layer(k, el.centroids, el, dtype, rule, exclude_self=True,
                     budget_mb=budget_mb, out=boundary, fused=fused)
        if plane is not None:
            add_image(boundary, k, el.centroids, el, plane, rule, budget_mb)
    diag = el.bk.xp.arange(el.n)
    boundary[diag, diag] += .5
    if coefficient is not None:
        add_single_layer(boundary, k, el.centroids, el, coefficient, budget_mb)
    if alpha is not None:
        _assemble_hypersingular(boundary, k, el, alpha, budget_mb=budget_mb)
        if near_bm:
            _correct_burton_miller(boundary, k, el, alpha)
    if interior is not None:
        double_layer(k, interior, el, dtype, integration, budget_mb=budget_mb, out=extra)
        if coefficient is not None:
            add_single_layer(extra, k, interior, el, coefficient, budget_mb)
        if plane is not None:
            add_image(extra, k, interior, el, plane, rule, budget_mb)
        if weight != 1.:
            extra *= weight


def _assemble_band(matrix, k, el, interior, weight, integration, budget_mb, boundary, extra):
    """Fill one boundary matrix and any CHIEF rows for the same wavenumber."""
    boundary[:] = matrix
    if interior is not None:
        double_layer(k, interior, el, boundary.dtype, integration, budget_mb=budget_mb, out=extra)
        if weight != 1.:
            extra *= weight


def _frequency_factors(indices, workers, el, interior, weights, c, freqs,
                       integration, budget_mb, plane=None):
    """Factor independent CPU matrices and yield them in the requested order."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    from copy import copy

    bk, n = el.bk, el.n

    def factor(body, i):
        start = time.perf_counter()
        k = 2 * np.pi * freqs[i] / c
        weight = float(weights[i]) if weights is not None else 1.
        points = interior if weight else None
        assemble = partial(_assemble_direct, k, body, points, weight, None, None,
                           integration, budget_mb, plane=plane)
        if points is None:
            a = bk.matrix(n, n, np.complex128)
            assemble(a, None)
            result = bk.lu_factor(a)
        else:
            result = bk._factor_chief(n, len(points), np.complex128, assemble)
        return result, time.perf_counter() - start

    # Populate the shared geometry before starting workers. The list of
    # recently used receiver and interior blocks stays private to each worker.
    rest = iter(indices)
    el._frequency_workers = workers
    yield factor(el, next(rest))
    bodies = [copy(el) for _ in range(workers)]
    for body in bodies:
        body._near_extra = list(el._near_extra)
    queue = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for j, i in enumerate(rest):
            queue.append(pool.submit(factor, bodies[j % workers], i))
            if len(queue) == workers:
                yield queue.popleft().result()
        while queue:
            yield queue.popleft().result()


def _refinement_tile(n, m, r, budget_mb):
    from .cuda_kernels import lsqr_layout

    # Leave enough room for the iterates and row products within the space
    # of the double precision matrix used if refinement fails.
    room = m * (8 * n - 160 * r - 24)
    tile, _ = lsqr_layout(n, r, min(budget_mb, room / 2**20))
    return tile


def _refine_panels(k, el, interior, receivers, weight, integration, budget_mb, tile):
    """Refine CHIEF rows without keeping a second dense matrix on the GPU."""
    from .cuda_kernels import lsqr_products
    from .kernels import _near_blocks

    bk, xp = el.bk, el.bk.xp
    n, m = el.n, el.n + len(interior)
    a = bk.matrix(m, n, np.complex64)
    _assemble_direct(k, el, interior, weight, None, None, integration, budget_mb, a[:n], a[n:])
    targets = xp.concatenate([el.centroids, interior])
    corrections = tuple(_near_blocks(targets, el, n)) if integration == "near" and k else ()

    def products(z):
        return lsqr_products(k, targets, el, z, None, None, weight, corrections, tile)

    return bk._refine_adjoint(a, receivers, products=products)


def solve_table(verts, tris, centroids, normals, areas, freqs, doa_grid, out_h5_path,
                receivers=None, panel_indices=None, receiver_elements=None,
                chief_points=None, use_chief=True,
                c=C_SOUND, doa_chunk=4096, precision="single", backend="auto",
                integration="auto", dyn_quad=1, budget_mb=256.0,
                extra_metadata=None, resume=False, verbose=True, sources=None, formulation="chief",
                adjoint="auto", solver="direct", tol=1e-5, maxiter=None, krylov="auto",
                chief_rule="depth", normalized_admittance=0.0, *, impedance=None,
                material_ids=None, rho=None, nearfield=None, check_pressure=False,
                time_limit=None, chief_band=False, max_frequencies=None,
                save_adjoint=False, overwrite=True, reuse_adjoint=False, frequency_workers=1,
                rigid_plane_z=None, cpu_band_threads=None):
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
        Nonnegative frequencies [Hz].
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
        Points strictly inside the body [m]. By default `stl2bem.chief_points`
        chooses them for the highest frequency.
    use_chief : bool
        Add the CHIEF rows. A thin-walled body that has no admissible interior point is solved
        with the CBIE alone.
    chief_band : bool
        For closed rigid meshes, increase the weight of the interior equations from zero
        to one between half and three quarters of the first Dirichlet frequency of the
        axis-aligned bounding box. Applies to supplied points too. The default uses
        unit weights at every frequency. GMRES uses interior points only for a check.
    c : float
        Speed of sound [m/s].
    doa_chunk : int
        Directions per block. Block size affects memory use and can change rounding.
    precision : {"single", "double", "mixed"}
        Mixed precision refines rigid adjoint solves with single precision LU
        factors or, on the GPU with interior equations, QR factors. Residuals
        and other direct solves use double precision. In iterative solves only
        GMRES Arnoldi products use single precision. LSQR and the CHIEF probe
        use double precision. For nearby point sources, a single precision
        iterative solve uses double precision for the sweep if LSQR can run.
        Rigid LSQR skips frequencies with high inverse gain in single precision.
        For slender or closely spaced panels a single precision direct solve of the
        rigid CBIE uses double precision for the matrix and receiver rows.
        Stored pressures are complex64.
    backend : {"auto", "cupy", "numpy"}
        GPU if one can be used, GPU, or CPU.
    integration : {"auto", "analytic", "near", "centroid"}
        The default uses "near" for closely spaced opposing panels and, with
        Burton-Miller, for nearby tilted edges. Otherwise it uses "analytic".
        ``"near"`` adds a correction for close triangles to analytic integration.
        Surface receivers accept ``"auto"``, ``"analytic"`` and ``"near"``.
    dyn_quad : {1, 3, 7}
        Points of the triangle rule for the dynamic part of the kernel.
    budget_mb : float
        Target workspace for assembly and iterative solver blocks [MiB]. Geometry and the
        smallest block can exceed this amount.
    extra_metadata : dict, optional
        Attributes added to the file. Standard file labels omit directories.
        The attributes of the solver are not replaced.
    resume : bool or "check"
        True retries unfinished frequencies, including those with unconverged or
        non-finite pressures. Keep the same settings or increase the iteration limit.
        "check" validates an existing file and returns its recorded status for each
        frequency without reading pressure values or writing to the file.
    verbose : bool
        Print the setup and show the progress.
    sources : array_like, shape (S, 3), optional
        Positions of point sources [m] (near field), given with ``doa_grid=None``.
    formulation : {"chief", "burton-miller"}
        ``"chief"`` solves the CBIE with CHIEF rows by least squares. ``"burton-miller"`` adds
        the normal-derivative equation with coefficient -j min(1/k, k L²), where L is
        the equal-area sphere diameter of each closed surface. CHIEF settings are ignored.
    adjoint : {"auto", True, False}
        Solve per receiver (True) or per direction (False). ``"auto"`` solves per receiver when
        there are fewer receivers than directions and the R x N receiver rows fit `budget_mb`.
    solver : {"direct", "iterative"}
        ``"direct"`` assembles and factorizes the matrix. ``"iterative"`` is the matrix-free
        solver of `stl2bem.iterative`, for the CHIEF formulation or the CBIE alone.
    tol : float
        Upper limit on the iterative solver's relative residual estimate. GMRES
        and LSQR use at most 1e-7 in mixed or double precision. Single precision
        GMRES uses at most 1e-6. Nearby point sources and sensitive systems
        can require a smaller tolerance. For a double precision rigid CHIEF
        adjoint solve with LSQR and ``tol < 1e-5``, the original row residual
        must also meet ``tol`` unless `check_pressure` sets its own limits.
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
        the body. Zero gives the rigid boundary. Nonzero beta accepts ``"auto"``, ``"analytic"``
        and ``"near"``. NumPy requires double precision. CuPy also accepts single
        precision with either integration rule.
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
        LSQR also checks each unpreconditioned receiver row to a relative
        tolerance of 1e-5. If both rigid CHIEF solves converge but either check
        fails, LSQR retries once with a shifted ILU within the iteration limit.
        A frequency stays incomplete if either solve fails or any pressure differs
        by more than 1e-5 plus 0.001 times the adjoint pressure magnitude.
    time_limit : float, optional
        Wall time in seconds, including preparation. The solver finishes the current
        frequency and checks the limit before starting the next incomplete one.
    max_frequencies : int, optional
        Attempt at most this many new frequency solves. Reused results and the
        uniform plane wave at 0 Hz do not count. A failed iteration counts as an attempt.
    save_adjoint : bool, optional
        Store receiver rows for ``evaluate_directions``. Requires plane waves and
        selects an adjoint solve when ``adjoint="auto"``.
    reuse_adjoint : bool, optional
        Use up to three previous receiver solutions to start GMRES or LSQR at evenly spaced
        frequencies. Requires iterative double or mixed precision. Selects receiver
        solves when ``adjoint="auto"``. A resumed solve starts with no previous rows.
    rigid_plane_z : float, optional
        Height in metres of a rigid plane below the entire mesh and all receivers.
        For plane waves from nonnegative elevations, the pressure includes repeated
        scattering between the plane and a rigid body. Use double precision and
        the direct solver with the CHIEF formulation. At DC the pressure is two.
    frequency_workers : int, optional
        Maximum number of simultaneous CPU factorizations. Values above one
        require double precision, rigid plane waves and direct solves
        without a time limit. Each worker needs its own matrix. Set BLAS to
        one thread per worker before starting Python. The default is one.
    cpu_band_threads : int or None, optional
        Use 1 to 64 C++ threads for boundary assembly in a double precision CPU
        direct solve. Requires rigid plane waves, the conventional boundary integral
        equation and one or three quadrature points. The cached geometry and
        matrices together use up to budget_mb MiB in addition to solver workspace.
        The default uses the Python solver without the extension.
    overwrite : bool, optional
        Allow replacing an existing file when starting a new solve. Set to False
        to require a new path. A resumed solve always validates the existing file.

    Returns
    -------
    out_h5_path : str or Path
        The file, with the datasets ``p`` (complex64, shape (R, D, F)), ``doa_grid``, ``freqs``
        and ``positions``, and ``source_positions`` for point sources. The settings are stored
        as attributes. If a single precision CPU solve rebuilds a CHIEF matrix for QR,
        ``matrix_rebuilt`` marks those frequencies. The iterative solver adds ``solver_krylov``,
        ``solver_iterations``, ``solver_residual``, ``solver_products``, ``solver_converged``
        and ``solver_chief_residual``. In mixed precision, ``solver_single_products`` counts
        the single precision subset of ``solver_products``. With `check_pressure`,
        ``solver_pressure_ratio`` gives the largest difference divided by its
        allowed value and ``solver_row_residual`` gives the largest LSQR receiver
        row residual before preconditioning. For rigid surfaces with a near-field
        check, ``solver_ilu_gain`` and ``solver_effective_tol`` record the initial inverse
        gain and the tolerance used. For LSQR, ``solver_ilu_shifted`` identifies the
        shifted factorization and ``solver_equation_residual`` records any residual
        measured before preconditioning. When single precision GMRES corrects selected
        directions or receiver rows, ``solver_refined_columns`` counts them and
        ``solver_correction_residual`` gives their largest residual before rounding.
        With `reuse_adjoint`, ``solver_history_size`` counts prior frequencies used
        for prediction and ``solver_reused_receivers`` counts accepted guesses.
        ``frequency_seconds`` records the latest solve at each frequency in seconds,
        excluding file writes. Untimed entries and plane waves at 0 Hz have NaN.
    ndarray of str
        Only for resume="check". Status labels follow the order of freqs.
        "complete" indicates a candidate for reuse. "recheck" indicates a solve
        that needs a new convergence check. Other labels match inspect --progress.

    Raises
    ------
    ValueError
        If the inputs are inconsistent or the settings differ from the file to resume.
        A point source cannot lie inside the body, at the origin or at a receiver.
    FloatingPointError
        If a direct solve produces a non-finite pressure.
    TimeLimitReached
        If frequencies remain when the limit is reached. Use resume=True with
        the same inputs and a new time allowance to continue.
    FrequencyLimitReached
        If more frequencies remain after `max_frequencies` solves. The file retains
        the full frequency grid and all completed results.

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
    budget = _SolveBudget.begin(time_limit)
    budget_mb = workspace_mb(budget_mb)
    checking = isinstance(resume, str) and resume == "check"
    _quadrature_rule(dyn_quad)
    if not checking and not isinstance(resume, (bool, np.bool_)):
        raise ValueError("resume must be True, False or 'check'")
    if not isinstance(save_adjoint, (bool, np.bool_)):
        raise ValueError("save_adjoint must be a boolean")
    if not isinstance(reuse_adjoint, (bool, np.bool_)):
        raise ValueError("reuse_adjoint must be a boolean")
    if reuse_adjoint:
        if solver != "iterative" or precision not in ("double", "mixed") or not adjoint:
            raise ValueError("reuse_adjoint requires iterative receiver solves "
                             "in double or mixed precision")
        if adjoint == "auto":
            adjoint = True
    if not isinstance(check_pressure, (bool, np.bool_)):
        raise ValueError("check_pressure must be a boolean")
    if not isinstance(overwrite, (bool, np.bool_)):
        raise ValueError("overwrite must be a boolean")
    if save_adjoint:
        if sources is not None or adjoint is False:
            raise ValueError("save_adjoint requires plane waves and receiver solves")
        if adjoint == "auto":
            adjoint = True
    if max_frequencies is not None:
        max_frequencies = positive_count(max_frequencies, "max_frequencies")
    if np.ndim(normalized_admittance) != 0:
        raise ValueError("normalized_admittance must be a scalar")
    try:
        beta = complex(normalized_admittance)
    except (ValueError, TypeError) as exc:
        raise ValueError("normalized_admittance must be a complex scalar") from exc
    if not np.isfinite(beta) or beta.real < 0:
        raise ValueError("normalized_admittance must be finite with nonnegative real part")
    freqs = frequencies(freqs, c)
    verts, tris, centroids, normals, areas = element_arrays(verts, tris, centroids, normals, areas)
    if impedance is not None:
        if beta:
            raise ValueError("give impedance or normalized_admittance, not both")
        z, ids, coeff = material_table(impedance, material_ids, rho, c, freqs, len(tris))
        uniform = np.all(ids == 1)
    elif material_ids is not None or rho is not None:
        raise ValueError("material_ids and rho require impedance")
    if beta or impedance is not None:
        if (backend not in ("numpy", "auto", "cupy") or precision not in ("single", "double")
                or (precision != "double" and backend != "cupy")
                or formulation != "chief" or integration not in ("auto", "analytic", "near")):
            raise ValueError("impedance or normalized_admittance requires CBIE, integration "
                             "'auto', 'analytic' or 'near' and double precision unless "
                             "backend='cupy'")
        if backend == "auto":
            backend = "numpy"
    if precision not in ("single", "double", "mixed"):
        raise ValueError("precision must be 'single', 'double' or 'mixed'")
    refine = precision == "mixed" and solver == "direct"
    if precision == "mixed" and (beta or impedance is not None or formulation != "chief"):
        raise ValueError("mixed precision requires rigid boundaries and CBIE")
    if integration not in ("auto", "analytic", "near", "centroid"):
        raise ValueError("integration must be 'auto', 'analytic', 'near' or 'centroid'")
    doa_chunk = positive_count(doa_chunk, "doa_chunk")
    if (receivers is None) == (panel_indices is None):
        raise ValueError("give exactly one of receivers= or panel_indices=")
    if receiver_elements is not None and receivers is None:
        raise ValueError("receiver_elements requires receivers")
    if formulation not in ("chief", "burton-miller"):
        raise ValueError(f"unknown formulation {formulation!r} (chief or burton-miller)")
    if solver not in ("direct", "iterative"):
        raise ValueError(f"unknown solver {solver!r} (direct or iterative)")
    iterative = solver == "iterative"
    if rigid_plane_z is not None:
        plane_options(sources is not None, iterative, formulation, beta or impedance is not None,
                      precision, integration)
        rigid_plane_z = plane_height(rigid_plane_z, surface_vertices(verts, tris))
    _check_metadata(extra_metadata)
    if check_pressure and (not iterative or precision != "double"):
        raise ValueError("check_pressure requires solver='iterative' and precision='double'")
    if nearfield is not None and not iterative:
        raise ValueError("nearfield requires solver='iterative'")
    if iterative:
        if precision == "mixed" and krylov == "lsqr":
            raise ValueError("mixed precision requires krylov='auto' or 'gmres'")
        if formulation != "chief":
            raise ValueError("solver='iterative' solves the CHIEF formulation (or the CBIE alone), "
                             "not Burton-Miller")
        maxiter = 1000 if maxiter is None else positive_count(maxiter, "maxiter")
        if krylov not in ("auto", "lsqr", "gmres"):
            raise ValueError(f"unknown krylov {krylov!r} (auto, lsqr or gmres)")
        if not 0 < float(tol) < 1:
            raise ValueError(f"tol must lie in (0, 1), got {tol!r}")
    bm = formulation == "burton-miller"
    if bm:
        use_chief = False  # Burton-Miller needs no interior points
    if not isinstance(chief_band, (bool, np.bool_)):
        raise ValueError("chief_band must be a boolean")
    if chief_band or rigid_plane_z is not None:
        from .stl_io import _edge_report
        defects, consistent, _ = _edge_report(np.asarray(tris))
        if defects or not consistent or not len(tris):
            option = "rigid_plane_z" if rigid_plane_z is not None else "chief_band"
            raise ValueError(f"{option} requires a closed, consistently oriented mesh")
    if chief_band:
        from .chief import _chief_cutoff, _chief_weights
        if not use_chief or beta or impedance is not None:
            raise ValueError("chief_band requires CHIEF and a rigid boundary")
        cutoff = _chief_cutoff(surface_vertices(verts, tris), c)
        row_weights = _chief_weights(freqs, cutoff)
        use_chief = bool(row_weights.any())
    frequency_workers = positive_count(frequency_workers, "frequency_workers")
    if cpu_band_threads is not None:
        cpu_band_threads = positive_count(cpu_band_threads, "cpu_band_threads")
        if (cpu_band_threads > 64 or frequency_workers != 1 or budget or iterative or bm
                or beta or impedance is not None or sources is not None or rigid_plane_z is not None
                or precision != "double" or backend not in ("numpy", "auto")
                or integration == "centroid" or dyn_quad not in (1, 3)):
            raise ValueError("cpu_band_threads requires 1 to 64 threads, one frequency worker, "
                             "rigid plane waves in free space, a double precision direct CPU "
                             "solve with 1 or 3 quadrature points, CHIEF or CBIE, analytic or "
                             "near integration and no time limit.")
        from ._band import _extension
        _extension()
        backend = "numpy"
    if frequency_workers > 1:
        if (backend == "cupy" or precision != "double" or iterative or bm or beta
                or impedance is not None or sources is not None or budget):
            raise ValueError("frequency_workers > 1 requires direct CPU solves for "
                             "rigid plane waves in double precision without time_limit")
        if backend == "auto":
            backend = "numpy"
    bk = Backend(backend)
    xp = bk.xp
    rdt, cdt = (np.float32, np.complex64) if precision == "single" else (np.float64, np.complex128)
    # Keep the input frame for file coordinates, source normalization and near pairs.
    # A large common offset would consume precision in single precision differences.
    origin = None
    wide = promote = False
    direct = not iterative and not beta and impedance is None
    automatic = integration == "auto"
    rigid_iterative = iterative and not beta and impedance is None
    integration, opposing, tight_pair, contact = panel_integration(
        verts, tris, centroids, normals, areas, integration, direct and precision == "single",
        normal_derivative=bm, check_iterative=rigid_iterative)
    if rigid_plane_z is not None and plane_gap(verts, tris, rigid_plane_z) and automatic:
        integration = "near"
    if iterative and integration == "centroid":
        dyn_quad = 1
    if automatic and integration == "near" and verbose:
        print("  Close panels. Using near integration. Check mesh convergence.")
    if precision == "single" or (precision == "mixed" and iterative):
        k_max = 2 * math.pi * float(np.max(freqs)) / c
        origin, wide, promote = operator_frame(verts, tris, centroids, areas, k_max, opposing,
                                               tight_pair)
        wide = wide and precision == "single"
        if wide:
            rdt = np.float64

    def local(points):
        return points if origin is None else np.asarray(points, np.float64) - origin

    if promote:
        cdt = np.complex128
        if verbose:
            print("  Thin walls or gaps. Using a double precision matrix and receiver rows.")
    shifted = origin is not None and precision == "single"
    boundary = local(verts) if shifted else verts
    centers = local(centroids) if shifted else centroids
    if use_chief and chief_points is None:  # automatic, as on the command line
        from .chief import chief_points as _find_chief_points
        from .stl_io import mesh_from_arrays
        chief_points = _find_chief_points(mesh_from_arrays(boundary, tris), n=20, seed=0,
                                          use_gpu=bk.gpu, verbose=verbose,
                                          k_max=2 * math.pi * float(np.max(freqs)) / c,
                                          rule=chief_rule)
        if shifted:
            chief_points = chief_points + origin
    elif use_chief:
        chief_points = interior_coordinates(chief_points, verts, tris, rdt, use_gpu=bk.gpu,
                                            origin=origin if shifted else None)
    if use_chief and len(chief_points) == 0:  # thin-walled body, see chief.chief_points
        use_chief = False
    from tqdm import tqdm

    if sources is not None:
        sources, doa_grid = source_positions(sources)
        check_field_points(sources, verts, tris, use_gpu=bk.gpu, name="point source")
        incidence = "point"
    elif doa_grid is None:
        raise ValueError("give doa_grid (plane waves) or sources (point sources)")
    else:
        incidence = "plane"
    input_grid = directions(doa_grid)
    doa_grid = unit_directions(input_grid) if incidence == "plane" else input_grid
    N, n_doa, n_freq = len(tris), len(doa_grid), len(freqs)
    if receivers is not None:
        positions = coordinates(receivers, "receivers")
        if receiver_elements is not None:
            if integration == "centroid":
                raise ValueError("surface receivers require integration='auto', "
                                 "'analytic' or 'near'")
            mode = "surface"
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
            # The exterior solid angle sets the scale at edges and vertices.
            r_scale = 1.0 + r_w.sum(axis=1)
            if not np.all(np.isfinite(r_scale)) or (r_scale < 1).any():
                raise ValueError("receiver_elements: the weights of a receiver must be finite with "
                                 "a non-negative sum")
        else:
            check_field_points(positions, verts, tris, use_gpu=bk.gpu)
            mode = "representation"
    else:
        panel_indices = np.asarray(panel_indices)
        if (panel_indices.ndim != 1 or panel_indices.size == 0
                or panel_indices.dtype.kind not in "iu"):
            raise ValueError("panel_indices must be a nonempty vector of integer indices")
        if (panel_indices < 0).any() or (panel_indices >= N).any():
            raise ValueError(f"panel_indices out of range [0, {N})")
        panel_indices = panel_indices.astype(np.int64, copy=False)
        positions = np.asarray(centroids, np.float64)[panel_indices]
        mode = "element"
    if rigid_plane_z is not None:
        plane_height(rigid_plane_z, centers, doa_grid, positions)
    R = len(positions)
    requested_precision = precision
    source_peak = 0.
    if incidence == "point":
        check_source_distance(sources, positions)
        if mode == "representation":
            warn_resolution(positions, np.asarray(verts, np.float64), np.asarray(tris),
                            receiver=True)
        edge = float(np.sqrt(2 * np.mean(areas)))
        peaks = check_source_distance(sources, centroids, "centroids", within=2 * edge, peaks=True)
        source_peak = float(peaks.max())
        close_sources = peaks > 0
        if use_chief:
            check_source_distance(sources, chief_points, "CHIEF points")
        if iterative:
            precision = point_solve_precision(precision, krylov, use_chief, source_peak)
            if precision != requested_precision:
                rdt, cdt = np.float64, np.complex128
                if verbose:
                    print("  Nearby point sources. Using double precision for the LSQR sweep.")
    if adjoint == "auto":
        adjoint = use_adjoint(N, R, n_doa, np.dtype(cdt).itemsize, budget_mb)
    elif not isinstance(adjoint, bool):
        raise ValueError(f"adjoint must be 'auto', True or False, not {adjoint!r}")
    c_inc = {"element": 0, "representation": 1, "surface": 2}[mode]

    if chief_band and not use_chief:
        row_weights.fill(0.)
    active = row_weights > 0 if chief_band else None
    scheme = "BM" if bm else ("CHIEF" if use_chief else "CBIE")
    if chief_band and verbose:
        print(f"  CHIEF threshold: {cutoff:.6g} Hz, interior points enabled at "
              f"{active.sum()} of {n_freq} frequencies")
    if verbose:
        print(f"[BEM-{scheme}] {n_freq} freq x {n_doa} "
              f"{'point sources' if incidence == 'point' else 'DOA'}, "
              f"mesh {N} elements -> {R} receivers "
              f"({mode}){f' + {len(chief_points)} CHIEF points' if use_chief else ''}")
        if bk.fallback_reason:
            print(f"          GPU not used: {bk.fallback_reason}")
        print(f"          backend={bk.name}, precision={precision}, integration={integration}"
              f"{f' (dynamic part {dyn_quad}-point)' if integration != 'centroid' else ''}, "
              f"solves per {'receiver' if adjoint else 'direction'}, "
              f"pressure array {_format_size(R * n_doa * n_freq * 8)}")
        if iterative:
            print(f"          solver=iterative (near-field ILU), tol={tol:g}, "
                  f"maxiter={maxiter}")
            if precision == "single" and tol < 1e-6:
                print("          warning: single-precision products level off near a residual of "
                      "1e-6; use precision='double' for smaller tolerances")

    if iterative:  # element pairs of the near-field preconditioner (geometry only)
        from .iterative import (CHIEF_RESIDUAL_MAX, NEARFIELD_RADIUS, PROBE_MAXITER, THIN_FRACTION,
                                IterativeSystem, double_layer_apply, mean_edge, nearfield_pairs,
                                probe_field, product_kernels, thin_fraction)
        nf_radius = NEARFIELD_RADIUS * mean_edge(verts, tris)
        nf_pairs = None
        if nearfield is not None:
            nearfield._check_mesh(centroids, normals, nf_radius)
            nnz, thin = nearfield.nnz, nearfield.thin_fraction
        elif checking:
            from .iterative import _nearfield_stats
            nnz, thin = _nearfield_stats(centroids, normals, nf_radius)
        else:
            nf_pairs = nearfield_pairs(centroids, nf_radius)
            nnz = N + len(nf_pairs[0])
            thin = thin_fraction(normals, centroids, nf_pairs)
        cap = krylov_limit("double", source_peak)
        correction_tol = min(tol, gmres_tolerance(adjoint), cap)
        forward_tol = min(tol, gmres_tolerance(False), cap) if check_pressure else tol
        adjoint_tol = min(tol, gmres_tolerance(True), cap) if check_pressure else tol
        rigid = not (beta or impedance is not None)
        square_lsqr = (krylov == "lsqr" and contact.close and rigid
                       and (not use_chief or chief_band))
        if krylov == "auto":  # GMRES on the square CBIE where LSQR is slow (stl2bem.iterative)
            krylov_used = "gmres" if (not use_chief or thin >= THIN_FRACTION) else "lsqr"
        else:
            krylov_used = krylov

    local_chief = local(chief_points) if shifted and use_chief else chief_points
    axis_type = np.float64 if shifted or incidence == "point" else rdt
    geom = axis_type if mode == "element" else np.float64
    arrays = [("verts", verts, np.float64), ("tris", tris, np.int64),
              ("centroids", centroids, geom), ("normals", normals, geom), ("areas", areas, geom),
              ("freqs", freqs, np.float64), ("positions", positions, geom)]
    dir_type = np.float64 if mode == "representation" else axis_type
    arrays.append(("sources", sources, np.float64) if incidence == "point"
                  else ("doa_grid", doa_grid, dir_type))
    if shifted:
        arrays.append(("operator_origin", origin, np.float64))
    if use_chief:
        arrays.append(("chief_points", chief_points, axis_type))
    if mode == "surface":
        arrays += [("receiver_index", r_idx, np.int64), ("receiver_weight", r_w, np.float64)]
    if mode == "element":
        arrays.append(("panel_indices", panel_indices, np.int64))
    if impedance is not None:
        arrays += [("rho", rho, np.float64), ("impedance", z, np.complex128),
                   ("material_ids", ids, np.int64)]
    data = table_axes(freqs, input_grid, positions, sources)
    if shifted:
        data["operator_origin"] = origin
    attrs = dict(c_sound=c, use_chief=use_chief, n_full_mesh=N, receiver_mode=mode,
                 integration=integration, dyn_quad=dyn_quad, precision=requested_precision,
                 backend=bk.name,
                 convention=CONVENTION, incidence=incidence, formulation=formulation,
                 adjoint=bool(adjoint))
    if rigid_plane_z is not None:
        attrs["rigid_plane_z"] = rigid_plane_z
        arrays.append(("rigid_plane_z", rigid_plane_z, np.float64))
    lengths = bm_lengths(verts, tris, areas, freqs, c) if bm else None
    if lengths is not None:
        attrs["bm_coupling"] = "shell"
        data["bm_length_m"] = lengths
        arrays.append(("bm_length_m", lengths, np.float64))
    if doa_grid is not input_grid:
        attrs["normalized_directions"] = True
    if wide:
        attrs["coordinate_precision"] = "double"
    if promote:
        attrs["matrix_precision"] = "double"
    if mode == "element":
        data.update(normals=np.asarray(normals)[panel_indices].astype("float32"),
                    areas=np.asarray(areas)[panel_indices].astype("float32"),
                    panel_indices_in_full_mesh=panel_indices)
    if use_chief:
        data["chief_points"] = np.asarray(chief_points, np.float64)
    elif not bm and not beta and impedance is None:
        from .chief import _interior_bound, _interior_notice
        bound = _interior_bound(surface_vertices(verts, tris), c)
        if bound is not None:
            attrs["interior_bound_hz"] = bound
            if rigid_plane_z is not None:
                notice = _interior_notice(bound, freqs, rigid_plane=True)
                if notice:
                    warnings.warn(notice, RuntimeWarning, stacklevel=2)
    if chief_band:
        attrs["chief_cutoff_hz"] = cutoff
        data["chief_active"] = active.astype(np.uint8)
        data["chief_weight"] = row_weights
        arrays.extend([("chief_active", active, np.uint8),
                       ("chief_weight", row_weights, np.float64)])
    if beta:
        attrs["normalized_admittance"] = beta
    if impedance is not None:
        attrs["rho"] = float(rho)
        data.update(impedance=z, material_ids=ids)
    if iterative:
        mixed = (chief_band and use_chief and krylov == "auto" and krylov_used == "lsqr"
                 and np.any(~active & ((freqs > 0) | (incidence == "point"))))
        if incidence == "point" and requested_precision == "single":
            attrs["solver_precision"] = precision
        attrs.update(solver="iterative", solver_method="AUTO" if mixed else krylov_used.upper(),
                     solver_tol=float(tol), solver_maxiter=maxiter, preconditioner="near-field ILU",
                     nearfield_radius_m=nf_radius, krylov=krylov, thin_fraction=thin,
                     nearfield_nnz=nnz)
        if check_pressure:
            attrs.update(check_pressure=True, forward_tol=forward_tol, adjoint_tol=adjoint_tol)
        else:
            if precision != "single" and krylov != "gmres" and (use_chief or krylov == "lsqr"):
                attrs["lsqr_tol"] = min(tol, cap)
            if rigid and (use_chief or square_lsqr):
                attrs["lsqr_probe"] = True
                if krylov != "gmres" and precision == "double" and tol < ROW_TOL:
                    key = "lsqr_row_tol" if adjoint else "lsqr_normal_tol"
                    attrs[key] = float(tol)
            if rigid and krylov == "lsqr":
                attrs["lsqr_square"] = square_lsqr
            if krylov_used == "gmres" or mixed:
                attrs["gmres_probe"] = rigid and contact.close
                attrs["gmres_tol"] = min(tol, krylov_limit(precision, source_peak))
                if precision == "single":
                    attrs["gmres_correction_tol"] = correction_tol
                if rigid and contact.tight:
                    attrs["gmres_tight"] = True
    if save_adjoint:
        attrs["save_adjoint"] = True
    history = None
    if reuse_adjoint:
        from .iterative import _AdjointHistory
        attrs["reuse_adjoint"] = True
        history = _AdjointHistory()
    wide_phase = adjoint and incidence == "plane" and "gmres_correction_tol" in attrs
    fingerprint = setup_fingerprint(arrays, attrs)
    attrs["setup_sha256"] = fingerprint(maxiter)

    def table_state(f, new):
        if not new:
            check_previous_solve(f, attrs, verts, tris, centroids, normals, areas)
        flags = rebuilt_matrices(f, arrays, attrs) if "matrix_rebuilt" in f else None
        saved_rows = None
        if save_adjoint:
            direct = r_scale if mode == "surface" else np.full(R, c_inc)
            geometry_dtype = rdt
            if wide_phase:
                previous = f.get("adjoint/points")
                if new or getattr(previous, "dtype", None) == np.float64:
                    geometry_dtype = np.float64
            saved_rows = _prepare_rows(f, new, centers, normals if bm else None,
                                       local_chief if use_chief else None,
                                       local(positions) if shifted else positions,
                                       direct, geometry_dtype, cdt)
        return saved_rows, flags

    if checking:
        with h5py.File(out_h5_path, "r") as table:
            table_state(table, False)
            return resume_table(table, data, attrs, fingerprint, None, verbose, extra_metadata)

    el = Elements(bk, boundary, tris, centers, normals, areas, dyn_quad=dyn_quad, real_dtype=rdt,
                  centroid_rule=integration == "centroid" and not bm)
    fused = (bk.gpu or cdt != np.complex64 or _single_columns(N, dyn_quad, freqs, incidence))
    inner = None
    prepare_inner = iterative and precision == "mixed"
    if iterative:
        attrs["solver_kernels"] = product_kernels(el, integration)
    if lengths is not None:
        lengths = bk.asarray(lengths, dtype=np.float64)
    doa_g = bk.asarray(doa_grid, dtype=rdt) if incidence == "plane" else None
    src_g = bk.asarray(sources, dtype=np.float64) if incidence == "point" else None

    receiver_doa = doa_g
    if incidence == "plane" and (mode == "representation" or wide_phase) and rdt == np.float32:
        receiver_doa = bk.asarray(doa_grid, dtype=np.float64)

    def incident(k, pts, d0, d1, bm_normals=None):
        """Incident field of the directions d0:d1 at the points."""
        if incidence == "plane":
            d = receiver_doa if pts.dtype == np.float64 else doa_g
            wave = plane_waves(k, d[d0:d1], pts, cdt, xp, bm_normals=bm_normals,
                               parallel=frequency_workers == 1)
            if rigid_plane_z is not None:
                wave += reflected_wave(k, d[d0:d1], pts, rigid_plane_z, cdt, xp,
                                       parallel=frequency_workers == 1)
            return wave
        return point_sources(k, src_g[d0:d1], pts, cdt, xp, bm_normals=bm_normals)

    interior = bk.asarray(local_chief, dtype=rdt) if use_chief else None
    if incidence == "point":
        # The amplitude varies as 1/r. Rounding either endpoint before
        # subtracting can move a nearby source onto a microphone.
        cen_g = bk.asarray(centroids, dtype=np.float64)
        rec_g = bk.asarray(positions, dtype=np.float64)
        incident_chief = bk.asarray(chief_points, dtype=np.float64) if use_chief else None
    else:
        # Large receiver rows amplify phase errors before the final sum.
        cen_g = bk.asarray(centers, dtype=np.float64) if wide_phase else el.centroids
        receiver_dtype = np.float64 if mode == "representation" or wide_phase else rdt
        rec_g = bk.asarray(local(positions) if shifted else positions, dtype=receiver_dtype)
        incident_chief = (bk.asarray(local_chief, dtype=np.float64)
                          if wide_phase and use_chief else interior)
    pidx_g = bk.asarray(panel_indices) if mode == "element" else None
    ridx_g = bk.asarray(r_idx) if mode == "surface" else None
    rw_g = bk.asarray(r_w, dtype=rdt) if mode == "surface" else None
    # 1 + sum of the weights
    scale_g = bk.asarray(r_scale, dtype=rdt) if mode == "surface" else None
    incident_scale = (bk.asarray(r_scale, dtype=np.float64)
                      if wide_phase and mode == "surface" else scale_g)
    # The receiver rows are computed from double-precision geometry: a surface receiver is evaluated
    # a nanometre above its element (panels.surface_receivers), far below the rounding of
    # single-precision coordinates, and the corrected surface value
    # (1 + sum w) (p_inc - M p) - sum w p_j holds in the limit of zero height, with an error that
    # grows linearly with the height. These are only R x N entries; in double precision they are
    # the arrays of the system.
    if mode != "element" and (rdt != np.float64 or shifted):
        el_rec = Elements(bk, verts, tris, centroids, normals, areas, dyn_quad=dyn_quad,
                          real_dtype=np.float64)
    else:
        el_rec = el
    qr_elements = el if rdt == np.float64 else None
    if not shifted and el_rec is not el:
        qr_elements = el_rec

    def rebuild_chief(k, weight, b, extra):
        """Recover the original geometry before QR of a sensitive single precision system."""
        nonlocal qr_elements, rebuilt
        if qr_elements is None:
            qr_elements = Elements(bk, boundary, tris, centers, normals, areas, dyn_quad=dyn_quad,
                                   real_dtype=np.float64, centroid_rule=integration == "centroid")
        _assemble_direct(k, qr_elements, np.asarray(local_chief, dtype=np.float64),
                         weight, None, None, integration, budget_mb, b, extra, fused=fused)
        rebuilt = True

    same_frame = not shifted or incidence == "point"
    rec64 = rec_g if same_frame and rec_g.dtype == np.float64 else bk.asarray(positions, np.float64)
    if mode == "surface":
        touch_r, touch_j, angles = _surface_entries(positions, r_idx, r_w, verts, tris)
        touch_rows, touch_cols = bk.asarray(touch_r), bk.asarray(touch_j)
        static = bk.asarray(angles)

    def receiver_matrix(k, coefficient, r0=0, r1=None, *, precise=False):
        """Rows r0:r1 of the boundary operator at the receivers."""
        dtype = np.complex128 if precise or el_rec is not el else cdt
        rows = double_layer(k, rec64[r0:r1], el_rec, dtype, integration, budget_mb=budget_mb)
        if mode == "surface":
            # The dynamic double layer vanishes on each touching triangle in the limit.
            start, stop = np.searchsorted(touch_r, [r0, r0 + len(rows)])
            part = slice(start, stop)
            rows[touch_rows[part] - r0, touch_cols[part]] = static[part]
        if coefficient is not None:
            add_single_layer(rows, k, rec64[r0:r1], el_rec, coefficient, budget_mb)
        if rigid_plane_z is not None:
            add_image(rows, k, rec64[r0:r1], el_rec, rigid_plane_z, integration, budget_mb)
        return rows if precise else rows.astype(cdt, copy=False)

    buf = np.empty((R, n_doa), dtype=np.complex64)

    def receiver_rows(k, coefficient=None, start=0, count=R, *, precise=False):
        """Rows t for the receiver formula c_inc * p_inc(receivers) + t @ solution."""
        block = slice(start, start + count)
        if mode == "element":
            t = xp.zeros((count, N), dtype=np.complex128 if precise else cdt)
            t[xp.arange(count), pidx_g[block]] = 1
        else:
            t = receiver_matrix(k, coefficient, start, start + count, precise=precise)
            xp.negative(t, out=t)
            if mode == "surface":
                scale = bk.asarray(r_scale[block], dtype=np.float64) if precise else scale_g[block]
                weights = bk.asarray(r_w[block], dtype=np.float64) if precise else rw_g[block]
                t *= scale[:, None]
                for kk in range(ridx_g.shape[1]):
                    t[xp.arange(count), ridx_g[block, kk]] -= weights[:, kk]
        return t

    def directions_from_rows(k, W, bm_normals, chief_g, weight, chunk=doa_chunk, *, precise=False):
        """Fill buf with c_inc * p_inc(receivers) + W b for every direction.

        W = t A^+ has the shape (R, rows of the system). `chunk` directions are evaluated at a
        time.
        """
        if save_adjoint:
            _store_rows(saved, i, bk.asnumpy(W), N, weight)
        for d0 in range(0, n_doa, chunk):
            d1 = min(d0 + chunk, n_doa)
            b = incident(k, cen_g, d0, d1, bm_normals)
            out = _apply_rows(W[:, :N], b, xp, wide or precise, budget_mb)
            del b
            if chief_g is not None:
                rhs = incident(k, incident_chief, d0, d1)
                if weight != 1.:
                    rhs *= weight
                out += _apply_rows(W[:, N:], rhs, xp, wide or precise, budget_mb)
                del rhs
            if mode == "surface":
                out += incident_scale[:, None] * incident(k, rec_g, d0, d1)
            elif c_inc:
                out += c_inc * incident(k, rec_g, d0, d1)
            buf[:, d0:d1] = bk.asnumpy(out).astype(np.complex64)
            del out

    def solve_iterative(k, coefficient, chief_g, weight):
        """Solve one frequency with the matrix-free solver, fill buf and return the statistics.

        GMRES solves the square CBIE rows. With CHIEF points it first solves a probe field and
        measures how far the solution misses the CHIEF rows. With ``krylov="auto"`` a frequency
        whose probe misses them by more than CHIEF_RESIDUAL_MAX, which indicates an interior
        resonance close by, is solved by LSQR with the CHIEF rows.
        """
        nonlocal inner, prepare_inner
        method = "gmres" if krylov == "auto" and chief_g is None else krylov_used
        system = IterativeSystem(k, el, chief_g, cdt, integration,
                                 pairs=nf_pairs, tol=tol, maxiter=maxiter, budget_mb=budget_mb,
                                 krylov=method, coefficient=coefficient, chief_weight=weight)
        chief_res = float("nan")
        if method == "gmres" and chief_g is not None:
            bp = probe_field(k, el.centroids, chief_g, cdt, xp)
            system.maxiter = min(maxiter, PROBE_MAXITER)  # GMRES slows down close to a resonance
            chief_res = system.chief_residual(system.solve(bp), bp)
            system.maxiter = maxiter
            probe_ok = system.stats["converged"]
            # the products of the probe stay counted
            system.stats.update(iterations=0, residual=0.0, converged=True)
            if krylov == "auto" and (chief_res > CHIEF_RESIDUAL_MAX or not probe_ok):
                method = system.krylov = "lsqr"
        sensitive = False
        if method == "gmres" and "gmres_tol" in attrs:
            system.tol = attrs["gmres_tol"]
            system.check_roundoff = precision == "single"
            system.stats["effective_tol"] = system.tol
        if method == "gmres" and (attrs.get("gmres_probe") or (check_pressure and contact.gap)):
            sensitive = system.prepare_gmres(adjoint, nf_pairs if contact.gap else None,
                                             tight=contact.tight)
        if method == "gmres":
            if prepare_inner:
                prepare_inner = False
                if el._guard_angles:
                    warnings.warn("High aspect ratios or closely spaced edges require "
                                  "double precision in GMRES.",
                                  RuntimeWarning, stacklevel=2)
                else:
                    try:
                        inner = Elements(bk, local(verts), tris, local(centroids), normals,
                                         areas, dyn_quad=dyn_quad, real_dtype=np.float32)
                    except _CollapsedTriangle:
                        warnings.warn("A triangle collapses in single precision. "
                                      "GMRES will use double precision for this mesh.",
                                      RuntimeWarning, stacklevel=2)
            if not sensitive:
                system.inner_elements = inner
        system.stats.update(krylov=method, chief_residual=chief_res)
        verify = False
        if method == "lsqr" and "lsqr_tol" in attrs:
            system.tol = attrs["lsqr_tol"]
            system.stats["effective_tol"] = system.tol
        if method == "lsqr" and (square_lsqr if chief_g is None else attrs.get("lsqr_probe")):
            sensitive = system.prepare_lsqr(nf_pairs, adjoint)
            verify = sensitive and not check_pressure
            if "lsqr_row_tol" in attrs:
                system.row_tol = attrs["lsqr_row_tol"]
                verify = False
            elif "lsqr_normal_tol" in attrs:
                system.normal_tol = attrs["lsqr_normal_tol"]
                if sensitive:
                    system.normal_tol = min(system.normal_tol, NORMAL_TOL)
                verify = False
        if sensitive and precision == "single":
            # Rounding the operator can change pressures even at a small residual.
            system.stats.update(converged=False, iterations=0, residual=np.nan)
            buf.fill(complex(np.nan, np.nan))
            if save_adjoint and existing:
                saved[i] = complex(np.nan, np.nan)
            return system.stats
        if history is not None:
            if (method == "lsqr" and sensitive) or not freq:
                history.reset()
            else:
                changed = impedance is not None and i > 0 and not np.array_equal(z[:, i], z[:, i-1])
                capacity = adjoint_capacity(system.M, R, n_freq, budget_mb, lsqr=method == "lsqr")
                following = (i + 1 < n_freq and not done[i+1] and freqs[i+1] != 0
                             and attempted != max_frequencies
                             and (not chief_band or row_weights[i+1] == weight)
                             and (impedance is None or np.array_equal(z[:, i], z[:, i+1])))
                history.begin(i, freq, weight, changed, method, capacity,
                              freqs[i+1] if following else None)
        solve_pressures(system, k, coefficient, chief_g, weight, verify)
        stats = system.stats
        if verify:
            limit = ROW_TOL if adjoint else NORMAL_TOL
            stats["converged"] &= stats["equation_residual"] <= limit
        if (check_pressure and method == "lsqr" and chief_g is not None and coefficient is None
                and stats["converged"] and stats["iterations"] < maxiter
                and (stats["pressure_ratio"] > 1 or stats["row_residual"] > ROW_TOL)):
            previous = stats["iterations"]
            system.maxiter = maxiter - previous
            system.tol = adjoint_tol
            system.replace_ilu(nf_pairs, shifted=True)
            stats["setup_seconds"] += system.P.seconds
            if history is not None:
                history.reset()
            stats.update(initial_pressure_ratio=stats["pressure_ratio"],
                         initial_row_residual=stats["row_residual"], iterations=0, residual=0.)
            solve_pressures(system, k, coefficient, chief_g, weight)
            stats["iterations"] += previous
        return stats

    field_corrections = None

    def forward_values(k, coefficient, sol, d0, d1, *, columns=None):
        """Evaluate one direction block, or just its corrected columns in double precision."""
        nonlocal field_corrections
        if mode == "element":
            return sol[pidx_g, :]
        precise = columns is not None
        if precise:
            out = exact_incident(k, positions, columns + d0)
        else:
            out = incident(k, rec_g, d0, d1)
        if mode == "surface":
            r_step = max(1, int(budget_mb * 2 ** 20 // (N * 16)))
            for r0 in range(0, R, r_step):
                r1 = min(r0 + r_step, R)
                out[r0:r1] -= receiver_matrix(k, coefficient, r0, r1, precise=precise) @ sol
            scale = bk.asarray(r_scale, dtype=np.float64) if precise else scale_g
            weights = bk.asarray(r_w, dtype=np.float64) if precise else rw_g
            out *= scale[:, None]
            for kk in range(ridx_g.shape[1]):
                out -= weights[:, kk, None] * sol[ridx_g[:, kk], :]
            return out
        if integration == "near" and k and field_corrections is None:
            from .kernels import _near_blocks
            field_corrections = tuple(_near_blocks(positions, el_rec))
        rdl = double_layer_apply(k, rec64, el_rec, sol, np.complex128, integration,
                                 budget_mb=budget_mb, coefficient=coefficient,
                                 corrections=field_corrections)
        out -= rdl if precise else rdl.astype(cdt, copy=False)
        return out

    def exact_incident(k, points, indices):
        if incidence == "point":
            pts = bk.asarray(points, dtype=np.float64)
            return point_sources(k, src_g[xp.asarray(indices)], pts, np.complex128, xp)
        pts = local(points) if shifted else points
        directions = bk.asarray(doa_grid[indices], dtype=np.float64)
        return plane_waves(k, directions, bk.asarray(pts, dtype=np.float64), np.complex128, xp)

    full_geometry = el_rec if el_rec.real_dtype == np.float64 else None

    def original_elements():
        nonlocal full_geometry
        if full_geometry is None:
            full_geometry = Elements(bk, verts, tris, centroids, normals, areas, dyn_quad=dyn_quad,
                                     real_dtype=np.float64, centroid_rule=integration == "centroid")
        return full_geometry

    def correct_directions(system, k, b, sol, values, d0, d1):
        minimum = np.min(np.abs(values), axis=0)
        selected = system.correction_mask(b, sol, 1.e-5 + .001 * minimum)
        if incidence == "point":
            selected |= close_sources[d0:d1]
        columns = np.flatnonzero(selected)
        if not len(columns):
            return
        rhs = exact_incident(k, centroids, columns + d0)
        corrected = system.refine_forward(original_elements(), sol, rhs, columns, correction_tol)
        del rhs
        out = forward_values(k, system.original_coefficient, corrected, d0, d1, columns=columns)
        values[:, columns] = bk.asnumpy(out)

    def solve_pressures(system, k, coefficient, chief_g, weight, verify=False):
        """Evaluate the requested pressure table with the current preconditioner."""
        method = system.krylov
        if adjoint or check_pressure:
            if check_pressure:
                system.tol = min(system.tol, adjoint_tol)
            t = receiver_rows(k, coefficient)
            if method == "gmres" and system.check_roundoff:
                def precise_rows(start, count, columns):
                    rows = receiver_rows(k, coefficient, start, count, precise=True)
                    rhs = rows[xp.asarray(columns)].conj().T
                    return original_elements(), rhs, correction_tol

                W = system.adjoint(t, dtype=cdt, refine=precise_rows, near_source=source_peak > 0)
            elif history is not None and history.last is not None:
                W = system.adjoint(t, dtype=cdt, history=history)
            elif method == "gmres":
                W = system.adjoint(t, dtype=cdt)
            else:
                W = system.adjoint(t).astype(cdt, copy=False)
            if check_pressure and method == "lsqr":
                system.stats["row_residual"] = system.adjoint_residual(W, t)
            if verify:
                system.stats["equation_residual"] = system.adjoint_residual(W, t)
            del t
            step = incident_columns(N, system.M, R, np.dtype(cdt).itemsize, budget_mb,
                                    min(doa_chunk, n_doa), incidence, gpu=bk.gpu)
            directions_from_rows(k, W, None, chief_g, weight, step,
                                 precise=bool(system.stats.get("refined_columns")))
            del W
            if not check_pressure:
                return
            ratio = 0.
        if check_pressure:
            system.tol = forward_tol
        step = forward_columns(N, system.M, R, np.dtype(cdt).itemsize, budget_mb,
                               min(doa_chunk, n_doa), method)
        for d0 in range(0, n_doa, step):
            d1 = min(d0 + step, n_doa)
            b = incident(k, cen_g, d0, d1)
            if chief_g is not None:
                rhs = incident(k, incident_chief, d0, d1)
                if method == "lsqr" and weight != 1.:
                    rhs *= weight
                b = xp.vstack([b, rhs])
            sol = system.solve(b)
            if verify:
                error = system.normal_residual(sol, b)
                system.stats["equation_residual"] = max(
                    system.stats.get("equation_residual", 0.), error)
            out = forward_values(k, coefficient, sol, d0, d1)
            values = bk.asnumpy(out.astype(np.complex64, copy=False))
            del out
            if system.check_roundoff:
                correct_directions(system, k, b, sol, values, d0, d1)
            if method == "gmres" and chief_g is not None:
                system.stats["chief_residual"] = max(system.stats["chief_residual"],
                                                     system.chief_residual(sol, b))
            del b
            if check_pressure:
                ratio = max(ratio, _pressure_ratio(values, buf[:, d0:d1]))
            if not adjoint:
                buf[:, d0:d1] = values
            del sol, values
        if check_pressure:
            system.stats["pressure_ratio"] = ratio

    def start_band(indices):
        from ._band import Schedule

        selected = freqs[indices]
        selected = selected[selected != 0][:max_frequencies]
        if selected.size:
            return Schedule(el, 2 * np.pi * selected / c, int(budget_mb * 2**20),
                            threads=cpu_band_threads)
        return None

    t_start = time.perf_counter()
    existing = resume and os.path.exists(out_h5_path)
    band = None
    if cpu_band_threads is not None and not existing:
        band = start_band(slice(None))
    fmode = "r+" if existing else ("x" if resume or not overwrite else "w")
    if budget and not existing and budget.expired():
        raise TimeLimitReached(freqs[0], 0, 0, 0, n_freq, budget.elapsed(), opened=False)
    paused = None
    with h5py.File(out_h5_path, fmode) as f, ExitStack() as cleanup:
        if not existing:
            create_table(f, data, attrs, extra_metadata)
        saved, rebuild_flags = table_state(f, not existing)
        if existing:
            done = resume_table(f, data, attrs, fingerprint, buf, verbose, extra_metadata)
        else:
            done = np.zeros(n_freq, dtype=bool)
        previous_seconds = float(f.attrs.get("solve_seconds", 0.))
        work = np.flatnonzero(~done)
        if cpu_band_threads is not None:
            if existing:
                band = start_band(work)
        elif not bk.gpu and not iterative and max_frequencies != 1:
            count = len(work) if incidence == "point" else np.count_nonzero(freqs[work])
            el._cache_boundary = count > 1
        if work.size and "frequency_seconds" not in f:
            timing = f.create_dataset("frequency_seconds", (n_freq,), dtype="f8", fillvalue=np.nan)
        else:
            timing = _frequency_times(f, n_freq)

        near_timing = None
        if integration == "near" and work.size:
            near_timing = f.require_dataset("near_setup_seconds", (n_freq,), dtype="f8",
                                            fillvalue=np.nan)
        setup_recorded = False

        def record(index, pressure, stats=None, *, method="double", steps=-1, ratio=np.nan):
            nonlocal setup_recorded, rebuild_flags
            if rebuilt and rebuild_flags is None:
                rebuild_flags = rebuilt_matrices(f, arrays, attrs)
            if rebuild_flags is not None:
                rebuild_flags[index] = rebuilt
            if shifted and incidence == "plane" and freqs[index] != 0:
                _restore_phase(pressure, 2 * np.pi * freqs[index] / c, doa_grid, origin)
            if refine or promote:
                f["direct_method"][index] = method.encode()
                f["refinement_steps"][index] = steps
                f["refinement_residual"][index] = ratio
            now = time.perf_counter()
            if timing is not None:
                timing[index] = now - started if started is not None else np.nan
            if near_timing is not None:
                correction = el._near_self
                if correction is not None and not setup_recorded:
                    near_timing[index] = correction.setup_seconds
                    setup_recorded = True
                else:
                    near_timing[index] = 0.
            f.attrs["solve_seconds"] = previous_seconds + (now - t_start)
            write_frequency(f, index, pressure, stats)

        if verbose and done.sum():
            print(f"          resume: {int(done.sum())}/{n_freq} frequencies already done")
        it = tqdm(work, desc=f"[{scheme}] p_total", unit="freq") if verbose and work.size else work

        pending = None
        if frequency_workers > 1:
            indices = work[freqs[work] != 0][:max_frequencies]
            if len(indices) > 2:
                size = min(frequency_workers, len(indices) - 1)
                factors = _frequency_factors(indices, size, el, interior,
                                             row_weights if chief_band else None, c, freqs,
                                             integration, budget_mb, rigid_plane_z)
                pending = cleanup.enter_context(closing(factors))
        attempted = 0
        warned_precision = False
        for i in it:
            rebuilt = False
            freq = freqs[i]
            dc = freq == 0 and incidence == "plane"
            expired = budget and budget.expired()
            if expired or (not dc and attempted == max_frequencies):
                if verbose:
                    it.close()
                complete = f["freq_done"][:] == 1
                state = (freq, complete.sum(), done.sum(), (~complete[:i]).sum(),
                         (~done[i:]).sum())
                paused = (TimeLimitReached(*state, budget.elapsed()) if expired
                          else FrequencyLimitReached(*state))
                break
            if dc:
                if history is not None:
                    history.reset()
                started = None
                record(i, 1.0 if rigid_plane_z is None else 2.0, method="dc")
                continue
            attempted += 1
            started = time.perf_counter()
            k = 2.0 * np.pi * freq / c
            coefficient = 1j * k * beta if beta else None
            if impedance is not None:
                coefficient = coeff[i, 1] if uniform else coeff[i, ids]
            weight = float(row_weights[i]) if chief_band else 1.
            chief_g = interior if weight else None
            if iterative:
                if nf_pairs is None:
                    nf_pairs = nearfield._indices()
                stats = solve_iterative(k, coefficient, chief_g, weight)
                record(i, buf, stats)
                if history is not None and not f["freq_done"][i]:
                    history.reset()
                failure = "" if stats["converged"] else krylov_failure(f, i)
                if (not warned_precision and failure and precision == "single"
                        and stats["iterations"] == 0):
                    warnings.warn(f"{axis_value(freq)} Hz. {failure}", RuntimeWarning, stacklevel=2)
                    warned_precision = True
                if check_pressure and verbose and stats["pressure_ratio"] > 1:
                    tqdm.write(f"          {axis_value(freq)} Hz failed the pressure check "
                               f"(maximum ratio {stats['pressure_ratio']:.3g})")
                if verbose and stats.get("row_residual", 0.) > ROW_TOL:
                    tqdm.write(f"          {axis_value(freq)} Hz failed the receiver row check "
                               f"(relative residual {stats['row_residual']:.3g})")
                bk.free()
                if verbose:
                    it.set_postfix(krylov=stats["krylov"], iterations=stats["iterations"],
                                   residual=f"{stats['residual']:.1e}")
                    if failure:
                        tqdm.write(f"          {axis_value(freq)} Hz. {failure}")
                    elif not stats["converged"]:
                        tqdm.write(f"          warning: {axis_value(freq)} Hz "
                                   f"did not reach tol={tol:g} in "
                                   f"{maxiter} iterations (residual {stats['residual']:.1e})")
                continue
            method, steps, ratio = "double", -1, np.nan
            count = 0 if chief_g is None else len(chief_g)
            if (promote and bk.gpu and adjoint and chief_g is not None
                    and integration in ("analytic", "near") and N >= 1280):
                tile = _refinement_tile(N, N + count, R, budget_mb)
                if tile:
                    W, steps, ratio = _refine_panels(k, el, chief_g, receiver_rows(k), weight,
                                                     integration, budget_mb, tile)
                    bk.free()
                    if W is not None:
                        directions_from_rows(k, W, None, chief_g, weight)
                        del W
                        record(i, buf, method="qr", steps=steps, ratio=ratio)
                        bk.free()
                        continue
                    method = "qr_retry"
            # k = 0 (point source, DC): the CBIE is unique
            alpha, bm_normals = _bm_terms(k, lengths, el.normals if bm else None, xp)
            if band is None:
                assemble = partial(_assemble_direct, k, el, chief_g, weight, coefficient,
                                   alpha, integration, budget_mb, fused=fused, plane=rigid_plane_z)
            else:
                # A second assembly for pivoted QR must reuse the current matrix.
                matrix = band.matrix(k, integration == "near")
                assemble = partial(_assemble_band, matrix, k, el, chief_g, weight, integration,
                                   budget_mb)
            if (bk.gpu and adjoint and precision == "double" and coefficient is None
                    and incidence == "plane" and N >= 1024 and 0 < count <= 32 and R <= 16
                    and integration in ("analytic", "near") and dyn_quad <= 3):
                W = bk._chief_adjoint(N, count, assemble, receiver_rows(k))
                bk.free()
                if W is not None:
                    directions_from_rows(k, W, None, chief_g, weight)
                    del W
                    record(i, buf, method=method, steps=steps, ratio=ratio)
                    bk.free()
                    continue
            refine_here = refine and adjoint and (chief_g is None or bk.gpu)
            if pending is not None:
                if chief_g is None:
                    lu, duration = next(pending)
                else:
                    fac, duration = next(pending)
                started = time.perf_counter() - duration
            elif chief_g is not None and not refine_here:
                rebuild = (partial(rebuild_chief, k, weight)
                           if not bk.gpu and cdt == np.complex64 else None)
                fac = bk._factor_chief(N, count, cdt, assemble, rebuild=rebuild)
            else:
                A = bk.matrix(N + count, N, cdt)
                assemble(A[:N], A[N:])
                if not refine_here:
                    lu = bk.lu_factor(A)
                    del A
            del assemble
            if adjoint:
                # receiver values = c_inc * p_inc(receivers) + t @ solution with t (R, N), so with
                # W = t A^+ (t A^-1 for the square system) every direction costs a product W b and
                # not a solve
                t = receiver_rows(k, coefficient)
                if refine_here:
                    W, steps, ratio = bk._refine_adjoint(A, t)
                    method = "refined" if chief_g is None else "qr"
                    if W is None:
                        bk.free()
                        if chief_g is None:
                            method = "fallback"
                            W = bk.lu_adjoint(bk.lu_factor(A), t)
                        else:
                            method = "qr_retry"
                            W = bk.lstsq_adjoint(bk.lstsq_factor(A), t)
                    del A
                elif chief_g is not None:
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
                directions_from_rows(k, W, bm_normals, chief_g, weight)
                del W
                record(i, buf, method=method, steps=steps, ratio=ratio)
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
                b = incident(k, cen_g, d0, d1, bm_normals)
                if chief_g is not None:
                    rhs = incident(k, incident_chief, d0, d1)
                    if weight != 1.:
                        rhs *= weight
                    b = xp.vstack([b, rhs])
                    del rhs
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
                    del out, Mc
                del sol

            record(i, buf)
            if chief_g is not None:
                del fac
            else:
                del lu
            del Mrec
            bk.free()
        f.attrs["solve_seconds"] = previous_seconds + (time.perf_counter() - t_start)

    if paused is not None:
        raise paused

    if verbose:
        print(f"[BEM] saved table: {file_label(out_h5_path)} "
              f"({_format_size(os.path.getsize(out_h5_path))})")
    return out_h5_path


def compute_p_total_panel_major(freqs, doa_grid, centroids, normals, areas, panel_indices,
                                out_h5_path, chief_points=None, use_chief=None, c=C_SOUND,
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
    use_chief : bool, optional
        Defaults to True with a mesh. Placing or checking interior points requires both
        `verts` and `tris`.
    integration : {"analytic", "near", "centroid"}, optional
        Default: ``"analytic"`` with `verts` and `tris`, ``"centroid"`` without.

    Returns
    -------
    out_h5_path : str or Path
    """
    if (verts is None) != (tris is None):
        raise ValueError("supply both verts and tris")
    if use_chief is None:
        use_chief = verts is not None or chief_points is not None
    if verts is None:
        if use_chief:
            raise ValueError("CHIEF requires verts and tris to check interior points")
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
