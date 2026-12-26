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

import h5py
import numpy as np

from .adjoint import _prepare_rows, _store_rows
from ._cost import (PLANE_FIELD_BYTES, POINT_FIELD_BYTES, estimate_cost, forward_columns,
                    incident_columns, iterations_estimate, use_adjoint)
from ._field import check_field_points
from ._inputs import (check_source_distance, coordinates, directions, frequencies,
                      material_table, positive_count, source_positions)
from ._metadata import file_label
from ._table_io import (CONVENTION, create_table, resume_table, setup_fingerprint,
                        table_axes, write_frequency)
from .backend import Backend
from .panels import solid_angle
from .kernels import (Elements, _CollapsedTriangle, add_single_layer, double_layer, hypersingular,
                      plane_waves, plane_waves_dn, point_sources, point_sources_dn)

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
                   f"{pending} pending. Paused before {freq:g} Hz.")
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
                         f"{failed} failed, {pending} pending. Paused before {freq:g} Hz.")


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
    a, e = np.meshgrid(np.deg2rad(az), np.deg2rad(el), indexing="ij")
    a, e = a.ravel(), e.ravel()
    doa = np.column_stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    return doa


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
        Frequencies computed at once.
    verbose : bool
        Print the name and size of the file.
    sources : array_like, shape (S, 3), optional
        Positions of point sources [m].

    Returns
    -------
    None
    """
    freqs = frequencies(freqs, c)
    panel_pos = coordinates(panel_pos, "receivers")
    freq_chunk = positive_count(freq_chunk, "freq_chunk")
    if sources is not None:
        sources, doa_grid = source_positions(sources)
        check_source_distance(sources, panel_pos)
    doa_grid = directions(doa_grid)
    N, G, F = len(panel_pos), len(doa_grid), len(freqs)
    kk = 2.0 * np.pi * freqs / c
    with h5py.File(out_h5_path, "w") as f:
        data = table_axes(freqs, doa_grid, panel_pos, sources)
        data.update(areas=np.ones(N, "float32"),
                    panel_indices_in_full_mesh=np.arange(N, dtype=np.int64))
        attrs = dict(mesh_type="free_field", use_chief=False, c_sound=c,
                     incidence="plane" if sources is None else "point",
                     convention=CONVENTION + " Free field: p = p_inc (no body).")
        p = create_table(f, data, attrs, extra_metadata)
        for f0 in range(0, F, freq_chunk):
            f1 = min(f0 + freq_chunk, F)
            if sources is None:
                block = np.exp(1j * (panel_pos @ doa_grid.T)[:, :, None] * kk[None, None, f0:f1])
            else:
                block = np.stack([point_sources(k, sources, panel_pos, np.complex128, np)
                                  for k in kk[f0:f1]], axis=2)
            block = block.astype(np.complex64)
            if not np.isfinite(block).all():
                raise FloatingPointError("non-finite free-field pressure")
            p[:, :, f0:f1] = block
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


def _surface_entries(positions, indices, verts, tris):
    """Signed solid angles divided by 4 pi for distinct receiver and triangle pairs."""
    ordered = np.sort(indices, axis=1)
    rows, slots = np.nonzero(np.diff(ordered, axis=1, prepend=-1))
    cols = ordered[rows, slots]
    vertices = np.asarray(verts, np.float64)[np.asarray(tris)[cols]]
    angles = solid_angle(positions[rows], *vertices.transpose(1, 0, 2))
    return rows, cols, angles / (4 * math.pi)


def solve_table(verts, tris, centroids, normals, areas, freqs, doa_grid, out_h5_path,
                receivers=None, panel_indices=None, receiver_elements=None,
                chief_points=None, use_chief=True,
                c=C_SOUND, doa_chunk=4096, precision="single", backend="auto",
                integration="analytic", dyn_quad=1, budget_mb=256.0,
                extra_metadata=None, resume=False, verbose=True, sources=None, formulation="chief",
                adjoint="auto", solver="direct", tol=1e-5, maxiter=None, krylov="auto",
                chief_rule="depth", normalized_admittance=0.0, *, impedance=None,
                material_ids=None, rho=None, nearfield=None, check_pressure=False,
                time_limit=None, chief_band=False, max_frequencies=None,
                save_adjoint=False):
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
        CHIEF points [m]. Default: chosen by `stl2bem.chief_points` for the highest frequency.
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
        Directions evaluated at once. It changes the memory, not the table.
    precision : {"single", "double", "mixed"}
        Mixed precision refines rigid adjoint solves with single precision LU
        factors or, on the GPU with interior equations, QR factors. Residuals
        and other direct solves use double precision. In iterative solves only
        GMRES Arnoldi products use single precision. LSQR and the CHIEF probe
        use double precision. Stored pressures are complex64.
    backend : {"auto", "cupy", "numpy"}
        GPU if one can be used, GPU, or CPU.
    integration : {"analytic", "near", "centroid"}
        ``"near"`` adds a correction for close triangles to analytic integration.
        Surface receivers accept ``"analytic"`` and ``"near"``.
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
        the body. Zero gives the rigid boundary. Nonzero beta requires ``"analytic"``
        or ``"near"`` integration and double precision on NumPy. CuPy also accepts single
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

    Returns
    -------
    out_h5_path : str or Path
        The file, with the datasets ``p`` (complex64, shape (R, D, F)), ``doa_grid``, ``freqs``
        and ``positions``, and ``source_positions`` for point sources. The settings are stored
        as attributes. The iterative solver adds, for every frequency, ``solver_krylov``,
        ``solver_iterations``, ``solver_residual``, ``solver_products``, ``solver_converged``
        and ``solver_chief_residual``. In mixed precision, ``solver_single_products`` counts
        the single precision subset of ``solver_products``. With `check_pressure`,
        ``solver_pressure_ratio``
        gives the largest difference divided by its allowed value at each frequency.
        ``frequency_seconds`` records the latest solve at each frequency in seconds,
        excluding file writes. Untimed entries and plane waves at 0 Hz have NaN.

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
    if not isinstance(save_adjoint, (bool, np.bool_)):
        raise ValueError("save_adjoint must be a boolean")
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
                or formulation != "chief" or integration not in ("analytic", "near")):
            raise ValueError("impedance or normalized_admittance requires CBIE, 'analytic' or "
                             "'near' integration and double precision unless backend='cupy'")
        if backend == "auto":
            backend = "numpy"
    if precision not in ("single", "double", "mixed"):
        raise ValueError("precision must be 'single', 'double' or 'mixed'")
    refine = precision == "mixed" and solver == "direct"
    if precision == "mixed" and (beta or impedance is not None or formulation != "chief"):
        raise ValueError("mixed precision requires rigid boundaries and CBIE")
    if integration not in ("analytic", "near", "centroid"):
        raise ValueError("integration must be 'analytic', 'near' or 'centroid'")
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
        maxiter = 1000 if maxiter is None else int(maxiter)
        if krylov not in ("auto", "lsqr", "gmres"):
            raise ValueError(f"unknown krylov {krylov!r} (auto, lsqr or gmres)")
        if not (0 < float(tol) < 1) or maxiter < 1:
            raise ValueError(f"tol must lie in (0, 1) and maxiter be positive, not tol={tol!r}, "
                             f"maxiter={maxiter!r}")
    bm = formulation == "burton-miller"
    if bm:
        use_chief = False  # Burton-Miller needs no interior points
    if not isinstance(chief_band, (bool, np.bool_)):
        raise ValueError("chief_band must be a boolean")
    if chief_band:
        from .chief import _chief_cutoff, _chief_weights
        from .stl_io import _edge_report
        if not use_chief or beta or impedance is not None:
            raise ValueError("chief_band requires CHIEF and a rigid boundary")
        defects, consistent, _ = _edge_report(np.asarray(tris))
        if defects or not consistent or not len(tris):
            raise ValueError("chief_band requires a closed, consistently oriented mesh")
        cutoff = _chief_cutoff(verts, c)
        row_weights = _chief_weights(freqs, cutoff)
        use_chief = bool(row_weights.any())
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
        sources, doa_grid = source_positions(sources)
        check_field_points(sources, verts, tris, use_gpu=bk.gpu, name="point source")
        incidence = "point"
    elif doa_grid is None:
        raise ValueError("give doa_grid (plane waves) or sources (point sources)")
    else:
        incidence = "plane"
    doa_grid = directions(doa_grid)
    N, n_doa, n_freq = len(tris), len(doa_grid), len(freqs)
    if receivers is not None:
        positions = coordinates(receivers, "receivers")
        if receiver_elements is not None:
            if integration == "centroid":
                raise ValueError("surface receivers require 'analytic' or 'near' integration")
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
            # 1 / (1 - S): 2 on a face, more on an edge or a vertex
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
    R = len(positions)
    if incidence == "point":
        check_source_distance(sources, positions)
        if rdt == np.float32:
            check_source_distance(sources, positions.astype(rdt))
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

    el = Elements(bk, verts, tris, centroids, normals, areas, dyn_quad=dyn_quad, real_dtype=rdt)
    inner = None
    prepare_inner = iterative and precision == "mixed"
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
    interior = bk.asarray(chief_points, dtype=rdt) if use_chief else None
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
    if mode == "surface":
        touch_r, touch_j, angles = _surface_entries(positions, r_idx, verts, tris)
        touch_rows, touch_cols = bk.asarray(touch_r), bk.asarray(touch_j)
        static = bk.asarray(angles)

    def receiver_matrix(k, coefficient, r0=0, r1=None):
        """Rows r0:r1 of the boundary operator at the receivers."""
        rows = double_layer(k, rec64[r0:r1], el_rec, np.complex128 if el_rec is not el else cdt,
                            integration, budget_mb=budget_mb)
        if mode == "surface":
            # The dynamic double layer vanishes on each touching triangle in the limit.
            start, stop = np.searchsorted(touch_r, [r0, r0 + len(rows)])
            part = slice(start, stop)
            rows[touch_rows[part] - r0, touch_cols[part]] = static[part]
        if coefficient is not None:
            add_single_layer(rows, k, rec64[r0:r1], el_rec, coefficient, budget_mb)
        return rows.astype(cdt, copy=False)

    buf = np.empty((R, n_doa), dtype=np.complex64)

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

    def directions_from_rows(k, W, alpha, chief_g, weight, chunk=doa_chunk):
        """Fill buf with c_inc * p_inc(receivers) + W b for every direction.

        W = t A^+ has the shape (R, rows of the system). `chunk` directions are evaluated at a
        time.
        """
        if save_adjoint:
            _store_rows(saved, i, bk.asnumpy(W), N, weight)
        for d0 in range(0, n_doa, chunk):
            d1 = min(d0 + chunk, n_doa)
            b = incident(k, cen_g, d0, d1)
            if alpha is not None:
                b = b + alpha * incident_dn(k, d0, d1)
            out = W[:, :N] @ b
            del b
            if chief_g is not None:
                rhs = incident(k, chief_g, d0, d1)
                if weight != 1.:
                    rhs *= weight
                out += W[:, N:] @ rhs
            if mode == "surface":
                out += scale_g[:, None] * incident(k, rec_g, d0, d1)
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
        if method == "gmres":
            if prepare_inner:
                prepare_inner = False
                try:
                    inner = Elements(bk, verts, tris, centroids, normals, areas,
                                     dyn_quad=dyn_quad, real_dtype=np.float32)
                except _CollapsedTriangle:
                    warnings.warn("A triangle collapses in single precision. "
                                  "GMRES will use double precision for this mesh.",
                                  RuntimeWarning, stacklevel=2)
            system.inner_elements = inner
        system.stats.update(krylov=method, chief_residual=chief_res)
        if adjoint or check_pressure:
            system.tol = adjoint_tol
            W = system.adjoint(receiver_rows(k, coefficient)).astype(cdt, copy=False)
            step = incident_columns(N, system.M, R, np.dtype(cdt).itemsize, budget_mb,
                                    min(doa_chunk, n_doa), incidence)
            directions_from_rows(k, W, None, chief_g, weight, step)
            del W
            if not check_pressure:
                return system.stats
            witness = buf.copy()
        system.tol = forward_tol
        step = forward_columns(N, system.M, R, np.dtype(cdt).itemsize, budget_mb,
                               min(doa_chunk, n_doa), method)
        for d0 in range(0, n_doa, step):
            d1 = min(d0 + step, n_doa)
            b = incident(k, cen_g, d0, d1)
            if chief_g is not None:
                rhs = incident(k, chief_g, d0, d1)
                if method == "lsqr" and weight != 1.:
                    rhs *= weight
                b = xp.vstack([b, rhs])
            sol = system.solve(b)
            if method == "gmres" and chief_g is not None:
                system.stats["chief_residual"] = max(system.stats["chief_residual"],
                                                     system.chief_residual(sol, b))
            del b
            if mode == "element":
                out = sol[pidx_g, :]
            else:
                out = incident(k, rec_g, d0, d1)
                if mode == "surface":
                    r_step = max(1, int(budget_mb * 2 ** 20 // (N * 16)))
                    for r0 in range(0, R, r_step):
                        r1 = min(r0 + r_step, R)
                        out[r0:r1] -= receiver_matrix(k, coefficient, r0, r1) @ sol
                    out *= scale_g[:, None]
                    for kk in range(ridx_g.shape[1]):
                        out -= rw_g[:, kk, None] * sol[ridx_g[:, kk], :]
                else:
                    rdl = double_layer_apply(k, rec64, el_rec, sol, np.complex128, integration,
                                             budget_mb=budget_mb, coefficient=coefficient)
                    out = out - rdl.astype(cdt, copy=False)
                    del rdl
            buf[:, d0:d1] = bk.asnumpy(out).astype(np.complex64)
            del sol, out
        if check_pressure:
            ratio = _pressure_ratio(buf, witness)
            system.stats["pressure_ratio"] = ratio
            if adjoint:
                buf[:] = witness
        return system.stats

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
    data = table_axes(freqs, doa_grid, positions, sources)
    attrs = dict(c_sound=c, use_chief=use_chief, n_full_mesh=N, receiver_mode=mode,
                 integration=integration, dyn_quad=dyn_quad, precision=precision, backend=bk.name,
                 convention=CONVENTION, incidence=incidence, formulation=formulation,
                 adjoint=bool(adjoint))
    if mode == "element":
        data.update(normals=np.asarray(normals)[panel_indices].astype("float32"),
                    areas=np.asarray(areas)[panel_indices].astype("float32"),
                    panel_indices_in_full_mesh=panel_indices)
    if use_chief:
        data["chief_points"] = np.asarray(chief_points, "float32")
    elif not bm and not beta and impedance is None:
        from .chief import _interior_bound
        bound = _interior_bound(verts, c)
        if bound is not None:
            attrs["interior_bound_hz"] = bound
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
        attrs.update(solver="iterative", solver_method="AUTO" if mixed else krylov_used.upper(),
                     solver_tol=float(tol), solver_maxiter=maxiter, preconditioner="near-field ILU",
                     nearfield_radius_m=nf_radius, krylov=krylov, thin_fraction=thin,
                     solver_kernels=product_kernels(el, integration),
                     nearfield_nnz=N + len(nf_pairs[0]))
        if check_pressure:
            attrs.update(check_pressure=True, forward_tol=forward_tol, adjoint_tol=adjoint_tol)
    if save_adjoint:
        attrs["save_adjoint"] = True
    fingerprint = setup_fingerprint(arrays, attrs)
    attrs["setup_sha256"] = fingerprint(maxiter)
    fmode = "r+" if resume and os.path.exists(out_h5_path) else "w"
    t_start = time.perf_counter()
    if budget and fmode == "w" and budget.expired():
        raise TimeLimitReached(freqs[0], 0, 0, 0, n_freq, budget.elapsed(), opened=False)
    paused = None
    with h5py.File(out_h5_path, fmode) as f:
        if fmode == "w":
            create_table(f, data, attrs, extra_metadata)
        if save_adjoint:
            direct = r_scale if mode == "surface" else np.full(R, c_inc)
            saved = _prepare_rows(f, fmode == "w", centroids, normals if bm else None,
                                  chief_points if use_chief else None, positions, direct,
                                  rdt, cdt)
        if fmode == "w":
            done = np.zeros(n_freq, dtype=bool)
        else:
            done = resume_table(f, data, attrs, fingerprint, buf, verbose)
        previous_seconds = float(f.attrs.get("solve_seconds", 0.))
        work = np.flatnonzero(~done)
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
            nonlocal setup_recorded
            if refine:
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

        attempted = 0
        for i in it:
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
                started = None
                record(i, 1.0 + 0j, method="dc")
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
                stats = solve_iterative(k, coefficient, chief_g, weight)
                record(i, buf, stats)
                if check_pressure and verbose and stats["pressure_ratio"] > 1:
                    tqdm.write(f"          {freq:.1f} Hz failed the pressure check "
                               f"(maximum ratio {stats['pressure_ratio']:.3g})")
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
            A = bk.matrix(N + (len(chief_g) if chief_g is not None else 0), N, cdt)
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
            refine_here = refine and adjoint and (chief_g is None or bk.gpu)
            if chief_g is not None:
                double_layer(k, chief_g, el, cdt, integration, budget_mb=budget_mb, out=A[N:])
                if coefficient is not None:
                    add_single_layer(A[N:], k, chief_g, el, coefficient, budget_mb)
                if weight != 1.:
                    A[N:] *= weight
                if not refine_here:
                    fac = bk.lstsq_factor(A)
                    del A
            elif not refine_here:
                lu = bk.lu_factor(A)
                del A
            if adjoint:
                # receiver values = c_inc * p_inc(receivers) + t @ solution with t (R, N), so with
                # W = t A^+ (t A^-1 for the square system) every direction costs a product W b and
                # not a solve
                t = receiver_rows(k, coefficient)
                method, steps, ratio = "double", -1, np.nan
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
                directions_from_rows(k, W, alpha, chief_g, weight)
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
                b = incident(k, cen_g, d0, d1)
                if alpha is not None:
                    b = b + alpha * incident_dn(k, d0, d1)
                if chief_g is not None:
                    rhs = incident(k, chief_g, d0, d1)
                    if weight != 1.:
                        rhs *= weight
                    b = xp.vstack([b, rhs])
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
    integration : {"analytic", "near", "centroid"}, optional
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
