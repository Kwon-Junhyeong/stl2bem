"""Memory and time estimates for direct and iterative boundary element solves."""
from __future__ import annotations

import math

import numpy as np

from ._inputs import positive_count, workspace_mb
from .backend import _Q_BLOCK, _few_chief_rows


# Array workspace per (element, direction), including temporary values.
# The GPU point-source kernel keeps distances and phases in registers.
PLANE_FIELD_BYTES = 24
POINT_FIELD_BYTES = 104
_MIN_RESTART = 10
_MAX_RESTART = 60

# GPU product time per matrix entry in ns (docs/validation.md). Each pair gives
# the cost per pass and per column. Rule 0 evaluates the kernel at the centroid.
_GPU_SINGLE = {0: (0.0115, 0.00227), 1: (0.024, 0.0036),
               3: (0.041, 0.0032), 7: (0.088, 0.0036)}
_GPU_DOUBLE = {0: (0.50, 0.037), 1: (1.14, 0.034),
               3: (2.17, 0.034), 7: (3.90, 0.034)}


def use_adjoint(n, receivers, directions, itemsize, budget_mb):
    """Whether the receiver rows fit and need fewer solves than the incident directions."""
    return receivers < directions and receivers * n * itemsize <= budget_mb * 2 ** 20


# LSQR also holds a predicted solution, its preimage and the extra recurrence vectors.
_LSQR_EXTRA = 8


def adjoint_capacity(n, receivers, frequencies, budget_mb, *, lsqr=False):
    """Number of complete double precision receiver tables available for extrapolation."""
    rows = int(budget_mb * 2**20 // (16 * max(1, n * receivers)))
    if lsqr:
        rows -= _LSQR_EXTRA
    return max(0, min(3, frequencies - 1, rows))


def gmres_tolerance(adjoint):
    """Residual limits used in the forward and adjoint pressure comparison."""
    return 1e-8 if adjoint else 1e-10


def krylov_limit(precision, source_peak=0.):
    """Residual ceiling for an iterative solve."""
    if precision == "single":
        return 1.e-6
    if source_peak:
        # A large point-source field can hide errors on the far side.
        return min(gmres_tolerance(False), max(1.e-13, 1.e-5 / (4 * source_peak)))
    return 1.e-7


def gmres_restart(n, columns, budget_mb):
    """Number of Arnoldi steps, with one extra vector for the residual."""
    vectors = budget_mb * 2 ** 20 // (16 * n * max(columns, 1))
    return int(min(_MAX_RESTART, max(_MIN_RESTART, vectors - 1)))


def gmres_long_cycle(n, columns, budget_mb, remaining):
    """Block width and cycle length for a slow restart, within the same basis budget."""
    vectors = int(budget_mb * 2**20 // (16 * n))
    length = min(remaining, _MAX_RESTART)
    width = min(columns, max(1, vectors // (length + 1)))
    return width, min(length, gmres_restart(n, width, budget_mb))


def gmres_columns(n, receivers, budget_mb, maxiter, *, gpu=False, itemsize=16,
                  integration="analytic", dyn_quad=1):
    """Fit one basis per receiver in the block, with at least one receiver."""
    basis = 16 * n * (min(_MIN_RESTART, maxiter) + 1)
    width = max(1, min(receivers, int(budget_mb * 2**20 // basis)))
    if gpu and width < receivers:
        from .cuda_kernels import MF_COLUMNS, fixed_product_width

        method = "analytic" if integration == "near" else integration
        group = fixed_product_width(17, itemsize, method, dyn_quad) or MF_COLUMNS
        blocks, last = divmod(receivers, width)
        passes = blocks * math.ceil(width / group) + math.ceil(last / group)
        if width > group and passes > math.ceil(receivers / group):
            width = width // group * group
    return width


def _column_bytes(n, rows, receivers, itemsize):
    """Per-column Krylov vectors and products, excluding the GMRES basis."""
    return 16 * (3 * rows + 5 * n) + 2 * itemsize * (rows + n + receivers)


def forward_columns(n, rows, receivers, itemsize, budget_mb, limit, krylov):
    """Size a block of right-hand sides with room for the minimum GMRES restart."""
    per_column = _column_bytes(n, rows, receivers, itemsize)
    if krylov == "gmres":
        per_column += 16 * (_MIN_RESTART + 1) * n
    return int(max(1, min(limit, budget_mb * 2 ** 20 // per_column)))


def _gpu_point_workspace(rows, receivers, itemsize):
    """Fixed coordinate storage and bytes per source for a block of point sources."""
    coordinates = 3 * 8 * (rows + receivers)
    fields = itemsize * (rows + 3 * receivers)
    return coordinates, fields + 64  # source coordinates and norm reduction


def _field_peak(n, rows, receivers, columns, itemsize, incidence, gpu, multiprocessors):
    """Peak of a forward solve evaluated at exterior points in double precision."""
    if not receivers:
        return 0
    k, r = columns, receivers
    # A shifted plane wave also needs the original receiver coordinates.
    frames = 2 if incidence == "plane" and itemsize == 8 else 1
    fixed = frames * 24 * r + k * (16 * n + itemsize * rows)
    # Incident field, double-layer product and one near correction.
    fields = (itemsize + 32) * k * r
    if incidence == "point" and not gpu:
        fields = max(fields, POINT_FIELD_BYTES * k * r)
    if gpu:
        from .cuda_kernels import MF_COLUMNS, product_splits
        if multiprocessors is not None:
            split = product_splits(n, r, multiprocessors)[0]
        else:
            split = min(math.ceil(n / 32), math.ceil(300000 / r))
        if split > 1:
            partial = 16 * min(k, MF_COLUMNS) * split * r
            fields = max(fields, (itemsize + 16) * k * r + partial)
    return fixed + fields


def _qr_workspace(rows, columns):
    """Estimate bytes for single precision cuSOLVER QR and blocked application of Q."""
    # The factorization has a fixed block even for small matrices. Applying
    # the reflectors to many columns also needs space proportional to the width.
    return 8 * 2 * _Q_BLOCK * (max(rows, 128) + _Q_BLOCK + columns)


def incident_columns(n, rows, receivers, itemsize, budget_mb, limit, incidence, *, gpu=False):
    """Size the incident fields for multiplication by the adjoint receiver rows."""
    budget = budget_mb * 2 ** 20
    if gpu and incidence == "point":
        fixed, per_direction = _gpu_point_workspace(rows, receivers, itemsize)
        budget -= fixed
    else:
        per_direction = itemsize * (rows + 2 * receivers) + (88 * n if incidence == "point" else 0)
    return int(max(1, min(limit, budget // per_direction)))


def _band_workspace(n, quad, budget_mb, solves):
    """Return the matrix count and total bytes for cached CPU band assembly."""
    from importlib.util import find_spec

    n = positive_count(n, "n_elem")
    if n > 1_000_000:
        raise ValueError("cpu_band_threads supports up to 1000000 elements")
    if find_spec(__package__ + "._native_band") is None:
        # Two static terms and two values per point, in blocks of 32 rows.
        # Allow one cache line for the header when planning without the extension.
        geometry = 64 + 16 * (1 + quad) * n * 32 * ((n + 31) // 32)
    else:
        from ._band import _extension
        geometry = _extension().required(n, quad)
    matrix = 16 * n * n
    slots = min(4, solves, (int(budget_mb * 2**20) - geometry) // matrix)
    if not geometry or slots < 1:
        minimum = math.ceil((geometry + matrix) / 2**20)
        raise ValueError("Insufficient budget_mb for the band geometry and one matrix. "
                         f"Try {minimum} MiB or omit cpu_band_threads.")
    return slots, geometry + slots * matrix


def estimate_cost(n_elem, n_chief, n_doa, n_freq, n_panel, doa_chunk, itemsize=8, tile=1024,
                  gpu=True, adjoint=None, formulation="chief", budget_mb=256.0, n_free=0,
                  incidence="plane", solver="direct", ka_max=None, tol=1e-5, maxiter=1000,
                  krylov="lsqr", iterations=None, integration="analytic", dyn_quad=1, *,
                  nearfield_nnz=None, check_pressure=False, mixed=False, correction_nnz=None,
                  gpu_multiprocessors=None, double_coordinates=False, reuse_adjoint=False,
                  frequency_workers=1, cpu_band_threads=None, max_frequencies=None):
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
        Bytes per complex number, 8 in single precision and 16 in double.
        Use 16 when nearby point sources trigger double precision LSQR.
    tile : int
        Not used.
    gpu : bool
        Estimate for the GPU, or for the CPU.
    adjoint : bool or "auto", optional
        Solve per receiver. Default: as ``solve_table(adjoint="auto")`` chooses, per receiver when
        R < D and the R x N receiver rows fit `budget_mb`.
    formulation : {"chief", "burton-miller"}
        Formulation of the direct solver.
    budget_mb : float
        Positive, finite workspace budget of `solve_table` [MiB].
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
    krylov : {"lsqr", "gmres", "auto"}
        With "auto", use GMRES without CHIEF points. With CHIEF points, the
        choice depends on the mesh and frequency, so report the larger estimate
        for each of memory, solve time and block size across both methods.
    iterations : float, optional
        Iteration count of the iterative solver, for example ``solver_iterations`` of an earlier
        table of the same body. Default: `iterations_estimate`.
    integration : {"analytic", "near", "centroid"}
        The time estimate excludes the sparse correction for ``"near"``.
    correction_nnz : int, optional
        Candidate entries for the centroid and receiver corrections, excluding the diagonal.
        Use `stl2bem.kernels.count_correction_pairs` for a known mesh. The default assumes
        up to 64 neighbours per target and can underestimate memory on long, thin triangles.
    dyn_quad : {1, 3, 7}
        Quadrature points for the dynamic term. The GPU product time depends on the
        rule and the number of columns per pass. Centroid integration ignores this option.
    nearfield_nnz : int, optional
        Entries including the diagonal before ILU. Defaults to 38 per element.
    gpu_multiprocessors : int, optional
        Streaming multiprocessor count for GPU partial sums. When omitted,
        estimate storage for at least 300,000 partial rows.
    double_coordinates : bool, optional
        Allow for double precision geometry with single precision matrix entries.
        Timings use the original single precision calibration.
    frequency_workers : int, optional
        Maximum simultaneous CPU factorizations. Memory includes the extra
        matrices. Times refer to one worker.
    cpu_band_threads : int or None, optional
        Estimate C++ assembly with 1 to 64 threads for a direct solve with
        ``gpu=False``, ``itemsize=16`` and one frequency worker. The time estimate
        assumes the default CPU assembly.
    max_frequencies : int, optional
        Limit the number of solves when estimating CPU matrix storage.
        Time and file size refer to the full grid.
    reuse_adjoint : bool, optional
        Include previous receiver solutions. Times assume independent solves.
    check_pressure : bool
        Include both solves for the iterative pressure check in double precision.
    mixed : bool, optional
        Allow for single precision LU or GPU QR factors and adjoint refinement with
        `itemsize=16`. For GMRES, include the single precision copy of the geometry.
        Select "auto" or "gmres" for mixed precision iterative solves.
        The time estimate assumes a double precision solve.

    Returns
    -------
    cost : dict
        ``"memory_gb"`` (peak memory, GB = 10^9 bytes), ``"gpu_gb"``, ``"seconds"``, ``"file_mb"``
        and ``"adjoint"`` (whether the solve is per receiver). If refinement uses more memory,
        ``"double_memory_gb"`` gives the estimate for the same solve in double precision.
        ``"pressure_buffer_gb"`` gives the RAM for one frequency of output. It is
        included in the CPU estimate and separate from GPU memory.
        For point sources, ``"source_check_seconds"`` is the one-time part of
        ``"seconds"`` for testing every source against the mesh. This can be
        much shorter when sources lie outside the bounding box.
        The iterative solver adds
        ``"solver"``, ``"iterations"``, ``"iterations_estimated"``, ``"nearfield_gb"``,
        ``"nearfield_nnz"``, ``"columns"`` and ``"krylov"``. For receiver solves,
        ``"receiver_columns"`` gives the maximum number of receivers in a block.
        For single precision GMRES, memory includes the workspace
        for possible corrections. The time estimate excludes these extra products.
        With ``reuse_adjoint``, ``history_capacity`` gives the maximum number of
        past frequencies retained and ``history_bytes`` includes prediction workspace.
        With ``cpu_band_threads``, ``band_slots`` gives the matrix count and
        ``band_bytes`` includes these matrices and the cached geometry. Without
        the extension, the estimate allows 64 bytes for the geometry header.

    Notes
    -----
    Memory of the direct solver in bytes, in single precision (double precision doubles the
    single-precision arrays), with B = min(doa_chunk, D) directions at a time and M = N + n_chief
    rows. Per receiver `solve_table` frees the factorization before it evaluates the directions, so
    the peak is the larger of the two phases; per direction both are held together.

    GPU: 0.7 GB for the context, the libraries and the workspace of the solver, plus

    - per receiver, the larger of the matrix phase (the system matrix 8 M N, factorized in place,
      the QR workspace and the receiver rows 16 R N) and
      the direction phase (W, 8 R M, and a block of incident fields with their temporaries,
      ``PLANE_FIELD_BYTES`` N B or the point-source block and coordinates);
    - per direction, the matrix, the QR workspace, the right-hand sides 24 M B, the receiver rows
      8 R N and the point-source fields.

    The CPU estimate includes 0.5 GB of overhead and 8 R D bytes for one frequency.
    For a few CHIEF rows the CPU factors the N by N matrix in place and
    stores the extra rows and a small Cholesky factor separately. The estimate
    allows for rebuilding the full matrix for pivoted QR. Other CHIEF solves
    reserve 16 M N + 16 N^2 bytes for the matrix and its Gram matrix.
    Conversion from single precision uses at most 64 temporary columns.
    A square system uses in-place LU. Burton-Miller assembly includes
    temporary storage for CPU row tiles or GPU quadrature and diagonal entries.

    Small temporaries are not counted. The time per frequency is that of the assembly and the
    factorization plus a part per direction: a product of N terms per receiver when solving per
    receiver, a solve when solving per direction. Point sources add their fields and, once per
    table, the check that no source lies inside the body. The constants of the time were fitted to
    timing runs on one machine, and other machines scale accordingly; the runs and the accuracy of
    the estimate are given in docs/validation.md, "Accuracy of the resource estimate".
    """
    budget_mb = workspace_mb(budget_mb)
    if integration not in ("analytic", "near", "centroid"):
        raise ValueError("estimate_cost needs integration='analytic', 'near' or 'centroid'. "
                         "Use --dry_run to select integration from the mesh.")
    # Promote small NumPy integers before computing storage in bytes.
    counts = (n_elem, n_panel, n_doa, n_chief, n_freq, n_free, doa_chunk,
              dyn_quad, itemsize, correction_nnz)
    (N, R, D, n_chief, n_freq, n_free, doa_chunk, dyn_quad, itemsize, correction_nnz) = (
        int(v) if isinstance(v, np.integer) else v for v in counts)
    frequency_workers = positive_count(frequency_workers, "frequency_workers")
    solves = n_freq - n_free
    if max_frequencies is not None:
        solves = min(solves, positive_count(max_frequencies, "max_frequencies"))
    if cpu_band_threads is not None:
        threads = positive_count(cpu_band_threads, "cpu_band_threads")
        if (threads > 64 or frequency_workers != 1 or gpu or itemsize != 16 or mixed
                or solver != "direct" or formulation != "chief" or incidence != "plane"
                or integration == "centroid" or dyn_quad not in (1, 3)):
            raise ValueError("cpu_band_threads requires 1 to 64 threads, one frequency worker, "
                             "a direct CPU solve in double precision for rigid plane waves, "
                             "CHIEF or CBIE and analytic or near integration with 1 or 3 points.")
    if frequency_workers > 1 and (gpu or itemsize != 16 or mixed or solver != "direct"
                                  or formulation != "chief" or incidence != "plane"):
        raise ValueError("frequency_workers > 1 requires direct CPU solves for "
                         "rigid plane waves in double precision")
    wide = double_coordinates and itemsize == 8
    extra = 0
    if wide:
        if dyn_quad not in (1, 3, 7):
            raise ValueError("dyn_quad must be 1, 3 or 7")
        extra = 4 * (N * (19 + 3 * dyn_quad) + 3 * (n_chief + R + D))
    double_pairs = 0
    if integration == "near":
        if correction_nnz is None:
            correction_nnz = min(64, N) * (N + R)
        if (not isinstance(correction_nnz, (int, np.integer))
                or not 0 <= correction_nnz <= N * (N + R)):
            raise ValueError("correction_nnz must fit the matrix and receiver rows")
        # Two index arrays and a real coefficient, with assembly or sparse product workspace.
        entries = correction_nnz + min(64, N) * n_chief
        real_bytes = 8 if wide else itemsize // 2
        extra += entries * (2 * (8 + real_bytes) + itemsize)
        double_pairs = entries * (2 * (8 + 8) + 16)
        if formulation == "burton-miller":
            # Shared row and column indices, normal derivative and complex combination.
            extra += correction_nnz * (2 * real_bytes + itemsize)
        integration = "analytic"
    scale = itemsize / 8  # double precision: twice the single-precision arrays
    if not isinstance(reuse_adjoint, (bool, np.bool_)):
        raise ValueError("reuse_adjoint must be a boolean")
    if reuse_adjoint:
        if (solver != "iterative" or itemsize != 16
                or (adjoint is not None and not adjoint)):
            raise ValueError("reuse_adjoint requires iterative receiver solves "
                             "with itemsize=16")
        adjoint = True
    if adjoint is None or adjoint == "auto":
        adjoint = use_adjoint(N, R, D, itemsize, budget_mb)
    if mixed and (formulation != "chief" or itemsize != 16):
        raise ValueError("mixed precision requires CBIE with itemsize=16")
    if check_pressure and (solver != "iterative" or itemsize != 16 or mixed):
        raise ValueError("check_pressure requires the double-precision iterative solver")
    if solver == "iterative":
        maxiter = positive_count(maxiter, "maxiter")
        if mixed and krylov == "lsqr":
            raise ValueError("mixed precision requires krylov='auto' or 'gmres'")
        if krylov not in ("auto", "lsqr", "gmres"):
            raise ValueError(f"unknown krylov {krylov!r} (auto, lsqr or gmres)")
        if krylov == "auto" and not n_chief:
            krylov = "gmres"
        if gpu_multiprocessors is not None:
            gpu_multiprocessors = positive_count(gpu_multiprocessors, "gpu_multiprocessors")
        if (mixed or (gpu and integration != "centroid")) and dyn_quad not in (1, 3, 7):
            raise ValueError("dyn_quad must be 1, 3 or 7")
        if integration == "centroid":
            dyn_quad = 1
        if mixed:
            # Extra float32 surface arrays, including the dynamic quadrature points.
            extra += 4 * N * (19 + 3 * dyn_quad)
        if nearfield_nnz is not None and (not isinstance(nearfield_nnz, (int, np.integer))
                                          or not N <= nearfield_nnz <= N * N):
            raise ValueError("nearfield_nnz must include the diagonal and fit the matrix")

        def estimate(dual, target, method):
            result = _estimate_iterative(N, n_chief, D, n_freq, R, doa_chunk, itemsize, gpu,
                                         dual, budget_mb, n_free, incidence, ka_max, target,
                                         maxiter, method, iterations, integration, dyn_quad,
                                         nearfield_nnz, shared=check_pressure and dual,
                                         gpu_multiprocessors=gpu_multiprocessors)
            added = extra
            if reuse_adjoint:
                size = adjoint_capacity(N + n_chief, R, n_freq - n_free, budget_mb,
                                        lsqr=method == "lsqr")
                history = 16 * size * (N + n_chief) * R
                if dual and size:
                    if method == "lsqr":
                        history += 16 * _LSQR_EXTRA * (N + n_chief) * R
                    else:
                        history += 32 * N * result["columns"]
                result.update(history_capacity=size, history_bytes=history)
                added += history
            if method == "gmres" and itemsize == 8:
                # Allow for correcting every column with double precision geometry.
                added += double_pairs + 8 * N * (19 + 3 * dyn_quad)
                block = 16 * result["columns"] * (3 * N + (0 if dual else R))
                if dual:
                    if incidence == "plane":
                        added += 8 * (3 * (N + n_chief + D + R) + R)
                    # Accumulation starts after the last corrected block is released.
                    total = 16 * (R + min(D, doa_chunk))
                    tile = min(total * N, max(total, min(16., budget_mb) * 2**20))
                    block = max(block, tile)
                added += block
            result["memory_gb"] += added / 1e9
            if gpu:
                result["gpu_gb"] += added / 1e9
            return result

        peaks = ("memory_gb", "gpu_gb", "iterations", "columns")

        def method_cost(method):
            if not check_pressure:
                target = tol
                if method == "gmres" or itemsize == 16:
                    precision = "single" if itemsize == 8 else "double"
                    target = min(tol, krylov_limit(precision))
                return estimate(adjoint, target, method)
            forward = estimate(False, min(tol, gmres_tolerance(False)), method)
            reverse = estimate(True, min(tol, gmres_tolerance(True)), method)
            cost = (reverse if adjoint else forward).copy()
            for key in peaks:
                cost[key] = max(forward[key], reverse[key])
            cost["seconds"] = forward["seconds"] + reverse["seconds"]
            if incidence == "point":
                cost["source_check_seconds"] = forward["source_check_seconds"]
            cost["receiver_columns"] = reverse["columns"]
            return cost

        if krylov != "auto":
            return method_cost(krylov)
        cost = method_cost("lsqr")
        gmres = method_cost("gmres")
        for key in (*peaks, "seconds", "nearfield_gb"):
            cost[key] = max(cost[key], gmres[key])
        cost["krylov"] = "auto"
        if reuse_adjoint:
            for key in ("history_capacity", "history_bytes"):
                cost[key] = max(cost[key], gmres[key])
        return cost
    if solver != "direct":
        raise ValueError(f"unknown solver {solver!r} (direct or iterative)")
    bm = formulation == "burton-miller"
    assembly = 0
    if bm:
        # Per-row lengths, complex coupling, scaled normals and casting workspace.
        extra += 64 * N
        if gpu:
            real_bytes = 8 if wide else itemsize // 2
            # The GPU writes each off-diagonal entry directly into the matrix.
            diagonal = min(N, max(1, int(budget_mb * 2**20) // 1024))
            workspace = (21 * N + 7) * real_bytes + N * itemsize + 1024 * diagonal
        else:
            from .kernels import _hypersingular_tiles
            _, _, workspace = _hypersingular_tiles(N, itemsize == 8 and not wide, gpu, budget_mb)
        assembly = itemsize * N * N + workspace
    lsq = n_chief > 0 and not bm
    M = N + (n_chief if lsq else 0)
    B = min(doa_chunk, D)
    rec = (16 if adjoint else 8) * R * N
    fields = N * B if incidence == "point" else 0
    if gpu:
        mat = 8 * M * N
        work = _qr_workspace(M, R if adjoint else B) if lsq else 0
        fixed, per_source = _gpu_point_workspace(M, R, itemsize)
        if incidence == "point":
            # Source positions stay resident across blocks. Single precision
            # receiver evaluation can also hold a double precision mesh.
            mesh_bytes = itemsize // 2 + (8 if itemsize == 8 and not wide else 0)
            extra += 24 * D + mesh_bytes * (19 + 3 * dyn_quad) * N
        if adjoint:
            # The factorization is released before evaluating the incident fields.
            factor_phase = scale * (mat + work + rec)
            if incidence == "point":
                factor_phase += fixed
            block = (fixed + B * per_source if incidence == "point"
                     else PLANE_FIELD_BYTES * scale * N * B)
            direction_phase = itemsize * R * M + block
            mem = 0.7e9 + max(assembly, factor_phase, direction_phase)
        else:
            solve = scale * (mat + 24 * M * B + rec + work)
            if incidence == "point":
                # The right-hand sides above already include one incident field.
                solve += fixed + B * (per_source - itemsize * M)
            mem = 0.7e9 + max(assembly, solve)
        per_freq = (3.6e-11 * N ** 2.57 * (20.0 if scale > 1 else 1.0)  # assembly and QR
                    + (2e-10 * N * D if adjoint else 1.2e-12 * N ** 2 * D))
    else:
        if bm:
            fields *= 2  # room for double precision projections in the CPU workers
        compact = lsq and _few_chief_rows(N, n_chief)
        if lsq:
            setup = 16 * M * N + 8 * M * min(N, 64) if itemsize == 8 else 0
            if compact:
                mat = 16 * (M * N + n_chief**2)
                # Extra rows during the update or a block of QR workspace.
                work = 16 * (max(2 * n_chief, 64) * M + n_chief**2)
                setup = max(setup, mat + work)
            else:
                mat = 16 * M * N + 16 * N * N
        else:
            mat = itemsize * N * N
            # The LU finite check uses a boolean array after assembly.
            setup = max(assembly, mat + N * N)
        if adjoint:
            if lsq:
                # Receiver rows, intermediate solution and adjoint rows.
                rows = 2 * M if compact else N + M
                factor_phase = mat + itemsize * R * N + 16 * R * rows
                if itemsize == 8:
                    factor_phase = max(factor_phase, 8 * R * N + 24 * R * M)
            else:
                factor_phase = mat + scale * rec
            # W in double precision
            direction_phase = 16 * R * M + scale * (24 if bm else 12) * N * B + 32 * fields
            peak = max(setup, factor_phase, direction_phase)
        else:
            rhs = (scale * 8 + 32) * M * B if lsq else scale * (24 if bm else 16) * N * B
            if compact:
                rhs += 16 * n_chief * N  # conjugate of the extra rows
            peak = max(setup, mat + rhs + scale * rec + 32 * fields)
        # The first factorization initializes the shared geometry. Each
        # outstanding solve holds a separate matrix and factor workspace.
        concurrent = max(1, min(frequency_workers, solves - 1))
        peak += (concurrent - 1) * max(setup, mat)
        mem = 0.5e9 + peak + 8 * R * D
        per_freq = 4.9e-11 * N ** 2.89 + (9e-9 * N * D if adjoint else 3.6e-10 * N ** 1.75 * D)
    if cpu_band_threads is not None:
        slots, band_bytes = 0, 0
        if solves > 0:
            slots, band_bytes = _band_workspace(N, int(dyn_quad), budget_mb, solves)
            extra += band_bytes
    elif not gpu and solves > 1 and integration == "analytic":
        from .kernels import _boundary_bytes

        extra += _boundary_bytes(N, dyn_quad, 8 if wide else itemsize // 2, budget_mb)
    double_memory = (mem + extra) / 1e9
    if mixed and adjoint and (gpu or not lsq):
        # Keep the complex128 matrix for residuals and the complex64 factors.
        matrices = (24 if gpu else 25) * M * N
        vectors = 112 * R * M + (_qr_workspace(M, R) if lsq else 0)
        overhead = 0.7e9 if gpu else 0.5e9 + 8 * R * D
        mem = max(mem, overhead + matrices + vectors)
    mem += extra
    per_freq += _point_field_seconds(N, D, gpu, B, bm) if incidence == "point" else 0.0
    once = _inside_check_seconds(N, D, gpu) if incidence == "point" else 0.0
    cost = {"memory_gb": mem / 1e9, "gpu_gb": mem / 1e9 if gpu else 0.0,
            "pressure_buffer_gb": 8 * R * D / 1e9,
            "seconds": per_freq * max(n_freq - n_free, 0) + once,
            "file_mb": R * D * n_freq * 8 / 1024 ** 2, "adjoint": bool(adjoint)}
    if incidence == "point":
        cost["source_check_seconds"] = once
    if cpu_band_threads is not None:
        cost.update(band_slots=slots, band_bytes=band_bytes)
    if cost["memory_gb"] > double_memory:
        cost["double_memory_gb"] = double_memory
    return cost


def _point_field_seconds(N, D, gpu, width, derivative=False):
    """Time of the incident fields of D point sources at N elements, once per frequency."""
    if gpu:
        return (6e-10 if derivative else 4.5e-10) * N * D + 5e-5 * math.ceil(D / width)
    return 1.1e-8 * N * D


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
                        integration="analytic", dyn_quad=1, nearfield_nnz=None, shared=False,
                        gpu_multiprocessors=None):
    """Memory and time of ``solve_table(solver="iterative")``, for `estimate_cost`.

    Memory in bytes, with M = N + n_chief rows, K columns per solve (a block of receivers
    or directions chosen as in `solve_table`) and s = 1 in single
    and 2 in double precision:

    - Krylov vectors and products: 16 (3 M + 5 N) K + 16 s (M + N + R) K. GMRES adds
      16 N K (min(restart, maxiter) + 1) for its basis and 16 N K for the current
      conjugated vectors. Each block uses its own restart length;
    - GPU workspace: the larger of the partial sums and the paired LSQR block.
      Partial sums take 8 s times the pass width (16 or 17) times max(M, 3 * 10^5);
      on the CPU, tiles of rows of `budget_mb`;
    - per receiver, the receiver rows and W = t A^+: 8 s R (N + M);
    - per receiver, one block of incident fields and receiver products.
      Point sources on the GPU also use double precision coordinates and one norm per source;
    - on the CPU, 8 R D for the output at one frequency, also used for the pressure check;
    - 0.3 GB (GPU) or 0.5 GB (CPU) for the libraries.

    The near-field preconditioner is held in RAM on the CPU, about 2 kB per 38 entries
    (``"nearfield_gb"``). Double precision LSQR allows an extra complex value and
    row index per entry for the second factorization. No N x N array is formed.

    The time per frequency is that of the setup (the near-field entries and their ILU), of the
    iterations (two products per iteration for LSQR; one per GMRES step
    and one per restart cycle to check the residual, with a one-column probe for CHIEF),
    each with an application of the preconditioner, summed over the blocks of directions,
    and of the products W b per direction as in the direct solve per receiver. The iterations are
    estimated by `iterations_estimate` at the mean ka of a band from 0 to `ka_max`, at most
    `maxiter`, unless `iterations` gives a count. The real count depends on the body and on the
    interior resonances; `solve_table` stores it (``solver_iterations``). The constants were
    fitted to timing runs on one machine (docs/validation.md, "Accuracy of the resource
    estimate"); those of the compiled CPU products (Numba installed, analytic integration) to
    runs on 20 threads.
    """
    s = itemsize / 8
    M = N + n_chief
    ka = 10.0 if ka_max is None else float(ka_max)
    estimated = iterations is None
    its = min(float(maxiter), iterations_estimate(ka / 2, tol) if estimated else float(iterations))
    limit = min(doa_chunk, D)
    if adjoint:
        total = max(R, 1)
        K = total
        if krylov == "gmres":
            K = gmres_columns(N, total, budget_mb, maxiter, gpu=gpu, itemsize=itemsize,
                              integration=integration, dyn_quad=dyn_quad)
    else:  # blocks of directions, never more columns than directions
        K = forward_columns(N, M, R, itemsize, budget_mb, limit, krylov)
        total = D
    blocks = [K] * (total // K) + ([total % K] if total % K else [])
    solves = len(blocks)
    nnz = 38 * N if nearfield_nnz is None else int(nearfield_nnz)
    per_column = _column_bytes(N, M, R, itemsize)
    mem = per_column * K
    if krylov == "gmres":
        for k in set(blocks):
            restart = gmres_restart(N, k, budget_mb)
            basis = (min(restart, maxiter) + 1) * k
            if maxiter > 2 * restart and k > 1 and restart < _MAX_RESTART:
                # A smaller block can fit a longer cycle after a slow restart.
                capacity = int(budget_mb * 2**20 // (16 * N))
                longest = min(_MAX_RESTART, maxiter - restart)
                basis = max(basis, min(capacity, (longest + 1) * k))
            mem = max(mem, k * per_column + 16 * N * (basis + k))
    if adjoint:
        B = incident_columns(N, M, R, itemsize, budget_mb, limit, incidence, gpu=gpu)
        if gpu and incidence == "point":
            fixed, held = _gpu_point_workspace(M, R, itemsize)
            mem += fixed
        else:
            held = ((POINT_FIELD_BYTES * N if incidence == "point" else PLANE_FIELD_BYTES * s * N)
                    + itemsize * (M - N + 2 * R))
        mem += itemsize * R * (N + M) + held * B
    elif gpu and incidence == "point":
        mem += _gpu_point_workspace(M, R, itemsize)[0] + 64 * K
    if gpu:
        from .cuda_kernels import (MF_COLUMNS, fixed_product_width, lsqr_layout, product_passes,
                                   product_splits)

        # A wider solve may have 17 active columns after some columns converge.
        wide = K >= 17 and fixed_product_width(17, itemsize, integration, dyn_quad)
        rows = max(M, 300000)
        if gpu_multiprocessors is not None:
            rows = max(b * product_splits(a, b, gpu_multiprocessors)[0]
                       for a, b in ((N, M), (M, N), (N, N)))
        work = itemsize * (wide or MF_COLUMNS) * rows
        if krylov == "gmres" and itemsize == 8:
            work = max(work, 16 * MF_COLUMNS * rows)
        if itemsize == 16 and integration == "analytic" and (krylov == "lsqr" or n_chief):
            for k in set(blocks):
                _, workspace = lsqr_layout(N, k, budget_mb)
                work = max(work, workspace)
        mem += work
    if not adjoint:
        mem = max(mem, _field_peak(N, M, R, K, itemsize, incidence, gpu, gpu_multiprocessors))
    if gpu:
        mem += 0.3e9 + 100 * s * N
    else:
        mem += 0.5e9 + budget_mb * 2 ** 20 + 8 * R * D

    compiled = False
    if not gpu and integration == "analytic":
        from .cpu_kernels import available
        compiled = available()

    def product(k):  # one product with k columns
        if compiled:  # Numba kernels, all cores
            return M * N * (8e-10 + 1e-11 * k) * (2.7 if s > 1 else 1.0)
        if not gpu:
            return M * N * (6e-8 + 1e-10 * k) * s
        passes = product_passes(k, itemsize, integration, dyn_quad)
        rule = 0 if integration == "centroid" else dyn_quad
        base, column = (_GPU_DOUBLE if s > 1 else _GPU_SINGLE)[rule]
        return M * N * 1e-9 * (base * passes + column * k)

    precond = lambda k: 1.1e-9 * nnz * k + 4e-4  # ILU solve, transfers
    setup = 0.0 if shared else 2.5e-7 * nnz
    if krylov == "gmres":
        def gmres_time(k):
            cycles = math.ceil(its / gmres_restart(N, k, budget_mb))
            return (its + cycles) * (product(k) + precond(k))

        per_freq = setup + sum(gmres_time(k) for k in blocks)
        if n_chief and not shared:
            per_freq += gmres_time(1)
    else:  # LSQR: two products per iteration
        per_freq = setup + sum(2 * its * (product(k) + precond(k)) for k in blocks)
    per_freq += (2e-10 if gpu else 9e-9) * N * D if adjoint else solves * R * N * 1e-10
    if incidence == "point":
        per_freq += _point_field_seconds(N, D, gpu, B if adjoint else K)
    once = _inside_check_seconds(N, D, gpu) if incidence == "point" and not shared else 0.0
    near_bytes = 2e3 * nnz / 38
    if krylov == "lsqr" and itemsize == 16:
        near_bytes += 20 * nnz
    return {"memory_gb": mem / 1e9, "gpu_gb": mem / 1e9 if gpu else 0.0,
            **({"source_check_seconds": once} if incidence == "point" else {}),
            "pressure_buffer_gb": 8 * R * D / 1e9,
            "seconds": per_freq * max(n_freq - n_free, 0) + once,
            "file_mb": R * D * n_freq * 8 / 1024 ** 2, "adjoint": bool(adjoint),
            "solver": "iterative", "iterations": its, "iterations_estimated": estimated,
            "nearfield_gb": near_bytes / 1e9, "nearfield_nnz": nnz,
            **({"receiver_columns": K} if adjoint else {}),
            "columns": K, "krylov": krylov}
