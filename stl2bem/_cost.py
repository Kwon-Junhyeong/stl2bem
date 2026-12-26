"""Memory and time estimates for direct and iterative boundary element solves."""
from __future__ import annotations

import math

import numpy as np


# GPU memory per (element, direction) of a block of incident fields with their temporaries: plane
# waves in single precision, and point sources, whose differences, distances and phases are
# computed in double precision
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


def gmres_restart(n, columns, budget_mb):
    """Number of Arnoldi steps, with one extra vector for the residual."""
    vectors = budget_mb * 2 ** 20 // (16 * n * max(columns, 1))
    return int(min(_MAX_RESTART, max(_MIN_RESTART, vectors - 1)))


def _column_bytes(n, rows, receivers, itemsize):
    """Per-column Krylov vectors and products, excluding the GMRES basis."""
    return 16 * (3 * rows + 5 * n) + 2 * itemsize * (rows + n + receivers)


def forward_columns(n, rows, receivers, itemsize, budget_mb, limit, krylov):
    """Size a block of right-hand sides with room for the minimum GMRES restart."""
    per_column = _column_bytes(n, rows, receivers, itemsize)
    if krylov == "gmres":
        per_column += 16 * (_MIN_RESTART + 1) * n
    return int(max(1, min(limit, budget_mb * 2 ** 20 // per_column)))


def incident_columns(n, rows, receivers, itemsize, budget_mb, limit, incidence):
    """Size the incident fields for multiplication by the adjoint receiver rows."""
    per_direction = itemsize * (rows + 2 * receivers) + (88 * n if incidence == "point" else 0)
    return int(max(1, min(limit, budget_mb * 2 ** 20 // per_direction)))


def estimate_cost(n_elem, n_chief, n_doa, n_freq, n_panel, doa_chunk, itemsize=8, tile=1024,
                  gpu=True, adjoint=None, formulation="chief", budget_mb=256.0, n_free=0,
                  incidence="plane", solver="direct", ka_max=None, tol=1e-5, maxiter=1000,
                  krylov="lsqr", iterations=None, integration="analytic", dyn_quad=1, *,
                  nearfield_nnz=None, check_pressure=False, mixed=False, correction_nnz=None):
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
    check_pressure : bool
        Include both solves for the iterative pressure check in double precision.
    mixed : bool, optional
        Allow for single precision LU or GPU QR factors and adjoint refinement with
        `itemsize=16`. For GMRES, include the single precision copy of the geometry.
        The time estimate assumes a double precision solve.

    Returns
    -------
    cost : dict
        ``"memory_gb"`` (peak memory, GB = 10^9 bytes), ``"gpu_gb"``, ``"seconds"``, ``"file_mb"``
        and ``"adjoint"`` (whether the solve is per receiver). If refinement uses more memory,
        ``"double_memory_gb"`` gives the estimate for the same solve in double precision.
        The iterative solver adds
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
    extra = 0
    if integration == "near":
        if correction_nnz is None:
            correction_nnz = min(64, N) * (N + R)
        if (not isinstance(correction_nnz, (int, np.integer))
                or not 0 <= correction_nnz <= N * (N + R)):
            raise ValueError("correction_nnz must fit the matrix and receiver rows")
        # Two index arrays and a real coefficient, with assembly or sparse product workspace.
        entries = correction_nnz + min(64, N) * n_chief
        extra = entries * (2 * (8 + itemsize // 2) + itemsize)
        integration = "analytic"
    scale = itemsize / 8  # double precision: twice the single-precision arrays
    if adjoint is None:
        adjoint = use_adjoint(N, R, D, itemsize, budget_mb)
    if mixed and (formulation != "chief" or itemsize != 16):
        raise ValueError("mixed precision requires CBIE with itemsize=16")
    if check_pressure and (solver != "iterative" or itemsize != 16 or mixed):
        raise ValueError("check_pressure requires the double-precision iterative solver")
    if solver == "iterative":
        if (mixed or (gpu and integration != "centroid")) and dyn_quad not in (1, 3, 7):
            raise ValueError("dyn_quad must be 1, 3 or 7")
        if mixed:
            # Extra float32 surface arrays, including the dynamic quadrature points.
            extra += 4 * N * (19 + 3 * dyn_quad)
        if nearfield_nnz is not None and (not isinstance(nearfield_nnz, (int, np.integer))
                                          or not N <= nearfield_nnz <= N * N):
            raise ValueError("nearfield_nnz must include the diagonal and fit the matrix")

        def estimate(dual, target):
            result = _estimate_iterative(N, n_chief, D, n_freq, R, doa_chunk, itemsize, gpu,
                                         dual, budget_mb, n_free, incidence, ka_max, target,
                                         maxiter, krylov, iterations, integration, dyn_quad,
                                         nearfield_nnz, shared=check_pressure and dual)
            result["memory_gb"] += extra / 1e9
            if gpu:
                result["gpu_gb"] += extra / 1e9
            return result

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
    double_memory = (mem + extra) / 1e9
    if mixed and adjoint and (gpu or not lsq):
        # Keep the complex128 matrix for residuals and the complex64 factors.
        # The CPU can also need a Fortran-order copy during double precision fallback.
        matrices = (24 if gpu else 32) * M * N
        vectors = 112 * R * M + (4096 * M if lsq else 0)
        overhead = 0.7e9 if gpu else 0.5e9 + 8 * R * D
        mem = max(mem, overhead + matrices + vectors)
    mem += extra
    per_freq += _point_field_seconds(N, D, gpu) if incidence == "point" else 0.0
    once = _inside_check_seconds(N, D, gpu) if incidence == "point" else 0.0
    cost = {"memory_gb": mem / 1e9, "gpu_gb": mem / 1e9 if gpu else 0.0,
            "seconds": per_freq * max(n_freq - n_free, 0) + once,
            "file_mb": R * D * n_freq * 8 / 1024 ** 2, "adjoint": bool(adjoint)}
    if cost["memory_gb"] > double_memory:
        cost["double_memory_gb"] = double_memory
    return cost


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

    - Krylov vectors and products: 16 (3 M + 5 N) K + 16 s (M + N + R) K. GMRES adds
      16 N K (restart + 1) for its basis and up to 16 N K restart for the conjugate in
      Gram-Schmidt. Each block uses its own restart length;
    - partial sums on the GPU: 8 s times the pass width (16 or 17) times max(M, 3 * 10^5);
      on the CPU, tiles of rows of `budget_mb`;
    - per receiver, the receiver rows and W = t A^+: 8 s R (N + M);
    - per receiver, the directions at once: B (field + 8 s (n_chief + 2 R)), with B as
      `solve_table` sizes it and field = ``PLANE_FIELD_BYTES`` s N or ``POINT_FIELD_BYTES`` N;
    - 0.3 GB (GPU) or 0.5 GB (CPU) for the libraries.

    The near-field preconditioner is held in RAM on the CPU, about 2 kB per 38 entries
    (``"nearfield_gb"``). No N x N array is formed.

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
        K, blocks = max(R, 1), [max(R, 1)]
    else:  # blocks of directions, never more columns than directions
        K = forward_columns(N, M, R, itemsize, budget_mb, limit, krylov)
        blocks = [K] * (D // K) + ([D % K] if D % K else [])
    solves = len(blocks)
    nnz = 38 * N if nearfield_nnz is None else int(nearfield_nnz)
    per_column = _column_bytes(N, M, R, itemsize)
    mem = per_column * K
    if krylov == "gmres":
        for k in set(blocks):
            restart = gmres_restart(N, k, budget_mb)
            vectors = restart + 1 + min(restart, maxiter)
            mem = max(mem, k * (per_column + 16 * N * vectors))
    if adjoint:
        B = incident_columns(N, M, R, itemsize, budget_mb, limit, incidence)
        held = ((POINT_FIELD_BYTES * N if incidence == "point" else PLANE_FIELD_BYTES * s * N)
                + itemsize * (M - N + 2 * R))
        mem += 8 * s * R * (N + M) + held * B
    if gpu:
        from .cuda_kernels import MF_COLUMNS, fixed_product_width

        # A wider solve may have 17 active columns after some columns converge.
        wide = K >= 17 and fixed_product_width(17, itemsize, integration, dyn_quad)
        mem += 0.3e9 + itemsize * (wide or MF_COLUMNS) * max(M, 3e5) + 100 * s * N
    else:
        mem += 0.5e9 + budget_mb * 2 ** 20

    compiled = False
    if not gpu and integration == "analytic":
        from .cpu_kernels import available
        compiled = available()

    def product(k):  # one product with k columns
        if compiled:  # Numba kernels, all cores
            return M * N * (8e-10 + 1e-11 * k) * (2.7 if s > 1 else 1.0)
        if not gpu:
            return M * N * (6e-8 + 1e-10 * k) * s
        width = fixed_product_width(k, itemsize, integration, dyn_quad) or MF_COLUMNS
        passes = (k + width - 1) // width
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
    per_freq += _point_field_seconds(N, D, gpu) if incidence == "point" else 0.0
    once = _inside_check_seconds(N, D, gpu) if incidence == "point" and not shared else 0.0
    return {"memory_gb": mem / 1e9, "gpu_gb": mem / 1e9 if gpu else 0.0,
            "seconds": per_freq * max(n_freq - n_free, 0) + once,
            "file_mb": R * D * n_freq * 8 / 1024 ** 2, "adjoint": bool(adjoint),
            "solver": "iterative", "iterations": its, "iterations_estimated": estimated,
            "nearfield_gb": 2e3 * nnz / 38 / 1e9, "nearfield_nnz": nnz,
            "columns": K, "krylov": krylov}
