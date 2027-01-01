"""HDF5 pressure tables, solver status and restart compatibility."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import numpy as np

from .backend import REFINEMENT_STEPS, REFINEMENT_TOL
from ._inputs import axis_value, coordinates, directions, frequencies, source_positions
from ._metadata import file_label, table_attribute

ROW_TOL = 1e-5
NORMAL_TOL = 1e-8
_PROBE_FIELDS = ("ilu_gain", "ilu_shifted", "effective_tol", "equation_residual")

CONVENTION = ("engineering e^{+jwt}; p_inc = exp(+jk d.r), d = unit vector towards the source; "
              "G = exp(-jkr)/(4 pi r); normals out of the body. Positive-frequency STFT bins "
              "(e^{-jwt} kernel) have the same phase as this table. Point sources: "
              "p_inc = (r0/r) exp(-jk(r - r0)), relative to the free field at the origin.")

_RESERVED_ATTRS = {"c_sound", "use_chief", "layout", "n_panels", "n_full_mesh", "n_doa", "n_freq",
                   "coordinate_precision", "matrix_precision", "normalized_directions",
                   "rigid_plane_z",
                   "receiver_mode", "integration", "dyn_quad", "precision", "backend", "convention",
                   "incidence", "formulation", "adjoint", "setup_sha256", "mesh_sha256",
                   "solve_seconds", "solver",
                   "solver_precision", "solver_method", "solver_tol", "solver_maxiter",
                   "preconditioner", "bm_coupling",
                   "nearfield_radius_m", "nearfield_nnz", "krylov", "thin_fraction",
                   "solver_kernels", "chief_cutoff_hz", "refinement_limit", "refinement_tol",
                   "check_pressure", "forward_tol", "adjoint_tol", "row_tol", "interior_bound_hz",
                   "normalized_admittance", "rho", "impedance", "material_ids", "save_adjoint",
                   "lsqr_probe", "lsqr_tol", "lsqr_square", "lsqr_row_tol", "lsqr_normal_tol",
                   "gmres_probe", "gmres_tight",
                   "gmres_tol", "gmres_correction_tol", "reuse_adjoint"}


@contextmanager
def new_output(path):
    """Expose a completed file only if the destination is still unused."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{file_label(path)} already exists")
    with TemporaryDirectory(dir=path.parent) as folder:
        partial = Path(folder) / ("table" + path.suffix)
        yield partial
        if os.name == "nt":
            partial.rename(path)
        else:
            path.hardlink_to(partial)


def _probe_storage(table, n):
    for name in _PROBE_FIELDS:
        key = "solver_" + name
        if key not in table:
            table.create_dataset(key, shape=(n,), dtype=np.float64, fillvalue=np.nan)


def _solver_precision(table):
    return _attribute(table, "solver_precision") or _attribute(table, "precision")


def previous_solves(table):
    """Yield frequency masks and notices for results saved before the current checks."""
    if "solver_krylov" not in table:
        return
    from ._cost import gmres_tolerance, krylov_limit

    method = table["solver_krylov"]
    if method.shape != table["freqs"].shape or method.dtype.kind != "S":
        raise ValueError("invalid solver_krylov in iterative table")
    method = method[:]
    if table.attrs.get("check_pressure"):
        if "row_tol" not in table.attrs:
            yield method == b"lsqr", ("These LSQR pressure checks lack receiver row residuals. "
                                      "Use resume='check' to identify frequencies to repeat.")
        return
    rigid = not ("impedance" in table or table.attrs.get("normalized_admittance"))
    precision = _solver_precision(table)
    single = precision == "single"
    near = (rigid and "gmres_probe" not in table.attrs
            and _attribute(table, "integration") == "near")
    earlier = "gmres_tol" not in table.attrs and "adjoint" in table.attrs
    loose = single and table.attrs.get("adjoint") and table.attrs.get("gmres_tol", 0.) > 1.e-6
    # The full mesh needed for the source distance check may be unavailable.
    limit = krylov_limit(precision, "source_positions" in table)
    if near or earlier or loose:
        used = method == b"gmres"
        if not single or not (near or earlier):
            target = gmres_tolerance(table.attrs.get("adjoint")) if near and not single else limit
            used &= table["solver_residual"][:] > target
        yield used, ("Earlier GMRES results may need a tighter tolerance or higher precision. "
                     "Check the original setup with resume='check' before reusing these pressures.")

    used = method == b"lsqr"
    adjoint = table.attrs.get("adjoint")
    key = "lsqr_row_tol" if adjoint else "lsqr_normal_tol"
    if (rigid and precision == "double" and table.attrs.get("solver_tol", 1.) < ROW_TOL
            and (table.attrs.get("use_chief") or table.attrs.get("lsqr_square"))
            and key not in table.attrs):
        active = used.copy()
        if "chief_weight" in table and not table.attrs.get("lsqr_square"):
            active &= table["chief_weight"][:] > 0
        checks = "receiver rows" if adjoint else "forward equations"
        yield active, (f"These LSQR results lack a check of the original {checks}. "
                       "Use resume='check' to identify frequencies to repeat.")
    if (precision in ("double", "mixed") and "lsqr_tol" not in table.attrs
            and "solver_residual" in table):
        used &= table["solver_residual"][:] > limit
        yield used, ("Earlier LSQR results may need a tighter tolerance. "
                     "Check the original setup with resume='check' before reusing these pressures.")
    if single and "source_positions" in table and "solver_precision" not in table.attrs:
        yield used, ("Earlier single precision LSQR results can lose accuracy near point sources. "
                     "Check the original setup with resume='check'.")
    elif single and rigid:
        interior = (table["chief_weight"][:] > 0 if "chief_weight" in table
                    else bool(table.attrs.get("use_chief")))
        missing = np.where(interior, not table.attrs.get("lsqr_probe"),
                           "lsqr_square" not in table.attrs)
        yield used & missing, ("These single precision LSQR results have no inverse gain check. "
                               "On thin walls, verify pressures with a double precision solve.")


def warn_unverified_solve(table, indices):
    """Warn only about earlier solves in the requested frequency band."""
    for used, notice in previous_solves(table):
        if used[indices].any():
            warnings.warn(notice, RuntimeWarning, stacklevel=3)


def precision_failure(table, index):
    """Whether the near-field inverse requires a higher working precision."""
    if _solver_precision(table) != "single" or "solver_ilu_gain" not in table:
        return False
    from .iterative import ILU_GAIN_LIMIT
    method = table["solver_krylov"][index]
    checked = ((method == b"lsqr" and table.attrs.get("lsqr_probe"))
               or (method == b"gmres" and table.attrs.get("gmres_probe")))
    tight = method == b"gmres" and table.attrs.get("gmres_tight")
    return bool(checked and (tight or table["solver_ilu_gain"][index] > ILU_GAIN_LIMIT))


def krylov_failure(table, index, *, cli=False):
    """Explain an unmet tolerance or a failed residual verification."""
    if "solver_krylov" not in table:
        return ""
    code = table["solver_krylov"][index]
    if code not in (b"gmres", b"lsqr"):
        return ""
    key = code.decode()
    method = key.upper()
    cap = table.attrs.get(key + "_tol")
    probed = table.attrs.get(key + "_probe")
    if probed and key == "lsqr" and "chief_weight" in table and not table.attrs.get("lsqr_square"):
        probed = table["chief_weight"][index] > 0
    if not (probed or cap):
        return ""
    if precision_failure(table, index):
        from .iterative import ILU_GAIN_LIMIT
        gain = table["solver_ilu_gain"][index]
        retry = ("--precision double --check_pressure" if cli else
                 "precision='double' and check_pressure=True")
        if method == "GMRES" and table.attrs.get("gmres_tight"):
            return (f"Single precision GMRES is unreliable on closely spaced panels "
                    f"(ILU inverse gain {gain:.3g}). Use {retry} in a new file.")
        return (f"Single precision {method} is unreliable at an ILU inverse gain of "
                f"{gain:.3g} (limit {ILU_GAIN_LIMIT:g}). Use {retry} in a new file.")
    residual = table["solver_residual"][index]
    tol = table["solver_effective_tol"][index] if probed else cap
    if residual > tol:
        retry = "--resume and a higher --maxiter" if cli else "a higher iteration limit"
        label = "LSQR residual estimate" if method == "LSQR" else "GMRES residual"
        return (f"The {label} {residual:.3g} exceeded the effective tolerance "
                f"{tol:.3g}. Retry with {retry}.")
    if method == "GMRES" and "solver_correction_residual" in table:
        from ._cost import gmres_tolerance
        target = table.attrs.get("gmres_correction_tol", gmres_tolerance(False))
        error = table["solver_correction_residual"][index]
        if error > target:
            return (f"The correction residual {error:.3g} exceeded {target:.3g}. "
                    "Increase the iteration limit or use double precision in a new file.")
    if not probed:
        return ""
    error = table["solver_equation_residual"][index]
    if np.isfinite(error):
        return (f"The residual before preconditioning was {error:.3g}. "
                "Compare with a direct solve in a separate file.")
    return ""


def _probe_failures(table, freqs, tol, residual):
    """Check results produced with the sparse inverse probe."""
    from ._cost import gmres_tolerance
    from .iterative import ILU_GAIN_LIMIT
    for name in ("krylov", *_PROBE_FIELDS):
        key = "solver_" + name
        kind = "S" if name == "krylov" else "f"
        if (key not in table or table[key].shape != freqs.shape
                or table[key].dtype.kind != kind):
            raise ValueError(f"missing or invalid {key} in iterative table")
    method = table["solver_krylov"][:]
    lsqr = (method == b"lsqr") & bool(table.attrs.get("lsqr_probe"))
    gmres = (method == b"gmres") & bool(table.attrs.get("gmres_probe"))
    if ("chief_weight" in table or "chief_active" in table
            or "chief_cutoff_hz" in table.attrs):
        if "chief_weight" not in table or "chief_active" not in table:
            raise ValueError("missing chief_weight or chief_active in iterative table")
        weights = table["chief_weight"]
        if weights.shape != freqs.shape or weights.dtype.kind != "f":
            raise ValueError("invalid chief_weight in iterative table")
        values = weights[:]
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("invalid chief_weight in iterative table")
        active = table["chief_active"]
        if active.shape != freqs.shape or not np.array_equal(active[:], values > 0):
            raise ValueError("inconsistent chief_active and chief_weight in iterative table")
        if not table.attrs.get("lsqr_square"):
            lsqr &= values > 0
    gain, shifted, effective, error = (table["solver_" + name][:] for name in _PROBE_FIELDS)
    valid = (np.isfinite(gain) & (gain > 0) & (effective > 0)
             & (effective <= tol) & (residual <= effective))
    valid &= ~lsqr | (shifted == 0) | (shifted == 1)
    unexpected = (method == b"gmres") & ~np.isnan(error)
    tight = gmres & bool(table.attrs.get("gmres_tight"))
    if _solver_precision(table) == "single":
        valid &= (gain <= ILU_GAIN_LIMIT) & ~tight
    else:
        adjoint = table.attrs["adjoint"]
        limit = ROW_TOL if adjoint else NORMAL_TOL
        valid &= (~lsqr | (gain <= ILU_GAIN_LIMIT) | ((error >= 0) & (error <= limit)))
        key = "lsqr_row_tol" if adjoint else "lsqr_normal_tol"
        if key in table.attrs:
            limit = table.attrs[key]
            if np.ndim(limit) or np.asarray(limit).dtype.kind not in "iuf" or limit != tol:
                raise ValueError(f"invalid {key} in iterative table")
            valid &= ~lsqr | ((error >= 0) & (error <= tol))
        sensitive = tight | (gmres & (gain > ILU_GAIN_LIMIT))
        valid &= ~sensitive | (effective <= gmres_tolerance(adjoint))
    return unexpected | ((lsqr | gmres) & ~valid) | ~np.isin(method, (b"lsqr", b"gmres"))


def iterative_failures(table, freqs):
    """Identify invalid or unconverged solves, excluding the uniform plane wave at DC."""
    keys = ("solver_iterations", "solver_converged", "solver_residual", "freq_done")
    for key in keys:
        if key not in table or table[key].shape != freqs.shape:
            raise ValueError(f"missing or invalid {key} in iterative table")
    tol = table.attrs.get("solver_tol")
    if (np.ndim(tol) or np.asarray(tol).dtype.kind not in "iuf"
            or not np.isfinite(tol) or not 0 < tol < 1):
        raise ValueError("missing or invalid solver tolerance in iterative table")
    iterations = table["solver_iterations"][:]
    residual = table["solver_residual"][:]
    solved = ((iterations >= 0) & (table["solver_converged"][:] == 1)
              & np.isfinite(residual) & (residual >= 0) & (residual <= tol))
    if "solver_precision" in table.attrs:
        if (_attribute(table, "precision") != "single" or "source_positions" not in table
                or _attribute(table, "solver_precision") not in ("single", "double")):
            raise ValueError("invalid solver_precision in iterative table")
    for name in ("lsqr_row_tol", "lsqr_normal_tol"):
        if name not in table.attrs:
            continue
        if (not table.attrs.get("lsqr_probe") or _solver_precision(table) != "double"
                or not (table.attrs.get("use_chief") or table.attrs.get("lsqr_square"))
                or "lsqr_tol" not in table.attrs
                or table.attrs.get("adjoint") != (name == "lsqr_row_tol")):
            raise ValueError(f"incomplete LSQR checks for {name} in iterative table")
    if table.attrs.get("lsqr_probe") or table.attrs.get("gmres_probe"):
        solved &= ~_probe_failures(table, freqs, tol, residual)
    requested = _attribute(table, "krylov")
    if requested in ("lsqr", "gmres") and not table.attrs.get("check_pressure"):
        if "solver_krylov" not in table or table["solver_krylov"].shape != freqs.shape:
            raise ValueError("invalid solver_krylov in iterative table")
        solved &= table["solver_krylov"][:] == requested.encode()
    if table.attrs.get("reuse_adjoint"):
        for key in ("solver_history_size", "solver_reused_receivers"):
            if (key not in table or table[key].shape != freqs.shape
                    or table[key].dtype.kind not in "iu"):
                raise ValueError(f"missing or invalid {key} in iterative table")
        history = table["solver_history_size"][:]
        used = table["solver_reused_receivers"][:]
        solved &= (history >= 0) & (history <= np.minimum(3, np.arange(len(freqs))))
        solved &= (used >= 0) & (used <= table["p"].shape[0]) & ((used == 0) | (history > 0))
        methods = table["solver_krylov"][:]
        solved &= (history == 0) | (np.isin(methods, (b"gmres", b"lsqr")) & (freqs > 0))
    if "gmres_tol" in table.attrs or "lsqr_tol" in table.attrs:
        from ._cost import krylov_limit
        if ("solver_krylov" not in table or table["solver_krylov"].shape != freqs.shape
                or table["solver_krylov"].dtype.kind != "S"):
            raise ValueError("invalid solver_krylov in iterative table")
        method = table["solver_krylov"][:]
        precision = _attribute(table, "precision")
        solved &= np.isin(method, (b"lsqr", b"gmres"))
        for name in ("gmres", "lsqr"):
            cap = table.attrs.get(name + "_tol")
            if cap is None:
                continue
            limit = (1.e-5 if precision == "single" and table.attrs["adjoint"]
                     else krylov_limit(precision))
            if (np.ndim(cap) or np.asarray(cap).dtype.kind not in "iuf"
                    or not 0 < cap <= min(tol, limit)):
                raise ValueError(f"invalid {name.upper()} tolerance")
            solved &= (method != name.encode()) | (residual <= cap)
    if ("gmres_correction_tol" in table.attrs or "solver_refined_columns" in table
            or "solver_correction_residual" in table):
        from ._cost import gmres_tolerance
        if "gmres_tol" not in table.attrs or precision != "single":
            raise ValueError("unexpected GMRES correction records")
        for name, kinds in (("solver_refined_columns", "iu"),
                            ("solver_correction_residual", "f")):
            if (name not in table or table[name].shape != freqs.shape
                    or table[name].dtype.kind not in kinds):
                raise ValueError(f"missing or invalid {name} in iterative table")
        count = table["solver_refined_columns"][:]
        error = table["solver_correction_residual"][:]
        adjoint = table.attrs["adjoint"]
        solved &= (count >= 0) & (count <= table["p"].shape[0 if adjoint else 1])
        target = table.attrs.get("gmres_correction_tol")
        if (np.ndim(target) or np.asarray(target).dtype.kind not in "iuf"
                or not 0 < target <= min(tol, gmres_tolerance(adjoint))):
            raise ValueError("missing or invalid GMRES correction tolerance")
        solved &= np.where(count == 0, np.isnan(error),
                           (method == b"gmres") & (error >= 0) & (error <= target))
    plane = "source_positions" not in table and table.attrs.get("incidence") in (
        "plane", b"plane", None)
    return ~solved & ~((freqs == 0) & plane)


def _matrix_precision(table):
    """Check precision metadata even when the caller only reads pressure slices."""
    attrs = table.attrs
    precision = _attribute(table, "precision")
    wide = _attribute(table, "coordinate_precision")
    promoted = _attribute(table, "matrix_precision")
    if wide is not None and (wide != "double" or precision != "single"):
        raise ValueError("invalid coordinate_precision in pressure table")
    if promoted is not None:
        formulation = _attribute(table, "formulation")
        if (promoted != "double" or wide != "double"
                or formulation not in ("chief", "burton-miller")
                or (formulation == "burton-miller" and attrs.get("use_chief"))
                or "solver_iterations" in table or _attribute(table, "solver") == "iterative"
                or "normalized_admittance" in attrs or "impedance" in table):
            raise ValueError("invalid matrix_precision in pressure table")
    elif "direct_method" in table and precision != "mixed":
        raise ValueError("missing matrix_precision for direct refinement records")
    if "matrix_rebuilt" in table:
        flags = table["matrix_rebuilt"]
        if (precision != "single" or promoted or "solver_iterations" in table
                or _attribute(table, "solver") == "iterative" or not attrs.get("use_chief")
                or flags.shape != table["freqs"].shape or flags.dtype != np.uint8
                or "geometry_sha256" not in flags.attrs or np.any(flags[:] > 1)):
            raise ValueError("invalid matrix_rebuilt in pressure table")
    return promoted == "double"


def frequency_status(table, freqs):
    """Return completion, solver failure and pressure check failure masks."""
    done = np.ones(len(freqs), dtype=bool)
    if "freq_done" in table:
        if table["freq_done"].shape != freqs.shape:
            raise ValueError("invalid freq_done in pressure table")
        done = table["freq_done"][:] == 1
    elif "setup_sha256" in table.attrs:
        raise ValueError("missing freq_done in pressure table")
    failed = np.zeros_like(done)
    mismatch = np.zeros_like(done)
    promoted = _matrix_precision(table)
    if ((table.attrs.get("precision") in ("mixed", b"mixed") or promoted)
            and table.attrs.get("solver") not in ("iterative", b"iterative")):
        for key, kind in (("direct_method", "S"), ("refinement_steps", "i"),
                          ("refinement_residual", "f")):
            if (key not in table or table[key].shape != freqs.shape
                    or table[key].dtype.kind != kind):
                raise ValueError(f"missing or invalid {key} in direct refinement records")
        for name, expected in (("refinement_limit", REFINEMENT_STEPS),
                               ("refinement_tol", REFINEMENT_TOL)):
            value = table.attrs.get(name, expected)
            if np.ndim(value) or value != expected:
                raise ValueError(f"unexpected {name} in direct refinement records")
        method = table["direct_method"][:]
        steps = table["refinement_steps"][:]
        ratio = table["refinement_residual"][:]
        tried = (steps >= 0) & (steps <= REFINEMENT_STEPS)
        skipped = (steps == -1) & np.isnan(ratio)
        passed = tried & np.isfinite(ratio) & (ratio >= 0) & (ratio <= REFINEMENT_TOL)
        retry = tried & (~np.isfinite(ratio) | (ratio > REFINEMENT_TOL))
        dc = (freqs == 0) & ("source_positions" not in table)
        active = np.full(freqs.shape, bool(table.attrs.get("use_chief", False)))
        if "chief_weight" in table:
            active = table["chief_weight"][:] > 0
        valid = (method == b"double") & skipped
        if table.attrs.get("adjoint"):
            lu = (passed & (method == b"refined")) | (retry & (method == b"fallback"))
            qr = (passed & (method == b"qr")) | (retry & (method == b"qr_retry"))
            valid = np.where(active, valid | qr, valid if promoted else lu)
        valid = np.where(dc, (method == b"dc") & skipped, valid)
        failed |= done & ~valid
    if table.attrs.get("solver") in ("iterative", b"iterative") or "solver_converged" in table:
        if table.attrs.get("precision") in ("mixed", b"mixed"):
            for key in ("solver_products", "solver_single_products"):
                if (key not in table or table[key].shape != freqs.shape
                        or table[key].dtype.kind != "i"):
                    raise ValueError(f"missing or invalid {key} in mixed precision table")
            low = table["solver_single_products"][:]
            failed |= (low < 0) | (low > table["solver_products"][:])
        failed |= iterative_failures(table, freqs)
    if table.attrs.get("check_pressure", False):
        if ("solver_pressure_ratio" not in table
                or table["solver_pressure_ratio"].shape != freqs.shape):
            raise ValueError("missing pressure check results")
        ratio = table["solver_pressure_ratio"][:]
        mismatch = ~np.isfinite(ratio) | (ratio < 0) | (ratio > 1)
        if "solver_row_residual" in table or "row_tol" in table.attrs:
            if "solver_krylov" not in table or table["solver_krylov"].shape != freqs.shape:
                raise ValueError("invalid solver_krylov in pressure table")
            method = table["solver_krylov"][:]
            lsqr = method == b"lsqr"
            dc = (freqs == 0) & ("source_positions" not in table)
            mismatch |= ~dc & ~lsqr & (method != b"gmres")
            requested = _attribute(table, "krylov")
            if requested in ("lsqr", "gmres"):
                mismatch |= ~dc & (method != requested.encode())
            if "solver_row_residual" in table:
                if table["solver_row_residual"].shape != freqs.shape:
                    raise ValueError("invalid solver_row_residual in pressure table")
                rows = table["solver_row_residual"][:]
                mismatch |= (method == b"gmres") & ~np.isnan(rows)
                mismatch |= lsqr & (~np.isfinite(rows) | (rows < 0) | (rows > ROW_TOL))
            else:
                mismatch |= lsqr
    if "solver_iterations" in table and "solver_converged" in table:
        pending = ~done & (table["solver_iterations"][:] == -1)
        failed &= ~pending
        mismatch &= ~pending
    return done & ~failed & ~mismatch, failed, mismatch


def frequency_labels(table, done, failed, mismatch):
    """Use the same status names in the progress report and the resume check."""
    labels = np.where(done, "complete", "pending").astype("U15")
    labels[failed] = "solver"
    for i in np.flatnonzero(failed & ~mismatch):
        if precision_failure(table, i):
            labels[i] = "precision"
    labels[mismatch] = "pressure"
    labels[failed & mismatch] = "solver+pressure"
    return labels


def plane_wave_dc(attrs):
    """Zero-frequency pressure relative to the direct incident wave."""
    return 2. if "rigid_plane_z" in attrs else 1.


def pressure_axes(f):
    """Read the coordinate axes and completion flags without reading any pressures."""
    hz = frequencies(f["freqs"][:])
    grid = directions(f["doa_grid"][:], stored=True)
    pos = coordinates((f["positions"] if "positions" in f else f["centroids"])[:], "receivers")
    if f["p"].shape != (len(pos), len(grid), len(hz)):
        raise ValueError("pressure dimensions differ from the table axes")
    done, _, _ = frequency_status(f, hz)
    sources = None
    if "source_positions" in f:
        sources = f["source_positions"][:]
        _, unit = source_positions(sources)
        if sources.shape != grid.shape or not np.allclose(unit, grid, rtol=1e-6, atol=1e-12):
            raise ValueError("point sources and directions disagree")
    expected = "point" if sources is not None else "plane"
    if f.attrs.get("incidence", expected) not in (expected, expected.encode()):
        raise ValueError("source_positions and incidence disagree")
    if "rigid_plane_z" in f.attrs:
        from ._plane import plane_height
        if sources is not None:
            raise ValueError("rigid_plane_z requires plane waves")
        plane_height(f.attrs["rigid_plane_z"], pos, grid)
    return hz, grid, pos, sources, done


def table_axes(freqs, directions, positions, sources):
    """Coordinates in the on-disk precision, including the legacy name for positions."""
    pos = np.asarray(positions, np.float64)
    data = dict(freqs=freqs, doa_grid=np.asarray(directions, np.float64),
                positions=pos, centroids=pos)
    if sources is not None:
        data["source_positions"] = sources
    return data


def _correction_storage(table, n):
    table.require_dataset("solver_refined_columns", (n,), dtype="i8", fillvalue=0)
    table.require_dataset("solver_correction_residual", (n,), dtype="f8", fillvalue=np.nan)


def pressure_tile(r, d):
    """Keep a frequency chunk within 512 KiB and minimize unused edge cells."""
    def split(a, b):
        groups = (b + 65535) // 65536
        width = (b + groups - 1) // groups
        rows = 65536 // width
        blocks = (a + rows - 1) // rows
        height = (a + blocks - 1) // blocks
        return height, width, height * width * blocks * groups

    rows, width, total = split(r, d)
    w, h, other = split(d, r)
    if other < total:
        return h, w, other
    return rows, width, total


def pressure_bytes(r, d, n):
    """Storage for complex64 pressures including partial chunks, excluding metadata."""
    cells = pressure_tile(r, d)[2] if n > 1 and r * d >= 4096 else r * d
    return 8 * n * cells


def create_table(table, data, attrs, extra=None):
    """Create pressure and coordinate arrays before any frequency is marked complete."""
    r, d, n = map(len, (data["positions"], data["doa_grid"], data["freqs"]))
    chunks = None
    if n > 1 and r * d >= 4096:
        rows, width, _ = pressure_tile(r, d)
        chunks = (rows, width, 1)
    p = table.create_dataset("p", shape=(r, d, n), dtype="complex64", chunks=chunks)
    table.create_dataset("freq_done", data=np.zeros(n, dtype="u1"))
    for key, values in data.items():
        if key == "centroids" and values is data["positions"]:
            table["centroids"] = table["positions"]
        else:
            table.create_dataset(key, data=values, fletcher32=key == "bm_length_m")
    if "impedance" in data:
        table["impedance"].attrs["units"] = "Pa s/m"
    for key, value in (extra or {}).items():
        if key not in _RESERVED_ATTRS and key not in attrs:
            table.attrs[key] = table_attribute(key, value)
    table.attrs.update(layout="panel_major", n_panels=r, n_doa=d, n_freq=n)
    table.attrs.update(attrs)
    if ((attrs.get("precision") == "mixed" or attrs.get("matrix_precision") == "double")
            and attrs.get("solver") != "iterative"):
        table.attrs.update(refinement_limit=REFINEMENT_STEPS, refinement_tol=REFINEMENT_TOL)
        table.create_dataset("direct_method", data=np.zeros(n, dtype="S8"))
        table.create_dataset("refinement_steps", data=np.full(n, -1, dtype=np.int8))
        table.create_dataset("refinement_residual", data=np.full(n, np.nan))
    if attrs.get("solver") == "iterative":
        if attrs.get("lsqr_probe") or attrs.get("gmres_probe"):
            _probe_storage(table, n)
        if attrs.get("check_pressure"):
            table.attrs["row_tol"] = ROW_TOL
            table.create_dataset("solver_pressure_ratio", data=np.full(n, np.nan))
            table.create_dataset("solver_row_residual", data=np.full(n, np.nan))
        if "gmres_correction_tol" in attrs:
            _correction_storage(table, n)
        if attrs.get("reuse_adjoint"):
            table.create_dataset("solver_history_size", data=np.zeros(n, dtype="u1"))
            table.create_dataset("solver_reused_receivers", data=np.zeros(n, dtype="i8"))
        table.create_dataset("solver_iterations", data=np.full(n, -1, dtype=np.int32))
        table.create_dataset("solver_residual", data=np.full(n, np.nan))
        table.create_dataset("solver_products", data=np.zeros(n, dtype=np.int64))
        if attrs.get("precision") == "mixed":
            table.create_dataset("solver_single_products", data=np.zeros(n, dtype=np.int64))
        table.create_dataset("solver_converged", data=np.zeros(n, dtype="u1"))
        table.create_dataset("solver_krylov", data=np.zeros(n, dtype="S5"))
        table.create_dataset("solver_chief_residual", data=np.full(n, np.nan))
    return p


def mesh_fingerprint(verts, tris):
    """Identify the same triangles across solver choices and mesh orderings."""
    points, indices = np.unique(verts[tris.ravel()], axis=0, return_inverse=True)
    points[points == 0] = 0.  # Treat both signs of zero as the same coordinate.
    faces = np.sort(indices.reshape(-1, 3), axis=1)
    faces = faces[np.lexsort(faces.T)]
    digest = hashlib.sha256()
    for a, dtype in ((points, "<f8"), (faces, "<i8")):
        digest.update(str(a.shape).encode())
        digest.update(np.ascontiguousarray(a, dtype=dtype))
    return digest.hexdigest()


def setup_fingerprint(arrays, attrs):
    """Hash the discretized problem in solver precision and the original field order."""
    sha = hashlib.sha256()
    mode = attrs["receiver_mode"]
    if mode == "surface":
        sha.update(b"surface:static-touching-panels")
    for name, a, dt in arrays:
        a = np.ascontiguousarray(np.asarray(a, dtype=dt), dtype=np.dtype(dt).newbyteorder("<"))
        sha.update(f"{name}:{a.dtype.str}:{a.shape};".encode())
        sha.update(a.tobytes())
    integration = attrs["integration"]
    if integration == "near" and attrs["formulation"] == "burton-miller":
        sha.update(b"near:normal-derivative")
    if (attrs["incidence"] == "point" and attrs["precision"] == "single"
            and "coordinate_precision" not in attrs
            and not any(name == "operator_origin" for name, _, _ in arrays)):
        sha.update(b"point:double-precision-distances")
    values = (float(attrs["c_sound"]), bool(attrs["use_chief"]),
              int(attrs["dyn_quad"]) if integration != "centroid" else None, integration,
              attrs["formulation"], attrs["precision"], mode, attrs["incidence"],
              bool(attrs["adjoint"]))
    sha.update(repr(values).encode())
    if attrs.get("save_adjoint"):
        sha.update(b"save_adjoint:1")
    if attrs.get("reuse_adjoint"):
        sha.update(b"reuse_adjoint:1")
    if attrs.get("check_pressure"):
        sha.update(b"check_pressure:1")
    if attrs.get("coordinate_precision") == "double":
        sha.update(b"coordinate_precision:double")
    if attrs.get("matrix_precision") == "double":
        sha.update(b"matrix_precision:double")
    if attrs.get("normalized_directions"):
        sha.update(b"normalized_directions:1")

    def fingerprint(limit):
        digest = sha.copy()
        if attrs.get("solver") == "iterative":
            digest.update(repr(("iterative", attrs["solver_tol"], int(limit),
                                attrs["krylov"])).encode())
        if "normalized_admittance" in attrs:
            beta = attrs["normalized_admittance"]
            digest.update(b"normalized_admittance:" + np.asarray(beta, dtype="<c16").tobytes())
        return digest.hexdigest()

    return fingerprint


def _attribute(table, key):
    val = table.attrs.get(key)
    return val.decode() if isinstance(val, bytes) else val


def _previous_solver(table):
    return ("setup_sha256" in table.attrs
            and getattr(table.get("doa_grid"), "dtype", None) == np.float32)


def check_previous_solve(table, attrs, verts, tris, centroids, normals, areas):
    """Reject incompatible work before updating any completion flags."""
    if not _previous_solver(table):
        return
    if _attribute(table, "precision") == "single":
        if _attribute(table, "incidence") == "point":
            raise ValueError("cannot resume: this table used rounded point-source distances. "
                             "Start a new file to use the original coordinates.")
        if _attribute(table, "receiver_mode") == "representation":
            raise ValueError("cannot resume: this table used single precision for the "
                             "incident field at external receivers. Start a new file.")
    if (_attribute(table, "formulation") == "burton-miller"
            and _attribute(table, "integration") == "near"):
        raise ValueError("cannot resume: the Burton-Miller normal derivative near the "
                         "surface has changed. Start a new file.")
    if (_attribute(table, "use_chief") and "solver_iterations" not in table
            and "numpy" in (_attribute(table, "backend") or "") and attrs["use_chief"]):
        from ._inputs import panel_integration
        # Normal equations can lose accuracy across close panels even in double precision.
        rule, *_ = panel_integration(verts, tris, centroids, normals, areas, "auto", False)
        if rule == "near":
            raise ValueError("cannot resume: the previous CPU CHIEF solve may be inaccurate "
                             "across close panels. Recompute all frequencies in a new file.")


def previous_precision_notice(table, hz, positions, sources=None, *, points=None):
    """Identify precision risks visible in the coordinates of earlier tables."""
    if not _previous_solver(table) or not len(hz):
        return
    from scipy.spatial import cKDTree

    if _attribute(table, "precision") == "single" and len(positions):
        eps = np.finfo(np.float32).eps
        extent = np.linalg.norm(positions, axis=1)
        if sources is not None and len(sources):
            gap = cKDTree(sources).query(positions)[0]
            if np.any(gap * 1e-3 <= eps * extent):
                return ("A point source is close enough to a receiver for single precision "
                        "rounding to affect its distance. Recompute in a new file.")
        if sources is None and np.max(hz) > 0:
            speed = table.attrs.get("c_sound")
            if (np.ndim(speed) == 0 and np.asarray(speed).dtype.kind in "iuf" and speed > 0
                    and 2 * np.pi * np.max(hz) * eps * np.max(extent) > 1e-3 * speed):
                return ("The previous single precision solve used coordinates far from the "
                        "phase origin. Check the phase with a new double precision solve.")
    if not np.max(hz) or not table.attrs.get("save_adjoint"):
        return
    n = table.attrs.get("n_full_mesh", 0)
    if points is None:
        points = table.get("adjoint/points")
    if (not isinstance(n, (int, np.integer)) or n < 3 or getattr(points, "ndim", 0) != 2
            or points.shape[0] < n or points.shape[1] != 3 or points.dtype.kind != "f"):
        return
    # Without triangles, compare each gap with the next neighbour on either side.
    centers = points[:n]
    if not np.isfinite(centers).all():
        return
    distances, ids = cKDTree(centers).query(centers, k=3)
    close = 16 * distances[:, 1] < distances[:, 2]
    pair = ids[:, 1]
    if (pair < n).all() and np.any(close & close[pair] & (pair[pair] == np.arange(n))):
        return ("This earlier table contains unusually close panel centers. For thin walls "
                "or gaps, recompute in a new file before reusing the saved receiver rows.")


def rebuilt_matrices(table, arrays, attrs):
    """Track CPU retries that use geometry beyond the single precision setup."""
    keys = {"centroids", "normals", "areas", "chief_points"}
    exact = [(name, values, np.float64) for name, values, _ in arrays if name in keys]
    digest = setup_fingerprint(exact, attrs)(None)
    shape = table["freqs"].shape
    if "matrix_rebuilt" in table:
        flags = table["matrix_rebuilt"]
        if flags.attrs.get("geometry_sha256") != digest:
            raise ValueError("cannot resume: geometry for double precision QR differs")
    else:
        flags = table.create_dataset("matrix_rebuilt", shape, dtype=np.uint8, fillvalue=0)
        flags.attrs["geometry_sha256"] = digest
    return flags


def _resume_settings(table, data, attrs, fingerprint, extra):
    """Check the stored problem before reading pressures or modifying solver records."""
    shape = (len(data["positions"]), len(data["doa_grid"]), len(data["freqs"]))
    if "p" not in table or table["p"].shape != shape or table["p"].dtype != np.complex64:
        raise ValueError(f"cannot resume: expected a complex64 table of shape {shape}")
    for key, label in (("freqs", "frequencies"), ("doa_grid", "directions"),
                       ("positions", "receiver positions")):
        if key not in table or not np.array_equal(
                table[key][:], data[key].astype(table[key].dtype)):
            raise ValueError(f"cannot resume: {label} differ in dataset '{key}'")
    if "requested_positions" in table:
        if ("requested_positions" not in data or not np.array_equal(
                table["requested_positions"][:], data["requested_positions"])):
            raise ValueError("cannot resume: requested microphone positions differ")
    elif "requested_positions" in data:
        warnings.warn("This table has no requested microphone positions. "
                      "Only evaluation positions can be checked.", stacklevel=3)
    for key in ("formulation", "integration", "precision", "receiver_mode", "incidence",
                "n_full_mesh", "convention"):
        if _attribute(table, key) != attrs[key]:
            raise ValueError(f"cannot resume: {key} differs from the existing table")
    if attrs["integration"] != "centroid" and _attribute(table, "dyn_quad") != attrs["dyn_quad"]:
        raise ValueError("cannot resume: dyn_quad differs from the existing table")
    if _attribute(table, "rigid_plane_z") != attrs.get("rigid_plane_z"):
        raise ValueError("cannot resume: rigid_plane_z differs from the existing table")
    if _attribute(table, "save_adjoint") != attrs.get("save_adjoint"):
        raise ValueError("cannot resume: save_adjoint differs from the existing table")
    if _attribute(table, "reuse_adjoint") != attrs.get("reuse_adjoint"):
        raise ValueError("cannot resume: reuse_adjoint differs from the existing table")
    if _attribute(table, "normalized_directions") != attrs.get("normalized_directions"):
        raise ValueError("cannot resume: direction normalization differs from the existing table")
    if _attribute(table, "bm_coupling") != attrs.get("bm_coupling"):
        raise ValueError("cannot resume: Burton-Miller coupling differs from the existing table")
    for key in ("origin_shift", "scale_to_m"):
        if not np.array_equal(_attribute(table, key), (extra or {}).get(key)):
            raise ValueError(f"cannot resume: {key} differs from the stored coordinate frame")
    old = _attribute(table, "setup_sha256")
    if old is None:
        raise ValueError("cannot resume: the existing table has no setup fingerprint")
    limit = attrs.get("solver_maxiter")
    previous = table.attrs.get("solver_maxiter", limit)
    if limit is not None and previous is not None and limit < previous:
        raise ValueError(f"cannot resume: maxiter must be at least {previous}")
    if old != fingerprint(previous):
        mode = _attribute(table, "adjoint")
        if mode is not None and mode != attrs["adjoint"]:
            direction = "receiver" if mode else "direction"
            raise ValueError(f"cannot resume: the existing table uses solves per {direction}. "
                             "The memory budget can change the automatic choice. "
                             f"Restore the original budget or choose solves per {direction}.")
        hint = (" Check the surface microphone correction near triangle edges."
                if attrs["receiver_mode"] == "surface" else "")
        raise ValueError("cannot resume: the mesh, CHIEF points, receivers, frequencies, "
                         "directions or sources, speed of sound, materials or settings "
                         "(dyn_quad, solves per receiver or direction, direct or iterative "
                         f"solver and its tolerance) differ from the existing table.{hint} "
                         "To recompute, choose a new output file and omit resume.")
    for key in ("c_sound", "use_chief", "adjoint", "solver", "precision", "solver_tol",
                "coordinate_precision", "matrix_precision", "check_pressure", "chief_cutoff_hz",
                "normalized_admittance", "rho", "krylov"):
        if _attribute(table, key) != attrs.get(key):
            raise ValueError(f"cannot resume: stored {key} differs from the solver settings")
    for key in ("centroids", "source_positions", "chief_points", "chief_active", "chief_weight",
                "panel_indices_in_full_mesh", "operator_origin",
                "areas", "normals", "impedance", "material_ids", "bm_length_m"):
        if (key in table) != (key in data):
            raise ValueError(f"cannot resume: stored {key} differs from the solver inputs")
        if key not in data:
            continue
        if key == "centroids" and table[key].id == table["positions"].id:
            continue
        expected = data[key]
        if key == "centroids" or (key == "chief_points" and table[key].dtype == np.float32):
            expected = expected.astype(table[key].dtype)
        if not np.array_equal(table[key][:], expected):
            raise ValueError(f"cannot resume: stored {key} differs from the solver inputs")
    return previous


def _check_records(table, n, iterative):
    """Check the records that a resumed solve will update."""
    seconds = np.asarray(table.attrs.get("solve_seconds", 0.))
    if seconds.ndim or seconds.dtype.kind not in "iuf" or not np.isfinite(seconds) or seconds < 0:
        raise ValueError("cannot resume: invalid solve_seconds")
    for key in ("backend", "solver_kernels"):
        if key in table.attrs and not isinstance(_attribute(table, key), str):
            raise ValueError(f"cannot resume: invalid {key}")

    def check(key, kinds, size=1):
        record = table.get(key)
        if (getattr(record, "shape", None) != (n,) or record.dtype.kind not in kinds
                or record.dtype.itemsize < size):
            raise ValueError(f"cannot resume: missing or invalid {key}")

    check("freq_done", "biu")
    if "near_setup_seconds" in table:
        check("near_setup_seconds", "f", 8)
    if iterative:
        check("solver_iterations", "i")
        check("solver_converged", "biu")
        check("solver_krylov", "S", 5)
        if table.attrs.get("reuse_adjoint"):
            check("solver_history_size", "iu")
            check("solver_reused_receivers", "iu", 8)
        check("solver_products", "iu")
        check("solver_residual", "f")
        check("solver_chief_residual", "f")
        if "solver_single_products" in table:
            check("solver_single_products", "iu")
        if "solver_refined_columns" in table:
            check("solver_refined_columns", "iu", 4)
            check("solver_correction_residual", "f", 8)
        for name in ("pressure_ratio", "row_residual", "initial_pressure_ratio",
                     "initial_row_residual", "ilu_cutoff", *_PROBE_FIELDS):
            if "solver_" + name in table:
                check("solver_" + name, "f", 8)


def resume_table(table, data, attrs, fingerprint, buffer, verbose, extra=None):
    """Check recorded frequencies, then verify their values only when resuming."""
    previous = _resume_settings(table, data, attrs, fingerprint, extra)
    limit = attrs.get("solver_maxiter")
    _check_records(table, len(data["freqs"]), limit is not None)
    upgrade_square = attrs.get("lsqr_square") and not table.attrs.get("lsqr_square")
    upgrade_lsqr = attrs.get("lsqr_probe") and not table.attrs.get("lsqr_probe")
    upgrade_gmres = ((attrs.get("gmres_probe") and not table.attrs.get("gmres_probe"))
                     or (attrs.get("gmres_tight") and not table.attrs.get("gmres_tight")))
    upgrade_rows = attrs.get("check_pressure") and "row_tol" not in table.attrs
    done, failed, mismatch = frequency_status(table, data["freqs"])
    repeat = np.zeros_like(done)
    if attrs.get("solver_precision") == "double" and _solver_precision(table) != "double":
        repeat |= done
    if limit is not None and (upgrade_lsqr or upgrade_rows):
        missing = done & (table["solver_krylov"][:] == b"lsqr")
        if "chief_weight" in table and attrs.get("lsqr_probe"):
            missing &= table["chief_weight"][:] > 0
        repeat |= missing
    if upgrade_square:
        square = done & (table["solver_krylov"][:] == b"lsqr")
        if "chief_weight" in table:
            square &= table["chief_weight"][:] == 0
        repeat |= square
    if upgrade_gmres:
        repeat |= done & (table["solver_krylov"][:] == b"gmres")
    if "gmres_tol" in attrs:
        # A small residual alone can miss errors near pressure minima.
        old_single = (attrs["precision"] == "single" and "gmres_tol" not in table.attrs)
        repeat |= (done & (table["solver_krylov"][:] == b"gmres")
                   & (old_single | (table["solver_residual"][:] > attrs["gmres_tol"])))
    if "lsqr_tol" in attrs:
        repeat |= (done & (table["solver_krylov"][:] == b"lsqr")
                   & (table["solver_residual"][:] > attrs["lsqr_tol"]))
    check = "lsqr_row_tol" if attrs.get("adjoint") else "lsqr_normal_tol"
    if check in attrs and check not in table.attrs:
        rows = done & (table["solver_krylov"][:] == b"lsqr")
        if "chief_weight" in table and not attrs.get("lsqr_square"):
            rows &= table["chief_weight"][:] > 0
        if attrs["incidence"] == "plane":
            rows &= data["freqs"] != 0
        repeat |= rows
    if buffer is None:
        labels = frequency_labels(table, done, failed, mismatch)
        labels[repeat] = "recheck"
        return labels
    done[repeat] = False
    for i in np.flatnonzero(done):
        if attrs.get("save_adjoint") and data["freqs"][i] != 0:
            if not np.isfinite(table["adjoint/rows"][i]).all():
                done[i] = False
                continue
        table["p"].read_direct(buffer, source_sel=np.s_[:, :, i])
        if (not np.isfinite(buffer).all()
                or (data["freqs"][i] == 0 and attrs["incidence"] == "plane"
                    and not np.all(buffer == plane_wave_dc(attrs)))):
            done[i] = False
    if repeat.any():
        table["solver_iterations"][repeat] = -1
        table["solver_converged"][repeat] = 0
        table["solver_products"][repeat] = 0
        table["solver_krylov"][repeat] = b""
        table["solver_residual"][repeat] = np.nan
        table["solver_chief_residual"][repeat] = np.nan
        if "solver_single_products" in table:
            table["solver_single_products"][repeat] = 0
    if upgrade_lsqr or upgrade_gmres:
        _probe_storage(table, len(done))
        if upgrade_lsqr:
            table.attrs["lsqr_probe"] = True
    if "solver_precision" in attrs:
        table.attrs["solver_precision"] = attrs["solver_precision"]
    if "lsqr_square" in attrs:
        table.attrs["lsqr_square"] = attrs["lsqr_square"]
    if "lsqr_tol" in attrs:
        table.attrs["lsqr_tol"] = attrs["lsqr_tol"]
    if check in attrs:
        table.attrs[check] = attrs[check]
    if "gmres_tol" in attrs:
        table.attrs["gmres_tol"] = attrs["gmres_tol"]
        if "gmres_correction_tol" in attrs:
            _correction_storage(table, len(done))
            table.attrs["gmres_correction_tol"] = attrs["gmres_correction_tol"]
            if repeat.any():
                table["solver_refined_columns"][repeat] = 0
                table["solver_correction_residual"][repeat] = np.nan
    if "gmres_probe" in attrs:
        table.attrs["gmres_probe"] = attrs["gmres_probe"]
        if attrs.get("gmres_tight"):
            table.attrs["gmres_tight"] = True
    if attrs.get("check_pressure"):
        if "solver_row_residual" not in table:
            table.create_dataset("solver_row_residual", data=np.full(len(done), np.nan))
        table.attrs["row_tol"] = ROW_TOL
    if limit is not None and limit > previous:
        table.attrs.update(solver_maxiter=limit, setup_sha256=attrs["setup_sha256"])
    if verbose and any(isinstance(v, (str, bytes)) and table_attribute(k, v) != v
                       for k, v in table.attrs.items()):
        print("  [WARN] existing table contains directory names. Before sharing, "
              "make a copy with python -m stl2bem.clean_paths INPUT OUTPUT")
    for key in ("backend", "solver_kernels"):
        if key in attrs:
            previous_names = _attribute(table, key) or ""
            if attrs[key] not in previous_names.split("+"):
                table.attrs[key] = "+".join(filter(None, [previous_names, attrs[key]]))
    table["freq_done"][:] = done
    table.flush()
    return done


def write_frequency(table, index, pressure, stats=None):
    """Store one frequency, including convergence and pressure checks when applicable."""
    complete = np.isfinite(pressure).all()
    if stats is None and not complete:
        raise FloatingPointError(f"non-finite pressure at {axis_value(table['freqs'][index])} Hz")
    table["p"][:, :, index] = pressure
    if stats is not None:
        for key in ("iterations", "residual", "products", "converged", "krylov", "chief_residual"):
            table[f"solver_{key}"][index] = stats[key].encode() if key == "krylov" else stats[key]
        if table.attrs.get("reuse_adjoint"):
            table["solver_history_size"][index] = stats.get("history_size", 0)
            table["solver_reused_receivers"][index] = stats.get("reused_receivers", 0)
        if "solver_single_products" in table:
            table["solver_single_products"][index] = stats.get("single_products", 0)
        if "solver_refined_columns" in table:
            table["solver_refined_columns"][index] = stats.get("refined_columns", 0)
            table["solver_correction_residual"][index] = stats.get("correction_residual", np.nan)
        if "ilu_cutoff" in stats or "solver_ilu_cutoff" in table:
            cutoff = table.require_dataset("solver_ilu_cutoff", table["freqs"].shape, dtype="f8",
                                           fillvalue=np.nan)
            cutoff[index] = stats.get("ilu_cutoff", np.nan)
        if table.attrs.get("lsqr_probe") or table.attrs.get("gmres_probe"):
            for name in _PROBE_FIELDS:
                table["solver_" + name][index] = stats.get(name, np.nan)
        complete = (complete and stats["converged"]
                    and 0 <= stats["residual"] <= table.attrs["solver_tol"])
    if "solver_pressure_ratio" in table:
        ratio = stats["pressure_ratio"] if stats is not None else 0.
        table["solver_pressure_ratio"][index] = ratio
        if stats is not None and stats["krylov"] == "lsqr":
            row_error = stats["row_residual"]
            table["solver_row_residual"][index] = row_error
            complete = complete and 0 <= row_error <= ROW_TOL
        else:
            table["solver_row_residual"][index] = np.nan
        for name in ("initial_pressure_ratio", "initial_row_residual"):
            key = "solver_" + name
            if key in table or stats is not None and name in stats:
                initial = table.require_dataset(key, table["freqs"].shape, dtype="f8",
                                                fillvalue=np.nan)
                initial[index] = stats.get(name, np.nan) if stats is not None else np.nan
        complete = complete and 0 <= ratio <= 1
    table["freq_done"][index] = int(complete)
    table.flush()


def _slices(indices):
    """Pair positive-stride HDF5 slices with consecutive output slices."""
    steps = np.diff(indices)
    if not len(steps) or (steps[0] > 0 and np.all(steps == steps[0])):
        step = int(steps[0]) if len(steps) else 1
        return [(slice(indices[0], indices[-1] + 1, step), slice(None))]
    runs = []
    start = 0
    while start < len(indices):
        stop = start + 1
        step = max(1, steps[start]) if start < len(steps) else 1
        while stop < len(indices) and steps[stop - 1] == step:
            stop += 1
        runs.append((slice(indices[start], indices[stop - 1] + 1, step), slice(start, stop)))
        start = stop
    return runs


def read_pressure(dataset, receivers, directions, frequencies):
    """Read only the requested (receiver, direction, frequency) blocks."""
    axes = receivers, directions, frequencies
    shape = tuple(map(len, axes))
    if not all(shape):
        return np.empty(shape, dtype=dataset.dtype)
    rows, cols, bands = map(_slices, axes)
    if len(rows) == len(cols) == len(bands) == 1:
        return dataset[rows[0][0], cols[0][0], bands[0][0]]
    p = np.empty(shape, dtype=dataset.dtype)
    for r, i in rows:
        for d, j in cols:
            for f, k in bands:
                p[i, j, k] = dataset[r, d, f]
    return p
