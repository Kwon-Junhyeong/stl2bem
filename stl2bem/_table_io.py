"""HDF5 pressure tables, solver status and restart compatibility."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .backend import REFINEMENT_STEPS, REFINEMENT_TOL
from ._inputs import coordinates, directions, frequencies, source_positions
from ._metadata import file_label, table_attribute

CONVENTION = ("engineering e^{+jwt}; p_inc = exp(+jk d.r), d = unit vector towards the source; "
              "G = exp(-jkr)/(4 pi r); normals out of the body. Positive-frequency STFT bins "
              "(e^{-jwt} kernel) have the same phase as this table. Point sources: "
              "p_inc = (r0/r) exp(-jk(r - r0)), relative to the free field at the origin.")

_RESERVED_ATTRS = {"c_sound", "use_chief", "layout", "n_panels", "n_full_mesh", "n_doa", "n_freq",
                   "receiver_mode", "integration", "dyn_quad", "precision", "backend", "convention",
                   "incidence", "formulation", "adjoint", "setup_sha256", "solve_seconds", "solver",
                   "solver_method", "solver_tol", "solver_maxiter", "preconditioner",
                   "nearfield_radius_m", "nearfield_nnz", "krylov", "thin_fraction",
                   "solver_kernels", "chief_cutoff_hz", "refinement_limit", "refinement_tol",
                   "check_pressure", "forward_tol", "adjoint_tol", "interior_bound_hz",
                   "normalized_admittance", "rho", "impedance", "material_ids", "save_adjoint"}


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
    plane = "source_positions" not in table and table.attrs.get("incidence") in (
        "plane", b"plane", None)
    return ~solved & ~((freqs == 0) & plane)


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
    if (table.attrs.get("precision") in ("mixed", b"mixed")
            and table.attrs.get("solver") not in ("iterative", b"iterative")):
        for key, kind in (("direct_method", "S"), ("refinement_steps", "i"),
                          ("refinement_residual", "f")):
            if (key not in table or table[key].shape != freqs.shape
                    or table[key].dtype.kind != kind):
                raise ValueError(f"missing or invalid {key} in mixed precision table")
        for name, expected in (("refinement_limit", REFINEMENT_STEPS),
                               ("refinement_tol", REFINEMENT_TOL)):
            value = table.attrs.get(name, expected)
            if np.ndim(value) or value != expected:
                raise ValueError(f"unexpected {name} in mixed precision table")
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
            valid = np.where(active, valid | qr, lu)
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
    if "solver_iterations" in table and "solver_converged" in table:
        pending = ~done & (table["solver_iterations"][:] == -1)
        failed &= ~pending
        mismatch &= ~pending
    return done & ~failed & ~mismatch, failed, mismatch


def pressure_axes(f):
    """Read the coordinate axes and completion flags without reading any pressures."""
    hz = frequencies(f["freqs"][:])
    grid = directions(f["doa_grid"][:])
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
    return hz, grid, pos, sources, done


def table_axes(freqs, directions, positions, sources):
    """Coordinates in the on-disk precision, including the legacy name for positions."""
    pos = np.asarray(positions, np.float64)
    data = dict(freqs=freqs, doa_grid=directions.astype(np.float32), positions=pos, centroids=pos)
    if sources is not None:
        data["source_positions"] = sources
    return data


def create_table(table, data, attrs, extra=None):
    """Create pressure and coordinate arrays before any frequency is marked complete."""
    r, d, n = map(len, (data["positions"], data["doa_grid"], data["freqs"]))
    chunks = None
    if n > 1 and r * d >= 4096:
        # One frequency per chunk, at most 512 KiB of complex64.
        groups = (d + 65535) // 65536
        width = (d + groups - 1) // groups
        rows = 65536 // width
        blocks = (r + rows - 1) // rows
        chunks = ((r + blocks - 1) // blocks, width, 1)
    p = table.create_dataset("p", shape=(r, d, n), dtype="complex64", chunks=chunks)
    table.create_dataset("freq_done", data=np.zeros(n, dtype="u1"))
    for key, values in data.items():
        table.create_dataset(key, data=values)
    if "impedance" in data:
        table["impedance"].attrs["units"] = "Pa s/m"
    for key, value in (extra or {}).items():
        if key not in _RESERVED_ATTRS and key not in attrs:
            table.attrs[key] = table_attribute(key, value)
    table.attrs.update(layout="panel_major", n_panels=r, n_doa=d, n_freq=n)
    table.attrs.update(attrs)
    if attrs.get("precision") == "mixed" and attrs.get("solver") != "iterative":
        table.attrs.update(refinement_limit=REFINEMENT_STEPS, refinement_tol=REFINEMENT_TOL)
        table.create_dataset("direct_method", data=np.zeros(n, dtype="S8"))
        table.create_dataset("refinement_steps", data=np.full(n, -1, dtype=np.int8))
        table.create_dataset("refinement_residual", data=np.full(n, np.nan))
    if attrs.get("solver") == "iterative":
        if attrs.get("check_pressure"):
            table.create_dataset("solver_pressure_ratio", data=np.full(n, np.nan))
        table.create_dataset("solver_iterations", data=np.full(n, -1, dtype=np.int32))
        table.create_dataset("solver_residual", data=np.full(n, np.nan))
        table.create_dataset("solver_products", data=np.zeros(n, dtype=np.int64))
        if attrs.get("precision") == "mixed":
            table.create_dataset("solver_single_products", data=np.zeros(n, dtype=np.int64))
        table.create_dataset("solver_converged", data=np.zeros(n, dtype="u1"))
        table.create_dataset("solver_krylov", data=np.zeros(n, dtype="S5"))
        table.create_dataset("solver_chief_residual", data=np.full(n, np.nan))
    return p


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
    values = (float(attrs["c_sound"]), bool(attrs["use_chief"]),
              int(attrs["dyn_quad"]) if integration != "centroid" else None, integration,
              attrs["formulation"], attrs["precision"], mode, attrs["incidence"],
              bool(attrs["adjoint"]))
    sha.update(repr(values).encode())
    if attrs.get("save_adjoint"):
        sha.update(b"save_adjoint:1")
    if attrs.get("check_pressure"):
        sha.update(b"check_pressure:1")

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


def resume_table(table, data, attrs, fingerprint, buffer, verbose):
    """Validate the stored problem and return a mask of reusable pressure slices."""
    shape = buffer.shape + (len(data["freqs"]),)
    if "p" not in table or table["p"].shape != shape or table["p"].dtype != np.complex64:
        raise ValueError(f"cannot resume: expected a complex64 table of shape {shape}")
    for key, label in (("freqs", "frequencies"), ("doa_grid", "directions"),
                       ("positions", "receiver positions")):
        if key not in table or not np.array_equal(
                table[key][:], data[key].astype(table[key].dtype)):
            raise ValueError(f"cannot resume: {label} differ in dataset '{key}'")
    for key in ("formulation", "integration", "precision", "receiver_mode", "incidence",
                "n_full_mesh"):
        if _attribute(table, key) != attrs[key]:
            raise ValueError(f"cannot resume: {key} differs from the existing table")
    if attrs["integration"] != "centroid" and _attribute(table, "dyn_quad") != attrs["dyn_quad"]:
        raise ValueError("cannot resume: dyn_quad differs from the existing table")
    if _attribute(table, "save_adjoint") != attrs.get("save_adjoint"):
        raise ValueError("cannot resume: save_adjoint differs from the existing table")
    old = _attribute(table, "setup_sha256")
    if old is None:
        raise ValueError("cannot resume: the existing table has no setup fingerprint")
    limit = attrs.get("solver_maxiter")
    previous = table.attrs.get("solver_maxiter", limit)
    if limit is not None and previous is not None and limit < previous:
        raise ValueError(f"cannot resume: maxiter must be at least {previous}")
    if old != fingerprint(previous):
        raise ValueError("cannot resume: the mesh, CHIEF points, receivers, frequencies, "
                         "directions or sources, speed of sound, materials or settings "
                         "(dyn_quad, solves per receiver or direction, direct or iterative "
                         "solver and its tolerance) differ from the existing table")
    for key in ("c_sound", "use_chief", "adjoint", "solver", "precision", "solver_tol",
                "check_pressure", "chief_cutoff_hz", "normalized_admittance", "rho"):
        if _attribute(table, key) != attrs.get(key):
            raise ValueError(f"cannot resume: stored {key} differs from the solver settings")
    for key in ("centroids", "source_positions", "chief_points", "chief_active", "chief_weight",
                "panel_indices_in_full_mesh",
                "areas", "normals", "impedance", "material_ids"):
        if (key in table) != (key in data) or key in data and not np.array_equal(
                table[key][:], data[key].astype(table[key].dtype) if key == "centroids"
                else data[key]):
            raise ValueError(f"cannot resume: stored {key} differs from the solver inputs")
    done, _, _ = frequency_status(table, data["freqs"])
    if limit is not None:
        for key in ("solver_products", "solver_krylov", "solver_chief_residual"):
            if key not in table or table[key].shape != done.shape:
                raise ValueError(f"cannot resume: missing or invalid {key}")
    for i in np.flatnonzero(done):
        if attrs.get("save_adjoint") and data["freqs"][i] != 0:
            if not np.isfinite(table["adjoint/rows"][i]).all():
                done[i] = False
                continue
        table["p"].read_direct(buffer, source_sel=np.s_[:, :, i])
        if (not np.isfinite(buffer).all()
                or (data["freqs"][i] == 0 and attrs["incidence"] == "plane"
                    and not np.all(buffer == 1))):
            done[i] = False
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
        raise FloatingPointError(f"non-finite pressure at {table['freqs'][index]:g} Hz")
    table["p"][:, :, index] = pressure
    if stats is not None:
        for key in ("iterations", "residual", "products", "converged", "krylov", "chief_residual"):
            table[f"solver_{key}"][index] = stats[key].encode() if key == "krylov" else stats[key]
        if "solver_single_products" in table:
            table["solver_single_products"][index] = stats.get("single_products", 0)
        complete = (complete and stats["converged"]
                    and 0 <= stats["residual"] <= table.attrs["solver_tol"])
    if "solver_pressure_ratio" in table:
        ratio = stats["pressure_ratio"] if stats is not None else 0.
        table["solver_pressure_ratio"][index] = ratio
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
