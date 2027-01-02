"""Keep completed pairs of direct solves together across limit checks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from ._field import warn_resolution
from ._inputs import unit_directions
from ._table_io import CONVENTION, mesh_fingerprint
from .changes import _identifier, _matched
from .study import _body, _interior_points, _separate


def _points(data):
    chief = data.attrs.get("use_chief")
    if (not isinstance(chief, (bool, np.bool_)) or chief != ("chief_points" in data)):
        raise ValueError("use_chief and stored interior points disagree")
    if not chief:
        return np.empty((0, 3))
    points = data["chief_points"][:]
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or points.dtype.kind != "f" or not np.isfinite(points).all()):
        raise ValueError("invalid interior points in pressure table")
    return points


def _validate(tables):
    required = dict(receiver_mode="representation", integration="near", dyn_quad=1,
                    precision="double", incidence="plane", formulation="chief",
                    adjoint=True, convention=CONVENTION)
    unsupported = ("rigid_plane_z", "normalized_admittance", "rho", "chief_cutoff_hz")
    first = tables[0]
    if first.freqs[0] <= 0 or not np.all(np.diff(first.freqs) > 0):
        raise ValueError("refinement needs increasing positive frequencies")
    for table in tables:
        attrs = table.attrs
        data = table.p.file
        chief = attrs.get("use_chief")
        if (any(attrs.get(k) != v for k, v in required.items())
                or any(k in attrs for k in unsupported)
                or any(k in data for k in ("impedance", "chief_weight", "solver_iterations"))
                or attrs.get("solver", "direct") != "direct"
                or "c_sound" not in attrs or not isinstance(chief, (bool, np.bool_))):
            raise ValueError("use rigid, double precision plane-wave tables from check_design")
        _points(data)
        if (np.any(attrs.get("origin_shift", 0))
                or not np.array_equal(table.positions, first.positions)
                or not np.array_equal(table._wave_directions, unit_directions(first.doa))
                or attrs["c_sound"] != first.attrs["c_sound"]
                or (table.requested_positions is not None
                    and not np.array_equal(table.positions, table.requested_positions))):
            raise ValueError("use a common unshifted frame, fixed receivers and identical sources")
        panels = attrs.get("n_full_mesh")
        if (not isinstance(panels, (int, np.integer)) or panels < 1
                or not _identifier(table, "setup_sha256") or not _identifier(table, "mesh_sha256")):
            raise ValueError("refinement requires the mesh, setup and panel count of each table")


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _paths(folder):
    return (folder / "before.h5", folder / "after.h5")


def _saved_points(folder, pair, receivers):
    # The input record binds these coordinates to both meshes and the full
    # frequency grid. open() also verifies every batch before any new solve.
    points = []
    for path, mesh in zip(_paths(folder), pair):
        warn_resolution(receivers, mesh.verts, mesh.tris, receiver=True)
        try:
            with h5py.File(path, "r") as data:
                points.append(_points(data))
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ValueError("cannot read interior points from saved pair") from exc
    return points


class Refinement:
    """Save a batch only when both tables are complete. Never cache decisions."""

    def __init__(self, directory, tables, meshes, budget, *, resume=False):
        _validate(tables)
        self.directory = Path(directory)
        self.base = tables[0]
        self.c = float(self.base.attrs["c_sound"])
        self.budget = budget
        self.tables = tables
        meshes = tuple(meshes)
        if len(meshes) != 2:
            raise ValueError("give a before and an after mesh")
        self.pair = tuple(_body(m, self.base.positions, len(tables) // 2 + 1, i)
                          for i, m in enumerate(meshes))
        self.digest = hashlib.sha256()
        seen = {_identifier(t, "mesh_sha256") for t in tables}
        if len(seen) != len(tables):
            raise ValueError("use distinct meshes throughout the study")
        for i, body in enumerate(self.pair):
            key = mesh_fingerprint(body.verts, body.tris)
            if key in seen:
                raise ValueError("each new shape requires a distinct mesh")
            seen.add(key)
            if len(body.tris) <= max(t.attrs["n_full_mesh"] for t in tables[i::2]):
                raise ValueError("increase the panel count for each design")
            self.update(body.verts, body.tris)
        self.batches = []
        if resume and self._next().is_dir():
            self.interior = _saved_points(self._next(), self.pair, self.base.positions)
        else:
            self.interior = _interior_points(self.pair, self.base.positions, self.c,
                                             self.base.freqs[-1])
        self.update(self.base.positions, self.base.doa, self.base.freqs, *self.interior)
        self.digest.update(str(self.c).encode())
        for t in tables:
            self.digest.update(_identifier(t, "setup_sha256").encode())
            self.digest.update(_identifier(t, "mesh_sha256").encode())
            if t.attrs["use_chief"]:
                self.update(t.p.file["chief_points"][:])

    def update(self, *arrays):
        for a in arrays:
            a = np.ascontiguousarray(a)
            self.digest.update(f"{a.dtype.str} {a.shape}".encode())
            self.digest.update(a)

    def open(self, survey, resume):
        dest = self.directory
        self.key = self.digest.hexdigest()
        marker = dest / "inputs.txt"
        if not resume:
            dest.mkdir()
            marker.write_text(self.key, encoding="ascii")
            return
        if not marker.is_file() or marker.read_text(encoding="ascii") != self.key:
            raise ValueError("cannot resume with different inputs, a missing input record "
                             "or a damaged saved pair")
        folders = sorted(dest.glob("batch-*"))
        for folder in folders:
            if folder != self._next():
                raise ValueError("missing or unexpected batch in the refinement directory")
            self._read(folder, survey)

    def _next(self):
        return self.directory / f"batch-{len(self.batches) + 1:08d}"

    def _record(self, folder):
        return dict(inputs=self.key, tables=[_digest(p) for p in _paths(folder)])

    def _read(self, folder, survey):
        record = json.loads((folder / "pair.json").read_text(encoding="ascii"))
        if record != self._record(folder):
            raise ValueError("a saved pair has changed or belongs to different inputs")
        paths = _paths(folder)
        with _matched(paths, None, 0.) as (tables, _, samples):
            for table, points in zip(tables, self.interior):
                if not np.array_equal(_points(table.p.file), points):
                    raise ValueError("interior points in saved pair differ from the study")
            for hz, pair in samples:
                k = np.searchsorted(self.base.freqs, hz)
                if (k >= len(self.base.freqs) or self.base.freqs[k] != hz or survey.checked[k]):
                    raise ValueError("unexpected frequency in saved pair")
                prior = [np.asarray(t.p[:, :, k], dtype=np.complex128) for t in self.tables]
                survey.record(k, prior + pair)
        self.batches.append([str(p) for p in paths])

    def solve(self, indices, survey, batch_size):
        step = batch_size or len(indices)
        for start in range(0, len(indices), step):
            self._batch(indices[start:start + step], survey)

    def _batch(self, indices, survey):
        base = self.base
        folder = self._next()
        with TemporaryDirectory(dir=self.directory) as tmp:
            work = Path(tmp) / "pair"
            work.mkdir()
            _separate(self.pair, base.freqs[indices], base.doa, _paths(work), base.positions,
                      self.c, self.budget, base.freqs[-1], interior=self.interior)
            record = self._record(work)
            (work / "pair.json").write_text(json.dumps(record), encoding="ascii")
            work.rename(folder)
        self._read(folder, survey)
