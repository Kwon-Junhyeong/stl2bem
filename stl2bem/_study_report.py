"""Pack numeric results into a self-contained design study."""

import base64
import csv
from importlib.resources import files
import json

import numpy as np


def check_size(models, samples):
    faces = sum(len(m.tris) for pair in models for m in pair)
    if samples > 500_000 or faces > 120_000:
        raise ValueError("HTML reports support up to 500000 samples and 120000 total panels. "
                         "Set report=False to write just tables and CSV.")


def _pack(a, dtype):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype)).decode("ascii")


def _geometry(mesh):
    xyz, indices = np.unique(mesh.verts[mesh.tris.ravel()], axis=0, return_inverse=True)
    t = indices.reshape(-1, 3)
    longest = max(np.linalg.norm(xyz[t[:, j]] - xyz[t[:, j-1]], axis=1).max()
                  for j in range(3))
    return dict(vertices=_pack(xyz, "<f8"), faces=_pack(t, "<u4"), edge=longest)


def _pair(pair):
    a, b = pair
    xyz = np.concatenate([m.verts[m.tris.ravel()] for m in pair])
    _, ix = np.unique(xyz, axis=0, return_inverse=True)
    triangles = np.sort(ix.reshape(-1, 3), axis=1)
    _, membership, count = np.unique(triangles, axis=0, return_inverse=True, return_counts=True)
    different = (count[membership.ravel()] == 1)
    return [dict(_geometry(a), changed=_pack(different[:len(a.tris)], "u1")),
            dict(_geometry(b), changed=_pack(different[len(a.tris):], "u1"))]


def _signal_mask(pair, floor):
    # Use the comparison precision. A browser's hypot can round to the other side
    # of the floor. Bits 0 and 1 describe the two traces independently.
    a, b = (np.abs(t.p.astype(np.complex128)) > floor for t in pair)
    return _pack((a.astype("u1") + 2 * b).transpose(2, 0, 1), "u1")


def write_report(root, models, tables, selection, threshold, floor):
    """Embed only numeric data and a fixed vocabulary. No filenames or user HTML."""
    base = tables[0][0]
    labels = ("sampled_within", "sampled_increase", "sampled_decrease", "recheck", "weak")
    codes = {key: i for i, key in enumerate(labels)}
    samples = base.p.size
    states = np.empty((samples, 2), dtype="u1")
    levels = np.empty((samples, 4), dtype="<f8")
    with (root / "changes.csv").open(encoding="utf8", newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            states[i] = codes[row["initial_status"]], codes[row["status"]]
            levels[i] = [float(row[key]) for key in ("change_db", "phase_deg", "min_db", "max_db")]
    # Each array is indexed by frequency, receiver, then direction. The last
    # pair contains only selected frequencies. Complex values alternate real and imaginary.
    data = dict(hz=base.freqs.tolist(), directions=base.doa.tolist(),
                receivers=base.positions.tolist(), selected=selection.tolist(),
                c=float(base.attrs["c_sound"]), threshold=threshold, floor=floor,
                meshes=[_pair(pair) for pair in models],
                usable=[_signal_mask(pair, floor) for pair in tables],
                pressures=[[_pack(t.p.transpose(2, 0, 1), "<c8") for t in pair]
                           for pair in tables],
                labels=labels, states=_pack(states, "u1"), levels=_pack(levels, "<f8"))
    template = files("stl2bem").joinpath("_study.html").read_text(encoding="utf8")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":"))
    (root / "index.html").write_text(template.replace("__STUDY_DATA__", payload),
                                     encoding="utf8")
