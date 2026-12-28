"""Frequency selection during surface refinement."""
import numpy as np
import pytest

import stl2bem as bem
from stl2bem import refinement
from stl2bem.shapes import box, icosphere


@pytest.fixture
def device(tmp_path):
    v, t = box(72, 44, 20, 1, center=(0, 0, 10))
    model = bem.write_stl(tmp_path / "lid.stl", v[t])
    return dict(model=model, mics=[[-23, -11, 20], [23, -11, 20]], units="mm",
                freqs=[0, 2000], azimuths=[0, 90, 180], edge_lengths=[95, 52, 34, 24],
                limits=(1, .1, 1), backend="numpy")


def test_only_unresolved_frequencies_continue(device, monkeypatch):
    solve = refinement._solve_mesh
    calls = []

    def record(*args, **kw):
        table = solve(*args, **kw)
        calls.append(table.freqs.tolist())
        return table

    monkeypatch.setattr(refinement, "_solve_mesh", record)
    zero, high = bem.refine_frequencies(**device)
    assert calls == [[0, 2000]] * 3 + [[2000]]
    assert zero.status == "stable"
    assert zero.table.freqs.tolist() == [0]
    assert np.all(zero.table.p == 1)
    assert zero.table.attrs["n_full_mesh"] == zero.triangles[-1]
    assert high.status == "needs_refinement" and high.table is None
    assert high.edges == tuple(device["edge_lengths"])
    assert {row["microphone"] for row in high.checks} == {1, 2}
    assert any(row["status"] != "within" for row in high.checks)


def test_independent_history_per_mesh(device, monkeypatch):
    from stl2bem.iterative import IterativeSystem

    def record(self, t, **options):
        history = options.get("history")
        if history is not None:
            sizes.setdefault(self.N, []).append(len(history.rows))
        return original(self, t, **options)

    original = IterativeSystem.adjoint
    sizes = {}
    monkeypatch.setattr(IterativeSystem, "adjoint", record)
    device.update(freqs=[700., 710., 720.], solver="iterative", chief_band=True)
    cold = bem.refine_frequencies(**device)
    assert not sizes
    repeated = bem.refine_frequencies(**device, reuse_adjoint=True)
    assert len(sizes) >= 3
    assert all(sequence[0] == 0 for sequence in sizes.values())
    assert any(max(sequence) > 0 for sequence in sizes.values())
    for a, b in zip(cold, repeated):
        assert a.status == b.status and a.triangles == b.triangles
        if a.table is not None:
            np.testing.assert_allclose(a.table.p, b.table.p, atol=1.e-5, rtol=1.e-3)


def test_unused_levels_and_triangle_limit(device):
    zero, high = bem.refine_frequencies(**device, max_triangles=100)
    assert zero.status == "stable"
    assert high.status == "triangle_limit" and high.table is None
    assert high.checks and max(high.triangles) <= 100
    early = bem.refine_frequencies(**device, max_triangles=10)
    assert all(r.status == "triangle_limit" and not r.edges for r in early)


def test_repeated_mesh_is_not_evidence(device):
    device["edge_lengths"] = [200., 180., 120.]
    for r in bem.refine_frequencies(**device):
        assert r.edges == (200.,)
        assert r.status == "too_few_meshes" and r.table is None


def test_local_coordinates_and_direct_pressure(device):
    device.update(refine_at=[23, -11, 20], radius=10, edge_lengths=[60, 20, 10, 6],
                  freqs=[300], elevations=[-20, 20], limits=(10, 2, 15))
    r, = bem.refine_frequencies(**device)
    assert r.status == "stable"
    assert len(r.checks) == 4
    base = bem.build_mesh(device["model"], units="mm", recenter="bbox", verbose=False)
    from stl2bem.prep import refine_mesh

    local = refine_mesh(base, max_edge=.06, centers=[[.023, -.011, .01]], radius=.01,
                        local_edge=r.edges[-1] * .001)
    assert r.triangles[-1] == len(local.tris)
    assert r.table.attrs["n_full_mesh"] == len(local.tris)


def test_planar_subdivision_does_not_restore_a_sphere(tmp_path):
    vertices, triangles = icosphere(100, 0)
    model = bem.write_stl(tmp_path / "sphere.stl", vertices[triangles])
    mic = np.array([[.11, 0., 0.], [0., 0., .155]])
    az = np.arange(0, 360, 90)
    doa = bem.direction_grid(az, [0])
    p = bem.rigid_sphere(2 * np.pi * 50 / 343, .1, mic, doa)
    ref = bem.Table(p[:, :, None], doa, np.array([50.]), mic)
    options = dict(units="mm", receivers="field", freqs=50, azimuths=az,
                   edge_lengths=[110, 70, 45], limits=(1, .1, 1), backend="numpy")
    result, = bem.refine_frequencies(model, mic * 1000, reference=ref, **options)
    assert result.status == "reference_mismatch"
    assert result.table is None
    assert any("reference.relative_pct" in row["status"] for row in result.checks)


@pytest.mark.parametrize("option, value, message", [
    ("edge_lengths", [20, 10], "edge lengths"),
    ("edge_lengths", [20, 10, 10], "edge lengths"),
    ("edge_lengths", [20, np.nan, 1], "edge lengths"),
    ("edge_lengths", [0, -1, -2], "edge lengths"),
    ("limits", [1, -1, 1], "limits"),
    ("limits", [1, np.nan, 1], "limits"),
    ("freqs", [300, 200], "increasing"),
    ("radius", 5., "refine_at"),
    ("max_shift", -1., "max_shift"),
    ("max_triangles", False, "positive integer"),
    ("recenter", "centroid", "fixed origin"),
])
def test_invalid_settings(device, option, value, message):
    device[option] = value
    with pytest.raises(ValueError, match=message):
        bem.refine_frequencies(**device)


def test_external_reference_requires_matching_samples(device):
    direct = {k: v for k, v in device.items() if k not in ("edge_lengths", "limits")}
    reference = bem.simulate(**direct)
    with pytest.raises(ValueError, match="exactly once"):
        bem.refine_frequencies(**device, reference=reference.select(freqs=0))
    reference.positions[0, 1] += .01
    with pytest.raises(ValueError, match="microphone 1 positions"):
        bem.refine_frequencies(**device, reference=reference)


def test_drift_and_nulls():
    def run(a, b, c):
        tables = [bem.Table(np.array([[[p]]]), np.array([[1., 0., 0.]]), np.array([500.]),
                            np.zeros((1, 3))) for p in (a, b, c)]
        return next(refinement._checks(tables, (1., .1, 1.), 0., None))

    assert "margin.relative_pct" in run(.992, .996, 1.)["status"]
    assert run(1., 1., 1.)["status"] == "within"
    assert run(1., 0., 1.)["status"] == "undefined"


def test_selected_frequency_count(device):
    zero, _ = bem.refine_frequencies(**device)
    assert zero.table.attrs["n_freq"] == len(zero.table.freqs) == 1


def test_distant_microphones_keep_distinct_positions(device):
    device.update(recenter="none", receivers="field", freqs=0, azimuths=0)
    calls = []
    for x in (100000., 100000.002):
        device["mics"] = [[x, 0., 0.]]
        r, = bem.refine_frequencies(**device)
        calls.append(r.table)
    with pytest.raises(ValueError, match="microphone 1 positions differ"):
        list(bem.compare_tables(*calls))
