"""Shared surface solves on small, closed, rigid bodies."""

import h5py
import numpy as np
import pytest

import stl2bem as bem
from stl2bem import variants
from stl2bem._reuse import SharedLU, UnsafeUpdate
from stl2bem.shapes import box, icosphere


def _assembly(gap=None, reverse=False):
    x, i = icosphere(.05, 1)
    if gap is not None:
        y, j = box(.014, .01, .008, 1, center=(.054 + gap, .005, 0))
        i = np.vstack((i, j + len(x)))
        x = np.vstack((x, y))
    return bem.mesh_from_arrays(x, i[::-1] if reverse else i)


def test_minimum_norm():
    # An exact adjoint residual alone cannot select the minimum-norm solution.
    fixed = SharedLU([[1.]])
    row = fixed.adjoint([[1]], [[0], [1]], [[1], [1]], [[1, 0]])
    a = np.array([[1, 1], [0, 1], [1, 1]])
    np.testing.assert_allclose(row @ a, [[1, 0]], atol=1e-14)
    np.testing.assert_allclose(row, np.linalg.pinv(a)[:1], atol=1e-14)
    with pytest.raises(UnsafeUpdate):
        SharedLU(np.diag([1., 1.e-12]))


@pytest.mark.parametrize("fallback", [False, True])
def test_compare_full_pressure(tmp_path, monkeypatch, fallback):
    if fallback:
        def reject(self, *args):
            raise UnsafeUpdate("fixed block too ill-conditioned")

        monkeypatch.setattr(SharedLU, "adjoint", reject)
    cases = [_assembly(), _assembly(.011), _assembly(.022, True)]
    targets = [tmp_path / f"design-{i}.h5" for i in range(len(cases))]
    points = [[.15, 0, .013], [.025, -.16, .011]]
    hz = [575, 3850]
    grid = bem.direction_grid([20, 80, 110, 200], [-15, 15])
    bem.solve_variants(cases, hz, grid, targets, receivers=points, c=341.)
    for body, path in zip(cases, targets):
        ref = path.with_suffix(".ref.h5")
        bem.solve_table(body.verts, body.tris, body.centroids, body.normals, body.areas,
                        hz, grid, ref, receivers=points, precision="double", backend="numpy",
                        integration="near", c=341., verbose=False)
        expected = bem.load_table(ref)
        with h5py.File(path) as f:
            assert f.attrs["shared_panels"] == 80
            assert np.all(f["independent_solve"][:] == fallback)
            assert f["freq_done"][:].all()
        np.testing.assert_allclose(bem.load_table(path).p, expected.p, rtol=1e-5, atol=1e-7)
    assert len(list(bem.design_changes(*targets[:2]))) == 32


def test_repeated_mesh_with_different_solver(tmp_path):
    bodies = [_assembly(), _assembly(.011)]
    paths = [tmp_path / f"shared-{i}.h5" for i in range(2)]
    refs = [tmp_path / f"full-{i}.h5" for i in range(2)]
    points = [[.2, 0, 0]]
    grid = bem.direction_grid([90])
    bem.solve_variants(bodies, [660], grid, paths, receivers=points)
    for body, path in zip(bodies, refs):
        tri = np.roll(body.tris[::-1], 1, axis=1)
        bem.solve_table(body.verts, tri, body.centroids[::-1], body.normals[::-1],
                        body.areas[::-1], [660], grid, path, receivers=points, adjoint=False,
                        precision="double", backend="numpy", integration="near", verbose=False)
    for order in (refs, refs[::-1]):
        with pytest.raises(ValueError, match="same mesh"):
            list(bem.design_changes(*paths, checks=[order], threshold_db=.05))


def test_reject_invalid_designs(tmp_path):
    targets = [tmp_path / "a.h5", tmp_path / "b.h5"]
    point = [[.2, 0, 0]]
    grid = bem.direction_grid([90])
    a, b = _assembly(), _assembly(.011)
    with pytest.raises(ValueError, match="distinct"):
        bem.solve_variants([a, b], [500], grid, targets[:1]*2, receivers=point)
    other = bem.mesh_from_arrays(*icosphere(.07, 1))
    with pytest.raises(ValueError, match="no identical panels"):
        bem.solve_variants([a, other], [500], grid, targets, receivers=point)
    with pytest.raises(ValueError):
        bem.solve_variants([a, b], [500], grid, targets, receivers=[[.065, .005, 0]])
    assert not any(tmp_path.iterdir())
    targets[1].write_bytes(b"unchanged")
    with pytest.raises(FileExistsError):
        bem.solve_variants([a, b], [500], grid, targets, receivers=point)
    assert not targets[0].exists()
    assert targets[1].read_bytes() == b"unchanged"


def test_no_interior_point(tmp_path, monkeypatch):
    calls = []

    def empty(body, **options):
        calls.append(options["k_max"])
        return np.empty((0, 3))

    monkeypatch.setattr(variants, "chief_points", empty)
    cases = [_assembly(), _assembly(.01)]
    paths = [tmp_path / f"case-{i}.h5" for i in range(2)]
    hz = 12584.856593789265
    grid = bem.direction_grid([10, 90])
    points = [[.13, 0., 0.]]
    with pytest.warns(RuntimeWarning, match="No CHIEF points"):
        bem.solve_variants(cases, [800, hz], grid, paths, receivers=points, budget_mb=.01)
    # Moving the division ahead of the final multiplication can change ceil((kR/2)^2).
    assert calls == [2 * np.pi * hz / 343.] * 2
    for body, path in zip(cases, paths):
        reference = path.with_suffix(".ref.h5")
        bem.solve_table(body.verts, body.tris, body.centroids, body.normals, body.areas,
                        [800, hz], grid, reference, receivers=points, use_chief=False,
                        backend="numpy", precision="double", integration="near", verbose=False)
        actual = bem.load_table(path)
        assert not actual.attrs["use_chief"]
        assert actual.attrs["interior_bound_hz"] < hz
        np.testing.assert_allclose(actual.p, bem.load_table(reference).p, rtol=1e-5, atol=1e-7)
    copy = tmp_path / "copy.h5"
    copy.write_bytes(paths[0].read_bytes())
    with pytest.raises(ValueError, match="different table"):
        list(bem.design_changes(*paths, checks=[(copy, paths[0])], threshold_db=.5))
    other = tmp_path / "another.h5"
    other.write_bytes(paths[1].read_bytes())
    with pytest.raises(ValueError, match="same solver setup"):
        list(bem.design_changes(*paths, checks=[(copy, other)], threshold_db=.5))


def test_validate_axes_and_outputs(tmp_path):
    models = [_assembly(), _assembly(.01)]
    paths = [tmp_path / "first.h5", tmp_path / "second.h5"]
    grid = bem.direction_grid([0])
    options = dict(receivers=[[.1, 0., 0.]])
    with pytest.raises(TypeError, match="sequence of paths"):
        bem.solve_variants(models, [1000], grid, "ab", **options)
    for bad in ([0], [1000, 1000]):
        with pytest.raises(ValueError, match="distinct positive frequencies"):
            bem.solve_variants(models, bad, grid, paths, **options)
    with pytest.raises(ValueError, match="distinct directions"):
        bem.solve_variants(models, [1000], np.vstack([grid, grid]), paths, **options)
    assert not any(tmp_path.iterdir())


def test_malformed_blocks():
    shared = SharedLU(np.eye(2))
    with pytest.raises(ValueError, match="block dimensions"):
        shared.adjoint([[1], [1]], [[0, 0]], [[1]], [[1, 1]])
    with pytest.raises(ValueError):
        shared.adjoint([[1], [np.inf]], [[0, 0]], [[1]], [[1, 1, 1]])
