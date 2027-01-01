"""Persistent common factors for rigid designs with moving attachments."""
import hashlib

import h5py
import numpy as np
import pytest

import stl2bem as bem
from stl2bem import _variant_cache, variants
from stl2bem._reuse import SharedLU, UnsafeUpdate
from stl2bem.shapes import box, icosphere


def _models(gap=.01, radius=.05):
    v, t = icosphere(radius, 1)
    p, j = box(.01, .02, .01, 1, center=(radius + gap + .005, 0, 0))
    return [bem.mesh_from_arrays(v, t),
            bem.mesh_from_arrays(np.vstack([v, p]), np.vstack([t, j + len(v)]))]


def _solve(root, name, *, models=None, frequencies=(700,), points=((.15, .02, 0),),
           angles=(10, 35), cached=True, **opts):
    targets = [root / f"{name}{i}.h5" for i in range(2)]
    if cached:
        opts["cache_dir"] = root
    bem.solve_variants(_models() if models is None else models, frequencies,
                       bem.direction_grid(angles), targets, receivers=points, **opts)
    return targets


def _compare(outputs, references, reused, fallback=False):
    for output, ref in zip(outputs, references):
        with h5py.File(output) as f, h5py.File(ref) as expected:
            assert f["freq_done"][:].all()
            np.testing.assert_array_equal(f["factor_reused"][:], reused)
            assert (f["independent_solve"][:] == fallback).all()
            assert f.attrs["setup_sha256"] == expected.attrs["setup_sha256"]
            np.testing.assert_allclose(f["p"][:], expected["p"][:], rtol=1e-5, atol=1e-7)


def test_reuse_common_geometry(tmp_path, monkeypatch):
    cold = _solve(tmp_path, "cold", frequencies=(700, 1200))
    opts = dict(frequencies=(1200, 700), models=_models(.03),
                points=((.18, 0, 0), (.12, .08, .04)), angles=(55, 70, 90))
    references = _solve(tmp_path, "reference", cached=False, **opts)
    with h5py.File(references[0]) as f:
        assert "factor_reused" not in f
    with h5py.File(cold[0]) as f:
        assert not f["factor_reused"][:].any()

    def unexpected(*args):
        pytest.fail("assembled the common block a second time")

    monkeypatch.setattr(variants, "_common_factor", unexpected)
    outputs = _solve(tmp_path, "new", **opts)
    _compare(outputs, references, [True, True])


def test_new_matrix(tmp_path, monkeypatch):
    first = _solve(tmp_path, "first")
    changes = [dict(frequencies=(710,)), dict(c=342.), dict(models=_models(.01, .051))]
    for i, opts in enumerate(changes):
        output = _solve(tmp_path, f"changed-{i}", **opts)
        with h5py.File(output[0]) as f:
            assert not f["factor_reused"][0]
    monkeypatch.setattr(_variant_cache, "_FORMAT", b"different integration")
    _compare(_solve(tmp_path, "format"), first, [False])


def test_cached_factor_fallback(tmp_path, monkeypatch):
    first = _solve(tmp_path, "first")

    def reject(*args):
        raise UnsafeUpdate("unreliable elimination")

    monkeypatch.setattr(SharedLU, "adjoint", reject)
    _compare(_solve(tmp_path, "next"), first, [False], fallback=True)


@pytest.mark.parametrize("damage", ["truncated", "swapped", "entry", "pivot", "nonfinite"])
def test_invalid_record(tmp_path, damage):
    original = _solve(tmp_path, "original")
    path, = tmp_path.glob("stl2bem-lu/*.lu")
    data = bytearray(path.read_bytes())
    if damage == "truncated":
        data = data[:128]
    elif damage == "swapped":
        _solve(tmp_path, "other", frequencies=(1200,))
        other, = set(tmp_path.glob("stl2bem-lu/*.lu")) - {path}
        data = other.read_bytes()
    elif damage == "entry":
        data[len(data) // 4] ^= 1
    else:
        if damage == "pivot":
            data[-36:-32] = np.int32(-1).tobytes()
        else:
            data[32:40] = np.float64(np.nan).tobytes()
        data[-32:] = hashlib.sha256(data[:-32]).digest()
    path.write_bytes(data)
    with pytest.warns(RuntimeWarning, match="Invalid LU cache entry"):
        checked = _solve(tmp_path, "checked")
    _compare(checked, original, [False])
    assert path.read_bytes() == data


def test_cache_limit(tmp_path):
    size = 32 * 80**2 + 4 * 80 + 64
    opts = dict(frequencies=(600, 800), cache_mb=size / 2**20)
    with pytest.warns(RuntimeWarning, match="size limit"):
        cold = _solve(tmp_path, "first", **opts)
    with pytest.warns(RuntimeWarning, match="size limit"):
        warm = _solve(tmp_path, "next", **opts)
    _compare(warm, cold, [True, False])
    assert sum(p.stat().st_size for p in (tmp_path / "stl2bem-lu").iterdir()) == size


@pytest.mark.parametrize("limit", [0, True, np.inf, np.nan, -1])
def test_invalid_cache_size(tmp_path, limit):
    with pytest.raises(ValueError, match="cache_mb"):
        _solve(tmp_path, "out", cache_mb=limit)
    assert not list(tmp_path.iterdir())


def test_interrupted_write(tmp_path, monkeypatch):
    def interrupted(self):
        yield self._fixed.T
        raise OSError("write failed")

    with monkeypatch.context() as patch:
        patch.setattr(SharedLU, "arrays", interrupted)
        with pytest.warns(RuntimeWarning, match="Cannot save"):
            cold = _solve(tmp_path, "cold")
    assert not list(tmp_path.rglob("*.part"))
    _compare(_solve(tmp_path, "next"), cold, [False])
    _compare(_solve(tmp_path, "reused"), cold, [True])


def test_competing_writers(tmp_path, monkeypatch):
    publish = _variant_cache.FactorCache._publish
    before = []

    def competing(self, path, key, shared):
        assert not path.exists()
        before.extend(_solve(tmp_path, "competing"))
        publish(self, path, key, shared)

    monkeypatch.setattr(_variant_cache.FactorCache, "_publish", competing)
    first = _solve(tmp_path, "writer")
    _compare(before, first, [False])
    _compare(_solve(tmp_path, "later"), first, [True])
    assert len(list(tmp_path.rglob("*.lu"))) == 1


@pytest.mark.parametrize("budget, expected", [
    (.02, (None, None)), (.12, ((1, 18), (1, 2))), (.165, ((1, 32), (1, 112))),
    (.24, ((3, 32), (1, 112))), (.32, ((3, 32), (3, 112)))
])
def test_partial_geometry(tmp_path, monkeypatch, budget, expected):
    opts = dict(budget_mb=budget, frequencies=(400, 800, 2300))
    reference = _solve(tmp_path, "base", cached=False, **opts)
    matrix = variants.CrossBlocks.matrix
    retained = []

    def check(self, k):
        blocks = (self.fixed, self.moving)
        retained.append(tuple(None if b.cache is None else b.cache.shape[:2] for b in blocks))
        return matrix(self, k)

    monkeypatch.setattr(variants.CrossBlocks, "matrix", check)
    _solve(tmp_path, "first", **opts)
    _compare(_solve(tmp_path, "next", **opts), reference, [True] * 3)
    assert retained == [expected] * 6


def test_output_inside_cache(tmp_path):
    folder = tmp_path / "stl2bem-lu"
    folder.mkdir()
    paths = [folder / "one.h5", tmp_path / "two.h5"]
    with pytest.raises(ValueError, match="separate"):
        bem.solve_variants(_models(), [800], bem.direction_grid([0]), paths,
                           receivers=[[.1, 0, 0]], cache_dir=tmp_path)
    assert not any(path.exists() for path in paths)


def test_extended_band_uses_current_chief_points(tmp_path):
    first = _solve(tmp_path, "short", frequencies=(330, 4600))
    hz = (18000, 4600, 330)
    revisit = _solve(tmp_path, "extended", frequencies=hz)
    direct = _solve(tmp_path, "fresh", frequencies=hz, cached=False)
    _compare(revisit, direct, [False, True, True])
    with h5py.File(first[0]) as a, h5py.File(revisit[0]) as b, h5py.File(direct[0]) as c:
        assert len(a["chief_points"]) < len(b["chief_points"])
        np.testing.assert_array_equal(b["chief_points"][:], c["chief_points"][:])
