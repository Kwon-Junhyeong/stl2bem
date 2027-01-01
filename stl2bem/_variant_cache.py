"""Read and write common rigid boundary matrices and their LU factors."""

import hashlib
import os
from pathlib import Path
import stat
from tempfile import NamedTemporaryFile
import warnings

import numpy as np
import scipy

from ._inputs import workspace_mb
from ._reuse import SharedLU, UnsafeUpdate


_FORMAT = b"stl2bem LU 1: rigid CHIEF, near, dyn_quad=1, complex128, Fortran order"
_DIGEST = hashlib.sha256().digest_size


def _identity(fixed):
    from . import __version__

    sha = hashlib.sha256(_FORMAT)
    sha.update(repr((__version__, np.__version__, scipy.__version__, np.dtype(complex).str,
                     fixed.n, fixed._guard_angles, fixed.qw)).encode())
    for a in (fixed.v0, fixed.v1, fixed.v2, fixed.n2, fixed.centroids, fixed.normals,
              fixed.areas, fixed.qp):
        sha.update(np.ascontiguousarray(a))
    return sha


def _lock(stream):
    if os.name == "nt":
        import msvcrt
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)


class FactorCache:
    """Store one fixed-size record per common boundary and wavenumber."""

    def __init__(self, directory, limit, fixed, outputs):
        try:
            self.limit = int(workspace_mb(limit) * 2**20)
        except ValueError:
            raise ValueError("cache_mb must be positive and finite") from None
        self.root = (Path(directory) / "stl2bem-lu").resolve()
        for path in outputs:
            target = path.resolve()
            if target.is_relative_to(self.root) or self.root.is_relative_to(target):
                raise ValueError("keep output files separate from the LU cache")
        self.root.mkdir(parents=True, exist_ok=True)
        self.n = fixed.n
        self.size = 2 * _DIGEST + self.n * (32 * self.n + 4)
        self.geometry = _identity(fixed)
        self.full = False

    def _key(self, k):
        sha = self.geometry.copy()
        sha.update(np.asarray(k))
        return sha.digest()

    def read(self, k):
        """Load a complete record, checking the key and payload before LAPACK sees them."""
        key = self._key(k)
        path = self.root / (key.hex() + ".lu")
        try:
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_size != self.size:
                raise ValueError
            with path.open("rb") as stream:
                if stream.read(_DIGEST) != key:
                    raise ValueError
                n = self.n
                f = np.empty((n, n), dtype=complex, order="F")
                lu = np.empty_like(f)
                piv = np.empty(n, dtype=np.int32)
                sha = hashlib.sha256(key)
                for array in (f.T, lu.T, piv):
                    if stream.readinto(array) != array.nbytes:
                        raise ValueError
                    sha.update(array)
                if stream.read(_DIGEST + 1) != sha.digest():
                    raise ValueError
            return SharedLU.from_factors(f, lu, piv)
        except FileNotFoundError:
            return None
        except (ValueError, UnsafeUpdate, OSError):
            warnings.warn("Invalid LU cache entry. Recomputing the common matrix.",
                          RuntimeWarning, stacklevel=3)
            return None

    def write(self, k, shared):
        """Reserve space under a nonblocking writer lock. Never replace an existing file."""
        if self.full:
            return
        key = self._key(k)
        path = self.root / (key.hex() + ".lu")
        try:
            with (self.root / ".lock").open("a+b") as lock:
                try:
                    _lock(lock)
                except (BlockingIOError, PermissionError):
                    return
                if path.exists():
                    return
                used = sum(p.lstat().st_size for p in self.root.iterdir())
                if used + self.size > self.limit:
                    self.full = True
                    warnings.warn("LU cache size limit reached. Skipping new entries.",
                                  RuntimeWarning, stacklevel=3)
                    return
                self._publish(path, key, shared)
        except OSError:
            warnings.warn("Cannot save LU cache entry. Continuing without it.",
                          RuntimeWarning, stacklevel=3)

    def _publish(self, path, key, shared):
        stream = NamedTemporaryFile(dir=self.root, suffix=".part", delete=False)
        temporary = Path(stream.name)
        try:
            with stream:
                stream.write(key)
                sha = hashlib.sha256(key)
                for array in shared.arrays():
                    sha.update(array)
                    stream.write(array)
                stream.write(sha.digest())
            if os.name == "nt":
                temporary.rename(path)
            else:
                path.hardlink_to(temporary)
        finally:
            temporary.unlink(missing_ok=True)
