"""Export complex pressure tables in the SOFA GeneralTF 2.0 convention (AES69).

Data.Real and Data.Imag have axes (source, receiver, frequency). SourcePosition
contains azimuth and elevation in degrees and distance in metres. The distance
is nominally 1 m for plane waves. ReceiverPosition uses mesh coordinates in metres.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from ._inputs import check_source_distance, coordinates, directions, frequencies, source_positions
from ._metadata import file_error, file_label, table_attribute
from .analysis import Table, load_table

COMMENT = ("Data[m, r, n] is the complex pressure at receiver r for source m at frequency n, "
           "relative to the free-field pressure at the origin. With the FFT kernel exp(-jwt), "
           "the received spectrum is S(w) * Data. ")
COMMENT_PLANE = "Sources are plane waves: the SourcePosition distance is nominal (1 m)."
COMMENT_POINT = "Sources are point sources (near field) at SourcePosition."


def _export_data(table):
    """Check the pressure axes and return the table and source distances in metres."""
    pos = coordinates(table.positions, "receiver positions")
    doa = directions(table.doa, stored=True)
    freqs = frequencies(table.freqs)
    p = np.asarray(table.p)
    if p.shape != (len(pos), len(doa), len(freqs)):
        raise ValueError("pressure shape must match receivers, directions and frequencies")
    if p.dtype.kind not in "iufc" or not np.isfinite(p).all():
        raise ValueError("pressures must be finite numbers")
    dist = np.ones(len(doa))
    sources = table.sources
    incidence = table.attrs.get("incidence")
    if ((incidence == "point" and sources is None)
            or (incidence == "plane" and sources is not None)):
        raise ValueError("source positions disagree with the incidence type")
    if sources is not None:
        sources, unit = source_positions(sources)
        if len(sources) != len(doa):
            raise ValueError("expected one source position per direction")
        if not np.allclose(unit, doa, atol=1e-6, rtol=0):
            raise ValueError("source positions disagree with the directions")
        check_source_distance(sources, pos)
        dist = np.linalg.norm(sources, axis=1)
        doa = unit
    return Table(p, doa, freqs, pos, table.attrs, sources), dist


def to_sofa(table, title: str = "", author_contact: str = "", organization: str = "",
            license: str = ""):
    """Convert an stl2bem table to a ``sofar.Sofa`` object (GeneralTF 2.0).

    Parameters
    ----------
    table : str, Path or Table
        HDF5 file written by `solve_table`, or a loaded table.
    title : str
        ``GLOBAL_Title``. Default: the ``body_id`` attribute of the table.
    author_contact, organization, license : str
        The SOFA global attributes of the same names.

    Returns
    -------
    sofa : sofar.Sofa

    Raises
    ------
    ValueError
        If pressures, frequencies or coordinates are invalid or their dimensions do not match.
    """
    try:
        import sofar as sf
    except ImportError as e:  # optional dependency
        raise ImportError("SOFA export needs the package sofar: pip install sofar") from e
    from . import __version__

    t, dist = _export_data(table if isinstance(table, Table) else load_table(table))
    az, el = t.az_el
    s = sf.Sofa("GeneralTF", version="2.0")
    s.Data_Real = np.ascontiguousarray(t.p.real.transpose(1, 0, 2), dtype=np.float64)  # (M, R, N)
    s.Data_Imag = np.ascontiguousarray(t.p.imag.transpose(1, 0, 2), dtype=np.float64)
    s.N = np.asarray(t.freqs, np.float64)
    s.SourcePosition = np.column_stack([az, el, dist])
    s.ReceiverPosition = np.asarray(t.positions, np.float64)
    body = str(t.attrs.get("body_id", "stl2bem table"))
    s.GLOBAL_Title = title or table_attribute("body_id", body)
    method = ""
    if t.attrs.get("mesh_type") in ("free_field", b"free_field"):
        method = "Free-field transfer functions without a scattering body. "
    elif "setup_sha256" in t.attrs:
        method = "Transfer functions computed by the boundary element method. "
    s.GLOBAL_Comment = method + COMMENT + (COMMENT_PLANE if t.sources is None else COMMENT_POINT)
    s.GLOBAL_Origin = f"stl2bem {__version__}"
    s.GLOBAL_History = "; ".join(
        f"{k}={t.attrs[k]}" for k in ("receiver_mode", "integration", "precision", "convention")
        if k in t.attrs)
    s.GLOBAL_AuthorContact = author_contact
    s.GLOBAL_Organization = organization
    if license:
        s.GLOBAL_License = license
    s.verify()
    return s


def write_sofa(table, path, compression: int = 4, **kwargs) -> Path:
    """Write an stl2bem table as a SOFA file (GeneralTF 2.0).

    Parameters
    ----------
    table : str, Path or Table
        HDF5 file written by `solve_table`, or a loaded table.
    path : str or Path
        SOFA file to write.
    compression : int
        Compression level of the file, 0 to 9.
    **kwargs
        ``title``, ``author_contact``, ``organization`` and ``license``, passed to `to_sofa`.

    Returns
    -------
    path : Path
        Output filename with the .sofa suffix.
    """
    import sofar as sf
    path = Path(path).with_suffix(".sofa")
    if not isinstance(table, Table) and path.exists() and path.samefile(table):
        raise ValueError("SOFA output must differ from the input table")
    sf.write_sofa(str(path), to_sofa(table, **kwargs), compression=compression)
    return path


def main(argv=None):
    """Export an HDF5 pressure table to SOFA.

    Parameters
    ----------
    argv : list of str, optional
        Arguments excluding the program name. Defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        Zero on success.
    """
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print("usage: python -m stl2bem.sofa table.h5 [out.sofa]")
        return 0
    src = Path(argv[0])
    dst = Path(argv[1]) if len(argv) > 1 else src.with_suffix(".sofa")
    try:
        print(f"wrote {file_label(write_sofa(src, dst))}")
    except OSError as exc:
        raise SystemExit(file_error(exc)) from None
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    except ImportError as e:  # sofar missing: one line instead of a traceback
        raise SystemExit(str(e))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
