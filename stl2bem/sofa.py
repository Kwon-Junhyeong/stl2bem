"""Export SOFA transfer functions (GeneralTF 2.0) or impulse responses (GeneralFIR 1.0).

The data axes are source, receiver and frequency or sample. SourcePosition
contains azimuth and elevation in degrees and distance in metres. The distance
is nominally 1 m for plane waves. ReceiverPosition uses mesh coordinates in metres.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ._inputs import check_source_distance, coordinates, directions, frequencies, source_positions
from ._metadata import file_error, file_label, table_attribute
from ._table_io import new_output
from .analysis import Table, load_table

COMMENT = ("Data[m, r, n] is the complex pressure at receiver r for source m at frequency n, "
           "relative to the free-field pressure at the origin. With the FFT kernel exp(-jwt), "
           "the received spectrum is S(w) * Data. ")
COMMENT_FIR = ("Data.IR[m, r, n] is the impulse response at receiver r for source m, "
               "relative to the free-field pressure at the origin. Sample n (starting at 0) "
               "occurs at (n + Data.Delay[0, r]) / Data.SamplingRate seconds. ")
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
            license: str = "", *, sample_rate=None, taper_from=None):
    """Convert a pressure table to SOFA transfer functions or impulse responses.

    Parameters
    ----------
    table : str, Path or Table
        HDF5 file written by `solve_table`, or a loaded table.
    title : str
        ``GLOBAL_Title``. Default: the ``body_id`` attribute of the table.
    author_contact, organization, license : str
        The SOFA global attributes of the same names.
    sample_rate : float, optional
        Sampling rate in Hz for GeneralFIR 1.0. The frequency grid must start
        at 0 Hz and meet the requirements of `Table.impulse_response`.
        Omit this argument for GeneralTF 2.0.
    taper_from : float, optional
        Starting frequency in Hz of the half-cosine taper in `Table.impulse_response`.
        Requires `sample_rate`. The default applies no taper.

    Returns
    -------
    sofa : sofar.Sofa
        For GeneralFIR, ``Data.IR`` holds centred samples and ``Data.Delay`` gives
        the first sample's offset in samples from the incident wave at the origin.

    Raises
    ------
    ValueError
        If the table is invalid or cannot produce the requested impulse response.
    """
    if sample_rate is None and taper_from is not None:
        raise ValueError("taper_from requires sample_rate")
    try:
        import sofar as sf
    except ImportError as e:  # optional dependency
        raise ImportError("SOFA export needs the package sofar: pip install sofar") from e
    from . import __version__

    t, dist = _export_data(table if isinstance(table, Table) else load_table(table))
    az, el = t.az_el
    if sample_rate is None:
        s = sf.Sofa("GeneralTF", version="2.0")
        s.Data_Real = np.ascontiguousarray(t.p.real.transpose(1, 0, 2), dtype=np.float64)
        s.Data_Imag = np.ascontiguousarray(t.p.imag.transpose(1, 0, 2), dtype=np.float64)
        s.N = np.asarray(t.freqs, np.float64)
        comment = COMMENT
        quantity = "transfer functions"
    else:
        time, response = t.impulse_response(sample_rate=sample_rate, taper_from=taper_from)
        if not np.isfinite(response).all():
            raise ValueError("impulse responses must be finite")
        s = sf.Sofa("GeneralFIR", version="1.0")
        s.Data_IR = response.transpose(1, 0, 2)
        s.Data_SamplingRate = float(sample_rate)
        s.Data_Delay = np.full((1, len(t.positions)), -(len(time) // 2), dtype=float)
        comment = COMMENT_FIR
        quantity = "impulse responses"
    s.SourcePosition = np.column_stack([az, el, dist])
    s.ReceiverPosition = np.asarray(t.positions, np.float64)
    body = str(t.attrs.get("body_id", "stl2bem table"))
    s.GLOBAL_Title = title or table_attribute("body_id", body)
    method = ""
    if t.attrs.get("mesh_type") in ("free_field", b"free_field"):
        method = f"Free-field {quantity} without a scattering body. "
    elif "setup_sha256" in t.attrs:
        method = f"{quantity.capitalize()} computed by the boundary element method. "
    s.GLOBAL_Comment = method + comment + (COMMENT_PLANE if t.sources is None else COMMENT_POINT)
    s.GLOBAL_Origin = f"stl2bem {__version__}"
    keys = ("receiver_mode", "integration", "precision", "convention", "rigid_plane_z")
    history = [f"{k}={t.attrs[k]}" for k in keys if k in t.attrs]
    if sample_rate is not None:
        history.append(f"last_frequency_hz={t.freqs[-1]}")
        if taper_from is not None:
            history.append(f"taper_from_hz={float(taper_from)}")
    s.GLOBAL_History = "; ".join(history)
    s.GLOBAL_AuthorContact = author_contact
    s.GLOBAL_Organization = organization
    if license:
        s.GLOBAL_License = license
    s.verify()
    return s


def write_sofa(table, path, compression: int = 4, *, sample_rate=None, taper_from=None,
               **kwargs) -> Path:
    """Write SOFA transfer functions or impulse responses from a pressure table.

    Parameters
    ----------
    table : str, Path or Table
        HDF5 file written by `solve_table`, or a loaded table.
    path : str or Path
        SOFA file to replace after a successful write.
    compression : int
        Compression level of the file, 0 to 9.
    sample_rate : float, optional
        Sampling rate in Hz for GeneralFIR 1.0. If omitted, write GeneralTF 2.0.
    taper_from : float, optional
        Half-cosine taper start in Hz. Requires `sample_rate`.
    **kwargs
        ``title``, ``author_contact``, ``organization`` and ``license``, passed to `to_sofa`.

    Returns
    -------
    path : Path
        Output filename with the .sofa suffix.
    """
    if (isinstance(compression, (bool, np.bool_))
            or not isinstance(compression, (int, np.integer)) or not 0 <= compression <= 9):
        raise ValueError("compression must be an integer from 0 to 9")
    path = Path(path).with_suffix(".sofa")
    if not isinstance(table, Table) and path.exists() and path.samefile(table):
        raise ValueError("SOFA output must differ from the input table")
    sofa = to_sofa(table, sample_rate=sample_rate, taper_from=taper_from, **kwargs)
    import sofar as sf
    # A failed NetCDF write can leave a truncated file.
    with TemporaryDirectory(dir=path.parent) as folder:
        partial = Path(folder) / "output.sofa"
        sf.write_sofa(str(partial), sofa, compression=int(compression))
        partial.replace(path)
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
    parser = argparse.ArgumentParser(prog="python -m stl2bem.sofa", allow_abbrev=False,
                                     description="Export a pressure table to SOFA.")
    parser.add_argument("table", type=Path, help="input HDF5 table")
    parser.add_argument("output", type=Path, nargs="?",
                        help="output file (default: input name with the .sofa suffix)")
    parser.add_argument("--sample-rate", type=float, metavar="HZ",
                        help="write GeneralFIR impulse responses at this rate (default: GeneralTF)")
    parser.add_argument("--taper-from", type=float, metavar="HZ",
                        help="start a half-cosine taper at this frequency (requires --sample-rate)")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing SOFA file")
    args = parser.parse_intermixed_args(argv)
    if args.taper_from is not None and args.sample_rate is None:
        parser.error("--taper-from requires --sample-rate")
    try:
        dst = (args.output or args.table).with_suffix(".sofa")
        with nullcontext(dst) if args.overwrite else new_output(dst) as path:
            write_sofa(args.table, path, sample_rate=args.sample_rate, taper_from=args.taper_from)
    except FileExistsError:
        raise SystemExit(f"{file_label(dst)} exists. Use --overwrite to replace it.") from None
    except OSError as exc:
        raise SystemExit(file_error(exc)) from None
    except (ValueError, ImportError) as exc:
        raise SystemExit(str(exc)) from None
    print(f"wrote {file_label(dst)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
