"""Export SOFA transfer functions (GeneralTF 2.0) or impulse responses (GeneralFIR 1.0).

The data axes are source, receiver and frequency or sample. SourcePosition
contains azimuth and elevation in degrees and distance in metres. The distance
is nominally 1 m for plane waves. ReceiverPosition uses mesh coordinates in metres.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory, gettempdir
import warnings

import h5py
import numpy as np

from ._inputs import (check_source_distance, coordinates, directions, frequencies,
                      source_positions, unmasked)
from ._metadata import file_error, file_label, table_attribute
from ._table_io import new_output, pressure_axes, previous_precision_notice
from .analysis import (Table, _check_impulse_edges, _impulse_samples, _require_complete,
                       _validate_pressure, load_table)

COMMENT = ("Data[m, r, n] is the complex pressure at receiver r for source m at frequency n, "
           "relative to the free-field pressure at the origin. With the FFT kernel exp(-jwt), "
           "the received spectrum is S(w) * Data. ")
COMMENT_FIR = ("Data.IR[m, r, n] is the impulse response at receiver r for source m, "
               "relative to the free-field pressure at the origin. Sample n (starting at 0) "
               "occurs at (n + Data.Delay[0, r]) / Data.SamplingRate seconds. ")
COMMENT_PLANE = "Sources are plane waves: the SourcePosition distance is nominal (1 m)."
COMMENT_POINT = "Sources are point sources (near field) at SourcePosition."
_TF_BLOCK = 512 * 1024  # Number of complex pressures, with at least one frequency per block.
_FIR_BLOCK = 2 * 1024**2  # Number of real samples, with at least one response per block.


def _sofar():
    """Import the optional SOFA package."""
    try:
        import sofar as sf
    except ImportError as e:
        raise ImportError("SOFA export requires stl2bem[sofa]") from e
    return sf


def _export_axes(table):
    """Check the pressure axes and return the table and source distances in metres."""
    pos = coordinates(table.positions, "receiver positions")
    doa = directions(table.doa, stored=True)
    freqs = frequencies(table.freqs)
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
    p = unmasked(table.p, "pressure")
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
    sf = _sofar()
    t, dist = _export_axes(table if isinstance(table, Table) else load_table(table))
    t.p = np.asarray(t.p)
    if t.p.shape != (len(t.positions), len(t.doa), len(t.freqs)):
        raise ValueError("pressure shape must match receivers, directions and frequencies")
    if t.p.dtype.kind not in "iufc" or not np.isfinite(t.p).all():
        raise ValueError("pressures must be finite numbers")
    if sample_rate is None:
        s = sf.Sofa("GeneralTF", version="2.0")
        s.Data_Real = np.ascontiguousarray(t.p.real.transpose(1, 0, 2), dtype=np.float64)
        s.Data_Imag = np.ascontiguousarray(t.p.imag.transpose(1, 0, 2), dtype=np.float64)
        s.N = np.asarray(t.freqs, np.float64)
    else:
        time, response = t.impulse_response(sample_rate=sample_rate, taper_from=taper_from)
        s = _fir(sf, response, sample_rate, len(time))
    return _metadata(s, t, dist, sample_rate, taper_from, title, author_contact,
                     organization, license)


def _fir(sf, response, rate, n):
    """Store samples in source order with the offset of the first sample."""
    s = sf.Sofa("GeneralFIR", version="1.0")
    s.Data_IR = _source_order(response)
    s.Data_SamplingRate = float(rate)
    s.Data_Delay = np.full((1, len(response)), -(n // 2), dtype=float)
    return s


def _source_order(response):
    """Check the transformed samples and put the source axis first."""
    if not np.isfinite(response).all():
        raise ValueError("impulse responses must be finite")
    return response.transpose(1, 0, 2)


def _metadata(s, t, dist, sample_rate, taper_from, title="", author_contact="",
              organization="", license=""):
    """Set source and receiver positions, provenance and convention metadata."""
    from . import __version__

    az, el = t.az_el
    comment = COMMENT if sample_rate is None else COMMENT_FIR
    quantity = "transfer functions" if sample_rate is None else "impulse responses"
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


def _copy_attributes(source, output):
    """Preserve UTF-8 character attributes in NetCDF."""
    for name in source.ncattrs():
        value = source.getncattr(name)
        output.setncattr(name, value.encode("utf-8") if isinstance(value, str) else value)


def _block_length(count, limit):
    """Fit equal-sized blocks with minimal padding at the end of the axis."""
    blocks = (count + limit - 1) // limit
    return (count + blocks - 1) // blocks


def _copy_layout(template, output, freqs, compression, *, fir=None):
    """Extend the verified SOFA template to all frequencies or samples."""
    length = len(freqs) if fir is None else fir[2]
    for name, dim in template.dimensions.items():
        output.createDimension(name, length if name == "N" else len(dim))
    _copy_attributes(template, output)
    for name, src in template.variables.items():
        data = name in ("Data.Real", "Data.Imag", "Data.IR")
        chunks = None
        if name == "Data.IR":
            width, rows, n = fir
            # Bound the cost of reading a single direction. Balance the last chunk.
            samples = _block_length(n, _FIR_BLOCK)
            group = _block_length(width, max(1, 131072 // (rows * samples)))
            chunks = group, rows, samples
        elif data:
            m, r, n = src.shape
            if compression:
                chunks = min(m, max(1, _TF_BLOCK // (r * n))), r, n
            elif m * r >= 4096:
                # A partial last band would be padded on disk without compression.
                chunks = min(m, max(1, _TF_BLOCK // r)), r, 1
        target = output.createVariable(name, src.dtype, src.dimensions, chunksizes=chunks,
                                       chunk_cache=4 * 1024**2 if data else None,
                                       zlib=bool(compression), complevel=compression)
        _copy_attributes(src, target)
        if name == "Data.IR":
            continue
        if data:
            target[:, :, :src.shape[-1]] = src[:]
        else:
            target[:] = freqs if name == "N" else src[:]


@contextmanager
def _stream(sf, path, template, freqs, compression, *, fir=None):
    """Populate the full SOFA file and verify its dimensions and metadata."""
    from netCDF4 import Dataset

    with Dataset(str(path), "w", format="NETCDF4") as output:
        with Dataset(str(template)) as layout:
            layout.set_auto_mask(False)
            _copy_layout(layout, output, freqs, compression, fir=fir)
        yield output
    with sf.SofaStream(str(path)) as stream:
        stream.verify()


def _write_impulses(sf, table, path, compression, sample_rate, taper_from, **kwargs):
    """Transform complete spectra in blocks of source and receiver pairs."""
    t, dist = _export_axes(table)
    if t.p.dtype.kind not in "iufc":
        raise ValueError("pressures must be finite numbers")
    rate, n, weight = t._impulse_grid(t.freqs, sample_rate, taper_from)
    r, m, _ = t.p.shape
    if n * r * m > np.iinfo(np.int64).max // 8:
        raise ValueError("sample_rate and frequency spacing give too many SOFA samples")
    pairs = max(1, _FIR_BLOCK // n)
    single = r * m <= pairs
    rows = min(r, pairs)
    if t.p.chunks and not single:
        # Read directions within a pressure chunk before moving to the next receivers.
        rows = min(rows, t.p.chunks[0])
    width = _block_length(m, pairs // rows)
    read_width = width
    if t.p.chunks and not single:
        # A spectrum spans many HDF5 chunks. Read each chunk once if it fits in
        # 128 MiB, then split the spectra into smaller inverse FFTs.
        size = rows * len(t.freqs) * t.p.dtype.itemsize
        count = min(m, t.p.chunks[1])
        if count > width:
            read_width = _block_length(count, max(width, (128 << 20) // size))
            width = _block_length(read_width, pairs // rows)

    def samples(p):
        _validate_pressure(p, t.freqs, t.attrs)
        _check_impulse_edges(p, n, weight)
        return _impulse_samples(p, n, weight)

    # One sample per source and receiver fixes all SOFA dimensions except N.
    data = samples(t.p[:]) if single else np.broadcast_to(0., (r, m, 1))
    s = _fir(sf, data, rate, n)
    _metadata(s, t, dist, rate, taper_from, **kwargs)
    if single:
        sf.write_sofa(str(path), s, compression=compression)
        return

    template = path.with_name("sample.sofa")
    sf.write_sofa(str(template), s, compression=0)
    with _stream(sf, path, template, t.freqs, compression, fir=(width, rows, n)) as output:
        for i in range(0, r, rows):
            for start in range(0, m, read_width):
                block = t.p[i:i + rows, start:start + read_width, :]
                for k in range(0, block.shape[1], width):
                    response = samples(block[:, k:k + width, :])
                    j = start + k
                    stop = j + response.shape[1]
                    output["Data.IR"][j:stop, i:i + rows, :] = _source_order(response)
                    del response
                del block


def _write_file(sf, table, path, compression, sample_rate, taper_from, **kwargs):
    """Write validated pressure or impulse response blocks to a temporary file."""
    with h5py.File(table, "r") as f:
        freqs, doa, pos, sources, done = pressure_axes(f)
        attrs = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in f.attrs.items()}
        _require_complete(f, freqs, done, np.arange(len(freqs)))
        if notice := previous_precision_notice(f, freqs, pos, sources):
            warnings.warn(notice, RuntimeWarning, stacklevel=2)
        p = f["p"]
        if sample_rate is not None:
            t = Table(p, doa, freqs, pos, attrs, sources)
            return _write_impulses(sf, t, path, compression, sample_rate, taper_from, **kwargs)
        step = max(1, _TF_BLOCK // (len(pos) * len(doa)))
        first = p[:, :, :step]
        _validate_pressure(first, freqs[:step], attrs)
        band = Table(first, doa, freqs[:step], pos, attrs, sources)
        sofa = to_sofa(band, **kwargs)
        if len(freqs) <= step:
            sf.write_sofa(str(path), sofa, compression=compression)
        else:
            template = path.with_name("band.sofa")
            sf.write_sofa(str(template), sofa, compression=0)
            del first, band, sofa
            with _stream(sf, path, template, freqs, compression) as output:
                for start in range(step, len(freqs), step):
                    indices = slice(start, start + step)
                    block = p[:, :, indices]
                    _validate_pressure(block, freqs[indices], attrs)
                    response = block.transpose(1, 0, 2)
                    output["Data.Real"][:, :, indices] = response.real
                    output["Data.Imag"][:, :, indices] = response.imag
                    del response, block


@contextmanager
def _output_path(path):
    """Replace the destination only after a complete NetCDF write."""
    with TemporaryDirectory(dir=path.parent) as folder:
        partial = Path(folder) / "output.sofa"
        if os.name == "nt" and not str(partial).isascii() and gettempdir().isascii():
            # Some Windows NetCDF builds cannot write to UTF-8 paths.
            with TemporaryDirectory() as local:
                staged = Path(local) / partial.name
                yield staged
                if staged.stat().st_dev == partial.parent.stat().st_dev:
                    staged.replace(partial)
                else:
                    copyfile(staged, partial)
        else:
            yield partial
        partial.replace(path)


def write_sofa(table, path, compression: int = 4, *, sample_rate=None, taper_from=None,
               **kwargs) -> Path:
    """Write SOFA transfer functions or impulse responses from a pressure table.

    With stream verification in sofar, file input is read in blocks of
    frequencies for GeneralTF or of complete spectra for GeneralFIR.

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
    if sample_rate is None and taper_from is not None:
        raise ValueError("taper_from requires sample_rate")
    sf = _sofar()
    stream = (not isinstance(table, Table)
              and hasattr(getattr(sf, "SofaStream", None), "verify"))
    if not stream:
        sofa = to_sofa(table, sample_rate=sample_rate, taper_from=taper_from, **kwargs)
    with _output_path(path) as partial:
        if stream:
            _write_file(sf, table, partial, int(compression), sample_rate, taper_from, **kwargs)
        else:
            sf.write_sofa(str(partial), sofa, compression=int(compression))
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
