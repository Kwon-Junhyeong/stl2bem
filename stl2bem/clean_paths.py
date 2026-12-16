"""Copy a stl2bem HDF5 table without the input directories in its standard attributes."""
import argparse
from pathlib import Path

import h5py

from ._metadata import file_error, file_label, table_attribute


def copy_table(source, destination):
    """Write a new file so discarded attribute bytes cannot survive in unused HDF5 space.

    Parameters
    ----------
    source : str or Path
        A stl2bem table with self-contained datasets.
    destination : str or Path
        New HDF5 file. Custom metadata is retained and needs separate review.
    """
    destination = Path(destination)
    with h5py.File(source, "r") as src:
        if not {"p", "freqs", "doa_grid", "positions"}.issubset(src):
            raise ValueError("expected a stl2bem table")
        for name in src:
            if not isinstance(src.get(name, getlink=True), h5py.HardLink):
                raise ValueError("cannot copy linked objects")
            obj = src[name]
            if not isinstance(obj, h5py.Dataset) or obj.is_virtual or obj.external:
                raise ValueError("expected self-contained datasets")
        out = h5py.File(destination, "x")
        try:
            with out:
                for key, value in src.attrs.items():
                    out.attrs[key] = table_attribute(key, value)
                for name in src:
                    src.copy(name, out, without_attrs=True)
                    dataset = out[name]
                    for key, value in src[name].attrs.items():
                        dataset.attrs[key] = table_attribute(key, value)
        except BaseException:
            destination.unlink(missing_ok=True)
            raise


def main(argv=None):
    """Copy an HDF5 table with directory names removed from standard labels.

    Parameters
    ----------
    argv : list of str, optional
        Arguments excluding the program name. Defaults to ``sys.argv[1:]``.

    Returns
    -------
    None
    """
    parser = argparse.ArgumentParser(prog="python -m stl2bem.clean_paths", description=__doc__)
    parser.add_argument("source", help="input HDF5 table")
    parser.add_argument("destination", help="new HDF5 table (must not already exist)")
    args = parser.parse_args(argv)
    try:
        copy_table(args.source, args.destination)
    except FileExistsError:
        raise SystemExit("destination already exists, choose a new file") from None
    except OSError as exc:
        raise SystemExit(file_error(exc)) from None
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    print(f"wrote {file_label(args.destination)}. Review custom metadata before sharing.")


if __name__ == "__main__":
    main()
