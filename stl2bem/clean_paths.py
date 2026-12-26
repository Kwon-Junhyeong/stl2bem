"""Copy a stl2bem HDF5 table without the input directories in its standard attributes."""
import argparse
from pathlib import Path

import h5py

from ._metadata import file_error, file_label, table_attribute
from ._table_io import new_output


def _copy_group(source, dest, *, root=False):
    for key, value in source.attrs.items():
        dest.attrs[key] = table_attribute(key, value)
    for name in source:
        if not isinstance(source.get(name, getlink=True), h5py.HardLink):
            raise ValueError("cannot copy linked objects")
        obj = source[name]
        if root and name == "adjoint" and isinstance(obj, h5py.Group):
            _copy_group(obj, dest.create_group(name))
            continue
        if not isinstance(obj, h5py.Dataset) or obj.is_virtual or obj.external:
            raise ValueError("expected self-contained datasets")
        source.copy(name, dest, without_attrs=True)
        dataset = dest[name]
        for key, value in obj.attrs.items():
            dataset.attrs[key] = table_attribute(key, value)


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
        with new_output(destination) as path:
            with h5py.File(path, "x") as out:
                _copy_group(src, out, root=True)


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
