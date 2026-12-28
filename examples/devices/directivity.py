"""Save the complex horizontal response of a head or speaker array at 5 degree intervals."""
import argparse
from pathlib import Path

import numpy as np

import stl2bem as bem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["head", "speaker"])
    parser.add_argument("--out", type=Path, required=True, help="new HDF5 file")
    parser.add_argument("--backend", choices=["auto", "numpy", "cupy"], default="auto")
    args = parser.parse_args()

    folder = Path(__file__).resolve().parent
    table = bem.simulate(folder / f"{args.model}.stl", folder / f"{args.model}.csv",
                         units="mm", recenter="none", azimuths=np.arange(0, 360, 5),
                         freqs=np.arange(100, 2100, 100), backend=args.backend, out=args.out)
    # Azimuth increases from +x towards +y. The head faces -y.
    print("Frequency (Hz) and pressure magnitude per microphone for a source on -y")
    for hz, row in zip(table.freqs, abs(table.spectrum(270)).T):
        print(f"{hz:4.0f}", *row.round(4))


if __name__ == "__main__":
    main()
