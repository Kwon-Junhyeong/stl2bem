"""Compare two microphone spacings across frequency grids and mesh resolutions."""
from pathlib import Path

import numpy as np

import stl2bem as bem
from stl2bem.analysis import azimuth_ring, doa_error, free_field


def main():
    folder = Path(__file__).resolve().parent
    original = bem.load_mic_positions(folder / "mics.csv")
    wider = original.copy()
    wider[:, 1] = np.sign(original[:, 1]) * 16

    azimuths = np.arange(0, 360, 5)
    grid = azimuth_ring(720)
    freqs = [500, 800, 1000, 1500, 2000]
    print("SRP-PHAT with free-field steering, mean absolute azimuth error (degrees)")
    print("Triangles   Row spacing   Four tones   With 800 Hz")
    for edge in (None, 9):
        table = bem.simulate(folder / "housing.stl", np.vstack([original, wider]), units="mm",
                             freqs=freqs, azimuths=azimuths, max_edge=edge, backend="numpy")
        for i, mics in enumerate((original, wider)):
            body = table.select(receivers=slice(i * len(mics), (i + 1) * len(mics)))
            spacing = np.ptp(mics[:, 1])
            errors = []
            for sample in (body.select(freqs=[0, 2, 3, 4]), body):
                result = doa_error(sample, free_field(sample, doa=grid))
                errors.append(np.abs(result["azimuth_error"]).mean())
            print(f"{table.attrs['n_full_mesh']:9d}   {spacing:8g} mm   "
                  f"{errors[0]:10.2f}   {errors[1]:11.2f}")


if __name__ == "__main__":
    main()
