"""Compare azimuth errors for two microphone row spacings on the same lid."""
from pathlib import Path

import numpy as np

import stl2bem as bem
from stl2bem.analysis import azimuth_ring, doa_error, free_field


def main():
    folder = Path(__file__).resolve().parent
    original = bem.load_mic_positions(folder / "mics.csv")
    wider = original.copy()
    wider[:, 1] = np.sign(original[:, 1]) * 16  # y = +/-16 mm, 6 mm from each long edge

    azimuths = np.arange(0, 360, 5)
    table = bem.simulate(folder / "housing.stl", np.vstack([original, wider]), units="mm",
                         freqs=[500, 1000, 1500, 2000], azimuths=azimuths, backend="numpy")
    grid = azimuth_ring(720)
    step = 360 / len(grid)

    layouts = []
    for i, mics in enumerate((original, wider)):
        body = table.select(receivers=slice(i * len(mics), (i + 1) * len(mics)))
        layouts.append((body, free_field(body, doa=grid), np.ptp(mics[:, 1])))

    print("SRP-PHAT with free-field steering, absolute azimuth error (deg)")
    print("Frequencies (Hz)      Row spacing    Mean   95th pct   Maximum")
    for band in (None, (2000, 2000)):
        label = "500, 1000, 1500, 2000" if band is None else "2000"
        for body, steering, spacing in layouts:
            result = doa_error(body, steering, band=band, method="srp-phat", search="azimuth")
            # Source and search azimuths are multiples of the search step.
            error = np.rint(abs(result["azimuth_error"]) / step) * step
            print(f"{label:22} {spacing:6g} mm    {error.mean():6.2f} "
                  f"{np.percentile(error, 95):10.2f} {error.max():9.2f}")


if __name__ == "__main__":
    main()
