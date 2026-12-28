"""Compare azimuth estimates with and without the Booster T1 head surface."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

import stl2bem as bem
from stl2bem.analysis import doa_error, free_field


HEAD_SHA256 = "9cbf4fe83a721c809de65b1f0d0a379314f4523f7e2f8af7f0edc27c2ce385aa"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path, help="Booster T1 head STL in metres")
    args = parser.parse_args()
    try:
        digest = hashlib.sha256(args.mesh.read_bytes()).hexdigest()
    except OSError:
        parser.error("cannot read the head STL")
    if digest != HEAD_SHA256:
        parser.error("use the H2.STL mesh linked under Directivity in the main README")
    mics = Path(__file__).with_name("t1_mics.csv")
    table = bem.simulate(args.mesh, mics, units="m", max_edge=0.028, freqs=[500, 1000, 1500, 2000],
                         azimuths=np.arange(360), recenter="none")
    observed = table.select(doa=slice(1, None, 2))
    head = table.select(doa=slice(None, None, 2))
    print("Absolute azimuth error (deg)")
    print("Steering        Mean   95th pct   Maximum")
    for label, steering in (("Free field", free_field(head)), ("T1 head", head)):
        result = doa_error(observed, steering)
        err = np.abs(result["azimuth_error"])
        print(f"{label:12} {err.mean():7.2f} {np.percentile(err, 95):10.2f} {err.max():9.2f}")


if __name__ == "__main__":
    main()
