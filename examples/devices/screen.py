"""Measure the change in pressure ratio when a rigid screen gets wider."""
import json
from pathlib import Path

import numpy as np

import stl2bem as bem
from stl2bem.shapes import box


def screen(n, width):
    """Make a rigid screen centred between the microphones, in metres."""
    vertices, faces = box(.006, width, .114, (1, n, 3 * n // 4))
    return bem.mesh_from_arrays(vertices, faces)


def main():
    folder = Path("screen")
    folder.mkdir()
    levels = [(screen(n, .130), screen(n, .150)) for n in (8, 12, 16)]
    study = bem.check_design(
        levels, np.arange(500., 4001., 500.), bem.direction_grid(np.arange(0, 360, 5)),
        folder / "study", receivers=[[-.036, 0, 0], [.036, 0, 0]],
        threshold_db=.25, floor=.01, max_checks=0, report=False,
    )
    first, second = study.tables
    options = dict(checks=[second], microphone=2, reference=1, limit_db=.25, floor=.01,
                   meshes=levels[2], directory=folder / "checks")
    initial = bem.refine_limits(*first, **options, check_frequencies=[1000])
    row = initial["microphones"][0]
    print(f"At 1000 Hz, {row['withdrawn']} earlier violations were withdrawn.")
    print("Next frequency in Hz:", initial["next_hz"])

    result = bem.refine_limits(*first, **options, resume=True)
    print("Ratio increase limit:", result["status"])
    print("Checked on all three pairs in Hz:", result["checked_hz"])
    (folder / "result.json").write_text(json.dumps(result, indent=2), encoding="utf8")

    # At 55 degrees both pressures fall, by different amounts.
    sample = dict(frequency=4000, floor=.01)
    changes = bem.design_changes(*first, **sample)
    for r in changes:
        if r["source"] == 12:
            print(f"Mic {r['microphone']}: {r['change_db']:+.2f} dB")
    ratios = bem.pressure_ratios(*first, microphone=2, reference=1, **sample)
    for r in ratios:
        if r["source"] == 12:
            print(f"Mic 2 relative to mic 1: {r['change_db']:+.2f} dB")


if __name__ == "__main__":
    main()
