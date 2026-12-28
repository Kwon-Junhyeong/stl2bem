# stl2bem

[![PyPI](https://img.shields.io/pypi/v/stl2bem)](https://pypi.org/project/stl2bem/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24376763-blue)](https://doi.org/10.5281/zenodo.24376763)
[![tests](https://github.com/Kwon-Junhyeong/stl2bem/actions/workflows/tests.yml/badge.svg)](https://github.com/Kwon-Junhyeong/stl2bem/actions/workflows/tests.yml)

stl2bem predicts how the shape of a device or a head affects the sound at each microphone.
From a closed STL mesh or STEP model and microphone coordinates, it computes microphone
array transfer functions or head-related transfer functions (HRTFs). Each entry gives
the amplitude and phase at one microphone for a given source direction and frequency.

The boat shows the pressure over a whole surface. For an array, you can request just the
microphone responses. On dense direction grids, one adjoint boundary element solve per
microphone and frequency covers all source directions.

<a href="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/v0.6.0/docs/img/fig_pipeline.png">
  <picture>
    <source media="(min-width: 651px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/v0.6.0/docs/img/fig_pipeline.png">
    <img src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/v0.6.0/docs/img/fig_pipeline_mobile.png" alt="The STL mesh of a boat and its computed surface pressure in decibels relative to the incident pressure">
  </picture>
</a>

For four microphones on a rigid box, the median absolute level error was **0.73 dB**
across 262 directions after fitting channel responses and recording delays.
For the KEMAR mannequin, the median absolute error in interaural time difference was **4 µs**
without fitting, compared with **43 µs** for a rigid sphere model.
See the [validation results][validation] and [data and scripts on Zenodo](https://doi.org/10.5281/zenodo.25097516).

## Install

With Python 3.10 or later, install the [package](https://pypi.org/project/stl2bem/).

```bash
python -m pip install stl2bem
```

The solver supports rigid and [impedance boundaries][materials].
[Optional packages][extras] add NVIDIA GPU support, compiled CPU kernels, STEP meshing and SOFA export.

## Quick start

Four microphones sit on the lid of a [ported housing][housing].
Download [housing.stl][stl] and [mics.csv][mics] to the same directory.
Both files use millimetres. Run this code in that directory with stl2bem 0.8.0 or later.

The example computes the response to a 2 kHz plane wave from four directions.
It prints the pressure magnitudes for a source on the +x axis (0°).

```python
import stl2bem as bem

table = bem.simulate(
    "housing.stl", "mics.csv", units="mm",
    freqs=2000, azimuths=[0, 90, 180, 270]
)
p = table.response(frequency=2000, azimuth=0)
print(abs(p).round(3))
```

The four values **0.904, 1.034, 1.033 and 0.904** follow the row order in `mics.csv`.
A value of 1 means the same magnitude as the incident pressure at the housing centre.
Azimuth increases from +x towards +y.

`table.p` holds complex pressures indexed by microphone, direction and frequency.
Add `out="table.h5"` to save an [HDF5 file][output] or use `bem.write_csv(table, "responses.csv")`.

For your own array, [prepare a closed surface][cad] and supply one `x,y,z` row per microphone in the CAD frame.
To compare microphone spacings, run `python compare_layouts.py` in
[`examples/array`](https://github.com/Kwon-Junhyeong/stl2bem/tree/681c3f796acbb48beed88ec1f1221ca583b9f12c/examples/array)
in the source tree.

## Directivity

The arrow points towards the source of a 2 kHz plane wave.
In these plots, 0° is the front (−y) and 90° is +x, the direction used above.
The curves show the level at each microphone in dB relative to the incident wave.

**Robot head.** At 234°, the level at microphone 1 (blue) is **7.86 dB** higher than at microphone 2 (orange).

![Surface pressure and directional responses of the two side microphones on the robot head](https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/v0.6.0/examples/devices/head.gif)

**Smart speaker.** Microphones 1 (orange) and 4 (blue) sit on opposite sides of the ring.
The level is higher at microphone 1 at 90° and at microphone 4 at 270°.

![Surface pressure and directional responses of opposite microphones on the smart speaker](https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/v0.6.0/examples/devices/speaker.gif)

[Run the directivity calculations](https://github.com/Kwon-Junhyeong/stl2bem/tree/681c3f796acbb48beed88ec1f1221ca583b9f12c/examples#directivity)

[Estimate source azimuth with virtual microphones on a Booster T1 head](https://github.com/Kwon-Junhyeong/stl2bem/tree/681c3f796acbb48beed88ec1f1221ca583b9f12c/examples#booster-t1-head)

## Documentation

- [Command line and Python](https://github.com/Kwon-Junhyeong/stl2bem/blob/681c3f796acbb48beed88ec1f1221ca583b9f12c/docs/usage.md) and [examples for arrays and cavities][models]
- [Boundary element method](https://github.com/Kwon-Junhyeong/stl2bem/blob/681c3f796acbb48beed88ec1f1221ca583b9f12c/docs/method.md) and [performance benchmarks](https://github.com/Kwon-Junhyeong/stl2bem/blob/681c3f796acbb48beed88ec1f1221ca583b9f12c/docs/validation.md#performance)
- [Tests](https://github.com/Kwon-Junhyeong/stl2bem/tree/681c3f796acbb48beed88ec1f1221ca583b9f12c/tests) and [changelog](https://github.com/Kwon-Junhyeong/stl2bem/blob/681c3f796acbb48beed88ec1f1221ca583b9f12c/CHANGELOG.md)

## Citation

Kwon, J. *stl2bem: microphone transfer functions from STL meshes with rigid or impedance boundaries.*
Zenodo. [doi:10.5281/zenodo.24376763](https://doi.org/10.5281/zenodo.24376763).
See [CITATION.cff](https://github.com/Kwon-Junhyeong/stl2bem/blob/681c3f796acbb48beed88ec1f1221ca583b9f12c/CITATION.cff) for citation metadata.

## License

[MIT](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/LICENSE)

[housing]: https://github.com/Kwon-Junhyeong/stl2bem/tree/681c3f796acbb48beed88ec1f1221ca583b9f12c/examples#microphone-array
[models]: https://github.com/Kwon-Junhyeong/stl2bem/tree/681c3f796acbb48beed88ec1f1221ca583b9f12c/examples#arrays-and-cavities
[extras]: https://github.com/Kwon-Junhyeong/stl2bem/blob/681c3f796acbb48beed88ec1f1221ca583b9f12c/docs/usage.md#optional-packages
[validation]: https://github.com/Kwon-Junhyeong/stl2bem/blob/681c3f796acbb48beed88ec1f1221ca583b9f12c/docs/validation.md
[materials]: https://github.com/Kwon-Junhyeong/stl2bem/blob/681c3f796acbb48beed88ec1f1221ca583b9f12c/docs/usage.md#surface-materials
[output]: https://github.com/Kwon-Junhyeong/stl2bem/blob/681c3f796acbb48beed88ec1f1221ca583b9f12c/docs/usage.md#output
[cad]: https://github.com/Kwon-Junhyeong/stl2bem/blob/681c3f796acbb48beed88ec1f1221ca583b9f12c/docs/usage.md#preparing-cad
[stl]: https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/v0.6.0/examples/array/housing.stl
[mics]: https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/v0.6.0/examples/array/mics.csv
