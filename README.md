# <img src="docs/img/stl2bem.png" width="370" alt="stl2bem">

[![PyPI](https://img.shields.io/pypi/v/stl2bem)](https://pypi.org/project/stl2bem/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24376763-blue)](https://doi.org/10.5281/zenodo.24376763)
[![tests](https://github.com/Kwon-Junhyeong/stl2bem/actions/workflows/tests.yml/badge.svg)](https://github.com/Kwon-Junhyeong/stl2bem/actions/workflows/tests.yml)

stl2bem computes microphone array transfer functions and head-related transfer functions (HRTFs)
from a closed STL mesh or STEP model and microphone coordinates. For each frequency and source
direction, it gives the magnitude and phase of the sound pressure at each microphone.

<a href="docs/img/boat-wide.png">
  <picture>
    <source media="(max-width: 650px)" srcset="docs/img/boat-mobile.png">
    <img src="docs/img/boat-wide.png" alt="STL mesh of a boat and the calculated pressure on the same hull" width="900">
  </picture>
</a>

The boat shows pressure across the whole surface. Orange marks a higher pressure magnitude
than the incident wave and dark blue a lower one. For an array, you can request just the
microphone responses.

[Quick start](#quick-start) and [validation results][validation]

## One solve per microphone at each frequency

For each microphone, the adjoint solver computes a set of surface weights at one frequency.
It reuses those weights for every source direction. The pulse responses below combine
35 such calculations for one microphone, from 100 Hz to 3.5 kHz.

<a href="docs/img/adjoint-wide.png">
  <picture>
    <source media="(max-width: 650px)" srcset="docs/img/adjoint-mobile.png">
    <img src="docs/img/adjoint-wide.png" alt="A virtual microphone on the right side of a Booster T1 head, its surface weights and its responses to a pulse from different directions" width="900">
  </picture>
</a>

The virtual microphone sits on the right side of the [Booster T1][booster] head.
The colours show the real part of the weight per unit area at 3.5 kHz.
Orange means positive and dark blue means negative. Colour intensity follows
the magnitude on a logarithmic scale.

Each trace shows the microphone response to the same pulse from a different direction.
Time runs to the right. The top and bottom traces both show sound from the front.

## Benchmarks

**Time per frequency.** Both runs used stl2bem 0.3.0 on a sphere with 5,120 triangles.
The same table required either 10,000 solves (one per direction) or 32 solves
(one per microphone).

| Solver | 10,000 solves | 32 solves | Speedup |
|---|---:|---:|---:|
| Dense GPU | 0.433 s | 0.136 s | 3.2× |
| Dense CPU | 16.6 s | 3.47 s | 4.8× |
| Iterative GPU | 78.7 s | 0.334 s | 236× |

The dense solver factors the matrix once in both cases. The iterative solver starts
from scratch for each solve. With 32 directions and 32 microphones, both approaches
took about the same time.

Timings cover assembly through table generation after warm-up.
[Hardware](docs/validation.md#performance) and [benchmark data][data]

**Accuracy.** Median absolute errors against measurements, using the same solver version.

| Measurement | stl2bem | Reference model |
|---|---:|---|
| Rigid box, level at four microphones (0.5–7 kHz) | 0.73 dB | 2.40 dB, free field |
| FABIAN, band level at the ears (0.6–3.7 kHz) | 0.55 dB | 0.59 dB, Virtual.Lab |
| KEMAR, time difference between the ears (0.25–1.5 kHz) | 4 µs | 43 µs, rigid sphere |

The box comparison fits channel responses and recording delays for both models.
FABIAN uses the processed measurements from its database. KEMAR uses no fitting.
[Measurement conditions and results][validation]

## Install

With Python 3.10 or later, install the [package](https://pypi.org/project/stl2bem/).

```bash
python -m pip install stl2bem
```

The solver supports rigid and [impedance boundaries][materials].
[Optional packages][extras] add NVIDIA GPU support, compiled CPU kernels, STEP meshing and SOFA export.

## Quick start

Four microphones sit on the lid of a [ported housing][housing].
Save [housing.stl][stl] and [mics.csv][mics] in the same directory.
Both files use millimetres. Run this code in that directory to compute the
2 kHz response from four directions and print the magnitudes for a source on +x.

```python
import stl2bem as bem

table = bem.simulate(
    "housing.stl", "mics.csv", units="mm",
    freqs=2000, azimuths=[0, 90, 180, 270]
)
p = table.response(
    frequency=2000, azimuth=0
)
print(abs(p).round(3))
```

The four values **0.904, 1.034, 1.033 and 0.904** follow the row order in `mics.csv`.
A value of 1 means the same magnitude as the incident pressure at the housing centre.
Azimuth increases from +x towards +y.

`table.p` holds complex pressures indexed by microphone, direction and frequency.
Add `out="table.h5"` to save an [HDF5 file][output] or use `bem.write_csv(table, "responses.csv")`.

For your own array, [prepare a closed surface][cad] and supply one `x,y,z` row per microphone in the CAD frame.
The [spacing example](examples/array/compare_layouts.py) compares two layouts on the same housing.

## Gallery

Select a shape to open the model or its source. Each image shows surface pressure for
one incident wave at a frequency between 2 and 8 kHz. White marks the incident
magnitude, orange a higher magnitude and dark blue a lower one.

<p>
  <a href="https://github.com/BoosterRobotics/booster_assets/tree/12a97516f57469078707afb587a5f84c1cb110d1/robots/T1"><img src="docs/img/gallery/t1.png" width="160" alt="Booster T1"></a>
  <a href="https://doi.org/10.18154/RWTH-2020-11307"><img src="docs/img/gallery/kemar.png" width="160" alt="KEMAR mannequin"></a>
  <a href="examples/devices/speaker.stl"><img src="docs/img/gallery/speaker.png" width="160" alt="Smart speaker"></a>
  <a href="examples/array/housing.stl"><img src="docs/img/gallery/housing.png" width="160" alt="Ported housing"></a>
  <a href="examples/gallery/models/boat.stl"><img src="docs/img/gallery/boat.png" width="160" alt="Boat"></a>
  <a href="examples/gallery/models/bell.stl"><img src="docs/img/gallery/bell.png" width="160" alt="Bell"></a>
  <a href="examples/gallery/models/mug.stl"><img src="docs/img/gallery/mug.png" width="160" alt="Mug"></a>
  <a href="examples/gallery/models/bottle.stl"><img src="docs/img/gallery/bottle.png" width="160" alt="Bottle"></a>
  <a href="examples/gallery/models/pipe.stl"><img src="docs/img/gallery/pipe.png" width="160" alt="Pipe"></a>
  <a href="examples/gallery/models/star.stl"><img src="docs/img/gallery/star.png" width="160" alt="Star"></a>
</p>

The T1 images use an upper-body mesh adapted from [Booster Robotics][booster] ([BSD-3-Clause](https://github.com/BoosterRobotics/booster_assets/blob/12a97516f57469078707afb587a5f84c1cb110d1/LICENSE)).
The mannequin shows simulated pressure on the KEMAR model by [H. Braren and J. Fels](https://doi.org/10.18154/RWTH-2020-11307)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

## Directivity

The source stays fixed as the Booster T1 turns. The two virtual microphones sit on
opposite sides of its head. Left and right are relative to the robot. The bottom trace
shows the current orientation. The traces above it show the preceding orientations.

<a href="docs/img/directivity-wide.gif">
  <picture>
    <source media="(max-width: 650px)" srcset="docs/img/directivity-mobile.gif">
    <img src="docs/img/directivity-wide.gif" alt="As the robot turns past a fixed source, the pulse peaks shift in time and change height at the right and left microphones" width="900">
  </picture>
</a>

For sound from the robot’s right, the pulse at the left microphone peaks 0.56 ms later
than at the right microphone. Its peak is about 37% lower.

The [direction-finding example](examples/array/t1_head.py) uses the [T1 head mesh][head] alone
and [six virtual microphones](examples/array/t1_mics.csv).

## Documentation

- [Command line and Python](docs/usage.md) and [array and cavity models](examples/devices)
- [Boundary element method](docs/method.md) and [performance benchmarks](docs/validation.md#performance)
- [Tests](tests) and [changelog](CHANGELOG.md)

## Citation

Kwon, J. *stl2bem: microphone transfer functions from STL meshes with rigid or impedance boundaries.*
Zenodo. [doi:10.5281/zenodo.24376763](https://doi.org/10.5281/zenodo.24376763) covers all versions.
[Version 0.9.0](https://doi.org/10.5281/zenodo.25731049) has its own DOI. See [CITATION.cff](CITATION.cff).

## License

[MIT](LICENSE)

[data]: https://doi.org/10.5281/zenodo.25097516
[booster]: https://github.com/BoosterRobotics/booster_assets/tree/12a97516f57469078707afb587a5f84c1cb110d1/robots/T1
[housing]: examples/array
[head]: https://raw.githubusercontent.com/BoosterRobotics/booster_assets/12a97516f57469078707afb587a5f84c1cb110d1/robots/T1/meshes/H2.STL
[extras]: docs/usage.md#optional-packages
[validation]: docs/validation.md
[materials]: docs/usage.md#surface-materials
[output]: docs/usage.md#output
[cad]: docs/usage.md#preparing-cad
[stl]: https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/v0.9.0/examples/array/housing.stl
[mics]: https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/v0.9.0/examples/array/mics.csv
