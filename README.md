# <img src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/ed0ca9c7ab1b97c41454b4d24a5c7ff0b170e07e/docs/img/stl2bem.png" width="370" alt="stl2bem">

[![PyPI](https://img.shields.io/pypi/v/stl2bem)](https://pypi.org/project/stl2bem/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24376763-blue)](https://doi.org/10.5281/zenodo.24376763)
[![tests](https://github.com/Kwon-Junhyeong/stl2bem/actions/workflows/tests.yml/badge.svg)](https://github.com/Kwon-Junhyeong/stl2bem/actions/workflows/tests.yml)

stl2bem computes microphone array transfer functions and head-related transfer
functions (HRTFs) from a closed STL mesh or STEP model and microphone coordinates.
For each source direction it gives the complex response of every microphone
across a frequency band. Use the responses for beamforming or
[direction finding](https://github.com/Kwon-Junhyeong/stl2bem/blob/adfd4ff5bc0f17701582a94955849969742efbbd/docs/usage.md#free-field-steering).

<a href="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/ed0ca9c7ab1b97c41454b4d24a5c7ff0b170e07e/docs/img/boat-wide.png">
  <picture>
    <source media="(max-width: 650px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/ed0ca9c7ab1b97c41454b4d24a5c7ff0b170e07e/docs/img/boat-mobile.png">
    <img src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/ed0ca9c7ab1b97c41454b4d24a5c7ff0b170e07e/docs/img/boat-wide.png" alt="STL mesh of a boat and the calculated pressure on the same hull" width="900">
  </picture>
</a>

The mesh and the pressure map show the same hull. Orange marks pressure
magnitudes above the incident wave and blue marks lower ones.
For a microphone array you can compute just the responses at the microphones.

[Quick start](#quick-start) and [validation results](https://github.com/Kwon-Junhyeong/stl2bem/blob/adfd4ff5bc0f17701582a94955849969742efbbd/docs/validation.md)

## Install

With Python 3.10 or later, run

```bash
python -m pip install stl2bem
```

The default installation runs on a CPU. [Optional packages](https://github.com/Kwon-Junhyeong/stl2bem/blob/adfd4ff5bc0f17701582a94955849969742efbbd/docs/usage.md#optional-packages)
add compiled CPU kernels, NVIDIA GPU support, STEP meshing and SOFA export.

## Quick start

Save [housing.stl](https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/ed0ca9c7ab1b97c41454b4d24a5c7ff0b170e07e/examples/array/housing.stl) and [mics.csv](https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/ed0ca9c7ab1b97c41454b4d24a5c7ff0b170e07e/examples/array/mics.csv)
in the same folder. Both files use millimetres. In that folder, run this code
to compute the responses of four microphones on the lid from 100 Hz to 2 kHz.

```python
import numpy as np
import stl2bem as bem

bem.simulate(
    "housing.stl", "mics.csv", units="mm",
    freqs=np.arange(100, 2100, 100),
    azimuths=np.arange(0, 360, 5),
    out="table.h5",
)

table = bem.load_table("table.h5")
print(table.p.shape)
along_x = table.spectrum(0)
bem.write_csv(table, "plus_x.csv", azimuth=0)
```

The shape is `(4, 72, 20)` in microphone, direction and frequency order.
`along_x` contains the spectrum at each microphone for a source on +x.
Its rows follow `mics.csv` and its columns follow `table.freqs` in Hz.
Each value is the total pressure relative to the incident pressure at the
phase origin. The CSV contains the same 80 samples.

For your own design, [check the microphone positions](https://github.com/Kwon-Junhyeong/stl2bem/blob/adfd4ff5bc0f17701582a94955849969742efbbd/docs/usage.md#microphone-coordinates)
before solving. The [spacing example](https://github.com/Kwon-Junhyeong/stl2bem/blob/adfd4ff5bc0f17701582a94955849969742efbbd/docs/usage.md#comparing-two-microphone-layouts)
shows how a housing resonance can change which layout gives smaller direction errors.

## Directivity

As the robot turns past a fixed source, the same pulse reaches its left and
right microphones at different times. The bottom traces show the current
orientation. Earlier orientations appear above them.

<a href="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/ed0ca9c7ab1b97c41454b4d24a5c7ff0b170e07e/docs/img/directivity-wide.gif">
  <picture>
    <source media="(max-width: 650px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/ed0ca9c7ab1b97c41454b4d24a5c7ff0b170e07e/docs/img/directivity-mobile.gif">
    <img src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/ed0ca9c7ab1b97c41454b4d24a5c7ff0b170e07e/docs/img/directivity-wide.gif" alt="As the robot turns past a fixed source, the pulse peaks shift in time and change height at the right and left microphones" width="900">
  </picture>
</a>

For sound from the robot’s right, the peak at the left microphone arrives
0.56 ms later and is about 37% lower. The simulation uses an upper-body
mesh adapted from [Booster Robotics](https://github.com/BoosterRobotics/booster_assets/tree/12a97516f57469078707afb587a5f84c1cb110d1/robots/T1) ([BSD-3-Clause](https://github.com/BoosterRobotics/booster_assets/blob/12a97516f57469078707afb587a5f84c1cb110d1/LICENSE)).

The [direction-finding example](https://github.com/Kwon-Junhyeong/stl2bem/blob/adfd4ff5bc0f17701582a94955849969742efbbd/examples/array/t1_head.py) uses the
[T1 head](https://raw.githubusercontent.com/BoosterRobotics/booster_assets/12a97516f57469078707afb587a5f84c1cb110d1/robots/T1/meshes/H2.STL) alone and [six virtual microphones](https://github.com/Kwon-Junhyeong/stl2bem/blob/adfd4ff5bc0f17701582a94955849969742efbbd/examples/array/t1_mics.csv).

## Computing many directions

At each frequency the [adjoint solver](https://github.com/Kwon-Junhyeong/stl2bem/blob/adfd4ff5bc0f17701582a94955849969742efbbd/docs/method.md#solves-per-receiver)
computes surface weights once per microphone and reuses them for all
directions. The pulse responses below combine 35 frequencies from 100 Hz to
3.5 kHz at the right microphone.

<a href="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/ed0ca9c7ab1b97c41454b4d24a5c7ff0b170e07e/docs/img/adjoint-wide.png">
  <picture>
    <source media="(max-width: 650px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/ed0ca9c7ab1b97c41454b4d24a5c7ff0b170e07e/docs/img/adjoint-mobile.png">
    <img src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/ed0ca9c7ab1b97c41454b4d24a5c7ff0b170e07e/docs/img/adjoint-wide.png" alt="A virtual microphone on the right side of a Booster T1 head, its surface weights and its responses to a pulse from different directions" width="900">
  </picture>
</a>

The colours show the real part of the weight per unit area at 3.5 kHz.
Orange is positive and blue is negative. Each trace shows the response to a
pulse from a different direction. The first and last both show the front.

## Documentation

- [STL and STEP input](https://github.com/Kwon-Junhyeong/stl2bem/blob/adfd4ff5bc0f17701582a94955849969742efbbd/docs/usage.md#preparing-cad) and [surface impedance](https://github.com/Kwon-Junhyeong/stl2bem/blob/adfd4ff5bc0f17701582a94955849969742efbbd/docs/usage.md#surface-materials)
- [Reflections from a rigid plane](https://github.com/Kwon-Junhyeong/stl2bem/blob/adfd4ff5bc0f17701582a94955849969742efbbd/docs/usage.md#reflection-from-a-rigid-plane) and [comparison with recordings](https://github.com/Kwon-Junhyeong/stl2bem/blob/adfd4ff5bc0f17701582a94955849969742efbbd/docs/usage.md#comparing-a-table-with-recordings)
- [Pressure tables](https://github.com/Kwon-Junhyeong/stl2bem/blob/adfd4ff5bc0f17701582a94955849969742efbbd/docs/usage.md#output) and [complete table timings](https://github.com/Kwon-Junhyeong/stl2bem/blob/adfd4ff5bc0f17701582a94955849969742efbbd/docs/validation.md#complete-microphone-tables)
- [Impulse responses](https://github.com/Kwon-Junhyeong/stl2bem/blob/adfd4ff5bc0f17701582a94955849969742efbbd/docs/usage.md#impulse-response) and [SOFA export](https://github.com/Kwon-Junhyeong/stl2bem/blob/adfd4ff5bc0f17701582a94955849969742efbbd/docs/usage.md#sofa-export)
- [Rigid sphere up to 24 kHz](https://github.com/Kwon-Junhyeong/stl2bem/blob/adfd4ff5bc0f17701582a94955849969742efbbd/docs/validation.md#frequency-response-up-to-24-khz) and [example models](https://github.com/Kwon-Junhyeong/stl2bem/blob/adfd4ff5bc0f17701582a94955849969742efbbd/docs/validation.md#gallery)
- [Tests and development](https://github.com/Kwon-Junhyeong/stl2bem/blob/adfd4ff5bc0f17701582a94955849969742efbbd/docs/usage.md#contributing) and [changelog](https://github.com/Kwon-Junhyeong/stl2bem/blob/adfd4ff5bc0f17701582a94955849969742efbbd/CHANGELOG.md)

## Citation

Kwon, J. *stl2bem: microphone transfer functions from STL meshes with rigid or impedance boundaries.*
[Zenodo](https://doi.org/10.5281/zenodo.24376763) lists the releases.
See [CITATION.cff](https://github.com/Kwon-Junhyeong/stl2bem/blob/adfd4ff5bc0f17701582a94955849969742efbbd/CITATION.cff).

## License

[MIT](https://github.com/Kwon-Junhyeong/stl2bem/blob/adfd4ff5bc0f17701582a94955849969742efbbd/LICENSE)
