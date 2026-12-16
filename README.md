# stl2bem

[![PyPI](https://img.shields.io/pypi/v/stl2bem)](https://pypi.org/project/stl2bem/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24376763-blue)](https://doi.org/10.5281/zenodo.24376763)
[![tests](https://github.com/Kwon-Junhyeong/stl2bem/actions/workflows/tests.yml/badge.svg)](https://github.com/Kwon-Junhyeong/stl2bem/actions/workflows/tests.yml)

stl2bem computes microphone array transfer functions and head-related transfer functions (HRTFs)
from a closed STL mesh and microphone positions. At each frequency, one adjoint boundary element
solve per microphone covers all source directions. Both rigid and [impedance boundaries](https://github.com/Kwon-Junhyeong/stl2bem/blob/40678c197e6c739fbc906fa9f91eb2f854e32e83/docs/usage.md#surface-materials)
are supported on CPUs and NVIDIA GPUs.

<a href="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/40678c197e6c739fbc906fa9f91eb2f854e32e83/docs/img/fig_pipeline.png">
  <picture>
    <source media="(min-width: 651px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/40678c197e6c739fbc906fa9f91eb2f854e32e83/docs/img/fig_pipeline.png">
    <img src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/40678c197e6c739fbc906fa9f91eb2f854e32e83/docs/img/fig_pipeline_mobile.png" alt="The STL mesh of a boat and its computed surface pressure in decibels relative to the incident pressure">
  </picture>
</a>

For four microphones on a rigid box, the median absolute level error was **0.73 dB**
across 262 directions after fitting channel responses and recording delays.
For the KEMAR mannequin, the median absolute error in interaural time difference was **4 µs**
without fitting, compared with **43 µs** for a rigid sphere model.
See the [validation results][validation] and [data and scripts on Zenodo](https://doi.org/10.5281/zenodo.25097516).

## Directivity

The arrow points towards the source of a 2 kHz plane wave. Azimuth runs from the front (−y) towards +x.
Levels are in dB relative to the incident wave.

**Robot head.** At 234°, the level at microphone 1 (blue) is **7.86 dB** higher than at microphone 2 (orange).

![Surface pressure and directional responses of the two side microphones on the robot head](https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/40678c197e6c739fbc906fa9f91eb2f854e32e83/examples/devices/head.gif)

**Smart speaker.** Microphones 1 (orange) and 4 (blue) sit on opposite sides of the ring.
The level is higher at microphone 1 at 90° and at microphone 4 at 270°.

![Surface pressure and directional responses of opposite microphones on the smart speaker](https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/40678c197e6c739fbc906fa9f91eb2f854e32e83/examples/devices/speaker.gif)

[Run the directivity calculations](https://github.com/Kwon-Junhyeong/stl2bem/tree/40678c197e6c739fbc906fa9f91eb2f854e32e83/examples#directivity)

## Install

The CPU solver requires Python 3.10 or later.

```bash
python -m pip install stl2bem
```

[Optional packages][extras] add compiled CPU kernels, GPU acceleration, CAD preparation and SOFA export.

## Quick start

Save [housing.stl](https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/40678c197e6c739fbc906fa9f91eb2f854e32e83/examples/array/housing.stl) and [mics.csv](https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/40678c197e6c739fbc906fa9f91eb2f854e32e83/examples/array/mics.csv) in the same directory and run the command there.
The four microphones sit on the lid of a [ported housing][housing]. Both files use millimetres.
This example uses double precision on the CPU.

```bash
stl2bem --stl housing.stl --units mm --mics mics.csv --fs 4000 --nfft 8 --n_az 12 --n_el 7 --backend numpy --precision double --out table.h5
```

The thin walls leave too little room for interior CHIEF points, so `CBIE only` is expected.
Read the complex pressures from the [HDF5 file](https://github.com/Kwon-Junhyeong/stl2bem/blob/40678c197e6c739fbc906fa9f91eb2f854e32e83/docs/usage.md#output) in Python.

```python
import h5py

with h5py.File("table.h5") as f:
    p = f["p"]
    print(p.shape)
    print(f"{abs(p[0, 3, -1]):.3f}")
```

The table has shape `(4, 84, 5)`. The axes are microphone, direction (12 azimuths × 7 elevations) and frequency.
For a 2 kHz wave from +x, the pressure magnitude at microphone 1 is **0.904** times
the incident pressure magnitude at the housing centre.

To compute the same table in Python, apply the mesh scale and origin shift to the microphone coordinates.

```python
import numpy as np
import stl2bem as bem

mesh = bem.build_mesh("housing.stl", units="mm", f_max=2000)
xyz = bem.load_mic_positions("mics.csv", scale=mesh.info["scale_to_m"],
                             shift=mesh.info["origin_shift"])
mics, weights, _ = bem.surface_receivers(xyz, mesh)
doa, _, _ = bem.spherical_doa_grid(12, 7)
freqs = np.linspace(0, 2000, 5)
bem.solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                freqs, doa, "python.h5", receivers=mics, receiver_elements=weights,
                backend="numpy", precision="double")
```

For your own array, [prepare a closed mesh](https://github.com/Kwon-Junhyeong/stl2bem/blob/40678c197e6c739fbc906fa9f91eb2f854e32e83/docs/usage.md#preparing-cad) and supply one `x,y,z` row per microphone
in STL units, without a header. Use `--dry_run` to check the inputs and estimate memory and time.

## Documentation

- [Usage](https://github.com/Kwon-Junhyeong/stl2bem/blob/40678c197e6c739fbc906fa9f91eb2f854e32e83/docs/usage.md) and [examples for arrays and cavities][models]
- [Boundary element method](https://github.com/Kwon-Junhyeong/stl2bem/blob/40678c197e6c739fbc906fa9f91eb2f854e32e83/docs/method.md) and [performance benchmarks](https://github.com/Kwon-Junhyeong/stl2bem/blob/40678c197e6c739fbc906fa9f91eb2f854e32e83/docs/validation.md#performance)
- [Tests](https://github.com/Kwon-Junhyeong/stl2bem/tree/40678c197e6c739fbc906fa9f91eb2f854e32e83/tests) and [changelog](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/CHANGELOG.md)

## Citation

Kwon, J. *stl2bem: microphone transfer functions from STL meshes with rigid or impedance boundaries.*
Zenodo. [doi:10.5281/zenodo.24376763](https://doi.org/10.5281/zenodo.24376763).
See [CITATION.cff](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/CITATION.cff) for citation metadata.

## License

[MIT](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/LICENSE)

[housing]: https://github.com/Kwon-Junhyeong/stl2bem/tree/40678c197e6c739fbc906fa9f91eb2f854e32e83/examples#microphone-array
[models]: https://github.com/Kwon-Junhyeong/stl2bem/tree/40678c197e6c739fbc906fa9f91eb2f854e32e83/examples#arrays-and-cavities
[extras]: https://github.com/Kwon-Junhyeong/stl2bem/blob/40678c197e6c739fbc906fa9f91eb2f854e32e83/docs/usage.md#optional-packages
[validation]: https://github.com/Kwon-Junhyeong/stl2bem/blob/40678c197e6c739fbc906fa9f91eb2f854e32e83/docs/validation.md
