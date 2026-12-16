# stl2bem

[![PyPI](https://img.shields.io/pypi/v/stl2bem)](https://pypi.org/project/stl2bem/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24376763-blue)](https://doi.org/10.5281/zenodo.24376763)
[![tests](https://github.com/Kwon-Junhyeong/stl2bem/actions/workflows/tests.yml/badge.svg)](https://github.com/Kwon-Junhyeong/stl2bem/actions/workflows/tests.yml)

stl2bem computes microphone array transfer functions and head-related transfer functions (HRTFs)
from a closed STL mesh and microphone positions. It supports rigid and impedance boundaries on
CPUs and NVIDIA GPUs. At each frequency, one adjoint boundary element solve per microphone
covers all source directions.

[![Robot head with four microphones, surface pressure at 2 kHz and the directional responses of the two side microphones](https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/main/docs/img/fig_pipeline.png)](https://github.com/Kwon-Junhyeong/stl2bem/tree/main/examples#directivity)

At 2 kHz, a wave from 234° produces a level 7.86 dB higher at mic 1 than at mic 2.
See the [direction sweeps](https://github.com/Kwon-Junhyeong/stl2bem/tree/main/examples#directivity)
and [pressure animations](https://github.com/Kwon-Junhyeong/stl2bem/tree/main/examples#gallery-models).

## Install

For a CPU run, use Python 3.10 or later.

```bash
python -m pip install stl2bem
```

[Optional packages](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/usage.md#optional-packages)
add GPU support, compiled CPU kernels, CAD preparation and SOFA export.

## Quick start

Save [housing.stl](https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/main/examples/array/housing.stl)
and [mics.csv](https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/main/examples/array/mics.csv)
in the same folder. Both files use millimetres. Run this command there to compute the response
of four microphones on the lid of a [ported housing](https://github.com/Kwon-Junhyeong/stl2bem/tree/main/examples#microphone-array).

```bash
stl2bem --stl housing.stl --units mm --mics mics.csv --fs 4000 --nfft 8 --n_az 12 --n_el 7 --out table.h5
```

The `CBIE only` message is expected for this thin housing. Check the result in Python.

```python
import h5py

with h5py.File("table.h5") as f:
    p = f["p"]
    print(p.shape)                    # (4, 84, 5)
    print(f"{abs(p[0, 3, -1]):.3f}")  # 0.904
```

The axes are microphone, direction (12 × 7 grid) and frequency (0 to 2 kHz).
The second line gives the pressure magnitude at the first microphone for a 2 kHz wave from +x,
relative to the incident pressure at the centre of the housing.

To compute the same table in Python, apply the same scale and origin shift to the mesh and microphones.

```python
import numpy as np
import stl2bem as bem

mesh = bem.build_mesh("housing.stl", units="mm", f_max=2000)
xyz = bem.load_mic_positions(
    "mics.csv", scale=mesh.info["scale_to_m"], shift=mesh.info["origin_shift"]
)
mics, weights, _ = bem.surface_receivers(xyz, mesh)
doa, _, _ = bem.spherical_doa_grid(12, 7)
freqs = np.linspace(0, 2000, 5)
bem.solve_table(
    mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
    freqs, doa, "python.h5", receivers=mics, receiver_elements=weights,
)
```

For your own array, [prepare a closed surface](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/usage.md#preparing-cad)
and list one `x,y,z` row per microphone in STL units, without a header. Add `--dry_run` to check
the inputs and estimate memory and time. The defaults are plane waves and a rigid surface.
For point sources, set `--source_distance` in metres. You can assign
[surface impedance](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/usage.md#surface-materials)
to the whole body or selected triangles.

## Validation

On a rigid box with four microphones, the median absolute level error was **0.73 dB** after
fitting channel responses and recording delays. On KEMAR, the median absolute error in
interaural time difference was **4 µs** without fitting, compared with 43 µs for a rigid sphere.
The [validation results](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/validation.md)
also cover the exact sphere solution, bempp-cl and a 202,800-element matrix-free solve.
[Data and scripts](https://doi.org/10.5281/zenodo.25097516) are on Zenodo.

## Documentation

| Resource | Contents |
|---|---|
| [Usage](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/usage.md) | CAD preparation, [HDF5 and SOFA output](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/usage.md#output), phase convention and [localization error](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/usage.md#localization-error-of-a-table) |
| [Method](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/method.md) | boundary conditions, surface microphones, adjoint solves and [accuracy guidelines](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/method.md#accuracy-guidelines) |
| [Validation](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/validation.md) | measurements, numerical checks, convergence, time and memory |
| [Examples](https://github.com/Kwon-Junhyeong/stl2bem/tree/main/examples) | [arrays and cavities](https://github.com/Kwon-Junhyeong/stl2bem/tree/main/examples#arrays-and-cavities), gallery, absorptive pad, rigid sphere, bempp-cl cross-check and benchmarks |
| [Tests](https://github.com/Kwon-Junhyeong/stl2bem/tree/main/tests) | CPU and GPU regression tests |
| [Changelog](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/CHANGELOG.md) | changes by version |

## Citation

Kwon, J. stl2bem: microphone transfer functions from STL meshes with rigid or impedance boundaries. Zenodo.
[doi:10.5281/zenodo.24376763](https://doi.org/10.5281/zenodo.24376763). The metadata are in
[CITATION.cff](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/CITATION.cff).

## License

MIT (see [LICENSE](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/LICENSE)).
