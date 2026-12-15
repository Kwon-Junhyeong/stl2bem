# stl2bem

[![PyPI](https://img.shields.io/pypi/v/stl2bem)](https://pypi.org/project/stl2bem/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24376763.svg)](https://doi.org/10.5281/zenodo.24376763)
[![tests](https://github.com/Kwon-Junhyeong/stl2bem/actions/workflows/tests.yml/badge.svg)](https://github.com/Kwon-Junhyeong/stl2bem/actions/workflows/tests.yml)

stl2bem computes microphone array transfer functions and head-related transfer functions (HRTFs) from a
closed STL mesh and microphone positions. Use it to compare array layouts, design beamformers and test
direction finding in free space. The body is rigid by default. You can assign
[surface impedance](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/usage.md#surface-materials)
to the whole body or selected triangles.

The boundary element method (BEM) accounts for sound scattering by the body. At each frequency, one adjoint
solve per microphone covers all directions for plane waves or point sources. The solver runs on a CPU or
NVIDIA GPU and writes HDF5 or SOFA files.

![stl2bem: an STL triangle mesh in, the sound pressure on its surface out](https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/main/docs/img/fig_pipeline.png)

<table>
<tr>
<td width="33%"><img src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/main/docs/img/gallery_star.gif" alt="star, 4 kHz"></td>
<td width="33%"><img src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/main/docs/img/gallery_boat.gif" alt="toy boat, 3 kHz"></td>
<td width="33%"><img src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/main/docs/img/gallery_mug.gif" alt="mug, 2.5 kHz"></td>
</tr>
<tr>
<td align="center">star, 4 kHz</td><td align="center">toy boat, 3 kHz</td><td align="center">mug, 2.5 kHz</td>
</tr>
<tr>
<td><img src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/main/docs/img/gallery_bottle.gif" alt="wine bottle, 144 Hz"></td>
<td><img src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/main/docs/img/gallery_bell.gif" alt="bell, 2.5 kHz"></td>
<td><img src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/main/docs/img/gallery_pipe.gif" alt="elbow pipe, 1.4 kHz"></td>
</tr>
<tr>
<td align="center">wine bottle, 144 Hz</td><td align="center">bell, 2.5 kHz</td><td align="center">elbow pipe, 1.4 kHz</td>
</tr>
</table>

The animations show the real part of the total pressure over one period as a plane wave passes each object.

For four microphones on a rigid box, the median absolute level difference from measurements was 0.73 dB after
fitting channel responses and recording delays. For KEMAR, the median absolute error in interaural time difference was
4 µs without fitting. The [validation results](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/validation.md)
also cover the exact sphere solution, bempp-cl and a 202,800-element matrix-free solve.
[Data and scripts](https://doi.org/10.5281/zenodo.25097516) are available on Zenodo.

## Install

```bash
pip install stl2bem                  # NumPy, SciPy, h5py (CPU)
pip install "stl2bem[prep,sofa]"     # optional: merging CAD parts, SOFA export
pip install "stl2bem[numba]"         # optional: compiled CPU products of the iterative solver
pip install cupy-cuda12x             # optional GPU backend; pick the CuPy package of your CUDA version
```

The examples and figures need the repository: `git clone https://github.com/Kwon-Junhyeong/stl2bem`.

## Quick start

```bash
stl2bem --stl device.stl --units mm --mics mics.csv --out out/ --dry_run   # check mesh, microphones, resources
stl2bem --stl device.stl --units mm --mics mics.csv --out out/             # 0-8 kHz, 1-degree direction grid
stl2bem --stl device.stl --units mm --mics mics.csv --out out/ --source_distance 0.5   # sources 0.5 m away
```

`mics.csv` has one `x, y, z` row per microphone in STL units. Each microphone is projected onto the surface.
The default source is a plane wave. For nearby sources, set `--source_distance` in metres. The dry run
estimates memory, run time and the far-field distance (2D²/λ). See `stl2bem --help` for all options.

From Python:

```python
import numpy as np
from stl2bem import build_mesh, surface_receivers, solve_table, spherical_doa_grid

mesh = build_mesh("device.stl", units="mm", recenter="none")
mics, weights, _ = surface_receivers(np.loadtxt("mics.csv", delimiter=",") / 1000, mesh)
doa, az, el = spherical_doa_grid(360, 19)                 # 1 deg azimuth, 10 deg elevation
freqs = np.linspace(0, 4000, 129)
solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas, freqs, doa, "table.h5",
            receivers=mics, receiver_elements=weights)
```

**Preparing CAD.** The solver needs one closed, consistently oriented surface. `stl2bem-prep` merges the overlapping
parts of a CAD assembly into one ([usage](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/usage.md#preparing-cad)).

**Output.** One HDF5 file per body holds the total pressure `p[microphone, direction, frequency]` relative to the
incident wave at the origin, in the phase convention of an STFT. `--sofa` also writes a SOFA file
([usage](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/usage.md#output)).

## Documentation

| Resource | Contents |
|---|---|
| [Usage](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/usage.md) | CAD preparation, output format, phase convention and [localization error](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/usage.md#localization-error-of-a-table) |
| [Method](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/method.md) | boundary conditions, surface microphones, adjoint solves and [accuracy guidelines](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/method.md#accuracy-guidelines) |
| [Validation](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/validation.md) | measurements, numerical checks, convergence, time and memory |
| [Examples](https://github.com/Kwon-Junhyeong/stl2bem/tree/main/examples) | gallery, absorptive pad, rigid sphere, bempp-cl cross-check and benchmarks |
| [Tests](https://github.com/Kwon-Junhyeong/stl2bem/tree/main/tests) | CPU and GPU regression tests |
| [Changelog](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/CHANGELOG.md) | changes by version |

## Citation

Kwon, J. stl2bem: microphone transfer functions from STL meshes with rigid or impedance boundaries. Zenodo.
[doi:10.5281/zenodo.24376763](https://doi.org/10.5281/zenodo.24376763). The metadata are in
[CITATION.cff](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/CITATION.cff).

## License

MIT (see [LICENSE](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/LICENSE)).
