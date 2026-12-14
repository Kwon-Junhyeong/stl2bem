# stl2bem

[![PyPI](https://img.shields.io/pypi/v/stl2bem)](https://pypi.org/project/stl2bem/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24376763.svg)](https://doi.org/10.5281/zenodo.24376763)
[![tests](https://github.com/Kwon-Junhyeong/stl2bem/actions/workflows/tests.yml/badge.svg)](https://github.com/Kwon-Junhyeong/stl2bem/actions/workflows/tests.yml)

stl2bem computes the transfer functions of microphones on a rigid body with the boundary element method (BEM): the
pressure at each microphone for sound from every direction of a grid, over frequency, as used for direction finding,
beamforming and array design (for the two ears, the head-related transfer functions). From a closed STL mesh and the
microphone positions it solves once per microphone instead of once per direction, for plane waves or point sources,
on a CPU or an NVIDIA GPU, and writes HDF5 or SOFA files.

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

Plane waves passing six objects modeled in Fusion (3,800 to 12,000 triangles each): real part of the total
pressure on a slice through each object, over one period.

On a rigid sphere the computed field differs from the exact solution by a median 8.6 × 10⁻⁴ of the incident
amplitude, on the six objects above it agrees with the independent BEM library bempp-cl to 0.01-0.4 % (median), and
a sphere of 202,800 elements, whose matrix alone would take 330 GB, was solved matrix-free with a GPU memory pool
peak of 0.74 GB. Conditions and further results:
[docs/validation.md](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/validation.md).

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

`mics.csv` has one `x, y, z` row per microphone, in the STL units; each microphone is moved to the closest point of
the surface. Without `--source_distance` the sources are plane waves (far field). The dry run prints the distance
2D²/λ beyond which that holds for your body; closer sources need `--source_distance`. It also estimates the
memory and the run time. `stl2bem --help` lists all options.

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

**Preparing CAD.** The solver needs one closed, consistently oriented surface; `stl2bem-prep` merges the overlapping
parts of a CAD assembly into one ([usage](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/usage.md#preparing-cad)).

**Output.** One HDF5 file per body holds the total pressure `p[microphone, direction, frequency]` relative to the
incident wave at the origin, in the phase convention of an STFT; `--sofa` also writes a SOFA file
([usage](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/usage.md#output)).

## Documentation

| path | contents |
|---|---|
| [docs/usage.md](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/usage.md) | pressure around the body, analysis of a table, preparing CAD, output format and phase convention |
| [docs/method.md](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/method.md) | users and design, equations, CHIEF points, microphones on the surface, solves per microphone, iterative solver, Burton-Miller option, accuracy guidelines, memory and time |
| [docs/validation.md](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/validation.md) | every result with its conditions: gallery, rigid sphere, edges and vertices, CHIEF points, bempp-cl, performance |
| [examples](https://github.com/Kwon-Junhyeong/stl2bem/tree/main/examples) | gallery, rigid-sphere validation, bempp-cl cross-check, benchmark; each writes the numbers it reports |
| `tests/` | CPU tests run by continuous integration; `test_gpu.py` runs where a GPU is available |
| [CHANGELOG.md](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/CHANGELOG.md) | the changes of each version |

What limits the accuracy of a table (element size, a closed surface, thin plates, sharp resonances, microphones near
edges) is listed in the
[accuracy guidelines](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/method.md#accuracy-guidelines).

## Citation

Kwon, J. stl2bem: transfer functions of microphones on rigid bodies from STL meshes. Zenodo.
[doi:10.5281/zenodo.24376763](https://doi.org/10.5281/zenodo.24376763). The metadata are in
[CITATION.cff](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/CITATION.cff).

## License

MIT (see [LICENSE](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/LICENSE)).
