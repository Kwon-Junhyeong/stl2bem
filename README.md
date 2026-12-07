# stl2bem

[![PyPI](https://img.shields.io/pypi/v/stl2bem)](https://pypi.org/project/stl2bem/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24376763.svg)](https://doi.org/10.5281/zenodo.24376763)
[![tests](https://github.com/Kwon-Junhyeong/stl2bem/actions/workflows/tests.yml/badge.svg)](https://github.com/Kwon-Junhyeong/stl2bem/actions/workflows/tests.yml)

stl2bem computes the transfer functions of microphones on a rigid body: the response of each microphone to sound from
every direction of a grid, over frequency, the table that direction finding, beamforming and array design compare
recordings with (for the two ears, the head-related transfer functions). From the body's CAD model, a closed STL mesh,
and the microphone positions, it solves the boundary element method (BEM) once per microphone instead of once per
direction, without modelling a source at the microphone, for plane waves or point sources. It runs on a CPU or an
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

Plane waves passing six objects modeled in Fusion (3,800 to 12,000 triangles each): real part of the total
pressure on a slice through each object, over one period. Surface pressure and cavity resonances of the same
objects are in [docs/validation.md](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/validation.md#gallery).

On a rigid sphere the computed field differs from the exact solution by a median 8.6 × 10⁻⁴ of the incident
amplitude, and on six CAD objects it agrees with the independent BEM library bempp-cl to 0.01-0.4 % (median).

- **Microphone transfer functions from CAD.** An STL and microphone coordinates in, the total pressure p[microphone,
  direction, frequency] out, in the phase convention of an STFT.
- **CBIE with CHIEF points** against the interior resonances of a closed body; Burton-Miller as an experimental
  option.
- **Exact singular integration and microphones on the surface**, second-order convergent on a rigid sphere, with the
  solid angle of the surface at edges and vertices taken into account.
- **One adjoint solve per microphone** (when there are fewer microphones than directions): the receiver operator of
  the CHIEF least-squares system, the minimum-norm adjoint solution, from one factorization per frequency on a GPU
  (CuPy) or a CPU (NumPy and SciPy), or matrix-free by LSQR or GMRES; each direction then costs one product.

## Install

```bash
pip install stl2bem                  # NumPy, SciPy, h5py (CPU)
pip install "stl2bem[prep,sofa]"     # optional: merging CAD parts, SOFA export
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

The pressure on a plane through the body, as in the gallery above:

```python
from stl2bem.viz import plane_grid, field_on_points
pts, shape = plane_grid(center=(0, 0, 0), u=(1, 0, 0), v=(0, 0, 1), half=(0.2, 0.2), n=(241, 241))
field = field_on_points(mesh, 2000.0, doa=(1, 0, 0), points=pts).reshape(shape)   # NaN inside the body
```

The localization error that the body causes for a free-field SRP-PHAT:

```python
from stl2bem.analysis import load_table, free_field, doa_error, summarize
body = load_table("table.h5", elevations=[0])
print(summarize(doa_error(body, free_field(body), band=(300, 3000), method="srp-phat", search="azimuth")))
```

## Preparing CAD

The solver needs one closed, consistently oriented surface. A single solid exported from CAD usually is one; an
assembly usually is not, because its parts overlap. `stl2bem-prep` merges the parts:

```bash
stl2bem-prep chassis.stl board.stl battery.stl --pitch 8 --units mm --out body.stl
```

It voxelizes the parts (pitch = element size), fills enclosed cavities and extracts a closed surface. Features
smaller than the pitch disappear and thin plates become one pitch thick; `--align_z` keeps a flat microphone board
flat. In Fusion, set the maximum edge length of the STL export to about λ/6 at the highest frequency; the mesh
report prints the frequency limit from the longest element edge and warns when some elements are larger than λ/6
at the highest frequency.

## Output

One HDF5 file per body:

| dataset | shape | meaning |
|---|---|---|
| `p` | (R, D, F) complex64 | total pressure at receiver r for source d at frequency f, relative to the incident pressure at the origin |
| `doa_grid` | (D, 3) | unit vectors towards the sources; az x el grids are stored az-major (`i_az * n_el + i_el`) |
| `source_positions` | (D, 3) | point sources only: their positions (m) |
| `freqs` | (F,) | Hz |
| `positions` | (R, 3) | where `p` is evaluated (m, mesh frame); `centroids` is an older name for the same array |
| `chief_points` | (N_c, 3) | only when CHIEF is used: the interior points |
| `solver_krylov`, `solver_iterations`, `solver_residual`, `solver_products`, `solver_converged`, `solver_chief_residual` | (F,) | `--solver iterative` only: method, iterations, final residual estimate, products, convergence and CHIEF probe residual per frequency |

Attributes hold the mesh report, the solver options and the convention. `--sofa` (or
`python -m stl2bem.sofa table.h5`) also writes the table as a SOFA file (AES69, GeneralTF).

**Convention.** e^{+jωt}, incident wave exp(+jk d⋅r). For a source signal s(t) from direction d, the FFT/STFT bin
(usual e^{-jωt} kernel) at microphone m is S(ω)⋅p[m, d, ω], so tables and FFT-domain signals combine directly
without conjugation. The phase reference is the center of the bounding box (`--recenter bbox`); `--recenter none`
keeps the CAD origin.

## Results

**Rigid sphere against the exact solution.**

![Rigid sphere: real part of the exact field, of the stl2bem field and their difference on a plane through the center](https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/main/docs/img/readme_sphere_field.png)

A rigid sphere with 5,120 elements at ka = 3.7: the median difference from the exact series solution is 8.6 × 10⁻⁴
of the incident amplitude ([examples/validation_sphere](https://github.com/Kwon-Junhyeong/stl2bem/tree/main/examples/validation_sphere)).

**Surface pressure against the element size.**

<img src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/main/docs/img/readme_sphere_convergence.png" width="570" alt="Mean error of the surface pressure of a rigid sphere against the element size, earlier solver and stl2bem, at 500 Hz and 2 kHz">

On a rigid sphere the surface error falls with the square of the element size, and 320 elements are more
accurate than the earlier solver with 5,120. The earlier solver is the unreleased code stl2bem grew from: it took
the kernel at each element's centroid and gave each microphone the value of the nearest element centroid
(`--integration centroid --receivers snap` reproduces its tables).

**Six CAD objects.** The gallery at the top: plane waves passing six objects modeled in Fusion (3,800 to
12,000 triangles each), the real part of the total pressure on a slice through each object over one period
([examples/gallery](https://github.com/Kwon-Junhyeong/stl2bem/tree/main/examples/gallery)).

**Against bempp-cl.**

<img src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/main/docs/img/readme_crosscheck.png" width="640" alt="Median difference from bempp-cl on the six gallery slices, and the surface level of stl2bem against bempp-cl">

The six meshes solved again with [bempp-cl](https://github.com/bempp/bempp-cl), which uses a different formulation
(Burton-Miller, linear elements): the fields differ by 0.01-0.4 % (median), and the resonance frequencies by at most
0.5 % (wine bottle 144.66 Hz against 145.35 Hz, elbow pipe 1,447.0 Hz against 1,448.0 Hz)
([examples/crosscheck_bempp](https://github.com/Kwon-Junhyeong/stl2bem/tree/main/examples/crosscheck_bempp)).

**Time and memory.** The dense matrix sets the mesh size: with CHIEF points about 0.7 GB + 8 bytes × N² of GPU
memory or 0.5 GB + 40 bytes × N² of RAM for N elements, plus the block of directions solved at once; Burton-Miller
needs 8 bytes × N² more on the GPU. Time grows as N³; 24,300 elements take 5.1 GB. On one GPU one frequency with
65,160 directions takes 0.17 s for 4,800 elements and 0.84 s for 10,800, and a desktop CPU takes 5.7 s for 4,800;
version 0.1.1 took 2.6 s, 15 s and 106 s on the same machine
([examples/benchmark](https://github.com/Kwon-Junhyeong/stl2bem/tree/main/examples/benchmark)).
`--solver iterative` solves to a tolerance without storing the matrix (LSQR on the same least-squares system, or
GMRES on the surface equation alone for thin-walled bodies), and memory then grows as N instead of N²: a rigid sphere
of 202,800 elements, whose matrix alone would take 330 GB, took 42 s per frequency (8 microphones, 6,840 directions)
with a GPU memory pool peak of 0.74 GB and a mean error of 5.0 × 10⁻⁵ against the series solution at ka = π. Every
iteration still costs O(N²) operations, and a fast multipole method is not implemented. The dry run prints the
estimate for the chosen backend before a run.

Convergence, resonances and timings in detail: [docs/validation.md](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/validation.md).

## Documentation

| path | contents |
|---|---|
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
