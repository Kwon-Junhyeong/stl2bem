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
- **CBIE with CHIEF points** against the interior resonances of a closed body; Burton-Miller as an option.
- **Exact singular integration and microphones on the surface**, second-order accurate on smooth surfaces, with the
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

## Problem and users

A microphone array on a robot or another device finds the direction of a sound by comparing what its microphones
record with the response each direction would produce (the steering vectors, or array manifold). Microphones on a
body do not hear the free field: the body shadows the sound and diffracts it around its surface, so responses
computed from the microphone positions alone do not match the recordings. Measuring the responses takes a recording
for every direction and starts again whenever the body or a microphone position changes.

stl2bem is for developers of such arrays who have the CAD model of the body: it computes the responses for any
microphone layout before the device is built. Head-related transfer functions are the same table for the two ears.

## Design requirements

| requirement | how stl2bem meets it |
|---|---|
| Input as CAD exports it: an STL in mm, cm or m, often several overlapping parts | `--units` is required; `stl2bem-prep` merges the parts into one closed surface |
| Output that localization code uses without conversion | p[R, D, F] relative to the incident wave at the origin, on the FFT bins of `--fs` and `--nfft`, in the phase convention of an STFT |
| Microphones where the CAD puts them, also on an edge or a vertex | projected onto the surface and evaluated with a corrected formula (second order on smooth surfaces) |
| Valid across the band, including the interior resonances of the body | CHIEF points inside the body |
| A full direction grid (65,160 grid directions at 1 degree, 64,442 distinct) at every frequency | one factorization per frequency and, with fewer microphones than directions, one solve per microphone; each direction is a product |

## System architecture

The command `stl2bem` (`run.py`) reads and checks the mesh (`stl_io.py`), projects the microphones onto the surface
(`panels.py`) and places the CHIEF points (`chief.py`). `bem_core.py` assembles and solves every frequency with the
integrals of `kernels.py`, on CuPy or NumPy through `backend.py`; `iterative.py` solves without forming the matrix,
with the products of `cuda_kernels.py` on the GPU.

| | |
|---|---|
| Existing libraries | NumPy and SciPy (CPU linear algebra, incomplete LU), CuPy with cuSOLVER (GPU QR), h5py (HDF5), sofar (SOFA), scikit-image (marching cubes in `stl2bem-prep`) |
| This package | mesh checks, surface receivers, CHIEF point search, kernel integration, assembly and solve, matrix-free LSQR and GMRES, command line, CAD merge, direction-finding analysis of the tables, pressure on points around the body |

## Interior resonances: CBIE with CHIEF points

The surface equation of a rigid body (CBIE) has no unique solution at the frequencies where the interior of the body,
with a pressure-release surface, would resonate.

Two remedies were compared. CHIEF adds the interior equation at points inside the body and solves the over-determined
system by least squares. Burton-Miller combines the CBIE with its normal derivative and is unique at every
frequency. The Burton-Miller option of stl2bem (constant elements, collocation) damped the Helmholtz resonance of
the gallery's wine bottle: its half width is 0.166 Hz and its peak 52.9 dB, against 0.063 Hz and 61.4 dB in
bempp-cl, whose Burton-Miller with linear elements and Galerkin discretization does not show the damping. Which
ingredient causes it was not isolated. The default gives 0.061 Hz and 61.6 dB (the bottle has no room for CHIEF
points, so this is the CBIE alone, see below). CBIE with CHIEF is the default, and `--formulation burton-miller` is
an experimental option.

CHIEF points are placed automatically: random candidates inside the body (majority of three rays), at least 0.75
mean edges from the nearest element centroid, spread by farthest-point sampling. Points closer to the surface give
inaccurate rows that pull the solution away. Thin-walled bodies such as the bottle and the pipe have no room for such
points and need none: their irregular frequencies start near c / 2t for wall thickness t, about 40 kHz for 4 mm, and
they are solved with the CBIE alone.

The default count follows the depth of the deepest part of the body and the highest frequency, so a body with several
thick parts, such as a head on a torso, can get too few points in the smaller part. `--chief_rule parts`
(`solve_table(..., chief_rule="parts")`) splits the body into its thick parts and gives each part its own points: on
the FABIAN head and torso up to 3.7 kHz it placed 102 points, 19 of them in the head, where the default places 20
with 3 in the head. See [docs/method.md](docs/method.md#boundary-integral-equations).

## Kernel integration and microphones on the surface

<img src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/main/docs/img/readme_sphere_convergence.png" width="570" alt="Mean error of the surface pressure of a rigid sphere against the element size, earlier solver and stl2bem, at 500 Hz and 2 kHz">

The earlier solver this package grew from took the kernel at each element's centroid and gave each microphone the
value of the nearest element centroid. Both are first-order accurate and fail where elements are close compared with
their size: at sharp edges, across thin walls, and for a microphone just above the surface. stl2bem integrates the
static part of the kernel, that of 1/(4πr), exactly over every triangle as its signed solid angle, and the smooth
remainder with a 1-, 3- or 7-point rule. A microphone is projected onto the surface and evaluated with the corrected
representation 2(p_inc − Mp)(x) − p_j. It removes the jump that the constant pressure of the element under the point
adds just above the surface, so that on a fixed mesh it equals the boundary value of the computed solution. On an
edge or a vertex the elements meeting there subtend a solid-angle fraction S other than ½ and the correction becomes
((p_inc − Mp)(x) − Σ s_j p_j) / (1 − S).

On a rigid sphere the surface error falls with the square of the element size, and 320 elements are more
accurate than the earlier solver with 5,120. `--integration centroid --receivers snap` reproduces the earlier tables.
Equations: [docs/method.md](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/method.md).

## One factorization per frequency, one adjoint solve per microphone

A table needs thousands of incident directions at every frequency, and the BEM matrix depends only on the frequency.
stl2bem assembles the dense matrix once per frequency (on the GPU in one CUDA kernel) and factorizes it (QR in place
on the GPU; normal equations in double precision with Cholesky on the CPU; LU without CHIEF). The microphone values
are linear in the surface solution, so instead of solving every direction stl2bem solves the adjoint (transposed)
system once per microphone and takes its minimum-norm solution, which the CHIEF least squares requires; each direction
then costs one product, and the table is the same up to rounding. No source is modelled at the microphone, as
reciprocity would need: the microphone is the same pressure functional as in the per-direction table
([method](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/method.md#solves-per-receiver)). The dense matrix
sets the mesh size: with CHIEF points about 0.7 GB + 8 bytes × N² of GPU memory or 0.5 GB + 40 bytes × N² of RAM for N
elements, plus the block of directions solved at once; Burton-Miller needs 8 bytes × N² more on the GPU. Time grows as
N³; 24,300 elements take 5.1 GB. The dry run prints the estimate for the chosen backend before a run. On one GPU one
frequency with 65,160 directions takes 0.17 s for 4,800 elements and 0.84 s for 10,800, and a desktop CPU takes 5.7 s
for 4,800; version 0.1.1 took 2.6 s, 15 s and 106 s on the same machine
([examples/benchmark](https://github.com/Kwon-Junhyeong/stl2bem/tree/main/examples/benchmark)).

For meshes whose matrix does not fit, `--solver iterative` solves the same system by LSQR without storing it: the
products with the few microphone rows are computed on the fly (on the GPU in fused CUDA kernels), with an incomplete
LU of the near-field interactions as preconditioner (LSQR for the CHIEF least squares; GMRES on the surface equation
for thin-walled bodies, checked against the CHIEF points). Memory then grows as N instead of N², but every iteration
still costs O(N²) operations, and the number of iterations grows with frequency
([method](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/method.md#iterative-solver)). A fast multipole
method, which would also bring the time below N², is not implemented.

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

## Results

**Rigid sphere against the exact solution.**

![Rigid sphere: real part of the exact field, of the stl2bem field and their difference on a plane through the center](https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/main/docs/img/readme_sphere_field.png)

A rigid sphere with 5,120 elements at ka = 3.7: the median difference from the exact series solution is 8.6 × 10⁻⁴
of the incident amplitude ([examples/validation_sphere](https://github.com/Kwon-Junhyeong/stl2bem/tree/main/examples/validation_sphere)).

**Six CAD objects.** The gallery at the top: plane waves passing six objects modeled in Fusion (3,800 to
12,000 triangles each), the real part of the total pressure on a slice through each object over one period
([examples/gallery](https://github.com/Kwon-Junhyeong/stl2bem/tree/main/examples/gallery)).

**Against bempp-cl.**

<img src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/main/docs/img/readme_crosscheck.png" width="640" alt="Median difference from bempp-cl on the six gallery slices, and the surface level of stl2bem against bempp-cl">

The six meshes solved again with [bempp-cl](https://github.com/bempp/bempp-cl), which uses a different formulation
(Burton-Miller, linear elements): the fields differ by 0.01-0.4 % (median), and the resonance frequencies by at most
0.5 % (wine bottle 144.66 Hz against 145.35 Hz, elbow pipe 1,447.0 Hz against 1,448.0 Hz)
([examples/crosscheck_bempp](https://github.com/Kwon-Junhyeong/stl2bem/tree/main/examples/crosscheck_bempp)).

Convergence, resonances and timings in detail: [docs/validation.md](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/docs/validation.md).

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

## Repository structure

| path | contents |
|---|---|
| `stl2bem/` | the package: `run.py` (command line), `stl_io.py`, `panels.py`, `chief.py`, `kernels.py`, `cuda_kernels.py` (GPU assembly and matrix-free products), `bem_core.py`, `iterative.py` (matrix-free LSQR and GMRES), `backend.py`, `prep.py` (`stl2bem-prep`), `analysis.py`, `analytic.py`, `shapes.py`, `sofa.py`, `viz.py` |
| `examples/` | gallery, rigid-sphere validation, bempp-cl cross-check, benchmark; each writes the numbers it reports |
| `docs/` | `method.md` (equations), `validation.md` (all results), and the images in `docs/img` |
| `tests/` | CPU tests run by continuous integration; `test_gpu.py` runs where a GPU is available |

## Citation

Kwon, J. stl2bem: sound scattering by rigid objects from STL files. Zenodo.
[doi:10.5281/zenodo.24376763](https://doi.org/10.5281/zenodo.24376763). The metadata are in
[CITATION.cff](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/CITATION.cff).

## License

MIT (see [LICENSE](https://github.com/Kwon-Junhyeong/stl2bem/blob/main/LICENSE)).
