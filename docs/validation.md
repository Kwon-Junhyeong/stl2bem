# Validation and results

## Comparisons with measurements

These comparisons used the solver in [commit 8177dc5](https://github.com/Kwon-Junhyeong/stl2bem/commit/8177dc5ff9ce1ccd83a6c6ec7d5f4368fb87d6b8),
which has the same numerical implementation as release 0.3.0. The metric, frequency range and calibration
differ between experiments.

| Experiment | Frequency range | Median absolute difference | Comparison |
|---|---|---|---|
| Rigid box, 4 microphones, 262 directions | 0.5–7 kHz | 0.73 dB in level | 2.40 dB for free-field microphones |
| FABIAN head and torso, 11,105 directions | 0.6–3.7 kHz | 0.55 dB in band level | 0.59 dB for the published Virtual.Lab simulation |
| KEMAR, 64,800 directions | 0.25–1.5 kHz | 4 µs in interaural time difference | 43 µs for a rigid sphere model |

The box comparison fits channel responses and recording delays for both models. The FABIAN comparison
uses processed measurements at elevations of −60° and above and excludes cross-faded frequencies.
The KEMAR timing comparison uses unfitted responses.

The [validation dataset](https://doi.org/10.5281/zenodo.25097516) includes the analysis scripts and results.
To check the numbers without running the solver, download `scripts_logs_results.zip` and follow the dataset
README. It lists the original measurement sources and the steps to reproduce the comparisons. The archive
also covers edges and vertices, CHIEF points, point sources and resource estimates.

## Numerical checks and scale

A comparison with an exact solution tests both the mesh and the solver.
To isolate differences in the linear solve, use the same discrete equations
and evaluate the pressure at the same receivers.
The historical runs below use the settings of the stated releases. The
[archived examples](https://github.com/Kwon-Junhyeong/stl2bem/tree/v0.9.0/examples)
include the inputs, scripts and results. For a new model, check the
[pressure change under mesh refinement](usage.md#comparing-two-meshes).

### Rigid plane and point sources

[The rigid plane tests](../tests/test_rigid_plane.py) compare the pressure above
a plane with a free-space calculation containing the body and its mirror image.
The reference uses both incident directions and the phase shift for the height
of the plane. The tests cover surface microphones, exterior points and triangle
centres, with and without interior constraints. This checks the discretized
equations. Both solutions can share the same mesh error.

For an exterior point source, compare the [response after local refinement](usage.md#refinement-near-point-sources)
with the response on the original mesh. Keep the microphone positions fixed.
In narrow gaps, refine both facing surfaces. A small linear system residual
alone gives no bound on the microphone pressure error.

### Vented housings

At a resonance of an isolated air column, an intermediate pressure can
be undefined even when the exterior pressure is finite. The
[port tests](../tests/test_vented.py) check the coupled solution against
an air column with a known radiation load. They also evaluate the
[example housing](../examples/array) at a pole of the isolated interior
and immediately to either side. These tests check continuity across the
pole. To resolve a peak of the coupled system, sample both sides of the
peak and repeat with a finer wall mesh and port cross section.

## Gallery

Each image links to the model or its source. The colours show the surface
pressure magnitude for one plane wave. White marks the incident magnitude,
orange a higher value and blue a lower one. Each shape shows one frequency.
See the [usage guide](usage.md) for microphone responses over a frequency band.

<p>
  <a href="https://github.com/BoosterRobotics/booster_assets/tree/12a97516f57469078707afb587a5f84c1cb110d1/robots/T1"><img src="img/gallery/t1.png" width="160" alt="Booster T1"></a>
  <a href="https://doi.org/10.18154/RWTH-2020-11307"><img src="img/gallery/kemar.png" width="160" alt="KEMAR mannequin"></a>
  <a href="../examples/devices/speaker.stl"><img src="img/gallery/speaker.png" width="160" alt="Smart speaker"></a>
  <a href="../examples/array/housing.stl"><img src="img/gallery/housing.png" width="160" alt="Ported housing"></a>
  <a href="../examples/gallery/models/boat.stl"><img src="img/gallery/boat.png" width="160" alt="Boat"></a>
  <a href="../examples/gallery/models/bell.stl"><img src="img/gallery/bell.png" width="160" alt="Bell"></a>
  <a href="../examples/gallery/models/mug.stl"><img src="img/gallery/mug.png" width="160" alt="Mug"></a>
  <a href="../examples/gallery/models/bottle.stl"><img src="img/gallery/bottle.png" width="160" alt="Bottle"></a>
  <a href="../examples/gallery/models/pipe.stl"><img src="img/gallery/pipe.png" width="160" alt="Pipe"></a>
  <a href="../examples/gallery/models/star.stl"><img src="img/gallery/star.png" width="160" alt="Star"></a>
</p>

The T1 images use an upper-body mesh adapted from [Booster Robotics](https://github.com/BoosterRobotics/booster_assets/tree/12a97516f57469078707afb587a5f84c1cb110d1/robots/T1) ([BSD-3-Clause](https://github.com/BoosterRobotics/booster_assets/blob/12a97516f57469078707afb587a5f84c1cb110d1/LICENSE)).
The mannequin shows simulated pressure on the KEMAR model by [H. Braren and J. Fels](https://doi.org/10.18154/RWTH-2020-11307)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

The KEMAR image uses 2 kHz. The mug, bottle and pipe use 2.5 kHz, the T1
and boat 3 kHz, and the speaker, bell and star 4 kHz. The housing uses
8 kHz on a mesh refined from 944 to 3,776 triangles.

### Cavity resonances

The [rigid cavity models](../examples/gallery/models) illustrate physical resonances.
The 0.3.0 runs used one field microphone in the air inside each open cavity.
Coordinates are in mm in the original CAD frame. Directions point toward the source.
Each sweep added 31 samples within 1.5 grid steps of the strongest coarse peak.

| Model | Microphone (x, y, z) | Plane wave from | Sweep | Peak | Simple estimate |
|---|---|---|---|---:|---|
| Mug | (0, 0, 30) | −x | 64 samples from 150 to 2,000 Hz | 764 Hz | 775 Hz, quarter wave with end correction |
| Wine bottle | (0, 0, 80) | +x | 69 samples from 60 to 400 Hz | 144.5 Hz | About 160 Hz, Helmholtz resonator |
| Elbow pipe | (40, 0, 120) | −z | 57 samples from 200 to 3,000 Hz | 1,445 Hz | Multiples of 727 Hz, open pipe with end corrections |

## Rigid sphere against the exact solution

### Frequency response up to 24 kHz

The [sphere example](../examples/validation_sphere/run.py) saves a complex
transfer function for each of four microphones and 36 horizontal source
directions. Run it from the repository root with a new output path.

```bash
python examples/validation_sphere/run.py --out sphere.h5
```

The microphones lie 12 mm from the centre of a rigid sphere of radius 10 mm.
They stay in air, 2 mm outside the ideal sphere. A 1,536-point real FFT at a
sample rate of 48 kHz gives 769 frequencies from 0 to 24 kHz at 31.25 Hz
intervals. The code uses the static solution at zero and solves each positive
frequency directly. It uses 1,280 triangles, 20 CHIEF points, three quadrature
points per triangle, near corrections and double precision.

At each frequency the example divides the norm of the complex pressure error
across all 144 microphone and direction pairs by the norm of the exact pressure.
The largest ratio was 0.992% at 24 kHz on the [GPU](#direct-solver-on-a-rigid-box).
This result applies
to this sphere and these exterior microphones. A larger body or a microphone
closer to the surface needs its own mesh convergence check.

### Pressure on and around a 0.1 m sphere

The [0.9.0 archive](https://github.com/Kwon-Junhyeong/stl2bem/tree/v0.9.0/examples/validation_sphere)
contains the 0.1 m radius sphere experiment. It compares the pressure on and
around an STL mesh with the [exact series](method.md#rigid-sphere-reference-solution).
The simulation used 343 m/s for the speed of sound.

At 2 kHz (ka = 3.66), a plane wave from +x illuminated a 5,120-element sphere.
At 53,062 points in the xz plane the median absolute difference was
8.6 × 10⁻⁴ of the incident amplitude and 99.8% of differences were below 0.01.
The largest difference was 0.046, within 1 mm of the sphere. At distances of
at least 2 mm it was 0.015. The field evaluation near the boundary differs
from the [surface correction](method.md#discretization) for a flush microphone.

The 0.3.0 surface comparison used 24 microphone positions and 26 incident
directions. Each percentage is the mean absolute difference divided by the
mean magnitude of the exact pressure. The surface columns use analytic
integration with the microphone projected onto the mesh. The centroid columns
use centroid quadrature and the pressure at the assigned element center.
Both the quadrature and the receiver position change between columns.

| Elements | Mean edge | Surface, 500 Hz | Surface, 2 kHz | Centroid, 500 Hz | Centroid, 2 kHz |
|---|---|---:|---:|---:|---:|
| 320 | 30 mm | 0.57% | 2.93% | 6.19% | 17.3% |
| 1,280 | 15 mm | 0.15% | 0.75% | 3.44% | 9.46% |
| 5,120 | 7.5 mm | 0.037% | 0.19% | 1.78% | 4.79% |

### Point sources at a finite distance

The [validation dataset](https://doi.org/10.5281/zenodo.25097516) compares
0.3.0 point-source pressures with `stl2bem.analytic.rigid_sphere_point`.
Each source produced unit incident pressure at the origin. The test used
26 source directions at each distance (1.5, 3 and 12 times the radius a = 0.1 m),
32 random surface microphones and field receivers at 1.25 a and 2.5 a.
The table gives the range of relative total pressure errors over ka = 0.5 to 4.

| elements | surface, source at 1.5 a | surface, source at 12 a | field at 1.25 a, source at 12 a |
|---|---|---|---|
| 320 | 8.6 × 10⁻³ – 3.2 × 10⁻² | 3.9 × 10⁻³ – 3.3 × 10⁻² | 3.0 × 10⁻³ – 2.5 × 10⁻² |
| 1,280 | 2.2 × 10⁻³ – 8.0 × 10⁻³ | 1.0 × 10⁻³ – 8.3 × 10⁻³ | 7.5 × 10⁻⁴ – 6.1 × 10⁻³ |
| 5,120 | 5.5 × 10⁻⁴ – 2.0 × 10⁻³ | 2.5 × 10⁻⁴ – 2.1 × 10⁻³ | 1.9 × 10⁻⁴ – 1.5 × 10⁻³ |
| 20,480 (iterative) | 1.4 × 10⁻⁴ – 5.1 × 10⁻⁴ | 6.4 × 10⁻⁵ – 5.2 × 10⁻⁴ | 4.7 × 10⁻⁵ – 3.7 × 10⁻⁴ |

Every source distance, receiver group and ka converges at observed orders 1.94-2.03, as for plane waves. Solving per
receiver and per source gives the same stored table (direct solver, double precision) and tables 3.8 × 10⁻⁸ apart
with the iterative solver (tolerance 10⁻⁸).

## Sphere with two surface materials

The 0.5.0 [mixed sphere test](../tests/test_impedance.py) compares exterior pressures
with an axisymmetric spherical wave expansion. The reference projects the boundary condition onto
Legendre polynomials through degree 128, integrating each hemisphere separately. The incident
wave comes from +z. Four receivers lie on the +x, +y, +z and −z axes at 1.5 times the radius.
The error is the relative 2-norm of the four complex pressures. The mesh follows the equator.
The CPU direct solver used double precision, four CHIEF points and seven-point quadrature.

| ka | Northern β | Southern β | 88 elements | 336 elements | 1,312 elements |
|---|---|---|---:|---:|---:|
| 2 | 0.6 + 0.2j | 0 (rigid) | 3.497% | 0.890% | 0.223% |
| 2 | 0.6 + 0.2j | 0.2 − 0.3j | 3.530% | 0.914% | 0.230% |
| 1.5 | 0.3 − 0.2j | 0.2 + 0.4j | 3.506% | 0.895% | 0.225% |

The automated test runs the first two mesh sizes. To include the third, use levels 1, 2 and 3
in `test_mixed_sphere_convergence`. These checks use prescribed impedances.

### Surface pressure

For ka = 2 the [surface test](../tests/test_impedance.py) samples one face centre, one edge
midpoint and one vertex in each hemisphere, plus an equatorial edge midpoint and vertex.
Each mesh point is compared with the sphere at the same radial direction. The directions
can change with refinement. The mixed reference uses the Legendre expansion on the surface.
Increasing the maximum degree from 256 to 512 changed the pressure by less than 2 × 10⁻⁵
of the incident amplitude at these points.

| Relative 2-norm error at eight microphones | 88 elements | 336 elements | 1,312 elements |
|---|---:|---:|---:|
| Uniform β = 0.6 + 0.2j | 5.270% | 1.197% | 0.283% |
| Same β in the north, rigid south | 4.501% | 0.991% | 0.238% |

The largest absolute error at the equatorial edge and vertex of the finest mixed sphere
was 0.332% of the incident amplitude. The automated test covers the first two meshes.

### CPU iterative solver with impedance

The [product tests](../tests/test_impedance.py) compare forward and conjugate transpose
products against the assembled complex128 matrix for one, three and seven quadrature
points. They also check the complex inner product and the near-field matrix including
the single-layer diagonal. With a 320-element mixed sphere at 1,697.85, 1,715 and
1,732.15 Hz, the relative difference between iterative and direct CHIEF tables was at
most 1.70 × 10⁻⁹. On a 176-element box of thickness 3 mm at 500 and 2,000 Hz the
largest difference was 2.30 × 10⁻⁸. Both checks used double precision, one-point
quadrature, six incident directions, three surface microphones and a tolerance of 10⁻⁹.
These comparisons hold the discretization fixed.

### GPU solves with impedance

For the sphere and thin box above, the largest relative differences from the CPU
double-precision direct tables over both solve directions and all tested frequencies were

| GPU solver | Sphere | Thin box |
|---|---:|---:|
| Direct, single | 7.21 × 10⁻⁷ | 7.84 × 10⁻⁶ |
| Iterative, single, tolerance 10⁻⁵ | 5.73 × 10⁻⁶ | 2.02 × 10⁻⁴ |
| Iterative, double, tolerance 10⁻⁹ | 1.70 × 10⁻⁹ | 2.30 × 10⁻⁸ |

The GPU double-precision direct tables matched the CPU reference at the stored complex64
precision. Tightening the single-precision iterative tolerance to 10⁻⁶ on the thin box
reduced the largest relative difference to 2.43 × 10⁻⁵. The [GPU tests](../tests/test_gpu.py)
also compare the matrix, near entries and products for all three quadrature rules.

### Flat material interface

The [seam test](../tests/test_impedance.py) moves a microphone in 1 nm steps from −100 to
+100 nm across x = 0 on a flat box face. The x > 0 half has β = 0.6 + 0.2j and the other
half is rigid. With a 1 nm evaluation height, the largest change in complex pressure between
successive samples was 0.0762 of the incident amplitude with zero-height weights and
1.33 × 10⁻⁷ with `resolve_seams=True`. This measures continuity on a fixed mesh.

## Microphones on edges and vertices

The [0.3.0 study](https://doi.org/10.5281/zenodo.25097516) used a rigid box
of 0.30 × 0.20 × 0.12 m, eight plane-wave directions and ka = 0.5 to 6
(a = 0.15 m). The reference is a Richardson extrapolation on uniformly refined
meshes. The two finest meshes used the iterative solver. The table compares
relative errors at ka = 2 for three edge microphones, one vertex and six face points.

| microphones | 704 | 2,816 | 11,264 | 45,056 | 180,224 | order |
|---|---|---|---|---|---|---|
| on an edge, up to 0.2.2 | 1.0 × 10⁻¹ | 6.7 × 10⁻² | 4.2 × 10⁻² | 2.6 × 10⁻² | 1.6 × 10⁻² | 0.7-1.7, erratic |
| on an edge, 0.3.0 | 8.5 × 10⁻³ | 3.4 × 10⁻³ | 1.4 × 10⁻³ | 5.5 × 10⁻⁴ | 2.2 × 10⁻⁴* | 1.3 |
| at the vertex, up to 0.2.2 | 1.7 × 10⁻¹ | 9.3 × 10⁻² | 5.2 × 10⁻² | 2.9 × 10⁻² | 1.6 × 10⁻² | 0.85 |
| at the vertex, 0.3.0 | 6.1 × 10⁻³ | 2.5 × 10⁻³ | 1.0 × 10⁻³ | 4.0 × 10⁻⁴ | 1.6 × 10⁻⁴* | 1.3 |
| face points (unchanged) | 1.7 × 10⁻² | 6.8 × 10⁻³ | 2.7 × 10⁻³ | 1.1 × 10⁻³ | 4.4 × 10⁻⁴* | 1.3 |

\* The finest-mesh error is estimated from the extrapolation step.
Through 0.2.2 the correction assumed that the elements under the microphone
subtend half the full solid angle. On a box the fraction is ¼ at an edge and
⅛ at a vertex. With the [solid-angle correction](method.md#discretization)
in 0.3.0 the error decreased at a similar rate for all three groups.
Even 46 mm or more from an edge, the observed order was about 1.3.
Uniform refinement leaves the pressure gradient singular at a sharp edge.

## CHIEF points

The [0.3.0 placement tests](https://doi.org/10.5281/zenodo.25097516) used
full-weight interior equations throughout. The results do not test
[frequency-dependent CHIEF weights](method.md#frequency-dependent-chief-weights).

For a rigid sphere of radius 0.15 m, the interior eigenvalue at a zero of $j_l$
has multiplicity $2l+1$. Each CHIEF row removes at most one direction of the
null space. The table gives the largest surface error against the exact solution
within a window of ±0.02 to ±0.04 in $ka$ around each irregular frequency of
the mesh. The tests used 128 to 256 surface receivers and four plane waves.

| CHIEF points | ka ≤ 10, multiplicity ≤ 11 (5,120 elements) | ka 13.9-18.4, multiplicity 19-27 (20,480 elements) |
|---|---|---|
| none (CBIE alone) | 30 % | |
| 5 / 10 (fixed count) | 21 % / 7.7 % | |
| 20 (default up to 0.2.2) | 0.91 % | 5.5-13 % |
| 40 (fixed count) / 40 (pool to 0.75 h) | | 0.68-3.8 % / 0.67-1.05 % |
| 80 (fixed count) / 80 (pool to 0.75 h) | | 0.39-0.85 % / 0.34-0.53 % |
| automatic (0.3.0) | 0.91 % (20 points) | 0.27-0.48 % (65 points) |
| Burton-Miller | 0.74 % | |

At irregular frequencies, placing all points on a nodal set (the center,
the plane z = 0 or the z axis) gave errors of 18–30%. Placing 20 points at
depths of 0.25, 0.5 and 1 element gave errors of 6.2%, 2.0% and 1.2%.
Away from those frequencies the median error was 0.29%.

The tests also covered a box (2,816 elements) and the FABIAN head and torso
(15,000 elements). On FABIAN, 20 uniformly random points sometimes missed
the head, giving errors of 2.9% and 7.1% at 1,715 Hz. The
[default sampling rule](method.md#number-and-placement-of-interior-points)
placed two or three points in the head in every trial.

For bodies excluded from the fit, the following table compares surface
pressures at discrete irregular frequencies against Burton-Miller solutions
on the same mesh, using five placement seeds.

| body, cluster at the window (k_max R) | automatic points | automatic | 4 × automatic | 20 points | CBIE alone |
|---|---|---|---|---|---|
| cube 0.2 m, 9 / 12 / 15-fold (9.8 / 11.7 / 14.7) | 20-24 / 25-34 / 40-53 | 0.96-1.57 % | 0.95-1.50 % | 0.96-1.68 % | 72-146 % |
| cylinder r 0.1 m, h 0.2 m, 9 / 11 eigenvalues within 0.3 % (12.9 / 13.9) | 29-41 / 34-47 | 1.20-1.38 % | 1.10-1.21 % | 1.64-1.65 % | 26-37 % |
| two 0.16 m cubes and a bar, 2 × 6-fold (5.9) | 20 | 0.96-1.15 % | 0.94 % | 0.99 % | 160 % |
| two 0.16 m cubes and a bar, 2 × 9-fold (9.8) | 20-21 | **4.3-6.9 %** | 1.61 % | 5.3 % | 167 % |

The two formulations differed by about 0.9–1.6% in most cases. For two cubes
with coincident eigenvalues, the default count followed the depth of one
cube and the difference reached 6.9%. With 40 points the difference fell to
1.96%. Switching between receiver and direction solves in single precision
changed the tables by at most 1.8 × 10⁻⁵ of the largest value.

The [parts rule](method.md#number-and-placement-of-interior-points) assigns
points to each thick part by volume. The comparison used the same bodies,
windows and references with three placement seeds. Seed 0 also covered the
regular frequencies in each window.

| body, window (k_max R) | points "parts" | "parts" | default | 4 × default |
|---|---|---|---|---|
| cube, 9 / 12 / 15-fold (9.8 / 11.7 / 14.7) | 48-50 / 67-69 / 104-108 | 0.95-0.96 / 1.18-1.19 / 1.50 % | 0.96-1.57 % | 0.95 / 1.17 / 1.50 % |
| cylinder (12.9 / 13.9) | 65-67 / 74-75 | 1.14-1.16 / 1.24-1.26 % | 1.20-1.38 % | 1.10 / 1.21 % |
| two cubes and a bar, 2 × 6-fold (5.9) | 34-35 | 0.94 % | 0.96-1.15 % | 0.94 % |
| two cubes and a bar, 2 × 9-fold (9.8) | 92-93 | **1.61-1.64 %** | 4.3-6.9 % | 1.61 % |

For the two cubes, the smallest singular value rose from 0.0006–0.0010
to 0.0044–0.0048 with the parts rule. Using four times the default count
gave 0.0043. For the sphere up to ka = 10 the parts rule placed 28–31 points,
with maximum surface errors of 0.77–0.86%. The default gave 0.91–0.96%.
On the box the parts rule placed the minimum of 20 points.

For FABIAN up to 3.7 kHz, the parts rule placed 19 of 102 points in the
head. The default placed 3 of 20. Near 3.29 kHz the smallest singular
value fell to 0.007 with the default rule. With the parts rule it stayed
at or above 0.022 throughout the band.

## Performance

### Complete microphone tables

The housing in [the array example](../examples/array) has 944 triangles and
four microphones. The CPU runs below covered 72 azimuths at 5° intervals.
Times include loading the mesh, computing the complex responses, writing
HDF5 and loading the completed table. They exclude interpreter startup.
Both versions used the double-precision direct solver on an Intel Core
i5-13500 with six BLAS threads and up to 16 NumPy assembly threads.
The processes had access to 14 physical cores. Times are medians from
seven paired runs with alternating order. The comparison uses the 0.9.0
wheel and the development build that introduced geometry reuse in 0.10.0.

| Range | Step | Frequencies | 0.9.0 | 0.10.0 (development) |
|---|---:|---:|---:|---:|
| 100 to 2,000 Hz | 100 Hz | 20 | 3.11 s | 1.73 s |
| 0 to 2,000 Hz | 31.25 Hz | 65 | 9.57 s | 5.45 s |

Both versions returned identical stored complex pressures in these runs.
Use the [quick start](../README.md#quick-start) with `backend="numpy"` for
the first row. For the second, set `freqs=np.fft.rfftfreq(512, 1 / 16000)[:65]`
and choose a new output file.

The NumPy path reuses geometry across frequencies when it fits within a
quarter of the assembly budget. Larger meshes can take a different path.
These timings do not predict a speedup for a compiled kernel or GPU.

### Direct solver on a rigid box

The 0.3.0 [direct solver](method.md#solves-per-receiver) ran on an RTX 4060 Ti
8 GB and an Intel Core i5-13500 (20 threads, NumPy and SciPy). A rigid box
(0.30 × 0.20 × 0.15 m) had eight surface microphones, 20 CHIEF points and
6,840 plane-wave directions (360 azimuths and 19 elevations). Times average
the 800 and 1,000 Hz runs in single precision, including assembly and output.
Memory is in GB (10⁹ bytes). GPU memory is the increase above baseline,
sampled every 50 ms. CPU memory is the peak resident size of the process.

| elements | GPU time | GPU memory | CPU time | CPU memory |
|---|---|---|---|---|
| 1,200 | 0.014 s | 0.11 GB | 0.39 s | 0.65 GB |
| 4,800 | 0.11 s | 0.46 GB | 2.7 s | 1.6 GB |
| 10,800 | 0.74 s | 1.2 GB | 24 s | 5.4 GB |
| 14,700 | 1.7 s | 2.1 GB | not run | |
| 24,300 | 7.3 s | 5.1 GB | not run | |

The 1 kHz profile below gives the time for each phase in 0.3.0.
The final column gives the total time for 0.1.1, which solved per direction.

| Device | Elements | Directions | Assembly | Factorization | Receiver solves | Incident fields | Products and output | Total | 0.1.1 |
|---|---|---|---|---|---|---|---|---|---|
| GPU | 10,800 | 6,840 | 0.005 s | 0.68 s | 0.02 s | 0.01 s | 0.02 s | 0.74 s | 5.9 s |
| GPU | 10,800 | 65,160 | 0.005 s | 0.68 s | 0.02 s | 0.09 s | 0.04 s | 0.84 s | 15.2 s |
| CPU | 7,500 | 65,160 | 1.1 s | 5.5 s | 0.16 s | 2.8 s | 0.56 s | 10.1 s | 232 s |

At 10,800 elements, GPU factorization took about 0.68 s with either
direction grid. Releasing the factors before evaluating incident fields
limited the GPU memory peak. These measurements predate changes to CPU
factorization and GPU kernels. Use [a short local run](usage.md#pausing-and-resuming-a-sweep)
to estimate the cost on your hardware.

### Iterative solver

The 0.3.0 GPU runs used a rigid sphere of radius 0.1 m (12 n² triangles on
a projected cube) and two gallery models. Each solve used eight surface
microphones at a 1 nm evaluation height, 6,840 plane waves, 20 CHIEF points
and single precision. The iterative solver used `krylov="auto"` and
`tol=1e-5`. Times include matrix assembly or near-field setup for one
frequency. Peak active CuPy memory excludes the CUDA context. The pool
limit was 1.1 GB. Each case ran once on an idle GPU.

Agreement is the largest absolute difference between the two tables divided
by the largest direct pressure magnitude. Sphere error is the mean absolute
difference from the exact solution divided by the mean exact magnitude.

| body | elements | f (Hz) | ka | direct | iterative | iterations | agreement | error |
|---|---|---|---|---|---|---|---|---|
| sphere | 4,800 | 1,000 | 1.83 | 0.11 s, 0.21 GB | 0.12 s, 0.10 GB | 7 | 1.2e-06 | 1.1e-03 |
| sphere | 4,800 | 1,715 | 3.14 | 0.11 s, 0.21 GB | 0.14 s, 0.10 GB | 11 | 9.7e-06 | 2.0e-03 |
| sphere | 4,800 | 2,453 | 4.49 | 0.11 s, 0.21 GB | 0.20 s, 0.10 GB | 19 | 2.6e-06 | 3.0e-03 |
| sphere | 4,800 | 4,000 | 7.33 | 0.14 s, 0.21 GB | 0.18 s, 0.10 GB | 17 | 1.3e-05 | 5.6e-03 |
| sphere | 10,092 | 1,000 | 1.83 | 0.61 s, 0.86 GB | 0.27 s, 0.21 GB | 7 | 7.3e-07 | 5.8e-04 |
| sphere | 10,092 | 1,715 | 3.14 | 0.61 s, 0.86 GB | 0.33 s, 0.21 GB | 11 | 3.4e-06 | 1.1e-03 |
| sphere | 10,092 | 2,453 | 4.49 | 0.61 s, 0.86 GB | 0.45 s, 0.21 GB | 19 | 5.9e-06 | 1.5e-03 |
| sphere | 10,092 | 4,000 | 7.33 | 0.61 s, 0.86 GB | 0.42 s, 0.21 GB | 17 | 1.4e-05 | 2.9e-03 |
| gallery star | 3,800 | 1,000 | - | 0.07 s, 0.13 GB | 0.12 s, 0.08 GB | 13 | 7.1e-05 | - |
| gallery star | 3,800 | 4,000 | - | 0.07 s, 0.13 GB | 0.16 s, 0.08 GB | 21 | 7.5e-05 | - |
| gallery star | 3,800 | 8,000 | - | 0.07 s, 0.13 GB | 0.21 s, 0.08 GB | 34 | 5.8e-05 | - |
| gallery boat | 9,912 | 1,000 | - | 0.68 s, 0.83 GB | 0.47 s, 0.21 GB | 14 | 2.6e-05 | - |
| gallery boat | 9,912 | 4,000 | - | 0.68 s, 0.83 GB | 0.67 s, 0.21 GB | 30 | 4.5e-05 | - |
| gallery boat | 9,912 | 8,000 | - | 0.68 s, 0.83 GB | 8.96 s, 0.21 GB | 487 | 6.2e-05 | - |
| sphere | 58,800 | 1,715 | 3.14 | - | 4.42 s, 0.69 GB | 13 | - | 1.7e-04 |
| sphere | 58,800 | 4,000 | 7.33 | - | 5.03 s, 0.69 GB | 15 | - | 4.7e-04 |
| sphere | 202,800 | 1,715 | 3.14 | - | 42.15 s, 0.74 GB | 13 | - | 5.0e-05 |
| sphere | 202,800 | 4,000 | 7.33 | - | 51.65 s, 0.74 GB | 16 | - | 1.4e-04 |

At 10,092 elements the iterative solve used about a quarter of the direct
solver's GPU memory. On the boat, automatic selection used GMRES at 1 and
4 kHz but switched to LSQR at 8 kHz, where it took 13 times as long as the
direct solve. The dense complex64 matrix alone would require 28 GB for
58,800 elements or 329 GB for 202,800 elements.

#### Surface evaluation height

The [surface correction](method.md#discretization) is derived in the limit
of zero height. Version 0.2.2 reduced the offset from 1 µm to 1 nm.
The sphere study compared the mean errors at 1,715 and 4,000 Hz using
both offsets. The difference matters most on the finest meshes.

| elements | ka = π, 1 µm | ka = π, 1 nm | ka = 7.33, 1 µm | ka = 7.33, 1 nm |
|---|---|---|---|---|
| 4,800 | 2.04 × 10⁻³ | 2.02 × 10⁻³ | 5.70 × 10⁻³ | 5.60 × 10⁻³ |
| 10,092 | 1.04 × 10⁻³ | 1.05 × 10⁻³ | 2.85 × 10⁻³ | 2.87 × 10⁻³ |
| 58,800 | 2.26 × 10⁻⁴ | 1.67 × 10⁻⁴ | 6.02 × 10⁻⁴ | 4.71 × 10⁻⁴ |
| 202,800 | 1.87 × 10⁻⁴ | 5.02 × 10⁻⁵ | 4.31 × 10⁻⁴ | 1.41 × 10⁻⁴ |

#### Thin walls

The 0.3.0 sweeps used eight surface microphones and 360 directions
(36 azimuths and ten elevations). The test compared LSQR and GMRES
on the same meshes against a direct solve with CHIEF points. It used
single precision and `tol=1e-5`.

| body | thin walls | CHIEF points | LSQR iterations | GMRES iterations (accepted) | GMRES vs direct CHIEF table, accepted | rejected frequencies |
|---|---|---|---|---|---|---|
| star (3,800) | 8 % | 20 | 13-50 | 7-13 | ≤ 4 × 10⁻⁵ | 8.5, 10.5, 12.5 kHz (up to 2.2 × 10⁻³) |
| boat (9,912) | 35 % | 20 | 70-714 | 14-41 | ≤ 4.1 × 10⁻⁴ | 5, 6-9.5 kHz (up to 2.7 × 10⁻²) |
| mug (8,400) | 83 % | 5 | 94-902 | 19-54 | ≤ 1.1 × 10⁻⁴ | 6.5-7.5, 8.5-9.5 kHz (up to 5.5 × 10⁻⁴) |
| bell (12,012) | 92 % | 7 | 90-376 | 21-41 | ≤ 2.4 × 10⁻⁴ | 6, 6.5 kHz (up to 2.0 × 10⁻⁴) |

A probe residual of at most 0.002 at the CHIEF points counted as acceptance.
The automatic solver used LSQR on the star and switched from GMRES to LSQR
at rejected frequencies on the thin-walled models. Forcing GMRES on the boat
gave a difference of up to 2.7% at 7.5 kHz. The sweep times below cover
19 frequencies for the boat and mug and 13 for the bell. Two runs agreed
within 0.6%. The table shows the first.

| body | LSQR | `auto` (GMRES / LSQR frequencies) | GMRES forced | dense | `auto` vs dense |
|---|---|---|---|---|---|
| boat | 116 s | 93 s (10 / 9) | 39 s | 15 s | ≤ 4.1 × 10⁻⁴ |
| mug | 105 s | 63 s (13 / 6) | 17 s | 10 s | ≤ 4.1 × 10⁻⁴ |
| bell | 69 s | 30 s (11 / 2) | 16 s | 16 s | ≤ 4.7 × 10⁻⁴ |

The probe uses one excitation. A separate check compared 16 plane waves
with the same-mesh direct CHIEF solution at 70 frequencies on the boat and
a cube with a thin plate. Within 1% of a resonance, the worst directional
difference reached 14 times the probe residual. Only three frequencies
passed the residual criterion. The largest difference at those frequencies
was 8.3 × 10⁻⁵. Probe convergence was not recorded in these runs. Check
[forward and adjoint pressures](method.md#iterative-solver) when a particular
response matters.

#### LSQR across narrow gaps

In the 0.9.0 study of two rigid plates separated by 0.1 mm, the initial
near-field preconditioner gave 719 and 672 iterations at 900 and 910 Hz. Allowing
more fill without shifting the diagonal reduced both counts to 17.
The mesh had 192 triangles and no interior points. These were double
precision receiver solves with six microphones and 72 plane waves.
The [automatic solver](method.md#iterative-solver) chose GMRES and
took 27 and 23 iterations. LSQR uses two matrix products per step,
so iteration counts alone cannot predict the faster method.

A second comparison varied the gap, rotation, offset, mesh and frequency
and included thin boxes and spheres. Each of 60 positive-frequency cases
used six incident directions for the forward solve and 72 for the adjoint
solve, with six receivers at triangle centers. Both used double precision,
`integration="near"`, `dyn_quad=3` and no CHIEF points. All 120 solves on
each device converged within 1,000 iterations. The largest counts were
542 on the CPU and 532 on the GPU.

For each pressure p we computed |p − p_ref| / (10⁻⁵ + 10⁻³ |p_ref|),
using the direct CPU solution on the same mesh for p_ref. The maximum
was 0.00278 on the CPU and 0.00161 on the GPU. A value of one marks
the tolerance for agreement between the two solvers on the same mesh.

The [pressure tests](../tests/test_pressure.py) also cover a source
10 µm from a triangle center at 530 Hz. They compare the pressure at a
vertex against a double precision direct solve and check the precision
used when resuming the table.

### Accuracy of the resource estimate

The 0.9.0 GPU kernel evaluates point-source distances, phases and optional
normal derivatives together. In a single precision run on an
RTX 4060 Ti with CuPy 14.1.1, the direct CHIEF solver used 15,000 FABIAN
triangles, 20 interior points, two ears and 11,950 sources at 1.7 m.
The peak live CuPy allocations were 1.87 GB for source blocks of 256,
1,024, 4,096 and 11,950. The estimate was 2.57 GB including a 0.70 GB
allowance for the device context and libraries. At 200, 1,000 and
2,300 Hz the largest absolute pressure difference between the 256-source
block and any other block was 3.14 × 10⁻⁵.

The [0.3.0 calibration](https://doi.org/10.5281/zenodo.25097516) used two
microphones, single precision and two repetitions per case on the same CPU
and GPU. Rigid spheres had 1,280, 5,120 or 20,480 elements, ka = 3 and
10,000 plane waves. The FABIAN meshes had 15,000, 24,000 or 30,820 elements
and 11,950 point sources at 1.7 m and 1 kHz. The results predate the GPU
point-source kernel and later CPU factorizations.

The ranges give the estimate divided by the measurement minus one.
GPU process memory includes the CUDA context. CPU memory is peak resident
size. Fixed costs dominated the 1,280-element runs, where the estimate
understated dense solve time by about 60%.

| Solver | Time | Memory |
|---|---|---|
| Dense GPU, 5,120–24,000 elements | −4% to +8% | +1% to +10% from 15,000 elements |
| Dense CPU, 5,120–15,000 elements | −5% to 0% | −6% to +4% |
| Iterative GPU, measured iteration count | −26% to +1% | −24% to +20% |
| Iterative GPU, estimated count | Spheres +7% to +87%, FABIAN −28% to 0% | |

On a 5,120-element sphere excluded from the fit, tests varied the microphone
count from 2 to 32 and the direction count from 10 to 10,000 with both solve
orientations. The time estimates differed from measurements by −7% to +5%
(dense GPU), −40% to −2% (dense CPU) and −24% to −10% (iterative GPU with
measured counts). The [cost model](method.md#memory-and-time) accepts
`iterations=` for a measured count. The estimate of 12 + 3 ka at a tolerance
of 10⁻⁵ predicted 21 iterations on spheres that took 9–10, and 37 on the
head and torso that took 39–55.

#### Mixed precision GMRES

The 0.8.0 comparison used a [housing](../examples/array/housing.stl) with
944 triangles and [four surface microphones](../examples/array/mics.csv).
At 725, 780.5 and 800 Hz,
each microphone received 12 plane waves at each of three elevations
(−45°, 0° and 45°). All three solves used the same surface equations without
interior points. The reference was a double precision direct solve on the CPU.

| GMRES precision | Largest relative pressure difference | Largest residual |
|---|---:|---:|
| Double | 0.000024% | 9.86 × 10⁻⁹ |
| Mixed | 0.000084% | 9.45 × 10⁻⁹ |

The pressure difference is the norm of the difference over the 12 azimuths
divided by the reference norm, maximized over microphones, elevations and
frequencies. The values are rounded up. This comparison tests the linear
solver on one mesh. It does not measure discretization error.

Run this command from [examples/array](../examples/array).

```bash
stl2bem --stl housing.stl --units mm --mics mics.csv --frequencies 725 780.5 800 \
  --n_az 12 --elevations -45 0 45 --no_chief --integration near --dyn_quad 3 \
  --backend numpy --solver iterative --tol 1e-8 --precision mixed --out mixed.h5
```

Repeat with `--precision double --out double.h5`. For the reference, use
`--solver direct --precision double --out direct.h5`. Compare each iterative
table with the reference using `stl2bem compare mixed.h5 direct.h5 --maxima`
or `stl2bem compare double.h5 direct.h5 --maxima`.

#### Iterative GPU products

The estimate counts each pass over the elements and the residual check at the end
of each GMRES cycle. It excludes the sparse correction for `--integration near`.
To time a solve locally, use [`--max_frequencies 1`](usage.md#pausing-and-resuming-a-sweep).

For the 0.8.0 calibration a rigid sphere with 5,120 elements and 1, 4, 8 and
16 columns supplied GPU timings for all but the single precision one-point rule.
A separate rigid box
with 8,112 elements tested 3, 11 and 18 columns. Both used an RTX 4060 Ti and
a wavenumber of 30 rad/m. The table gives the range of estimated / measured
time minus one for forward and adjoint products on the box. Each measured time
is the median of four runs after one warm-up.

| Integration | Single precision | Double precision |
|---|---:|---:|
| Centroid | −3.9% to +18.6% | −17.4% to +0.1% |
| Analytic, 1 point | −3.8% to +29.3% | −12.9% to −1.6% |
| Analytic, 3 points | −15.5% to +0.9% | −4.5% to +2.3% |
| Analytic, 7 points | −17.2% to −4.4% | −5.9% to −1.8% |
