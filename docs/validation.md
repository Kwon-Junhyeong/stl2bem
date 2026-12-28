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

The [examples](../examples) reproduce the following checks and benchmarks.

- On a [5,120-element sphere](#rigid-sphere-against-the-exact-solution) at ka = 3.7, the median field
  difference from the exact solution was 8.6 × 10⁻⁴ of the incident amplitude.
- On the [six gallery meshes](#gallery-against-bempp-cl), median normalized field differences from
  bempp-cl ranged from 0.01% to 0.4% across objects.
- The [matrix-free solver](#iterative-solver) solved a 202,800-element sphere with 8 microphones and 6,840
  directions. Peak active CuPy memory was 0.74 GB, excluding the CUDA context. The dense complex64
  matrix alone would require about 330 GB.

## Gallery

Six objects modeled in Fusion and exported as STL in mm, with 3,800 to 12,000 triangles each
([examples/gallery](../examples/gallery)).

![surface pressure](img/fig_gallery_surface.png)

The maps show the level a surface microphone would measure relative to the incident wave.
Each frequency matches the corresponding [pressure animation](../examples#gallery-models).

![resonances](img/fig_resonance.png)

Pressure at a point inside the hollow objects over frequency. The resonances follow from the geometry alone and
agree with simple estimates:

| object | stl2bem | estimate |
|---|---|---|
| mug (closed at the bottom) | 764 Hz | 775 Hz, quarter-wave resonance with end correction |
| wine bottle | 144.5 Hz | about 160 Hz, Helmholtz resonator (crude neck model) |
| elbow pipe (open at both ends) | 1445 Hz refined around the strongest peak; 700, 2150 and 2900 Hz on the 50 Hz grid of the sweep | n × 727 Hz, open pipe with end corrections |

## Rigid sphere against the exact solution

A rigid sphere has an exact series solution. The sphere is written to an STL file in mm and read back like any
other model ([examples/validation_sphere](../examples/validation_sphere), numbers in its `results.md`).

![sphere field](img/fig_sphere_field.png)

Exact solution, stl2bem and their difference (5,120 elements, ka = 3.7, 53,062 grid points). The median difference
is 8.6 × 10⁻⁴ of the incident amplitude and 99.8 % of the points are below 10⁻². The largest differences, up to
0.05, are at the 118 points within 1 mm of the sphere: the field formula used for the map is only first-order
accurate on the surface itself, which is why microphones on the surface use a corrected formula (next figure). From
2 mm, a quarter of an element, outward the largest difference is 0.015. (Up to version 0.2.1 the largest difference
near the surface was 0.94: the rows of these points were computed from single-precision coordinates, which put
points closer to the surface than their rounding on the wrong side of an element.)

![sphere accuracy](img/fig_sphere_accuracy.png)

The left panel shows equatorial surface pressure for 1,280 elements. The right
panel shows how the mean surface error decreases with element size. The curve
labelled “Original” uses centroid quadrature and the nearest element pressure
(`--integration centroid --receivers snap`). The other curve uses analytic
integration and surface receivers.

| elements | edge | centroid, 500 Hz | surface, 500 Hz | centroid, 2 kHz | surface, 2 kHz |
|---|---|---|---|---|---|
| 320 | 30 mm | 6.19 % | 0.57 % | 17.3 % | 2.93 % |
| 1,280 | 15 mm | 3.44 % | 0.15 % | 9.46 % | 0.75 % |
| 5,120 | 7.5 mm | 1.78 % | 0.037 % | 4.79 % | 0.19 % |

### Point sources at a finite distance

Point sources (`sources=`, normalized by the free field each produces at the origin) at 1.5, 3 and 12 sphere radii
(a = 0.1 m; 26 directions each), against the exact series (`stl2bem.analytic.rigid_sphere_point`). Corrected
microphones at 32 random surface points and field points at 1.25 a and 2.5 a; ka = 0.5-4. Relative error of the
total pressure, range over ka:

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

The [mixed sphere test](../tests/test_impedance.py) compares exterior pressures with an
axisymmetric spherical wave expansion. The reference projects the boundary condition onto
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

A box of 0.30 × 0.20 × 0.12 m has no exact solution, so the reference is a Richardson extrapolation of uniformly
refined meshes (element sides 25 / 30 mm down to 1.6 / 1.9 mm, 704 to 180,224 elements, the finest two levels with
the iterative solver), 8 plane-wave directions, ka = 0.5 to 6 (a = 0.15 m). Microphones exactly on three edges and at
a vertex, and at six face points for comparison. Relative error against the reference, ka = 2:

| microphones | 704 | 2,816 | 11,264 | 45,056 | 180,224 | order |
|---|---|---|---|---|---|---|
| on an edge, up to 0.2.2 | 1.0 × 10⁻¹ | 6.7 × 10⁻² | 4.2 × 10⁻² | 2.6 × 10⁻² | 1.6 × 10⁻² | 0.7-1.7, erratic |
| on an edge, 0.3.0 | 8.5 × 10⁻³ | 3.4 × 10⁻³ | 1.4 × 10⁻³ | 5.5 × 10⁻⁴ | 2.2 × 10⁻⁴* | 1.3 |
| at the vertex, up to 0.2.2 | 1.7 × 10⁻¹ | 9.3 × 10⁻² | 5.2 × 10⁻² | 2.9 × 10⁻² | 1.6 × 10⁻² | 0.85 |
| at the vertex, 0.3.0 | 6.1 × 10⁻³ | 2.5 × 10⁻³ | 1.0 × 10⁻³ | 4.0 × 10⁻⁴ | 1.6 × 10⁻⁴* | 1.3 |
| face points (unchanged) | 1.7 × 10⁻² | 6.8 × 10⁻³ | 2.7 × 10⁻³ | 1.1 × 10⁻³ | 4.4 × 10⁻⁴* | 1.3 |

\* the size of the extrapolation step, i.e. the estimated error of the finest mesh. Up to 0.2.2 the corrected value
assumed that the elements under a microphone subtend half the full solid angle (S = ½); on an edge they subtend ¼
and at a box vertex ⅛, and the value kept half of the element-value error ([method.md](method.md#discretization)).
With the general form the edge and vertex microphones converge like the face points. Nothing here converges at
second order: the field is singular at the edges (pressure gradient ~ r^(−1/3)) and uniform constant elements
spread that error over the whole surface (order 4/3 also at face points 46 mm or more from every edge). Microphones
inside an element, as on the sphere above, give identical tables.

### Independent reference for edges and vertices

The reference above is built from stl2bem's own values. An independent one: bempp-cl 0.4.2, continuous
piecewise-linear Galerkin on meshes refined by newest-vertex bisection towards every edge and vertex and every
microphone (shape-regular, up to 26,000 triangles), three levels per body; its uncertainty U is estimated from the
base, edge and quadrature refinements. Bodies: the box above, a regular tetrahedron (edges of 70.5 degrees, vertices
of 0.551 sr) and an L-shaped block (a 90-degree concave edge). 8 plane waves, ka = 0.5, 2, 4 (a = 0.15 m). The box
reference above lies within U of this one in 26 of 27 cases (and at U in the last). Relative error at ka = 2 on the
finest uniform mesh with all three variants (box 11,264, tetrahedron 16,384, L-block 31,744 elements):

| microphones | U | element value | plain representation | corrected |
|---|---|---|---|---|
| box: face / 90-degree edge / vertex | 1.8 × 10⁻⁴ / 2.6 × 10⁻³ / 5.9 × 10⁻⁴ | 1.7 × 10⁻² / 8.3 × 10⁻² / 6.8 × 10⁻² | 8.8 × 10⁻³ / 2.1 × 10⁻² / 8.6 × 10⁻³ | 2.8 × 10⁻³ / 1.5 × 10⁻³ / 9.4 × 10⁻⁴ |
| tetrahedron: face / edge / vertex | 3.4 × 10⁻⁴ / 1.1 × 10⁻³ / 8.4 × 10⁻⁴ | 6.5 × 10⁻³ / 9.2 × 10⁻² / 3.3 × 10⁻² | 3.8 × 10⁻³ / 2.8 × 10⁻² / 3.2 × 10⁻³ | 2.3 × 10⁻³ / 1.5 × 10⁻³ / 5.4 × 10⁻⁴ |
| L-block: concave edge | 1.0 × 10⁻³ | 6.4 × 10⁻³ | 5.2 × 10⁻³ | 2.1 × 10⁻³ (1.33 up to 0.2.2) |
| tetrahedron: 5 mm from an edge | 7.3 × 10⁻⁴ | 4.7 × 10⁻³ | 2.3 × 10⁻³ | 7.0 × 10⁻³ |

On edges and vertices the corrected value is 6-35 times more accurate than the plain representation and 57-140 times
more accurate than the element value, and it converges at observed orders 1.1-1.4 (while its error is above U) where
those two converge at 0.5-0.7. Near an edge (1-10 mm) it converges monotonically, but the other two fluctuate with the
mesh and are by chance more accurate on some meshes (last row); within about one element of an edge none of the three
is accurate. The height of the evaluation point changes the value in proportion to the height from 10 nm to 0.1 mm,
also on edges, vertices and the concave edge; on the tested meshes the 1 nm value agrees with the zero-height limit to
1.1 × 10⁻⁶. Microphones exactly on a concave edge were wrong up to version 0.2.2 (the 1 nm point lay on the other face
and S was taken as on a convex edge, [method.md](method.md#discretization)); where a concave edge meets a flat face
(S = ⅜) the error went from 0.28-1.43 to 5 × 10⁻³ to 1.4 × 10⁻², the level of the reference uncertainty there.

## CHIEF points

The placement tests below used full-weight interior equations. They assess the
number and placement of interior points. The [frequency-dependent rule](method.md#frequency-dependent-chief-weights)
changes their weight and was not used in these tests.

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
| automatic (0.3.0) | 0.91 % (20 points, as before) | 0.27-0.48 % (65 points) |
| Burton-Miller | 0.74 % | |

Points on a nodal set of the modes fail whatever their number (the centre, the symmetry plane z = 0, the z axis:
18-30 %), and points closer to the surface than about one element give inaccurate rows (20 points 0.25 / 0.5 / 1
element deep: 6.2 / 2.0 / 1.2 % against 0.91 %). Away from the irregular frequencies all placements agree (median
0.29 %). On a box (2,816 elements, seven irregular frequencies up to 2.83 kHz) and the FABIAN head and torso (15,000
elements, 14 irregular frequencies between 1.05 and 2.2 kHz), 5 or more points remove every irregular frequency
(field against bempp-cl and NumCalc on the level of the regular frequencies; the CBIE alone is off by up to 367 % and
57 %); 20 and 100 points differ by 0.13-0.28 %. On FABIAN 20 uniformly random points failed (2.9 % and 7.1 % at
1,715 Hz) when none fell into the head; the farthest-point sampling of the default always put 2-3 there. The
automatic count therefore grows with the size of the body against the wavelength (at least 20, 0.25 (kR)², pool
down to half a wavelength from the surface; [method.md](method.md#boundary-integral-equations)); it leaves the
box and FABIAN cases above unchanged.

Out of sample (bodies the constant was not fitted on; Burton-Miller on the same mesh as reference, surface error at
the discrete irregular frequencies, five placement seeds):

| body, cluster at the window (k_max R) | automatic points | automatic | 4 × automatic | 20 points | CBIE alone |
|---|---|---|---|---|---|
| cube 0.2 m, 9 / 12 / 15-fold (9.8 / 11.7 / 14.7) | 20-24 / 25-34 / 40-53 | 0.96-1.57 % | 0.95-1.50 % | 0.96-1.68 % | 72-146 % |
| cylinder r 0.1 m, h 0.2 m, 9 / 11 eigenvalues within 0.3 % (12.9 / 13.9) | 29-41 / 34-47 | 1.20-1.38 % | 1.10-1.21 % | 1.64-1.65 % | 26-37 % |
| two 0.16 m cubes and a bar, 2 × 6-fold (5.9) | 20 | 0.96-1.15 % | 0.94 % | 0.99 % | 160 % |
| two 0.16 m cubes and a bar, 2 × 9-fold (9.8) | 20-21 | **4.3-6.9 %** | 1.61 % | 5.3 % | 167 % |

The errors of 0.9-1.6 % measure the difference between the two formulations on these meshes. The automatic count fails on
the body with two thick parts, whose eigenvalues coincide: it follows the depth of one part. 40 points gave 1.96 %
there ([method.md](method.md#boundary-integral-equations)). Solving per receiver or per direction changed the tables
by 2.0-4.5 × 10⁻⁶ of the largest value (1.8 × 10⁻⁵ in the window where the automatic count fails; single precision).

The optional rule `rule="parts"` (count per thick part from its volume, [method.md](method.md#boundary-integral-equations))
on the same bodies, windows and references (three placement seeds; seed 0 also on the regular frequencies of each
window):

| body, window (k_max R) | points "parts" | "parts" | default | 4 × default |
|---|---|---|---|---|
| cube, 9 / 12 / 15-fold (9.8 / 11.7 / 14.7) | 48-50 / 67-69 / 104-108 | 0.95-0.96 / 1.18-1.19 / 1.50 % | 0.96-1.57 % | 0.95 / 1.17 / 1.50 % |
| cylinder (12.9 / 13.9) | 65-67 / 74-75 | 1.14-1.16 / 1.24-1.26 % | 1.20-1.38 % | 1.10 / 1.21 % |
| two cubes and a bar, 2 × 6-fold (5.9) | 34-35 | 0.94 % | 0.96-1.15 % | 0.94 % |
| two cubes and a bar, 2 × 9-fold (9.8) | 92-93 | **1.61-1.64 %** | 4.3-6.9 % | 1.61 % |

The smallest singular value at the dips of the two cubes rose from 6-10 × 10⁻⁴ (default) to 4.4-4.8 × 10⁻³ (4 ×
default: 4.3 × 10⁻³). On the sphere of radius 0.15 m up to ka = 10 it placed 28-31 points (largest surface error
0.77-0.86 %, default 20 points 0.91-0.96 %, Burton-Miller 0.74 %), on the box the minimum of 20 points (field
against bempp-cl as with the default), on FABIAN (15,000 elements) at its test frequencies up to 2.2 kHz 37 points,
6 of them in the head (field against NumCalc at the irregular frequencies 0.93 %, default 0.95 %); for the table of
that mesh up to 2.3 kHz it places 40 points, 6 in the head. On the FABIAN mesh with its band to
3.7 kHz it places 102 points, 19 in the head, where the default places 3 of 20: with the default the smallest
singular value of the CHIEF system on the 15,000-element mesh fell to 7.0 × 10⁻³ at a head eigenvalue near 3.29 kHz
(median over 1.5-3.7 kHz 3.0 × 10⁻²), with "parts" it stayed at or above 2.2 × 10⁻² at every frequency.

## Gallery against bempp-cl

The gallery meshes are solved again with [bempp-cl](https://github.com/bempp/bempp-cl), an independent BEM library,
with a different formulation: Burton-Miller with continuous piecewise-linear elements instead of CBIE + CHIEF with
constant elements. Same triangles, frequency and direction
([examples/crosscheck_bempp](../examples/crosscheck_bempp)).

![cross-check](img/fig_crosscheck.png)

Top: difference of the field on the gallery slices, |p - p_bempp| / max(|p_bempp|, 1), where 1 is the incident
amplitude. The median is 0.01-0.4 %; the largest differences are at sharp corners and edges, where the field changes
fastest and the two kinds of elements differ most. Surface levels agree to 0.003-0.08 dB (median per object).

Bottom right: the two resonators. Near a sharp resonance a small frequency shift changes the amplitude many times,
so they are compared by the fitted resonance frequency, half width and peak level, and their field maps are taken
off resonance (bottle 300 Hz, pipe 1.1 kHz).

| resonance | stl2bem | bempp-cl |
|---|---|---|
| wine bottle (Helmholtz) | 144.66 Hz, half width 0.061 Hz, 61.6 dB | 145.35 Hz, half width 0.063 Hz, 61.4 dB |
| elbow pipe (2nd mode) | 1447.0 Hz, half width 10.8 Hz, 29.8 dB | 1448.0 Hz, half width 10.8 Hz, 29.9 dB |

These sweeps are finer than the gallery's (0.5 Hz and 5 Hz steps), hence 144.66 Hz and 1447.0 Hz instead of
144.5 Hz and 1445 Hz. The bottle resonance is set by its neck, only a few elements across on this mesh; the two
discretizations place it 0.5 % apart, with the same width and height.

The experimental Burton-Miller option of stl2bem is compared on the same data in
[method.md](method.md#burton-miller-experimental-option).

## Performance

![benchmark](img/fig_benchmark.png)

Time and peak memory per frequency for a box with 8 microphones and 6,840 plane-wave directions (1 degree in
azimuth, 10 degrees in elevation), assembly included ([examples/benchmark](../examples/benchmark)). GPU: RTX 4060
Ti 8 GB. CPU: Intel Core i5-13500 (20 threads), NumPy/SciPy. Memory in GB (10⁹ bytes): on the GPU what the solve
adds to the memory the process held before it, on the CPU the peak resident memory of the process.

| elements | GPU time | GPU memory | CPU time | CPU memory |
|---|---|---|---|---|
| 1,200 | 0.014 s | 0.11 GB | 0.39 s | 0.65 GB |
| 4,800 | 0.11 s | 0.46 GB | 2.7 s | 1.6 GB |
| 10,800 | 0.74 s | 1.2 GB | 24 s | 5.4 GB |
| 14,700 | 1.7 s | 2.1 GB | not run | |
| 24,300 | 7.3 s | 5.1 GB | not run | |

Where the time of one frequency goes, with 8 microphones
([profile_phases.py](../examples/benchmark/profile_phases.py), [profile.json](../examples/benchmark/profile.json)):

| | elements | directions | assembly | factorization | solves per microphone | incident fields | rest (products and output) | total | 0.1.1 |
|---|---|---|---|---|---|---|---|---|---|
| GPU | 10,800 | 6,840 | 0.005 s | 0.68 s | 0.02 s | 0.01 s | 0.02 s | 0.74 s | 5.9 s |
| GPU | 10,800 | 65,160 | 0.005 s | 0.68 s | 0.02 s | 0.09 s | 0.04 s | 0.84 s | 15.2 s |
| CPU | 7,500 | 65,160 | 1.1 s | 5.5 s | 0.16 s | 2.8 s | 0.56 s | 10.1 s | 232 s |

Version 0.2.1 solves for the microphones instead of the directions ([method.md](method.md#solves-per-receiver)),
assembles the matrix in one CUDA kernel, factorizes it in place without forming Q, and on the CPU forms the normal
equations with a Hermitian rank-k update and computes the incident fields on up to 16 threads. The QR factorization is
now nearly all of the GPU time. It grows as N³, and the matrix (8 bytes × N²) sets the largest mesh: 24,300 elements
take 5.1 GB on the 8 GB GPU, less than in version 0.2.1 (6.0 GB) because the solve per microphone frees the
factorization before the directions.

The solve per microphone returns the table of the solve per direction up to rounding: in double precision the
two agree to 10⁻⁹ of the largest value for every receiver mode, both formulations and point sources
(tests/test_core.py), and GPU tables agree with CPU tables to 10⁻⁶ (tests/test_gpu.py).

### Iterative solver

`--solver iterative` against the direct solver on meshes the direct solver still holds, then on larger spheres
([examples/benchmark/iterative.py](../examples/benchmark/iterative.py),
[results_iterative.json](../examples/benchmark/results_iterative.json)). Rigid sphere of radius 0.1 m (cube-sphere
mesh, 12 n² triangles) and two gallery models, 8 microphones on the surface, 6,840 plane-wave directions, 20 CHIEF
points, single precision, solves per microphone, tol = 10⁻⁵, default `krylov="auto"`. Time per frequency, assembly
or near-field setup included; memory: peak of CuPy's memory pool. Test conditions: RTX 4060 Ti 8 GB on an idle
machine (other processes below 0.25 cores on average, no other job computing on the GPU), pool limited to 1.1 GB,
microphones 1 nm above the surface, one run per case; the two large spheres in a separate run of the same script.
Agreement: max |p_iterative − p_direct| / max |p_direct|; error: mean relative error of the iterative table against
the series solution (the direct tables have the same errors to two digits).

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

* The tables agree to 1.4 × 10⁻⁵ (spheres) and 7.5 × 10⁻⁵ (star, boat) of the largest value.
* At 10,092 elements the iterative solver takes 0.27-0.45 s against 0.61 s for the direct one, with a quarter of the
  memory; at 4,800 the factorization is cheap and the direct solver is faster.
* Thin walls slow LSQR down. On the boat `krylov="auto"` keeps GMRES at 1 and 4 kHz (14 and 30 iterations, 0.7-1.0
  times the direct time) and falls back to LSQR at 8 kHz (487 iterations, 13 times the direct time;
  [method.md](method.md#iterative-solver), thin-wall sweeps below).
* 58,800 and 202,800 elements, whose matrices alone would take 28 GB and 330 GB, ran with a pool peak of 0.69 and
  0.74 GB.
* Up to version 0.2.1 the microphones were evaluated 1 µm above the surface; the corrected surface value holds in
  the limit of zero height and its error grows linearly with it ([method.md](method.md#discretization)). The
  receiver-height table below (development version before 0.2.2,
  [results_receiver_height.json](../examples/benchmark/results_receiver_height.json)) shows how 1 µm stopped the
  convergence:

| elements | ka = π, 1 µm | ka = π, 1 nm | ka = 7.33, 1 µm | ka = 7.33, 1 nm |
|---|---|---|---|---|
| 4,800 | 2.04 × 10⁻³ | 2.02 × 10⁻³ | 5.70 × 10⁻³ | 5.60 × 10⁻³ |
| 10,092 | 1.04 × 10⁻³ | 1.05 × 10⁻³ | 2.85 × 10⁻³ | 2.87 × 10⁻³ |
| 58,800 | 2.26 × 10⁻⁴ | 1.67 × 10⁻⁴ | 6.02 × 10⁻⁴ | 4.71 × 10⁻⁴ |
| 202,800 | 1.87 × 10⁻⁴ | 5.02 × 10⁻⁵ | 4.31 × 10⁻⁴ | 1.41 × 10⁻⁴ |

  At 1 nm the error falls by 3.3 at both ka from 58,800 to 202,800 elements, the ratio of the squared element sizes
  being 3.4.

Thin walls ([thin_walls.py](../examples/benchmark/thin_walls.py), [thin_walls.json](../examples/benchmark/thin_walls.json),
360 directions, 8 microphones): LSQR against GMRES on the square CBIE over frequency sweeps on the idle GPU, both
against the table of the direct solver with CHIEF points.

| body | thin walls | CHIEF points | LSQR iterations | GMRES iterations (accepted) | GMRES vs direct CHIEF table, accepted | rejected frequencies |
|---|---|---|---|---|---|---|
| star (3,800) | 8 % | 20 | 13-50 | 7-13 | ≤ 4 × 10⁻⁵ | 8.5, 10.5, 12.5 kHz (up to 2.2 × 10⁻³) |
| boat (9,912) | 35 % | 20 | 70-714 | 14-41 | ≤ 4.1 × 10⁻⁴ | 5, 6-9.5 kHz (up to 2.7 × 10⁻²) |
| mug (8,400) | 83 % | 5 | 94-902 | 19-54 | ≤ 1.1 × 10⁻⁴ | 6.5-7.5, 8.5-9.5 kHz (up to 5.5 × 10⁻⁴) |
| bell (12,012) | 92 % | 7 | 90-376 | 21-41 | ≤ 2.4 × 10⁻⁴ | 6, 6.5 kHz (up to 2.0 × 10⁻⁴) |

"Accepted": the probe solution misses the CHIEF rows by at most 2 × 10⁻³ (`krylov="auto"` keeps GMRES there; the
star is not thin-walled, so `auto` uses LSQR for it). Forced GMRES also solves the rejected frequencies, where it can
miss the CHIEF table (boat: up to 2.7 × 10⁻² at 7.5 kHz). Time of the whole sweep (19 frequencies on the boat and the
mug, 13 on the bell; two runs each, within 0.6 %, the first shown) with `krylov="auto"`, which falls back to LSQR at
the rejected frequencies, against LSQR and GMRES at every frequency and the dense solver:

| body | LSQR | `auto` (GMRES / LSQR frequencies) | GMRES forced | dense | `auto` vs dense |
|---|---|---|---|---|---|
| boat | 116 s | 93 s (10 / 9) | 39 s | 15 s | ≤ 4.1 × 10⁻⁴ |
| mug | 105 s | 63 s (13 / 6) | 17 s | 10 s | ≤ 4.1 × 10⁻⁴ |
| bell | 69 s | 30 s (11 / 2) | 16 s | 16 s | ≤ 4.7 × 10⁻⁴ |

On the boat the fallback frequencies take 72 % of the LSQR iterations. At these sizes the dense solver is the
fastest; the iterative solvers are for meshes whose matrix does not fit.

The probe is a single excitation. Checked against 16 other plane waves near interior resonances (a 0.12 m cube with
a 0.24 m × 6 mm plate through it, 6,012 elements, and the boat, 70 frequencies from 0 to 5 % and 14-60 % from a
resonance): the worst direction missed the CHIEF least-squares table by 0.5-14 times the probe residual within 1 % of
a resonance (14 on the boat) and 0.06-1.7 times farther away. In these forced-GMRES runs the criterion
ρ ≤ 2 × 10⁻³ passed at only 3 of the 70 frequencies (all far from any resonance; every direction within
8.3 × 10⁻⁵ of the direct CHIEF table) and failed at the others down to a residual of 2.3 × 10⁻³, including the boat
at 16 and 34 % from the nearest resonance. Whether the probe converged was not recorded in these runs. This supports
the criterion as a conservative filter on these cases; it does not certify other excitations.

#### LSQR across narrow gaps

For two rigid plates separated by 0.1 mm, the initial near-field
preconditioner gave 719 and 672 iterations at 900 and 910 Hz. Allowing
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

For point sources the GPU kernel now evaluates the distance, phase and
optional normal derivative together. In a single precision run on an
RTX 4060 Ti with CuPy 14.1.1, the direct CHIEF solver used 15,000 FABIAN
triangles, 20 interior points, two ears and 11,950 sources at 1.7 m.
The peak live CuPy allocations were 1.87 GB for source blocks of 256,
1,024, 4,096 and 11,950. The estimate was 2.57 GB including a 0.70 GB
allowance for the device context and libraries. At 200, 1,000 and
2,300 Hz the largest absolute pressure difference between the 256-source
block and any other block was 3.14 × 10⁻⁵.

The following calibration predates the GPU point-source kernel and the
current CPU factorization. Its timings and memory use describe those runs.

`estimate_cost` (and the dry run) against one-frequency runs: rigid spheres of 1,280, 5,120 and 20,480 elements
(ka = 3, 10,000 plane waves) and the FABIAN head and torso of 15,000, 24,000 and 30,820 elements (1 kHz, 11,950
point sources at 1.7 m), 2 microphones, single precision, two repetitions (spread at most 3.8 % from 5,120
elements on) on an idle machine. RTX 4060 Ti 8 GB; Intel Core i5-13500, 20 threads. Memory: the GPU memory of the
process (CUDA context included), the peak resident memory on the CPU. Estimate / measured − 1:

| | time | memory |
|---|---|---|
| dense GPU, 5,120-24,000 elements | −4 % to +8 % (before: −58 % to +21 %) | +1 % to +10 % from 15,000 elements (before: +1 % to +50 %) |
| dense CPU, 5,120-15,000 elements | −5 % to 0 % (before: −25 % to +1 %) | −6 % to +4 % (before: +4 % to +26 %) |
| iterative GPU, measured iteration count | −26 % to +1 % | −24 % to +20 % (before: −46 % to +32 %) |
| iterative GPU, estimated count (12 + 3 ka) | spheres +7 % to +87 %, FABIAN −28 % to 0 % (before: −73 % to +5,291 %) | |

On other runs not used for any fit (5,120-element sphere, 2-32 microphones, 10-10,000 directions, solves per
microphone and per direction) the time estimate is within −7 % to +5 % (dense GPU), −40 % to −2 % (dense CPU) and
−24 % to −10 % (iterative with the measured iteration count). What changed:

* Releasing the factorization before evaluating the incident fields made
  the peak the larger of the two phases. At 24,000 elements and blocks
  of 256 point sources, the estimate was 5.41 GB and the run used 5.17 GB.
* The earlier array implementation used 104 bytes per element and point
  source, including temporary arrays. The [current memory model](method.md#memory-and-time)
  accounts for source coordinates and the complex field separately.
* The iterative estimate counts blocks of directions no wider than the number of directions (at 10 directions it
  counted 327 columns), takes a measured iteration count when given (`iterations=`), and its product and
  preconditioner costs were refitted to the present kernels. The iteration model itself (12 + 3 ka) remains a rough
  guide: 9-10 iterations on the spheres where it assumes 21, 39-55 on the head and torso where it assumes 37.
* The factorization time was refitted (GPU 3.6 × 10⁻¹¹ N^2.57 s in single precision, about 20 times that in double
  on this GPU; CPU 4.9 × 10⁻¹¹ N^2.89 s).

At 1,280 elements fixed costs dominate: the dense time is underestimated by about 60 % (tens of milliseconds), the
iterative time from the iteration model overestimated by about 10 %, and the GPU memory overestimated by 0.5 GB (the 0.7 GB constant for the context and libraries; 0.18 GB measured).

#### Mixed precision GMRES

The [housing](../examples/array/housing.stl) has 944 triangles and
[four surface microphones](../examples/array/mics.csv). At 725, 780.5 and 800 Hz,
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

From `examples/array`, use these options for all three runs.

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

A rigid sphere with 5,120 elements and 1, 4, 8 and 16 columns supplied the GPU
timings for all but the single precision one-point rule. A separate rigid box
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
