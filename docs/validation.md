# Validation and results

All numbers on this page are produced by the scripts in [examples](../examples).

## Gallery

Six objects modeled in Fusion and exported as STL in mm ([examples/gallery](../examples/gallery)).

![surface pressure](img/fig_gallery_surface.png)

Pressure level on the surface for the waves of the README gallery, relative to the incident wave: louder on the
side facing the source, quieter in the shadow, strongly shaped by cavities. This is the level a microphone on the
surface would measure.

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

Left: pressure on the surface around the equator (1,280 elements). Right: mean error on the surface against the
element size, which falls with its square. "Original" is the unreleased code stl2bem grew from: one-point kernel
integration, values taken at the nearest element centroid.

| elements | edge | original, 500 Hz | stl2bem, 500 Hz | original, 2 kHz | stl2bem, 2 kHz |
|---|---|---|---|---|---|
| 320 | 30 mm | 6.19 % | 0.57 % | 17.3 % | 2.93 % |
| 1,280 | 15 mm | 3.44 % | 0.15 % | 9.46 % | 0.75 % |
| 5,120 | 7.5 mm | 1.78 % | 0.037 % | 4.79 % | 0.19 % |

Version 0.2.2 evaluates microphones on the surface 1 nm above it instead of 1 µm
([method.md](method.md#discretization)). The values above moved in the last digit (1,280 elements at 2 kHz:
0.74 % → 0.75 %; 5,120 elements at 500 Hz: 0.036 % → 0.037 %): at these element sizes the error of the 1 µm height
happened to offset a little of the discretization error. The tables themselves changed by 2 × 10⁻⁵ to 1.8 × 10⁻⁴ of
their mean value, and single microphones by up to 3 × 10⁻³ of the largest value (1,280 elements, 2 kHz).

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
| 1,200 | 0.014 s | 0.13 GB | 0.45 s | 0.65 GB |
| 4,800 | 0.12 s | 0.79 GB | 2.9 s | 1.6 GB |
| 10,800 | 0.81 s | 2.0 GB | 26 s | 5.4 GB |
| 14,700 | 1.9 s | 3.0 GB | not run | |
| 24,300 | 8.0 s | 6.0 GB | not run | |

Where the time of one frequency goes, with 8 microphones
([profile_phases.py](../examples/benchmark/profile_phases.py), [profile.json](../examples/benchmark/profile.json)):

| | elements | directions | assembly | factorization | solves per microphone | incident fields | rest (products and output) | total | 0.1.1 |
|---|---|---|---|---|---|---|---|---|---|
| GPU | 10,800 | 6,840 | 0.006 s | 0.75 s | 0.02 s | 0.01 s | 0.02 s | 0.81 s | 5.9 s |
| GPU | 10,800 | 65,160 | 0.006 s | 0.75 s | 0.02 s | 0.10 s | 0.04 s | 0.92 s | 15.2 s |
| CPU | 7,500 | 65,160 | 1.2 s | 7.8 s | 0.22 s | 3.1 s | 0.53 s | 12.8 s | 232 s |

Version 0.2.1 solves for the microphones instead of the directions
([method.md](method.md#solves-per-receiver)), assembles the matrix in one CUDA kernel, factorizes it in place
without forming Q, and on the CPU forms the normal equations with a Hermitian rank-k update and computes the incident
fields on up to 16 threads. The QR factorization is now nearly all of the GPU time. It grows as N³, and the matrix
(8 bytes × N²) sets the largest mesh: 24,300 elements took 6.0 GB on the 8 GB GPU.

The solve per microphone returns the table of the solve per direction up to rounding: in double precision the
two agree to 10⁻⁹ of the largest value for every receiver mode, both formulations and point sources
(tests/test_core.py), and GPU tables agree with CPU tables to 10⁻⁶ (tests/test_gpu.py).

### Iterative solver

`--solver iterative` against the direct solver on meshes the direct solver still holds, then on larger spheres
([examples/benchmark/iterative.py](../examples/benchmark/iterative.py),
[results_iterative.json](../examples/benchmark/results_iterative.json)). Rigid sphere of radius 0.1 m (cube-sphere
mesh, 12 n² triangles) and two gallery models, 8 microphones on the surface, 6,840 plane-wave directions, 20 CHIEF
points, single precision, solves per microphone, tol = 10⁻⁵. Time per frequency, assembly or near-field setup
included; memory: peak of CuPy's memory pool. Test conditions: RTX 4060 Ti 8 GB shared with long-running jobs of
other users (about 100 % utilization before the runs), pool limited to 1.1 GB; repeated runs differed by up to a
factor of 2. Agreement: max |p_iterative − p_direct| / max |p_direct|; error: mean relative error of the iterative
table against the series solution (the direct tables have the same errors to two digits).

| body | elements | f (Hz) | ka | direct | iterative | iterations | agreement | error |
|---|---|---|---|---|---|---|---|---|
| sphere | 4,800 | 1,000 | 1.83 | 0.23 s, 0.21 GB | 0.23 s, 0.10 GB | 7 | 1.2e-06 | 1.1e-03 |
| sphere | 4,800 | 1,715 | 3.14 | 0.14 s, 0.21 GB | 0.37 s, 0.10 GB | 11 | 9.8e-06 | 2.0e-03 |
| sphere | 4,800 | 2,453 | 4.49 | 0.19 s, 0.21 GB | 0.38 s, 0.10 GB | 19 | 2.5e-06 | 3.0e-03 |
| sphere | 4,800 | 4,000 | 7.33 | 0.21 s, 0.21 GB | 0.31 s, 0.10 GB | 17 | 1.2e-05 | 5.7e-03 |
| sphere | 10,092 | 1,000 | 1.83 | 1.31 s, 0.86 GB | 0.59 s, 0.21 GB | 7 | 8.3e-07 | 5.6e-04 |
| sphere | 10,092 | 1,715 | 3.14 | 1.02 s, 0.86 GB | 0.43 s, 0.21 GB | 11 | 3.3e-06 | 1.0e-03 |
| sphere | 10,092 | 2,453 | 4.49 | 1.00 s, 0.86 GB | 0.89 s, 0.21 GB | 19 | 5.9e-06 | 1.5e-03 |
| sphere | 10,092 | 4,000 | 7.33 | 0.99 s, 0.86 GB | 0.78 s, 0.21 GB | 17 | 1.3e-05 | 2.8e-03 |
| gallery star | 3,800 | 1,000 | - | 0.16 s, 0.13 GB | 0.23 s, 0.08 GB | 13 | 7.1e-05 | - |
| gallery star | 3,800 | 4,000 | - | 0.18 s, 0.13 GB | 0.31 s, 0.08 GB | 21 | 8.2e-05 | - |
| gallery star | 3,800 | 8,000 | - | 0.18 s, 0.13 GB | 0.61 s, 0.08 GB | 34 | 6.4e-05 | - |
| gallery boat | 9,912 | 1,000 | - | 1.61 s, 0.83 GB | 2.74 s, 0.20 GB | 85 | 4.1e-05 | - |
| gallery boat | 9,912 | 4,000 | - | 1.34 s, 0.83 GB | 8.93 s, 0.20 GB | 266 | 5.0e-05 | - |
| gallery boat | 9,912 | 8,000 | - | 1.36 s, 0.83 GB | 17.75 s, 0.20 GB | 487 | 6.2e-05 | - |
| sphere | 58,800 | 1,715 | 3.14 | - | 8.00 s, 0.68 GB | 13 | - | 2.3e-04 |
| sphere | 58,800 | 4,000 | 7.33 | - | 10.22 s, 0.68 GB | 15 | - | 6.0e-04 |
| sphere | 202,800 | 1,715 | 3.14 | - | 87.76 s, 0.70 GB | 12 | - | 1.9e-04 |
| sphere | 202,800 | 4,000 | 7.33 | - | 100.04 s, 0.70 GB | 16 | - | 4.3e-04 |

* The tables agree to 1.3 × 10⁻⁵ (spheres) and 8 × 10⁻⁵ (star, boat) of the largest value.
* At 10,092 elements the iterative solver is about as fast as the direct one with a quarter of the memory; at 4,800
  the factorization is cheap and the direct solver is faster.
* Thin walls slow LSQR down: the boat needs 85-487 iterations, 1.7-13 times the direct time
  ([method.md](method.md#iterative-solver)).
* 58,800 and 202,800 elements, whose matrices alone would take 28 GB and 330 GB, ran in 0.7 GB.
* The errors in this table were computed with the microphones 1 µm above the surface (the default then). From
  58,800 to 202,800 elements they hardly fell (2.3 × 10⁻⁴ → 1.9 × 10⁻⁴ at ka = π). The cause was the height: the
  corrected surface value holds in the limit of zero height and its error grows linearly with it
  ([method.md](method.md#discretization)). With 1 nm and the receiver rows in double precision
  ([results_receiver_height.json](../examples/benchmark/results_receiver_height.json), same runs otherwise) the
  error follows the square of the element size again:

| elements | ka = π, 1 µm | ka = π, 1 nm | ka = 7.33, 1 µm | ka = 7.33, 1 nm |
|---|---|---|---|---|
| 4,800 | 2.04 × 10⁻³ | 2.02 × 10⁻³ | 5.70 × 10⁻³ | 5.60 × 10⁻³ |
| 10,092 | 1.04 × 10⁻³ | 1.05 × 10⁻³ | 2.85 × 10⁻³ | 2.87 × 10⁻³ |
| 58,800 | 2.26 × 10⁻⁴ | 1.67 × 10⁻⁴ | 6.02 × 10⁻⁴ | 4.71 × 10⁻⁴ |
| 202,800 | 1.87 × 10⁻⁴ | 5.02 × 10⁻⁵ | 4.31 × 10⁻⁴ | 1.41 × 10⁻⁴ |

  From 58,800 to 202,800 elements the error now falls by 3.3 at both ka, the ratio of the squared element sizes
  being 3.4.

Thin walls ([thin_walls.py](../examples/benchmark/thin_walls.py), [thin_walls.json](../examples/benchmark/thin_walls.json),
360 directions, 8 microphones): LSQR against GMRES on the square CBIE over frequency sweeps, same test conditions.

| body | thin walls | CHIEF points | LSQR iterations | GMRES iterations (accepted) | GMRES vs CHIEF least squares, accepted | rejected frequencies |
|---|---|---|---|---|---|---|
| star (3,800) | 8 % | 20 | 13-50 | 7-15 | ≤ 4 × 10⁻⁵ | 8.5, 10.5, 12.5 kHz (up to 2.2 × 10⁻³) |
| boat (9,912) | 35 % | 20 | 70-717 | 14-41 | ≤ 4.1 × 10⁻⁴ | 5, 6-9.5 kHz (up to 2.7 × 10⁻²) |
| mug (8,400) | 83 % | 5 | 94-902 | 19-54 | ≤ 1.1 × 10⁻⁴ | 6.5-7.5, 8.5-9.5 kHz (up to 5.6 × 10⁻⁴) |
| bell (12,012) | 92 % | 7 | 91-376 | 21-41 | ≤ 6.1 × 10⁻⁴ | 6, 6.5 kHz (up to 6.3 × 10⁻⁴) |

"Accepted": the probe solution misses the CHIEF rows by at most 2 × 10⁻³ (`krylov="auto"` keeps GMRES there; the
star is not thin-walled, so `auto` uses LSQR for it). Total time of the sweeps: boat 220 s with LSQR and 102 s with
GMRES (19 frequencies), mug 210 s and 39 s, bell 131 s and 31 s.
