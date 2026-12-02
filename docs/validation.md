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
