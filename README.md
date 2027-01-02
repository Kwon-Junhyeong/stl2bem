<h1 align="center"><img src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/img/stl2bem.png" width="312" alt="stl2bem"></h1>

<p align="center">
  <a href="https://pypi.org/project/stl2bem/">PyPI</a>
  <a href="https://doi.org/10.5281/zenodo.24376763">DOI 10.5281/zenodo.24376763</a>
</p>

<p align="center">
  <strong>Simulate how sound interacts with 3D objects in Python.</strong><br>
  Use a closed STL mesh or STEP solid to find sound pressure on the surface and in the air.<br>
  Place microphones to get magnitude and phase for each channel, frequency and source direction.
</p>

<p align="center">
  <span><a href="#install">Install</a>&nbsp;&nbsp;&nbsp;<a href="#quick-start">Quick start</a></span> &ensp;
  <span><a href="#gallery">Gallery</a>&nbsp;&nbsp;&nbsp;<a href="#validation">Validation</a>&nbsp;&nbsp;&nbsp;<a href="https://github.com/Kwon-Junhyeong/stl2bem/blob/01b63ca73fe53762fd74825d84e3c90d2624de68/docs/usage.md">Guide</a></span>
</p>

<p align="center">
  <picture>
    <source media="(max-width: 650px) and (prefers-reduced-motion: no-preference)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/impeller-small.gif">
    <source media="(max-width: 650px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/impeller-small.png">
    <source media="(prefers-reduced-motion: no-preference)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/impeller.gif">
    <img src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/impeller.png" width="896" alt="A fixed impeller, its surface mesh and the moving pressure maxima as the incident wave changes direction.">
  </picture>
</p>

The impeller stays still. The orange marker shows the direction of the incoming plane wave. As it moves, the high-pressure regions move between blades. Violet and blue mark low pressure magnitude, while yellow and red mark high. [Explore the impeller](https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/impeller.md) or [check the solver against measurements](https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/validation.md#comparisons-with-measurements).

## Install

With Python 3.10 or later, run

```bash
python -m pip install stl2bem
```

The default installation runs on the CPU. The ring above a rigid floor in the [gallery](https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/experiments.md#model-and-solver) requires 0.11.0 or later. See the [installation options](https://github.com/Kwon-Junhyeong/stl2bem/blob/01b63ca73fe53762fd74825d84e3c90d2624de68/docs/usage.md#optional-packages) for STEP meshing, compiled CPU kernels, NVIDIA GPUs and SOFA export.

## Quick start

Download [sensor.stl](https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/examples/scenes/sensor.stl) into an empty folder. Run the following code there to write `sensor.h5`. The two rows in `points` give the coordinates of microphones A and B in millimetres. Each snaps to the nearest triangle centre.

```python
import numpy as np
import stl2bem as bem

points = [
    [25, -31.909342, 14.5],
    [64.083824, 31.449199, 14.5],
]
angles = np.arange(0, 360, 5)
table = bem.simulate(
    "sensor.stl", points,
    units="mm", mic_units="mm",
    recenter="none",
    receivers="snap",
    freqs=[2000], azimuths=angles,
    out="sensor.h5",
    integration="near", dyn_quad=3,
)
a, b = table.p[:, :, 0]
difference = 20 * np.log10(abs(b / a))
print(table.p.shape)
i = difference.argmin()
print(angles[i], round(difference[i], 2))
```

The complex array has shape `(2, 72, 1)`, ordered by microphone, source azimuth and frequency. The second line prints `240 -5.45`. At that angle, the pressure level at B is **5.45 dB lower** than at A. [Compare all 72 directions](https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/sensor.md#direction-samples).

With stl2bem 0.14.0 or later, export B/A, its phase and both original pressures for every direction.

```bash
stl2bem ratio sensor.h5 --mic 2 --reference 1 --csv ratios.csv
```

For a second design, [compare the two ratios](https://github.com/Kwon-Junhyeong/stl2bem/blob/01b63ca73fe53762fd74825d84e3c90d2624de68/docs/usage.md#pressure-ratios-between-microphones) at the same frequencies and directions.

## From geometry to sound pressure

The boundary element method (BEM) divides the surface into triangles. Solve for the pressure on those triangles, then evaluate the field at points in air without meshing the air volume.

<p align="center">
  <picture>
    <source media="(max-width: 650px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/geometry-small.png">
    <img src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/geometry.png" width="896" alt="The same sensor housing as a solid, a triangular mesh and a map of pressure magnitude.">
  </picture>
</p>

The raised fins and four recesses are part of the same sensor housing. At 2 kHz a plane wave arrives from the right. Orange marks surface pressure above the incident amplitude and grey marks pressure below it. The microphones in the quick start sample two triangles hidden at the bottoms of the recesses. A microphone away from the housing samples the surrounding field.

What changes at a microphone when you lift a plate by 7 mm? With stl2bem 0.13.0, [run the plate example](https://github.com/Kwon-Junhyeong/stl2bem/blob/01b63ca73fe53762fd74825d84e3c90d2624de68/docs/usage.md#checking-a-model-change-at-three-resolutions) to generate an interactive report you can open offline. Rotate both models together, pick a direction and frequency, and see whether a finer mesh changes the verdict at that microphone.

[Prepare a STEP model](https://github.com/Kwon-Junhyeong/stl2bem/blob/01b63ca73fe53762fd74825d84e3c90d2624de68/docs/usage.md#preparing-cad) or [inspect the housing](https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/sensor.md).

## Gallery

Choose a shape to inspect the results and run the Python example. On the T1, trefoil and impeller, violet to red shows increasing magnitude. In the cavities, violet to pale yellow shows increasing level. On the housing, orange marks values above the incident amplitude. Around the ring, between the posts and on the wing, orange is positive and blue-grey is negative.

The shaded previews interpolate surface values. The 3D viewer shows the original value on each triangle.

<p align="center">
  <a href="https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/t1.md"><picture><source media="(max-width: 650px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/case-t1.png 1.6x"><source srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/case-t1.png 2.2x"><img width="415" src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/case-t1.png" alt="Booster T1. Explore how turning the head changes pressure."></picture></a>
  <a href="https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/wells.md"><picture><source media="(max-width: 650px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/case-wells.png 1.6x"><source srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/case-wells.png 2.2x"><img width="415" src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/case-wells.png" alt="Seven cavities. Explore resonance."></picture></a>
  <a href="https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/sensor.md"><picture><source media="(max-width: 650px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/case-sensor.png 1.6x"><source srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/case-sensor.png 2.2x"><img width="415" src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/case-sensor.png" alt="Sensor housing. Explore directivity."></picture></a>
  <a href="https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/reflection.md"><picture><source media="(max-width: 650px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/case-reflection.png 1.6x"><source srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/case-reflection.png 2.2x"><img width="415" src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/case-reflection.png" alt="Rigid floor. Explore reflection and point sources separately."></picture></a>
  <a href="https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/knot.md"><picture><source media="(max-width: 650px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/case-knot.png 1.6x"><source srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/case-knot.png 2.2x"><img width="415" src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/case-knot.png" alt="Trefoil. Explore boundary conditions."></picture></a>
  <a href="https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/lattice.md"><picture><source media="(max-width: 650px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/case-lattice.png 1.6x"><source srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/case-lattice.png 2.2x"><img width="415" src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/case-lattice.png" alt="Post array. Explore scattering."></picture></a>
  <a href="https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/impeller.md"><picture><source media="(max-width: 650px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/case-impeller.png 1.6x"><source srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/case-impeller.png 2.2x"><img width="415" src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/case-impeller.png" alt="Stationary impeller. Explore surface pressure."></picture></a>
  <a href="https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/wing.md"><picture><source media="(max-width: 650px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/case-wing.png 1.6x"><source srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/case-wing.png 2.2x"><img width="415" src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/case-wing.png" alt="Swept test wing. Explore frequency response."></picture></a>
</p>

[Read the offline viewer guide](https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/interactive.md) or [explore ten more geometries](https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/library.md).

What happens when you widen a screen between two microphones? In the [screen example](https://github.com/Kwon-Junhyeong/stl2bem/blob/01b63ca73fe53762fd74825d84e3c90d2624de68/docs/usage.md#checking-an-increase-limit), both levels fall for a 4 kHz wave from 55°, yet the second gains **1.64 dB relative to the first** on the initial mesh pair. Check a 0.25 dB increase limit across 72 directions and eight frequencies. A finer mesh overturns all 12 earlier violations at 1 kHz. At 4 kHz a violation survives.

## Scattering in air

A plane wave approaches three staggered rows of posts from the bottom of the image. Follow a crest between the posts and past the ends of the array. Each contour joins points at the same instantaneous pressure.

<p align="center">
  <picture>
    <source media="(max-width: 650px) and (prefers-reduced-motion: no-preference)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/posts-small.gif">
    <source media="(max-width: 650px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/posts-small.png">
    <source media="(prefers-reduced-motion: no-preference)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/posts.gif">
    <img src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/posts.png" width="896" alt="A staggered array of rigid posts and the pressure in a horizontal slice through the gaps.">
  </picture>
</p>

The section cuts through the air near the middle of the posts. The dark discs mark the posts. Orange is positive and blue-grey is negative. Solid contours trace positive pressure and dashed contours trace negative pressure. Both include the incident and scattered waves.

[Reproduce the horizontal slice](https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/lattice.md)

## Frequency response

Keep the swept wing and source direction fixed. At **680 Hz**, one wavelength is longer than the wingspan. At **2,750 Hz**, more than two wavelengths fit across the span. The three views show the same incident phase at the origin.

<p align="center">
  <picture>
    <source media="(max-width: 650px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/frequency-small.png">
    <img src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/frequency.png" width="896" alt="At fixed phase, the pressure bands crossing a swept wing get closer from 680 to 2,750 Hz.">
  </picture>
</p>

Look along the leading edge as the bands get closer together. The wing is stationary. The wing and air share one instantaneous pressure scale. At 2,750 Hz, a positive band crosses the wing between two negative bands. Solid lines trace positive pressure in the air and dashed lines trace negative pressure.

[Compare all three frequencies](https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/wing.md)

### From a spectrum to a pulse

Place a point source 180 mm from the centre of the ring in unbounded air. Compare the near and far sides, each about 60 mm from the centre. Combine 50 frequencies from 100 Hz to 5 kHz. How long does it take for the peak to cross the ring?

<p align="center">
  <picture>
    <source media="(max-width: 650px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/pulse-small.png">
    <img src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/pulse.png" width="896" alt="The pulse peaks at the near side first and at the far side 0.410 ms later.">
  </picture>
</p>

The largest positive peaks are **0.410 ms apart**. Time zero is the peak of the direct pulse at the centre. [Reconstruct the two traces](https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/reflection.md#a-pulse-across-the-ring) from complex pressure.

## Cavity resonance

Seven openings have the same width but different depths. A wave arrives from above. The cutaway shows the sound level in the air inside each well. Only the view is cut. The solver uses the complete body.

<p align="center">
  <picture>
    <source media="(max-width: 650px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/depth-small.png">
    <img src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/depth.png" width="896" alt="The greatest response moves from the third well to the fourth and then the first.">
  </picture>
</p>

At **660 Hz**, the strongest response is in the third well from the left, which is 120 mm deep. At **1,650 Hz**, it shifts to the first well, which is 40 mm deep. All three views use the same level scale relative to the incident wave.

[Check the response near each floor](https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/wells.md)

## Boundary conditions

Change the boundary without changing the shape. The left trefoil has rigid walls. The right trefoil has a uniform normalized admittance of 0.65, which lets the boundary absorb sound.

<p align="center">
  <picture>
    <source media="(max-width: 650px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/impedance-small.png">
    <img src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/impedance.png" width="896" alt="Pressure magnitude on a rigid trefoil and a trefoil with a uniform normalized admittance of 0.65.">
  </picture>
</p>

The scale gives pressure magnitude relative to the incident wave. The high-pressure region on the upper loop shrinks. The magnitude still increases on some patches as the scattered wave changes. [Inspect the two solutions](https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/knot.md) or [assign different materials to surface regions](https://github.com/Kwon-Junhyeong/stl2bem/blob/01b63ca73fe53762fd74825d84e3c90d2624de68/docs/usage.md#surface-materials).

## Performance

**A gallery run on a laptop.** [The ring surface example](https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/reflection.md#reproduce-the-calculation) computed four fields at 4 kHz on 1,280 triangles in **25.7 s**. Peak process working set was **228 MiB**. This single CPU run with stl2bem 0.11.0 includes starting Python, building the mesh, two floor heights, two source ranges and writing the surface files. The air grids and pulse sweep are separate runs. [See the timing conditions](https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/validation.md#ring-surface-calculation).

The [rigid box benchmark](https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/validation.md#direct-solver-on-a-rigid-box) timed the single-precision direct solver in stl2bem 0.3.0 with eight microphones, 20 interior constraints and 6,840 directions. Each time is the mean of the runs at 800 Hz and 1,000 Hz, including assembly and output.

<p align="center">
  <picture>
    <source media="(max-width: 650px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/timing-small.png">
    <img src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/timing.png" width="896" alt="With 10,800 triangles the CPU took 24 seconds per frequency and the GPU took 0.74 seconds.">
  </picture>
</p>

The time axis is logarithmic. These are historical measurements for this box and hardware. [Compare full CPU runs on a vented housing](https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/validation.md#complete-microphone-tables) for a different workload.

## Validation

**Against an exact solution.** Four probes sit 2 mm outside a rigid sphere of radius 10 mm. The plot compares the numerical and analytical complex pressures at 48 frequencies from 500 Hz to 24 kHz. Each point is a relative L2 error over the four probes and 36 source directions.

<p align="center">
  <picture>
    <source media="(max-width: 650px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/accuracy-small.png">
    <img src="https://raw.githubusercontent.com/Kwon-Junhyeong/stl2bem/a24e82a76e928461dbe1a9c323efa62a27071431/docs/art/accuracy.png" width="896" alt="Increasing the surface resolution from 320 to 1,280 triangles reduces the maximum error from 4 percent to under 1 percent.">
  </picture>
</p>

The largest error across these frequencies falls from **4.00% to 0.99%** when the surface mesh goes from 320 to 1,280 triangles. [Run this comparison](https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/sphere.md) or [check convergence on your geometry](https://github.com/Kwon-Junhyeong/stl2bem/blob/01b63ca73fe53762fd74825d84e3c90d2624de68/docs/usage.md#comparing-two-meshes).

## Documentation

- [3D viewer guide](https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/interactive.md), [model library](https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/library.md) and [release notes](https://github.com/Kwon-Junhyeong/stl2bem/blob/1186a0fe556cc06d62e1f46c3b01289d8b64c6e6/CHANGELOG.md)
- [Input files and coordinate systems](https://github.com/Kwon-Junhyeong/stl2bem/blob/01b63ca73fe53762fd74825d84e3c90d2624de68/docs/usage.md) and [pressure in the air](https://github.com/Kwon-Junhyeong/stl2bem/blob/01b63ca73fe53762fd74825d84e3c90d2624de68/docs/usage.md#pressure-around-the-body)
- [Boundary integral formulation](https://github.com/Kwon-Junhyeong/stl2bem/blob/01b63ca73fe53762fd74825d84e3c90d2624de68/docs/method.md) and [numerical checks](https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/docs/validation.md)
- [Reflection from a rigid plane](https://github.com/Kwon-Junhyeong/stl2bem/blob/01b63ca73fe53762fd74825d84e3c90d2624de68/docs/usage.md#reflection-from-a-rigid-plane) and [comparisons with recordings](https://github.com/Kwon-Junhyeong/stl2bem/blob/01b63ca73fe53762fd74825d84e3c90d2624de68/docs/usage.md#comparing-a-table-with-recordings)
- [Impulse responses](https://github.com/Kwon-Junhyeong/stl2bem/blob/01b63ca73fe53762fd74825d84e3c90d2624de68/docs/usage.md#impulse-response) and [SOFA export](https://github.com/Kwon-Junhyeong/stl2bem/blob/01b63ca73fe53762fd74825d84e3c90d2624de68/docs/usage.md#sofa-export)
- [Contributing and running the tests](https://github.com/Kwon-Junhyeong/stl2bem/blob/01b63ca73fe53762fd74825d84e3c90d2624de68/docs/usage.md#contributing)

## Citation

Kwon, J. *stl2bem: microphone transfer functions from STL meshes with rigid or impedance boundaries.*
[Zenodo](https://doi.org/10.5281/zenodo.24376763) lists the releases.
See [CITATION.cff](https://github.com/Kwon-Junhyeong/stl2bem/blob/1186a0fe556cc06d62e1f46c3b01289d8b64c6e6/CITATION.cff).

## License

[MIT](https://github.com/Kwon-Junhyeong/stl2bem/blob/a24e82a76e928461dbe1a9c323efa62a27071431/LICENSE)
