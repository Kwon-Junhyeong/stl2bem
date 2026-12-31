[Back to the gallery](../README.md#gallery)

# Sensor housing

Two virtual microphones occupy triangles at the bottoms of opposite recesses. In the STEP coordinate system their positions in millimetres are A (25.000, −31.909, 14.500) and B (64.084, 31.449, 14.500). With the positive x axis pointing right, azimuth increases counterclockwise towards positive y.

<p align="center">
  <picture>
    <source media="(max-width: 650px)" srcset="../docs/art/direction-small.png">
    <img src="../docs/art/direction.png" width="896" alt="Microphones A and B in two recesses. The level difference reaches its minimum of -5.45 dB at 240 degrees.">
  </picture>
</p>

The gallery shows 5 kHz on the surface. Grey marks magnitudes below the incident amplitude and orange marks magnitudes above it. The transition is at 1. All four surface maps use the same magnitude scale from 0 to 2.8 times the incident amplitude. The plot here uses the two microphone responses at 2 kHz from the quick start. The level difference is 20 log₁₀ |B/A|. The curve returns to the first sample at 360°. The surface study uses a plane wave arriving from the right for the gallery view and samples 72 azimuths in the output file.

## Direction samples

Levels at the two microphones are relative to the incident pressure at the origin. All three level columns are in dB. Differences use the unrounded values.

| Azimuth | A | B | B minus A |
|---:|---:|---:|---:|
| 0° | +1.35 | +2.40 | +1.04 |
| 30° | +0.67 | +2.64 | +1.97 |
| 60° | +0.74 | +2.27 | +1.53 |
| 90° | +0.08 | +2.33 | +2.25 |
| 110° | -0.43 | +2.72 | +3.16 |
| 120° | -0.29 | +2.66 | +2.94 |
| 150° | +1.18 | +0.95 | -0.24 |
| 180° | +2.02 | -0.80 | -2.82 |
| 210° | +2.95 | -1.23 | -4.18 |
| 240° | +4.18 | -1.27 | -5.45 |
| 270° | +4.04 | +0.45 | -3.59 |
| 300° | +2.88 | +0.53 | -2.35 |
| 330° | +2.05 | +1.58 | -0.47 |

The [quick start](../README.md#quick-start) prints the minimum across all 72 angles. Download [the full CSV table](../examples/scenes/channels.csv).

## Moving one microphone

Keep A fixed. Move the other microphone from B to the recess directly below B. Call the new position C. The triangle centre is (64.084, −31.449, 14.500) mm. Both pairs use the same 2 kHz surface solution, with a unit incident pressure. The first angle points to the right. The other two come from the positive and negative extremes of the B minus A curve.

| Source | A (dB) | B (dB) | C (dB) |
|---:|---:|---:|---:|
| 0° | +1.35 | +2.40 | +2.39 |
| 110° | −0.43 | +2.72 | −0.73 |
| 240° | +4.18 | −1.27 | +2.66 |

The levels use the incident magnitude as reference. Compute differences before rounding. After running the surface example below, use the following code to check the three levels. The selected triangle indices apply to the supplied STL.

```python
import numpy as np

s = np.load("sensor.npz")
p = s["p"][[667, 432, 513], :, 1]
print((20 * np.log10(abs(p[:, [0, 22, 48]]))).T.round(2))
```

## Reproduce the calculation

The closed mesh has 5,272 triangles. The examples were tested with stl2bem 0.11.0. STL coordinates are in millimetres. Saved coordinates are in metres. The model is rigid unless a nonzero admittance is specified. The incident plane wave has unit pressure at the origin. Directions point towards the source. The sound speed is 343 m/s.

Download [sensor.stl](../examples/scenes/sensor.stl) and [solve.py](../examples/scenes/solve.py) and [response.py](../examples/scenes/response.py) into a new folder. Install stl2bem and run the following commands there.

```bash
python response.py
python solve.py sensor 800 2000 3600 5000 --circle 72
```

The surface file `sensor.npz` stores complex pressure in triangle, direction and frequency order. Use the real part of the complex pressure multiplied by exp(+iωt) to recover the instantaneous value. The colour maps in the rendered studies illustrate spatial variation. The saved values retain the complex response.

```python
import numpy as np

study = np.load("sensor.npz")
print(study["fr"])
print(study["p"].shape)
print(np.abs(study["p"]).max(axis=(0, 1)))
```

Download the optional [STEP solid](../examples/scenes/sensor.step). To regenerate the surface with Gmsh 4.14.1, run `import stl2bem as bem` and then `mesh = bem.mesh_from_step("sensor.step", units="mm", target_edge=8.4, min_circle_segments=10)`. A different mesher can change triangle ordering.

[Calculation and rendering details](experiments.md) or [return to the gallery](../README.md#gallery).

[Inspect triangle values in 3D](interactive.md).
