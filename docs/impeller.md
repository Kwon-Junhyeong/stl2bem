[Back to the gallery](../README.md#gallery)

# Stationary impeller

The nine blades are stationary. Follow the change in pressure magnitude as the source direction moves around the impeller. The shaft opening and its keyway provide a common reference in the two views. The marker indicates direction only. Angles run counterclockwise from the positive x axis in model coordinates, independent of the camera view. Each incident field is a plane wave.

<p align="center">
  <picture>
    <source media="(max-width: 650px) and (prefers-reduced-motion: no-preference)" srcset="../docs/art/impeller-small.gif">
    <source media="(max-width: 650px)" srcset="../docs/art/impeller-small.png">
    <source media="(prefers-reduced-motion: no-preference)" srcset="../docs/art/impeller.gif">
    <img src="../docs/art/impeller.png" width="896" alt="Surface triangles on a stationary impeller and its sound pressure magnitude as the incoming direction changes.">
  </picture>
</p>

The sweep uses 72 source azimuths at 3,890 Hz. The animation starts at 220° and shows every second direction in 10° steps. Violet and blue indicate lower magnitude, while yellow and red indicate higher magnitude. The colour scale saturates at an interpolated magnitude of 2.78 times the incident amplitude. Lighting also changes the brightness. Use the unlit viewer for individual triangle values. This calculation models scattering of an incoming wave. It does not predict noise from rotation.

## Reproduce the calculation

The closed mesh has 5,286 triangles. The examples were tested with stl2bem 0.11.0. STL coordinates are in millimetres. Saved coordinates are in metres. The model is rigid unless a nonzero admittance is specified. The incident plane wave has unit pressure at the origin. Directions point towards the source. The sound speed is 343 m/s.

Download [impeller.stl](../examples/scenes/impeller.stl) and [solve.py](../examples/scenes/solve.py) into a new folder. Install stl2bem and run the following commands there.

```bash
python solve.py impeller 3890 --circle 72
```

The surface file `impeller.npz` stores complex pressure in triangle, direction and frequency order. Use the real part of the complex pressure multiplied by exp(+iωt) to recover the instantaneous value. The colour maps in the rendered studies illustrate spatial variation. The saved values retain the complex response.

```python
import numpy as np

study = np.load("impeller.npz")
print(study["fr"])
print(study["p"].shape)
print(np.abs(study["p"]).max(axis=(0, 1)))
```

Download the optional [STEP solid](../examples/scenes/impeller.step). To regenerate the surface with Gmsh 4.14.1, run `import stl2bem as bem` and then `mesh = bem.mesh_from_step("impeller.step", units="mm", target_edge=9.8, min_circle_segments=10)`. A different mesher can change triangle ordering.

[Calculation and rendering details](experiments.md) or [return to the gallery](../README.md#gallery).

[Inspect triangle values in 3D](interactive.md).
