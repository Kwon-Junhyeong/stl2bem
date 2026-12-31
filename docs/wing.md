[Back to the gallery](../README.md#gallery)

# Swept test wing

The test surface connects 77 cross sections with 40 points each. It is a synthetic shape for comparing wavelengths. A plane wave arrives from the negative y direction. The 280 mm span is the same in all three views. At a sound speed of 343 m/s the wavelengths are 504, 214 and 125 mm. More pressure bands fit in the same view as the wavelength shortens.

<p align="center">
  <picture>
    <source media="(max-width: 650px)" srcset="../docs/art/frequency-small.png">
    <img src="../docs/art/frequency.png" width="896" alt="At fixed phase, the pressure bands crossing a swept wing get closer from 680 to 2,750 Hz.">
  </picture>
</p>

The cut through the surrounding air passes through the origin. Surface and air use the same phase offset of 0.55 radians at every frequency. The thin outline separates the wing from the cut plane. Both use a linear scale from −1.35 to +1.35 times the incident amplitude. Blue-grey is negative, light grey is near zero and orange is positive. In the air, the solid contour follows +0.55 and the dashed contour follows −0.55. At 2,750 Hz a positive band crosses the wing between two negative bands.

## Reproduce the calculation

The closed mesh has 6,160 triangles. The examples were tested with stl2bem 0.11.0. STL coordinates are in millimetres. Saved coordinates are in metres. The model is rigid unless a nonzero admittance is specified. The incident plane wave has unit pressure at the origin. Directions point towards the source. The sound speed is 343 m/s.

Download [wing.stl](../examples/scenes/wing.stl) and [solve.py](../examples/scenes/solve.py) and [field.py](../examples/scenes/field.py) into a new folder. Install stl2bem and run the following commands there.

```bash
python solve.py wing 680 1600 2750 --direction 0 -1 0
python field.py wing 680 1600 2750 --direction 0 -1 0
```

The surface file `wing.npz` stores complex pressure in triangle, direction and frequency order. Use the real part of the complex pressure multiplied by exp(+iωt) to recover the instantaneous value. The colour maps in the rendered studies illustrate spatial variation. The saved values retain the complex response.

```python
import numpy as np

study = np.load("wing.npz")
print(study["fr"])
print(study["p"].shape)
print(np.abs(study["p"]).max(axis=(0, 1)))
```

[Calculation and rendering details](experiments.md) or [return to the gallery](../README.md#gallery).

[Inspect triangle values in 3D](interactive.md).
