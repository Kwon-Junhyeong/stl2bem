[Back to the gallery](../README.md#gallery)

# Trefoil

Compare the exact same triangles under two boundary conditions at 4,200 Hz. A plane wave arrives from the negative x direction. Set the normalized admittance, ρc/Z, to zero for the rigid case and 0.65 for the second case. The second value is an illustrative boundary condition.

<p align="center">
  <picture>
    <source media="(max-width: 650px)" srcset="../docs/art/impedance-small.png">
    <img src="../docs/art/impedance.png" width="896" alt="Pressure magnitude on a rigid trefoil and a trefoil with a uniform normalized admittance of 0.65.">
  </picture>
</p>

The two views share a pressure scale from 0 to 2.4 times the incident magnitude. They show the magnitude at each triangle centre with no lighting correction. The unweighted median over all 4,752 triangles falls from 1.087 to 0.513. Magnitude increases on 172 triangles. A lower median does not imply lower pressure at every point.

## Reproduce the calculation

The closed mesh has 4,752 triangles. The examples were tested with stl2bem 0.11.0. STL coordinates are in millimetres. Saved coordinates are in metres. The model is rigid unless a nonzero admittance is specified. The incident plane wave has unit pressure at the origin. Directions point towards the source. The sound speed is 343 m/s.

Download [knot.stl](../examples/scenes/knot.stl) and [solve.py](../examples/scenes/solve.py) into a new folder. Install stl2bem and run the following commands there.

```bash
python solve.py knot 4200 --direction -1 0 0
python solve.py knot 4200 --direction -1 0 0 --admittance 0.65 --out lined.npz
```

The surface file `knot.npz` stores complex pressure in triangle, direction and frequency order. Use the real part of the complex pressure multiplied by exp(+iωt) to recover the instantaneous value. The colour maps in the rendered studies illustrate spatial variation. The saved values retain the complex response.

```python
import numpy as np

study = np.load("knot.npz")
print(study["fr"])
print(study["p"].shape)
print(np.abs(study["p"]).max(axis=(0, 1)))
```

[Calculation and rendering details](experiments.md) or [return to the gallery](../README.md#gallery).

[Inspect triangle values in 3D](interactive.md).
