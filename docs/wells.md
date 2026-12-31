[Back to the gallery](../README.md#gallery)

# Seven cavities

A plane wave reaches seven openings from above along the negative z axis. Each opening measures 21 by 40 mm. The diagram shows the level in the central vertical plane relative to the incident pressure, calculated as 20 log₁₀ |p|. The colour range is −6 to +34 dB. All levels below −6 dB share the lowest colour. Grey regions are solid. The hatched strip excludes samples near each wall. The 0 dB tick marks the incident amplitude. The surface viewer uses pressure ratios up to 48 for these three frequencies, with an inverse hyperbolic sine (asinh) scale to show the quieter parts of the walls.

<p align="center">
  <picture>
    <source media="(max-width: 650px)" srcset="../docs/art/depth-small.png">
    <img src="../docs/art/depth.png" width="896" alt="The greatest response moves from the third well to the fourth and then the first.">
  </picture>
</p>

A second calculation samples a point 4 mm above the centre of each floor. These are the largest sampled magnitudes from 390 to 1,950 Hz in steps of 30 Hz. A peak between samples may be higher. The probe sweep and the illustrated sections use the same model.

| Well from left | Depth (mm) | Peak sample (Hz) | Magnitude |
|---|---:|---:|---:|
| 1 | 40 | 1650 | 24.53 |
| 2 | 80 | 930 | 57.92 |
| 3 | 120 | 660 | 47.75 |
| 4 | 60 | 1200 | 41.67 |
| 5 | 100 | 750 | 44.51 |
| 6 | 50 | 1380 | 33.80 |
| 7 | 90 | 840 | 67.75 |

## Reproduce the calculation

The closed mesh has 5,524 triangles. The examples were tested with stl2bem 0.11.0. STL coordinates are in millimetres. Saved coordinates are in metres. The model is rigid unless a nonzero admittance is specified. The incident plane wave has unit pressure at the origin. Directions point towards the source. The sound speed is 343 m/s.

Download [wells.stl](../examples/scenes/wells.stl) and [solve.py](../examples/scenes/solve.py) and [field.py](../examples/scenes/field.py) into a new folder. Install stl2bem and run the following commands there.

```bash
python solve.py wells 660 1200 1650 --direction 0 0 1
python field.py wells 660 1200 1650 --direction 0 0 1
python field.py wells 390 420 450 480 510 540 570 600 630 660 690 720 750 780 810 840 870 900 930 960 990 1020 1050 1080 1110 1140 1170 1200 1230 1260 1290 1320 1350 1380 1410 1440 1470 1500 1530 1560 1590 1620 1650 1680 1710 1740 1770 1800 1830 1860 1890 1920 1950 --probe --direction 0 0 1
```

The surface file `wells.npz` stores complex pressure in triangle, direction and frequency order. Use the real part of the complex pressure multiplied by exp(+iωt) to recover the instantaneous value. The colour maps in the rendered studies illustrate spatial variation. The saved values retain the complex response.

```python
import numpy as np

study = np.load("wells.npz")
print(study["fr"])
print(study["p"].shape)
print(np.abs(study["p"]).max(axis=(0, 1)))
```

Download the optional [STEP solid](../examples/scenes/wells.step). To regenerate the surface with Gmsh 4.14.1, run `import stl2bem as bem` and then `mesh = bem.mesh_from_step("wells.step", units="mm", target_edge=10, min_circle_segments=10)`. A different mesher can change triangle ordering.

[Calculation and rendering details](experiments.md) or [return to the gallery](../README.md#gallery).

[Inspect triangle values in 3D](interactive.md).
