[Gallery](../README.md#gallery) / [Calculation details](experiments.md)

# A ring above a rigid floor

A plane wave arrives from the upper left. Its reflection meets the incoming wave and the sound scattered by the ring. Changing the floor height shifts the bands of high and low pressure.

<p align="center">
  <picture>
    <source media="(min-width: 651px) and (prefers-reduced-motion: no-preference)" srcset="art/floor.gif">
    <source media="(max-width: 650px)" srcset="art/floor-small.png">
    <img src="art/floor.png" width="896" alt="The ring stays centred as the floor gap increases from 30 to 75 mm. The bands of positive and negative pressure shift.">
  </picture>
</p>

The view cuts vertically through the ring at 4 kHz. The horizontal silver line is the rigid floor. The instantaneous pressure ranges from blue-grey (negative) through light grey (near zero) to orange (positive) on an asinh scale of ±3.8 times the direct incident amplitude. Solid contours mark +1 and dashed contours mark −1. The hatched rim identifies the unsampled margin. The ring remains still. Only the floor moves between the two calculations.

At the centre of the ring the pressure magnitude over the cycle rises from **0.916** to **1.113** times the direct incident amplitude as the gap increases from 30 to 75 mm. Both cases include repeated scattering between the ring and the floor.

## A point source at two distances

For this second experiment remove the floor. Move a point source along the negative x axis from 180 to 720 mm away from the centre. At the closer position, the wavefronts on the left curve more sharply.

<p align="center">
  <picture>
    <source media="(max-width: 650px)" srcset="art/distance-small.png">
    <img src="art/distance.png" width="896" alt="A point source 180 mm from the ring produces more curved wavefronts than one at 720 mm.">
  </picture>
</p>

Both panels use 4 kHz and the same time phase. The common range is ±9. An inverse hyperbolic sine (asinh) scale keeps the weaker wavefronts visible. The solid contours mark +0.65 and the dashed contours mark −0.65. Each response is normalized by its direct wave at the origin. This removes the change in overall source level with range. The pressure magnitudes at the ring centre are 0.624 and 0.617. The spatial patterns show a difference that one receiver at the centre would miss.

## A pulse across the ring

<p align="center">
  <picture>
    <source media="(max-width: 650px)" srcset="art/pulse-small.png">
    <img src="art/pulse.png" width="896" alt="The pulse peaks at the near side first and at the far side 0.410 ms later.">
  </picture>
</p>

The 180 mm point source illuminates the near side first. The largest positive peaks occur at −0.188 and +0.222 ms, a separation of **0.410 ms**. Zero is the peak of the direct pulse at the ring centre. The traces sample the nearest triangle centres to x = −60 and +60 mm, with y = z = 0.

The synthesis sums 50 positive-frequency components from 100 Hz to 5 kHz in 100 Hz steps. The weights are the squared sine of π times frequency divided by 5,100 Hz. Take the real part of the weighted sum of complex pressure times exp(+iωt), divided by the sum of weights. The pulse repeats every 10 ms. The reported peaks use a 1 µs time grid.

## Reproduce the calculation

Save [ring.py](../examples/scenes/ring.py) and run in an empty working folder with [stl2bem 0.11.0](experiments.md#model-and-solver). The script creates the ring directly from its two radii, 46 and 14 mm.

```bash
python ring.py surface
python ring.py air
python ring.py pulse
```

The first command writes triangle values for the [offline viewer](interactive.md). The second samples an xz section at y = 0. Each air file stores the valid positions and the complex responses at those points. To recover the pressure magnitude at the centre, run

```python
import numpy as np

for name in ("low", "high", "points"):
    data = np.load(name + "-air.npz")
    ok = data["valid"]
    i = np.hypot(data["x"][ok], data["z"][ok]).argmin()
    print(name, np.abs(data["p"][i, :, 0]).round(3))
```

The third command writes `pulse.csv` and `band.npz`. The plane cases use source direction (−0.8, 0, 0.6) and `rigid_plane_z` equal to −0.09 or −0.135 m. Point sources use `sources` in unbounded air. All cases use 1,280 triangles, 12 interior constraints, double precision, near integration and three quadrature points for the dynamic term. The air masks omit the solid and a 1 mm margin around its nominal cross section.

[Reflection settings](usage.md#reflection-from-a-rigid-plane) or [back to the gallery](../README.md#gallery).
