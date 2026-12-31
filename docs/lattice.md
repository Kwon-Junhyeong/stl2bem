[Back to the gallery](../README.md#gallery)

# Post array

A plane wave arrives from the negative y direction at 3,150 Hz. Its crests cross three staggered rows of five rigid posts on a common base. Each post has a nominal radius of 9.4 mm. The middle row is offset by 14.6 mm. The solver uses the exposed surfaces of all 15 posts and their common base.

<p align="center">
  <picture>
    <source media="(max-width: 650px) and (prefers-reduced-motion: no-preference)" srcset="../docs/art/posts-small.gif">
    <source media="(max-width: 650px)" srcset="../docs/art/posts-small.png">
    <source media="(prefers-reduced-motion: no-preference)" srcset="../docs/art/posts.gif">
    <img src="../docs/art/posts.png" width="896" alt="A staggered array of rigid posts and the pressure in a horizontal slice through the gaps.">
  </picture>
</p>

The horizontal section lies 54.5 mm above the base top. The dark discs show the post cross sections. The hatched rims mark the unsampled margins. Follow the solid positive contours at +0.65 and the dashed negative contours at −0.65 between the rows. Orange is positive and blue-grey is negative. The linear range is ±2.1 times the incident amplitude. The animation spans one cycle in slow motion.

## Reproduce the calculation

The closed mesh has 11,758 triangles. The examples were tested with stl2bem 0.11.0. STL coordinates are in millimetres. Saved coordinates are in metres. The model is rigid unless a nonzero admittance is specified. The incident plane wave has unit pressure at the origin. Directions point towards the source. The sound speed is 343 m/s.

Download [lattice.stl](../examples/scenes/lattice.stl) and [solve.py](../examples/scenes/solve.py) and [field.py](../examples/scenes/field.py) into a new folder. Install stl2bem and run the following commands there.

```bash
python solve.py lattice 3150 --direction 0 -1 0
python field.py lattice 3150 --direction 0 -1 0
```

The surface file `lattice.npz` stores complex pressure in triangle, direction and frequency order. Use the real part of the complex pressure multiplied by exp(+iωt) to recover the instantaneous value. The colour maps in the rendered studies illustrate spatial variation. The saved values retain the complex response.

```python
import numpy as np

study = np.load("lattice.npz")
print(study["fr"])
print(study["p"].shape)
print(np.abs(study["p"]).max(axis=(0, 1)))
```

Download the optional [STEP solid](../examples/scenes/lattice.step). To regenerate the surface with Gmsh 4.14.1, run `import stl2bem as bem` and then `mesh = bem.mesh_from_step("lattice.step", units="mm", target_edge=11.5, min_circle_segments=10)`. A different mesher can change triangle ordering.

[Calculation and rendering details](experiments.md) or [return to the gallery](../README.md#gallery).

[Inspect triangle values in 3D](interactive.md).
