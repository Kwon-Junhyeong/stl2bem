[Back to the gallery](../README.md#gallery)

# Calculation and rendering details

Six examples start from STL files. The stationary impeller, sensor housing, post array and seven cavities were designed in Autodesk Fusion. Python scripts generate the wing and trefoil directly as closed triangular meshes. In these six examples, all STL coordinates are in millimetres. The solution includes the full boundary of each object. Colour maps on a drawing of the object do not specify its wall material.

## Model and solver

The gallery uses stl2bem 0.11.0, which introduced the rigid plane. The quick start was also tested with 0.10.0. Every plane wave has unit amplitude at the origin. Directions point towards the source. The sign convention for time is exp(+iωt). Sound speed is 343 m/s. All walls are rigid except in the second trefoil calculation.

The six STL surface and air studies requested single precision on the GPU, with 16 interior CHIEF points, the direct solver, near integration and three quadrature points for the dynamic term. For the thin wing the solver used double precision for the matrix and receiver rows. On a CPU the scripts use double precision. Add `--gpu` on a configured system to repeat the GPU path. The recorded two-channel quick start ran on the CPU with 20 interior points. Its default backend depends on the installation. These are separate runs. In the sensor example the maximum change in level over the 144 matched values was below 0.001 dB.

### Two more geometries

The [T1 study](t1.md) starts from three meshes in metres. Its surface runs use a direct solve for four directions, 20 interior constraints, double precision, analytic integration and one dynamic quadrature point per panel. The array study uses adjoint solves. The [ring study](reflection.md) generates a torus in metres. It treats the point sources and the reflecting floor in separate runs. Each direct wave has unit amplitude and zero phase at the origin.

## Working with the output

The surface solver writes `p[triangle, direction, frequency]`. Each air slice in `*-air.npz` stores the complex pressure separately from its mask. To recover the first frequency on the post grid, run

```python
import numpy as np

s = np.load("lattice-air.npz")
grid = np.full(s["ok"].shape, np.nan, dtype=complex)
grid[s["ok"]] = s["p"][:, 0]
points_in_metres = s["xyz"][s["ok"].ravel()]
print(points_in_metres.shape, np.nanmax(np.abs(grid)))
```

The separate `wells-probe.npz` file contains one row per well and one column per frequency. The section script uses the internal `field_masks` routine in stl2bem 0.11.0.

## Reading the figures

The solver stores complex pressure at each triangle centre. For the housing and wing previews, each corner takes a distance-weighted average from incident faces with similar normals. The impeller, T1 and trefoil previews use a local slope estimate between neighbouring triangle centres. Soft shading shows curvature. The frequency study interpolates the signed surface values without lighting. In the trefoil comparison and the unlit 3D viewer each triangle retains its own value. Read individual values and extrema from the viewer or the complex arrays.

Violet through blue, green and yellow to red represents increasing magnitude. The housing uses grey below the incident amplitude and orange above it. Signed plots use blue-grey for negative values and orange for positive values, with light grey at zero. The ring and cavity surface viewers use asinh scaling. The cavity sections show level in dB from violet to pale yellow.

The sections show air pressure. In the six STL examples, points inside the solid and within 0.85 mm of the boundary are excluded. Nearby samples extend to the edge of the mask during interpolation. The post cross sections show the nominal design radius. On the wing the foreground surface and the plane through the air use the same scale and phase. Solid contours mark positive values and dashed contours mark negative values.

The housing preview uses a plane wave at 5 kHz from positive x. The STEP to mesh illustration and directivity experiment use 2 kHz. The impeller preview uses a source azimuth of 310°. The trefoil preview uses the rigid boundary. Compare colours within one study. Each study fixes its own limits across frequencies, poses or directions.

## Resolution

The pressure figures illustrate these meshes and settings. The largest mesh edge is below one sixth of a wavelength at the highest illustrated frequency for each object. This sampling rule alone does not establish convergence. Use [a second mesh](usage.md#comparing-two-meshes) to check a proposed design, especially near gaps and narrow resonances. The [sphere comparison](sphere.md) tests a geometry with a known exact solution. Its errors do not establish an accuracy bound on other objects.
