# Usage

The [quick start](../README.md#quick-start) computes four horizontal responses in Python.
Run the housing examples in [examples/array](../examples/array), where `housing.stl`,
`housing.step` and `mics.csv` are stored. Commands with paths starting in `examples/`
run from the repository root.

- [Choose source directions and frequencies](#frequencies-and-source-directions)
- [Place microphones](#microphone-coordinates) on a [hollow body](#hollow-bodies) or in air
- [Prepare a STEP or STL model](#preparing-cad) and [check openings](#checking-straight-passages)
- [Assign surface materials](#surface-materials)
- [Refine by frequency](#refining-by-frequency) or [compare meshes](#comparing-two-meshes)
- [Resume a sweep](#pausing-and-resuming-a-sweep) or [export responses](#output)

## Optional packages

The default installation runs on the CPU. Install optional packages from the repository root.

| Task | Installation |
|---|---|
| Merge CAD parts on a voxel grid | `python -m pip install ".[prep]"` |
| Mesh a STEP model with Gmsh | `python -m pip install ".[step]"` |
| Export SOFA files | `python -m pip install ".[sofa]"` |
| Compile CPU matrix products for the iterative solver | `python -m pip install ".[numba]"` |
| Run on an NVIDIA GPU with CUDA 12 | `python -m pip install ".[gpu]"` |

For other CUDA versions, install the matching CuPy package. Use `--backend cupy` to require the GPU
or `--backend numpy` to select the CPU.

If your shell cannot find `stl2bem`, run `python -m stl2bem` with the same arguments
from the Python environment where you installed the package. For `stl2bem-prep`,
use `python -m stl2bem.prep`.

## Frequencies and source directions

To compute just two frequencies for sources in front of the +x and −x faces, run

```bash
stl2bem --stl housing.stl --units mm --mics mics.csv --frequencies 500 2000 --azimuths 0 180 --out pair.h5
stl2bem inspect pair.h5 --frequency 2000
```

`--azimuths` alone selects the horizontal plane. Add `--elevations -30 0 30` to compute
all six directions. Azimuth runs from +x towards +y. Elevation runs from −90° at −z
to 90° at +z. Elevation varies fastest. Frequencies in Hz must be in increasing order.

```python
import stl2bem as bem

table = bem.simulate("housing.stl", "mics.csv", units="mm",
                     freqs=[500, 2000], azimuths=[0, 180], elevations=[-30, 0, 30])
p = table.response(frequency=2000, azimuth=180, elevation=30)
print(abs(p))
```

`table.response` returns the complex pressures in microphone order. If a requested
frequency or direction is absent, the error message gives the nearest sample.
`table.level_db` gives all magnitudes in dB relative to the incident pressure at the origin.
Use `source_distance=0.5` for a point source 0.5 m away in each direction.

For an FFT grid, use `--fs` and `--nfft` in place of `--frequencies`. The following
command computes 12 azimuths, seven elevations and five bins from 0 to 2000 Hz.
Add `--dry_run` to estimate memory and time before starting a large calculation.

```bash
stl2bem --stl housing.stl --units mm --mics mics.csv --fs 4000 --nfft 8 --n_az 12 --n_el 7 --backend numpy --precision double --out grid.h5
```

For a full horizontal sweep, use `--n_az 360 --n_el 1`. To sample the direction
straight below the origin, use `--elevations -90`.

For a rigid body, the command line uses single precision by default.
`bem.simulate` uses double precision. Use `--precision double` when comparing
a command line result with the Python example. Both save complex64 pressures.

For large tables, the command line and `solve_table` write one frequency at a time.
`simulate` holds the full result in memory, including when saving a copy with `out`.

### Interior constraints on a rigid body

Use `--chief_band` to skip the extra equations at low frequencies and increase their
weight gradually. The experimental rule estimates where the boundary equations
can lose uniqueness inside the solid. A cavity open to the air can resonate at
a much lower frequency. The default keeps the same interior points and weights
throughout the sweep.

```bash
stl2bem --stl ../devices/speaker.stl --units mm --mics ../devices/speaker.csv --frequencies 500 2000 3000 --azimuths 0 90 --chief_band --out speaker.h5
stl2bem inspect speaker.h5 --frequency 2000
```

In Python, pass `chief_band=True` to `simulate` or `solve_table`. Use the same option
on resume. The [frequency rule](method.md#frequency-dependent-chief-weights) requires
a closed rigid mesh. A dry run shows the transition frequencies. Compare the results
with a finer mesh when the sound level changes sharply.

### Mixed precision for rigid bodies

For a sweep with many directions and few microphones, try `--precision mixed`
with the direct solver. The following commands repeat the [housing sweep](#frequencies-and-source-directions)
and compare the stored pressures with the double precision result.

```bash
stl2bem --stl housing.stl --units mm --mics mics.csv --fs 4000 --nfft 8 --n_az 12 --n_el 7 --backend numpy --precision mixed --out mixed.h5
stl2bem inspect mixed.h5 --progress
stl2bem compare mixed.h5 grid.h5 --maxima
```

In Python, pass `precision="mixed"` to `simulate` or `solve_table`.
The direct solver [refines the receiver rows](method.md#mixed-precision-adjoint-solves)
using LU factors when there are no interior equations. At frequencies with
active CHIEF equations, it uses QR refinement on the GPU and double precision
on the CPU. Solves per direction always use double precision in this mode.
Keep the same interior constraints when comparing results.

Refinement keeps the double precision matrix in memory alongside the single
precision factors. When the extra storage reaches 0.01 GB, the dry run also shows
the memory estimate for `--precision double`. The time estimate assumes a double
precision solve. The dry run counts the frequencies that
will start with LU refinement, QR refinement or double precision. These
counts exclude the uniform plane wave at 0 Hz. Use `--resume` with the same
precision to continue a sweep.

With `--solver iterative --precision mixed`, GMRES uses single precision
for [products in the Krylov basis](method.md#mixed-precision-gmres).
The solver checks the residual in double precision after each restart.
For a first comparison, keep the mesh, CHIEF settings and `--tol` fixed
and run the same case with `--precision double`. See the
[housing comparison](validation.md#mixed-precision-gmres) for an example.

In `stl2bem inspect FILE --progress`, `Single` counts single precision products
within `Products`. A zero is expected when `--krylov auto` selects LSQR, which
runs in double precision. Use `--precision double` with explicit `--krylov lsqr`
or `--check_pressure`. The dry run includes the extra copy of the surface
geometry in memory and estimates time for double precision. If rounding
coordinates to single precision collapses a triangle, GMRES issues a warning
and uses double precision for the mesh.

### Checking for interior resonances

If a rigid body has no CHIEF points, the command line checks whether the
requested frequencies reach the [lower bound for the first interior mode](method.md#frequency-dependent-chief-weights).
The dry run and `stl2bem inspect` report the first sample at or above this
bound. The attribute `interior_bound_hz` gives the bound itself.

This warning identifies frequencies worth checking. A sharp peak can also
come from air in an open cavity. Keep the mesh and microphone positions
fixed and repeat the affected frequencies with CHIEF points or the direct
Burton-Miller solver. A small residual alone cannot distinguish the two
effects.

## Microphone coordinates

Use one row per microphone in the original CAD coordinate frame. A text file may start
with `x,y,z`. Separate the three coordinates with commas or whitespace.
Blank lines and lines starting with `#` are ignored. Row order sets channel order.

By default, `--mics` uses `--units` for both STL and STEP input. For coordinates in
metres and a model specified in millimetres, pass `--mic_units m --units mm`. Check the saved `positions` in metres
after surface projection. A unit mismatch can place several microphones at the
same point. Use `--dry_run` to see the evaluation points in the CAD frame and the
distance from each target to its assigned point in millimetres. For surface microphones
the distance excludes the small offset used to evaluate the pressure.

For a microphone off the surface, the report gives the displacement along
each axis. If several surface positions are equally close, check which one
the solver selected. A dry run leaves the output directory untouched.

In the [housing example](../examples/README.md#microphone-array), the point
`(12, 0, 20)` mm is at the centre of the port opening. The four microphones
in `mics.csv` are on the lid.

| Receiver mode | Position used for the calculation |
|---|---|
| `surface` (default) | Nearest point on the mesh. The port centre projects to the wall, about 5 mm away. |
| `field` | Input point in air. Use this mode for the pressure at the port centre. |
| `snap` | Nearest unused triangle centre. The solver assigns triangles in microphone order. |

Set `--receivers field` on the command line or `receivers="field"` in `simulate`
and supply the coordinates. When comparing meshes, check the projected coordinates
as well as the distance. Two points on opposite sides of the port can be equally
close to its centre.

To inspect surface placement in Python, pass positions in metres in the mesh
coordinate frame. This [STEP example](#step-solids) keeps the CAD origin and
checks the port centre and microphone 3.

```python
import stl2bem as bem

mesh = bem.mesh_from_step("housing.step", units="mm", target_edge=5,
                          min_circle_segments=32, recenter="none")
points = [[0.012, 0, 0.020], [0.023, 0.011, 0.020]]
for row in bem.receiver_projections(points, mesh):
    print(row.location, round(row.distance * 1000, 2), row.ambiguous)
```

The port centre is outside the solid and about 4.96 mm from several equally
close surface points. Microphone 3 is on the surface. For a recentered mesh,
subtract `mesh.info["origin_shift"]` from the CAD coordinates in metres first.
`row.point` gives the projected position in the mesh frame.

For automatic placement, omit `--mics` and use the default receiver mode.
The command line solver selects 24 triangle centres by default.
Set `--n_receivers` to at most the triangle count.

## Pressure around the body

This slice passes through the centre of the housing. The [gallery](../examples#gallery-models)
shows slices through six other models.

```python
import stl2bem as bem
from stl2bem.viz import plane_grid, field_on_points

mesh = bem.build_mesh("housing.stl", units="mm", f_max=2000)
pts, shape = plane_grid(center=(0, 0, 0), u=(1, 0, 0), v=(0, 0, 1), half=(0.2, 0.2), n=(241, 241))
field = field_on_points(mesh, 2000.0, doa=(1, 0, 0), points=pts).reshape(shape)   # NaN inside the body
```

## Surface materials

This Python example puts a locally reacting material on the upper half of a sphere. The two
impedances are illustrative values at 500 and 1000 Hz. The receiver is outside the sphere.

```python
import numpy as np
from stl2bem import mesh_from_arrays, solve_table
from stl2bem.shapes import icosphere

m = mesh_from_arrays(*icosphere(0.1, 2))
ids = np.where(m.centroids[:, 2] > 0, 1, 0)
solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas,
            [500., 1000.], np.eye(3), "coated.h5", receivers=[[0., 0., 0.15]],
            precision="double", backend="numpy", rho=1.2,
            impedance=[600 - 150j, 450 + 80j], material_ids=ids)
```

Assign IDs after merging, remeshing and removing degenerate triangles. The example classifies
each triangle by its centroid. For a sharp boundary, align triangle edges with the material
interface. Rebuild the IDs if the mesh changes, even if the triangle count stays the same.

ID 0 is rigid. IDs 1 through M select successive rows of an M × F impedance table in Pa·s/m.
For a second material, add a row and give its triangles ID 2. Every row must be used.
A scalar impedance applies at all frequencies. Supply one value per computed frequency
in order for a frequency response, including a finite nonzero value at DC if present.
There is no interpolation or extrapolation. Use the [sign convention](method.md#locally-reacting-surfaces)
and specify the air density `rho` in kg/m³. An absorption coefficient alone cannot determine
the complex impedance.

For a constant normalized admittance over the entire body, pass e.g. `normalized_admittance=0.6+0.2j`
in place of `rho`, `impedance` and `material_ids`. Changing the material input requires a new table.

For surface microphones, pass both the evaluation points and the correction weights.
Reuse them when comparing the same body with and without a coating.

```python
from stl2bem import surface_receivers

rec, weights, _ = surface_receivers([[0.1, 0., 0.], [0., 0., 0.1]], m, resolve_seams=True)
for name, material in [
    ("rigid", {}),
    ("pad", dict(rho=1.2, impedance=[600 - 150j, 450 + 80j], material_ids=ids)),
]:
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas,
                [500., 1000.], np.eye(3), f"{name}.h5", receivers=rec,
                receiver_elements=weights, precision="double", backend="numpy", **material)
```

Use `resolve_seams=True` for microphones very close to a triangle boundary on a flat face.
It leaves the projected positions unchanged. The default uses the zero-height weights.

To avoid storing the full system matrix, pass `solver="iterative"` to the same CPU calls.
Use `krylov="lsqr"` for a direct comparison with a CHIEF least-squares solve. Check
`solver_converged` for frequencies with `solver_iterations >= 0`. The solver tests
its relative residual estimate against `tol`. A plane wave at DC is filled
analytically and has iteration count −1. The cost estimate for rigid bodies
does not include the extra work or near-entry storage for surface impedance.

A small residual can still give a large pressure error near a cavity resonance.
To compare both iterative solutions, use `--solver iterative --check_pressure`.
The command selects double precision. In Python, pass `solver="iterative"`,
`precision="double"` and `check_pressure=True` to `solve_table`. Both solves
use the same mesh, boundary conditions and preconditioner. For many directions
the extra forward solves can dominate the cost.

For repeated solves on one mesh, construct `field = NearField(mesh)` with
`from stl2bem.iterative import NearField`. Pass `nearfield=field` to
`solve_table` and `nearfield_nnz=field.nnz` to `estimate_cost`. The command
line computes the pairs once and uses the count in its estimate.

To use an NVIDIA GPU for either solver, set `backend="cupy"` explicitly. Start with
`precision="double"` for reference tables. For larger problems, try the following
settings in the same `solve_table` call and check representative frequencies against
the reference, especially on [thin walls](validation.md#gpu-solves-with-impedance).

```python
gpu_options = dict(backend="cupy", solver="iterative", precision="single", tol=1e-6)
```

Pass `**gpu_options` in place of the corresponding individual keywords. The tolerance
controls a solver residual. The pressure error also depends on conditioning and mesh size.

### Command line

For a uniform impedance, add `--impedance 600-150j --rho 1.2` to a normal run.
For a frequency response, use `--materials pad.npz --rho 1.2` instead. Both options
default to double precision on the CPU, including with `--backend auto`. Select
`--backend cupy` explicitly for GPU runs. Both solvers accept `--integration analytic`
and `--integration near` with the default CHIEF formulation, with or without
interior points.

Create the NPZ file with `numpy.savez` using the following arrays.

| Key | Contents |
|---|---|
| `freqs` | Hz in solver order, either `--frequencies` or `np.fft.rfftfreq(nfft, 1 / fs)` |
| `impedance` | one row per material in Pa·s/m, or a vector for one material |
| `material_ids` | mixed surfaces only, one integer per triangle |
| `centroids` | mixed surfaces only, `mesh.centroids` in metres from `build_mesh` with the CLI units, scale and recentering |

Supply the last two arrays together. The CLI checks the frequencies and triangle
centroids even with `--dry_run`. Regenerate the file after remeshing. For surface
microphones close to a flat material interface, use `--resolve_seams` in both runs.
Output names generated for impedance include `_impedance`. Use distinct `--out`
paths when comparing multiple materials.

### Absorptive pad example

Run the [example](../examples/pad/run.py) from the repository root.

```bash
python examples/pad/run.py --out pad
```

Eight microphones sit on the two long sides of a 160 × 100 × 50 mm box. A pad covers
the positive-x half of the top. Only the boundary condition changes between `rigid.h5`
and `pad.h5`. The impedance values are illustrative. The model neglects pad thickness.

For microphones 1–7 relative to microphone 0, `changes.csv` reports the change in
level ratio (dB) and wrapped phase difference (degrees). Each row uses
`(p_i / p_0)_pad / (p_i / p_0)_rigid` at one azimuth and frequency. The 10,080 rows
cover 360 horizontal directions and 500, 1000, 1500 and 2000 Hz.

To reuse the saved inputs on the command line, run

```bash
stl2bem --stl pad/box.stl --units m --mics pad/mics.csv --materials pad/pad.npz --rho 1.2 --resolve_seams --fs 4000 --nfft 8 --dyn_quad 7 --n_az 360 --n_el 3 --out pad/cli.h5
```

The CLI grid includes elevations −90°, 0° and 90° per azimuth. Compare
`p[:, 1::3, :]` in `cli.h5` with `p` in `pad.h5`. For the horizontal plane alone, use `--n_el 1`.

## Localization error of a table

Use [the FFT grid](#frequencies-and-source-directions) to estimate the azimuth of
each horizontal source with SRP-PHAT. The simulated pressures include scattering
by the housing. The steering vectors use the same microphones in free space.

```python
from stl2bem.analysis import azimuth_ring, doa_error, free_field, load_table, summarize

body = load_table("grid.h5", elevations=[0], band=(500, 2000))
model = free_field(body, doa=azimuth_ring(360))
errors = doa_error(body, model, method="srp-phat", search="azimuth")
print(summarize(errors))
```

The input contains 12 horizontal sources spaced 30° apart. The estimator searches
360 azimuths at 1° intervals. Using the same 30° grid for both can hide small errors.
`search="azimuth"` adds the signed azimuth error. The directions in `model`
determine where the estimator searches. To test a subset of sources, pass their
indices in `sources`. The results follow that order.

A planar array in free space can give the same score to a source above the
array and its reflection below. `errors["ambiguous"]` marks tied directions.
`errors["angle_bounds"]` gives the smallest and largest 3D errors in degrees
among them. `errors["elevation_error"]` is positive when the estimate lies
above the source. `errors["elevation_bounds"]` gives the minimum and maximum
signed elevation errors in degrees. The estimate uses the first maximum.
Scores within `1e-14 + 1e-12 * abs(peak)` of the maximum count as tied.
The bounds cover only these ties. They do not estimate the effects of noise.

To check interpolation at the same elevation, keep every other direction
and estimate the pressures at the six omitted azimuths. The input to
`interpolate_azimuths` must cover a full circle at equal intervals.
For point sources, select one range with `distance` in metres.

```python
from stl2bem import compare_tables

training = body.select(doa=slice(None, None, 2))
held = body.select(doa=slice(1, None, 2))
estimate = training.interpolate_azimuths(held.az_el[0])
rows = compare_tables(estimate, held)
print(max(row["relative_pct"] for row in rows))
```

This checks a 60° spacing. To check 30°, compute 24 azimuths with `--n_az 24`
and repeat the comparison.

### Evaluating new directions from saved receiver rows

To add plane-wave directions later, include `--save_adjoint` in the original
solve. This selects one solve per receiver. From `examples/array`, run

```bash
stl2bem --stl housing.stl --units mm --mics mics.csv --fs 4000 --nfft 8 \
  --azimuths 0 --elevations 0 --backend numpy --precision double --save_adjoint --out rows.h5
```

The file now contains the receiver rows for each nonzero frequency. To
compute 12 new azimuths at two elevations, use

```python
from stl2bem import evaluate_directions

table = evaluate_directions("rows.h5", range(15, 360, 30), [-15, 15], band=(500, 2000))
print(table.p.shape)
```

This returns four microphones, 24 directions and four frequencies. The
function evaluates the incident field at the new directions and applies the
stored rows. It leaves the file unchanged. It uses NumPy by default. Set
`backend="cupy"` for the GPU or lower `doa_chunk` to use less temporary memory.

When contributions from different elements nearly cancel, rounding in the
sum can affect the final pressure. Use `precision="double"` in
`evaluate_directions` or `--precision double` in `stl2bem evaluate` to compute the
incident field and the sums in double precision. This reuses the saved rows.
If the original solve needs more precision, repeat it with `--precision double`.

By default Python returns `complex64` pressures and uses the precision of the
stored rows for the calculation. With `precision="double"` the result is
`complex128`. The file on disk stays unchanged.

The command reads saved rows and writes the CSV one frequency at a time.
To export the same responses, run

```bash
stl2bem evaluate rows.h5 --azimuths 15 45 75 105 135 165 195 225 255 285 315 345 \
  --elevations -15 15 --band 500 2000 --csv extra.csv
```

In Python, pass `save_adjoint=True` and `out` to `simulate`, or pass
`save_adjoint=True` to `solve_table`. Use the same option on resume.
`--dry_run` reports the additional storage. With many receivers it can
exceed the pressure table size. A paused table can supply a completed band.
The original convergence and pressure checks apply to the original solve.
Changing the mesh, microphones, boundary conditions or frequencies requires
a new solve.

### Interpolating across elevations

For a pressure table without saved rows, `Table.interpolate_directions`
estimates pressures between sampled directions. It needs at least four
elevations. Each ring away from the poles must contain four or more
equally spaced azimuths covering the circle. To check an omitted elevation
in [the housing sweep](#frequencies-and-source-directions), run

```python
from stl2bem import compare_tables, load_table

training = load_table("grid.h5", elevations=[-90, -30, 30, 90])
held = load_table("grid.h5", elevations=[0])
estimate = training.interpolate_directions(range(0, 360, 30), 0)
rows = compare_tables(estimate, held)
print(max(row["relative_pct"] for row in rows))
```

The method divides the pressure by the free-field response before fitting
cubic splines and restores that response at the requested angles. For raw
complex pressure interpolation, pass `normalize=False`. For point sources
at multiple ranges, select one `distance` in metres. The requested elevations
must lie within the sampled range. Check the directional spacing at the
highest frequencies you intend to use.

## Hollow bodies

For a perfectly rigid enclosure, model the surfaces in contact with the air that
connects to the source and microphones. A sealed air pocket has no effect on
exterior scattering. In a cup, bottle or duct, air can enter through the opening,
so the inside walls and the rim belong to the scattering surface. The triangles
must still form a closed boundary around the wall material.

For an open or non-manifold edge, the error gives the endpoints in metres
before recentering and identifies the adjacent input triangles. An open edge
has just one triangle. A non-manifold edge has more than two.

If adjacent triangles disagree on orientation, `build_mesh` tries to repair
the winding using the facet normals. If a closed surface still has inconsistent
winding, fix the orientation in the source model and export the STL again.

If the STL includes a separate inner wall around a sealed pocket, the mesh
report flags possible enclosed shells. All triangles are retained by default.
To omit enclosed shells without changing the outer triangles, run

```bash
stl2bem --stl housing.stl --units mm --exterior_only --mics mics.csv --frequencies 2000 --azimuths 0 --dry_run
```

The example housing has an open port. Its inner walls connect to the outer
surface around the rim, so this command removes **zero triangles**. A separate
closed shell inside a sealed housing would be removed.

```python
import stl2bem as bem

mesh = bem.build_mesh("housing.stl", units="mm", exterior_only=True, verbose=False)
print(mesh.info["removed_shells"], mesh.info["removed_triangles"])
```

Filtering precedes recentering and can change triangle indices. Recompute
microphone indices and CHIEF points on the resulting mesh. To transfer one
material label per original STL facet, in file order, use

```python
import numpy as np

material_ids = np.asarray(original_labels)[mesh.source_triangle_indices]
```

The indices refer to the file passed to `build_mesh` or the triangle array
passed to `mesh_from_arrays`. Voxelization creates new triangles, so assign
materials on the prepared mesh when using `stl2bem-prep --pitch`.

This option keeps separate external bodies and requires closed, consistently
wound shells. It rejects contact and intersections between shells. Within a shell,
triangles may meet only along their shared edge or at their shared vertex.
If two triangles violate these conditions, the error identifies one pair by
zero-based index in the input and gives both centroids in metres before
recentering. Use the indices to locate the facets in the original STL.

The solver does not model transmission through walls or a separate sound field
in a sealed pocket.

## Preparing CAD

### STEP solids

With the [STEP extra](#optional-packages), one STEP file can contain a single solid or
several bodies separated by air. Keep all parts in the same coordinate frame.
From `examples/array`, mesh the ported housing and calculate four horizontal responses.

```bash
stl2bem --step housing.step --units mm --target_edge 5 --mics mics.csv --frequencies 2000 --azimuths 0 90 180 270 --precision double --out cad.h5
```

```python
import stl2bem as bem

table = bem.simulate("housing.step", "mics.csv", units="mm", target_edge=5,
                     freqs=2000, azimuths=[0, 90, 180, 270])
```

STEP stores the unit of the model. Here `mm` specifies the unit of the requested edge
length and the microphone coordinates. Gmsh may produce edges longer than the target.
Check `table.attrs["edge_max_m"]` for the longest edge in metres.

For a small round port, add `--min_circle_segments 32` to the STEP command or
`min_circle_segments=32` to `simulate` or `mesh_from_step`. Each full circular CAD edge
gets at least 32 segments. A circle split into arcs is unaffected. Check `n_circles` in
the table attributes for the number of matching edges. The setting controls the rim.
Check the mesh inside the bore separately.

To keep the same triangles across runs, save an STL in the original CAD frame.

```bash
stl2bem-prep housing.step --units mm --target_edge 5 --out housing_5mm.stl
```

Use `--max_triangles` with `stl2bem` or `stl2bem-prep` to reject a mesh whose
estimated or final triangle count exceeds the limit. Meshing can use more memory than the estimate suggests.
For touching or overlapping parts, fuse them in CAD or use the STL workflow below.
If the CAD has a gap but the triangles intersect, reduce `--target_edge`. A finer
rim can also help when a shaft fits inside a circular opening.

### STL assemblies

The solver needs closed, consistently oriented surfaces. CAD assemblies often
contain overlapping parts. To merge STL parts, pass their file paths together
to `stl2bem-prep` and set `--pitch` in the chosen input units.

The pitch sets the voxel spacing in input units. By default the command samples
each surface and fills the cells it encloses. This can thicken walls and narrow gaps.
Use `--keep_all` to keep disconnected bodies and `--align_z` to align a horizontal
face with the grid.

If each STL contains one closed shell with consistent winding, `--solid` fills
cells whose centres lie inside any part. This can preserve a narrow gap between
parts, but a thin wall can fall between cell centres. Both methods fill sealed cavities.
For a single shell, the report compares the input and output volumes. With `--solid`
the command stops if the shell splits or the number of through holes changes.
For an assembly, check the merged surface directly. In Python, pass `solid=True`
to `stl2bem.prep.voxel_union`.

When exporting an STL from CAD, set the maximum edge length to
about λ/6 at the highest frequency. The mesh report checks the longest edge
and lists how many elements exceed this guideline. To check accuracy, compare
the pressures on successively finer meshes at representative frequencies.

To check a port or a microphone in air, pass a point inside the air space in
the original STL coordinates and units. This example runs from the repository root.

```bash
stl2bem-prep examples/gallery/models/bottle.stl --units mm --pitch 4 --air_point 0 0 80 --out body.stl
```

Repeat `--air_point X Y Z` for additional points. For a port, check both the
opening and a point inside the cavity. A blind recess can pass the first check.
The command reports the smallest distance to the prepared surface and stops
before writing if a point lies on the surface, in solid material or inside a
sealed shell. In Python, pass `air_points=[[0, 0, 80]]`
to `stl2bem.prep.voxel_union` and read `info["air_clearance"]` in input units.
For surface microphones, place the check point in the adjacent air.

In the [two-chamber example](../examples#arrays-and-cavities), the bore must
connect the chambers. Two points in air can still have a blocked path between them.
Use `--air_path` with both endpoints to check the entire straight segment.

```bash
stl2bem-prep examples/devices/coupled.stl --units mm --pitch 2 --solid --air_path 0 0 50 0 0 17 --out coupled-merged.stl
```

Repeat `--air_path` for each straight section of a bent passage. A segment that
touches the prepared surface or lies inside a sealed shell stops the command before
it writes the STL. In Python, pass `air_paths=[[[0, 0, 50], [0, 0, 17]]]` to
`voxel_union`. A clear line does not establish the width of a bore. Compare its
cross-section and wall thickness with the CAD model.
Reduce the pitch and compare microphone responses at the same frequencies, especially near resonances.

For a single closed shell, the voxelization report also warns about a change in the number
of through holes or a sampled loss of air space. See the
[accuracy guidelines](method.md#accuracy-guidelines) for the scope of these checks.

### Checking straight passages

To inspect one closed STL without writing a mesh, run

```bash
stl2bem-prep examples/devices/coupled.stl --units mm --report_passages
```

The report pairs openings on opposite faces of a wall. It gives the centre between
the rims, their minimum width and the distance between their planes in input units.
A polygonal rim can be narrower than the diameter in CAD. You can use the centre
with `--refine_at` and choose a radius that reaches the wall.

Voxelization requires the [prep extra](#optional-packages). Add `--report_passages`
to a `--pitch` command to check which straight paths through each opening survive. For example, compare pitches of 2 and 4 mm on
the same two chambers, using a different output name for each.

```bash
stl2bem-prep examples/devices/coupled.stl --units mm --pitch 2 --report_passages --out fine.stl
stl2bem-prep examples/devices/coupled.stl --units mm --pitch 4 --report_passages --out coarse.stl
```

Passage 1 opens to the exterior. Passage 2 connects the chambers. With the
4 mm pitch, the report finds no straight path through passage 2. With the 2 mm
pitch, some paths remain open and others are blocked. Check the cross-section
before using either mesh.

`--report_passages` issues warnings and allows the file to be written. Add
`--air_point 0 0 50 --air_point 0 0 17` to check that both points lie in air
connected to the exterior. At 4 mm the second point fails this check and the
command stops before writing. See the [sampling limits](method.md#accuracy-guidelines).

### Refining a closed mesh

If the STL already contains the port and its inner walls, use `--max_edge`
to subdivide the surface. This takes one closed, consistently wound STL.
It preserves the existing facets and cannot restore a missing opening.

For a global limit, subdivide the STL directly in the solver. The
[slotted enclosure](../examples/README.md#arrays-and-cavities) has a 2 mm opening
and four microphones. From `examples/devices`, limit the edges to 8 mm and compute
the response at 2 kHz for four azimuths. The solver stops if subdivision would
exceed 3,000 triangles.

```bash
stl2bem --stl slit.stl --units mm --mics slit.csv --max_edge 8 --max_triangles 3000 --frequencies 2000 --azimuths 0 90 180 270 --precision double --integration near --dyn_quad 3 --out slit.h5
```

```python
import stl2bem as bem

table = bem.simulate("slit.stl", "slit.csv", units="mm", max_edge=8, max_triangles=3000,
                     freqs=2000, azimuths=[0, 90, 180, 270], integration="near", dyn_quad=3)
```

The microphone coordinates stay in the original CAD frame. For a surface with
several materials, prepare the material IDs and centroids on the final mesh.
Use `--dry_run` to see the triangle count and the memory estimate before solving.

For closely spaced walls, `--integration near --dyn_quad 3` corrects the
[double layer](method.md#discretization) on nearby triangles. To check the
integration, repeat the solve with `--dyn_quad 7` and a new output file.
Then keep the integration settings fixed and reduce the edge limit to check
the mesh. These tests address different sources of error.

The dry run counts candidate pairs for the correction. Its time estimate excludes
the extra work. For a Python estimate on long, thin triangles, pass
`correction_nnz=count_correction_pairs(mesh, positions)` to `estimate_cost`.
Import `count_correction_pairs` from `stl2bem.kernels` and supply the receiver
positions in metres in the mesh frame. The default count can be too low.

For local subdivision or a reusable STL, use `stl2bem-prep`. From the repository
root, limit edges to 18 mm throughout the mesh and 2 mm near a point in the pipe.
All lengths and coordinates use the input STL units.

```bash
stl2bem-prep examples/gallery/models/pipe.stl --units mm --max_edge 18 \
    --refine_at 40 0 120 --radius 14 --local_edge 2 --max_triangles 12000 \
    --air_point 40 0 120 --out pipe_fine.stl
```

Select a radius that reaches the wall. The local limit applies to edges whose
midpoints lie inside the sphere and increases gradually outside it. Repeat
`--refine_at X Y Z` to specify more centres. The command warns if a sphere of
positive radius specified with `--refine_at` contains no edge midpoint.
It stops before writing if the triangle count would exceed `--max_triangles`.

In Python, use metres in the mesh coordinate frame. To keep the original STL
origin, load the mesh with `recenter="none"`.

```python
from stl2bem import build_mesh
from stl2bem.prep import refine_mesh

mesh = build_mesh("examples/gallery/models/pipe.stl", units="mm", recenter="none")
fine = refine_mesh(mesh, .018, centers=[[.040, 0, .120]], radius=.014,
                   local_edge=.002, max_triangles=12000)
```

Each child triangle inherits the original facet index in
`fine.source_triangle_indices`. Use this array to transfer material labels
before exporting. STL files do not store this mapping.

### Finding gaps and thin walls

Use `--max_gap` to find facing walls across air, or `--max_wall` to find
both sides of a thin solid. This example searches for air gaps up to 11 mm
wide and refines around both ends of each sample.

```bash
stl2bem-prep examples/gallery/models/boat.stl --units mm --max_edge 18 \
    --max_gap 11 --local_edge 2 --radius 2 --max_triangles 20000 --out boat_fine.stl
```

Choose the search limit slightly above the nominal width to allow for STL
rounding. `--radius` is the refinement radius around each endpoint. You can
combine both searches with `--refine_at`. If no search finds a sample and no
centre is supplied, the command stops before writing.

In Python, `stl2bem.prep.find_close_surfaces(mesh, max_gap=.011, max_wall=.005)`
returns two arrays of endpoint pairs in metres. For a nonempty array `gaps`,
pass `centers=gaps.reshape(-1, 3)` to `refine_mesh` to refine around the air gaps.
See the [accuracy guidelines](method.md#accuracy-guidelines) for sampling limits.

### Sizing edges by frequency and width

Use `--f_max` to set a global edge limit from the highest frequency in Hz.
The sound speed defaults to 343 m/s. Set `--c_sound` to the value used in
the solver. If you also give `--max_edge`, the smaller limit applies.

```bash
stl2bem-prep examples/gallery/models/boat.stl --units mm --f_max 3000 \
    --max_gap 11 --edges_per_span 6 --max_triangles 20000 --out boat_sized.stl
```

Here a 10 mm air gap sets a local limit of 10/6 mm at both walls.
Each measured width sets its own limit. The radius defaults to a quarter
of that width. Set `--radius` to use the same radius everywhere.
Use `--edges_per_span` with `--max_gap`, `--max_wall` or both. For explicit
centres, use `--refine_at` with `--local_edge`.

The search samples the input mesh before subdivision. If long triangles
span a small opening, subdivide first and repeat the search on the finer
mesh. In Python this keeps the original facet indices.

```python
from stl2bem.prep import find_close_surfaces, refine_mesh

# mesh is a closed surface in metres.
base = refine_mesh(mesh, max_edge=.006, max_triangles=30000)
gaps, _ = find_close_surfaces(base, max_gap=.011)
if len(gaps):
    fine = refine_mesh(base, f_max=3000, spans=gaps, edges_per_span=6,
                       max_triangles=60000)
```

## Sharing tables

The [microphone array example](../examples/README.md#microphone-array) creates `table.h5`.
The CLI stores the model filename without its directory. The `description` attribute
identifies the input as STL or STEP.
Choose filenames and a body name suitable for sharing. The body name also supplies the
default SOFA title.

Tables from stl2bem 0.4.1 and earlier can contain local paths. Resuming a calculation
preserves existing metadata. To prepare a separate copy, run

```bash
python -m stl2bem.clean_paths table.h5 shared.h5
```

The destination must be new. The command copies the datasets and removes directories
from `stl_file`, `stl_path`, `step_file`, `mesh_file`, `sofa_file`, `body_id`,
`reference_body` and the CLI's STL and STEP descriptions. Editing attributes in place can leave old text in unused
file space. Review custom metadata, filenames and any SOFA contact details separately.

## Comparing two meshes

Use the [STEP example](#step-solids) to create `cad.h5` with a target edge length
of 5 mm. In the same folder, reduce the target to 3.5 mm. Keep the microphone
coordinates, frequency, directions and precision fixed.

```bash
stl2bem --step housing.step --units mm --target_edge 3.5 --mics mics.csv --frequencies 2000 --azimuths 0 90 180 270 --precision double --out fine.h5
stl2bem compare cad.h5 fine.h5 --limits 1 0.1 1 --maxima --csv changes.csv
```

The second table supplies the reference pressure for relative differences.
The four rows of `changes.csv` correspond to the four microphones at 2000 Hz
and zero elevation. To check a band, compute both tables on the same frequency
grid.

To check the second microphone in the horizontal plane, select its row
in `mics.csv` and the elevation. The command reads only the selected
pressures and retains the original microphone and source numbers.

```bash
stl2bem compare cad.h5 fine.h5 --microphone 2 --elevation 0 --maxima
```

In Python the same filters are `microphone=2` and `elevation=0`. Each can
be used alone. When point sources at a selected elevation have different
ranges, specify `--distance` in metres (Python `distance`). Both tables
must still use the same channels and sources in the same order.
With a selection, the limits apply only to the selected responses.

The three example limits are 1% relative complex pressure difference, 0.1 dB level
difference and 1 degree phase difference. The last two apply to the 95th percentile
over azimuth. Each selected microphone and elevation must meet all three for a frequency to
count as within limits. Omit `--limits` to report differences alone. When the
reference pressure is small, compare `relative_pct` with `incident_rms_pct`.
The latter expresses the RMS difference as a percentage of the incident
pressure at the origin.

`--maxima` reports the source direction and both pressure magnitudes at the
largest individual pressure, level and phase differences. Each maximum can
occur at a different azimuth. A large level change at a weak microphone can
coincide with a small absolute pressure change. These individual maxima do
not affect the three limits.

In Python, `maxima=True` adds the same details to each row. For example,
`level_source` is the source number starting at 1 and `level_azimuth_deg` is
its azimuth. Use `table.p[:, level_source - 1, :]` to locate that source in
the pressure array. The number is `None` if no source has nonzero pressure
in both tables for that row.

```python
import stl2bem as bem

for row in bem.compare_tables("cad.h5", "fine.h5", limits=(1, 0.1, 1), maxima=True):
    print(row["microphone"], row["status"], row["level_db_max"], row["level_azimuth_deg"])
```

With `--limits`, the report identifies the lowest frequency outside the limits
or with an undefined difference. It shows the first affected microphone and
elevation at that frequency. The CSV includes all affected rows.

### Refining by frequency

The air in the housing moves through the port in the lid. Near a resonance,
the microphone pressures can depend strongly on the mesh inside the port.
To refine this part of the STL, centre the region halfway through the lid at
`(12, 0, 18)` mm. This example checks frequencies below, near and above the peak.

```python
import stl2bem as bem

results = bem.refine_frequencies(
    "housing.stl", "mics.csv", units="mm", freqs=[300, 840, 2000],
    azimuths=[0, 90, 180, 270], edge_lengths=[15, 6, 4, 3, 2, 1.5, 1],
    refine_at=[12, 0, 18], radius=6, limits=(1, 0.1, 1), max_triangles=2500,
)
for result in results:
    print(result.frequency_hz, result.status, result.triangles)
    if result.table is None:
        for row in result.checks:
            if row["status"] != "within":
                print(row["microphone"], row["elevation_deg"], row["status"])
```

Each frequency stops separately. Only meshes with more triangles than the last
one count. For STL, omit `refine_at` and `radius` to subdivide the whole surface.
For STEP, `edge_lengths` sets successive meshing targets on the solid.
All lengths above use the CAD units. For STEP, `recenter="bbox"` keeps the centre of the first mesh fixed. The microphone shift limit `max_shift`
is in metres, as in `compare_tables`.

The limits apply to relative complex pressure (%), **maximum** level difference
(dB) and **maximum** phase difference (degrees) at each microphone and elevation.
See the [three-mesh comparison and margin](method.md#refinement-by-frequency).
Use `reference=table` to check the finest result against independent pressures
with the same coordinates, frequencies and phase convention.

| Status | Result and next step |
|---|---|
| `stable` | `result.table` holds the finest response tested at this frequency. |
| `too_few_meshes` | Fewer than three distinct mesh sizes. Supply smaller edge lengths. |
| `needs_refinement` | Check the microphone and the failed comparison in `result.checks`. Extend the sequence or refine a different region. |
| `reference_mismatch` | The meshes agree with each other. Check the geometry and the independent reference. |
| `triangle_limit` | The next mesh exceeded the requested count or the STEP estimate. Check available memory before raising `max_triangles`. |

An unresolved frequency has no table. The rows in `checks` describe the last
three meshes. `coarse_middle`, `coarse_fine` and `middle_fine` identify the pairs,
`margin` gives the allowance for further change and `reference` compares the last
mesh with the optional reference. Check the phase changes between frequencies
before combining responses from different meshes.

### Checking two references

A small difference from one mesh can be misleading near a resonance. To check
the reference itself, compute a third table with the same microphones and sources.

```bash
stl2bem --step housing.step --units mm --target_edge 3 --mics mics.csv --frequencies 2000 --azimuths 0 90 180 270 --precision double --out check.h5
stl2bem compare cad.h5 fine.h5 --second_reference check.h5 --limits 1 0.1 1 --csv pairs.csv
```

The report gives the maximum relative difference for each pair. In the CSV
and in `compare_tables(..., second_reference="check.h5")`, the `pair` field
identifies the two pressures. The right side supplies the denominator.

| Pair | Files in this example |
|---|---|
| `table/reference` | `cad.h5` and `fine.h5` |
| `table/second_reference` | `cad.h5` and `check.h5` |
| `reference/second_reference` | `fine.h5` and `check.h5` |

All three pairs must meet the limits at every selected microphone and elevation
for a frequency to count as within limits. The report lists frequencies where
the references disagree or a difference is undefined. The CHIEF point count
can change with the target edge length, including a switch from zero to a
positive count. Check the counts before attributing a change to the mesh alone.

### Matching samples and coordinates

For different frequency grids, use `--common` (Python `common=True`) to compare all
exact matches across all input tables, or `--frequency 2000` for one shared sample.
Any incomplete frequency in the selection stops the comparison.
Check the triangle and CHIEF point counts printed for each table.
Keep the same direction and microphone order, phase origin, sound speed and source
positions. Surface projection can move a microphone. The default tolerance for this
shift is 1 micrometre. If the shift exceeds the tolerance, the error identifies
the microphone with the largest displacement and gives both positions in
millimetres relative to the phase origin.

For meshes prepared in Python, store the CAD origin shift
with `extra_metadata={"origin_shift": mesh.info["origin_shift"]}` in `solve_table`
when comparing against a recentered CLI table. Check both placements before increasing
`--max_shift` (metres). The [difference measures](method.md#comparing-pressure-tables)
describe agreement between tables. Both meshes can miss a narrow peak between samples.
Sample both sides of each peak or dip. Similar peak heights can hide a shift in
frequency or a phase difference at another microphone.

## Combining frequency bands

Use the [microphone array example](../examples/README.md#microphone-array) to
create `table.h5` at 2000 Hz. In the same folder, calculate three lower frequencies.

```bash
stl2bem --stl housing.stl --units mm --mics mics.csv --frequencies 500 1000 1500 --azimuths 0 90 180 270 --precision double --out low.h5
```

```python
import stl2bem as bem

table = bem.join_frequencies("low.h5", "table.h5")
print(table.freqs)
print(table.azimuth_rms(elevation=0)[0])
```

The result holds the four frequencies in ascending order. The second line of
output gives the RMS pressure at the first microphone across the four directions.
Each frequency must occur exactly once. For overlapping bands, pass `Table`
objects selected with `load_table(..., band=(lo, hi))`. Both endpoints are included.

Use the same body, boundary conditions, phase origin, sound speed, microphones
and sources. Microphone coordinates must match exactly. The function reads the
pressures into memory and leaves the files unchanged. It cannot verify that two
meshes represent the same object. Check each file's mesh and CHIEF settings
separately. The highest frequency in a band can affect CHIEF point selection.

### Phase changes between frequencies

A change of mesh can introduce a phase jump even when the two tables agree
at each frequency within the chosen limits. To check the change between samples,
compare the combined table with a single mesh over the same band.

```bash
stl2bem --stl housing.stl --units mm --mics mics.csv --frequencies 500 1000 1500 2000 --azimuths 0 90 180 270 --precision double --out full.h5
stl2bem compare low.h5 full.h5 --common --phase_step
```

```python
import stl2bem as bem

table = bem.join_frequencies("low.h5", "table.h5")
for row in bem.compare_tables(table, "full.h5", phase_step=True, microphone=1):
    if row["frequency_hz"] == 2000:
        print(row["step_from_hz"], row["frequency_hz"], row["phase_step_deg_p95"])
```

This example uses the same mesh throughout. For each direction the comparison
subtracts the two phase changes and wraps the difference to ±180 degrees.
The CSV records the 95th percentile and maximum absolute difference for each
microphone and elevation. The first frequency has no preceding sample.
A direction with zero pressure at either endpoint in either table is excluded
and counted in `step_nulls`.

Use at least two increasing frequencies. With `--common`, the intervals are
between successive shared frequencies, so check their spacing. The three
`--limits` still apply to individual frequencies only.

## Output

The commands below use `table.h5` from the [microphone array example](../examples/README.md#microphone-array)
and `grid.h5` from the [frequency sweep](#frequencies-and-source-directions).

`stl2bem inspect` shows the dimensions, frequency range and number of completed
frequencies without loading the pressure array. Select one frequency to preview individual microphone responses.
With `--csv` alone the command requires a complete table. To export part of a paused
calculation, select a completed frequency with `--frequency`.

```bash
stl2bem inspect table.h5
stl2bem inspect table.h5 --frequency 2000 --azimuth 0
stl2bem inspect table.h5 --frequency 2000 --csv responses.csv
stl2bem inspect grid.h5 --csv all_frequencies.csv
```

The CSV uses one row per frequency, direction and microphone. Microphone 1 corresponds to the first
input row, which is `table.p[0]` in Python. Columns include magnitude, relative level in dB, phase in degrees and both
components of the complex pressure. The file must be new.
In Python, `bem.write_csv(table, "responses.csv")` accepts either a table returned by
`simulate` or a path to an HDF5 file. Add `azimuth=0` to export one direction across
the frequency sweep.

The command line solver writes one HDF5 file per body. Pass `--out table.h5` to set the name.
If `--out` is a directory, the filename includes the body, direction grid,
point-source distance when applicable, formulation and receiver count.
Choose a separate output for each solver or frequency grid. Use `--overwrite`
to replace existing files or `--resume` to continue the same calculation.
Resuming continues only the main HDF5 file. If a requested free-field or SOFA
file already exists, move it or omit its export option before resuming.

### Frequency response at one microphone

To see how the response varies with frequency across the horizontal plane,
use the [frequency sweep](#frequencies-and-source-directions). The second
microphone is the second row in `mics.csv`.

```bash
stl2bem inspect grid.h5 --spectrum 2 --elevation 0 --csv spectrum.csv
```

Each row gives the root mean square (RMS) of the 12 pressure magnitudes at
one frequency, relative to the incident pressure at the origin. The level
in dB is 20 times the base-10 logarithm of that RMS. Every stored direction
at the selected elevation has equal weight, including repeats. If the point
sources span several distances, select one with `--distance` in metres.

The command needs a complete table with distinct frequencies. Its maximum
and minimum refer to the sampled frequencies. For a narrow resonance, add
samples around the peak and [compare both meshes](#comparing-two-meshes)
at the same frequencies.

```python
import stl2bem as bem

table = bem.load_table("grid.h5")
rms = table.azimuth_rms(elevation=0)
print(table.freqs, rms[1])
```

The rows of `rms` follow microphone order. Its columns follow `table.freqs`.
Use `table.response` for the complex pressure from a single direction.

### Impulse response

An incident wave can reach a microphone before it reaches the origin.
The time axis therefore includes negative times. For the housing in
[examples/array](../examples/array), compute the response to a plane wave
from the +x direction.

```bash
stl2bem --stl housing.stl --units mm --mics mics.csv --fs 4000 --nfft 160 --azimuths 0 --backend numpy --precision double --out sweep.h5
```

The frequency spacing is 25 Hz, so one period lasts 40 ms. The following
example samples that period at 16 kHz and finds the largest absolute value
at the first microphone.

```python
import numpy as np
import stl2bem as bem

table = bem.load_table("sweep.h5")
time, h = table.impulse_response(sample_rate=16000, taper_from=1500)
peak = np.argmax(np.abs(h[0, 0]))
print(time[peak], h[0, 0, peak])
```

The result has 640 samples per microphone and direction. Time is in seconds.
The peak can move with the chosen bandwidth. A half cosine reduces the response
from full weight at 1500 Hz to zero at 2000 Hz to limit ringing. Higher
frequencies remain zero. A higher output rate gives more samples in the same
period. To lengthen the period, compute more closely spaced frequencies.

The grid must start at 0 Hz and have equal spacing. The output rate must be
an integer multiple of that spacing. If the last frequency is half the output
rate, its pressure must be real. For a complex value, use a higher rate or
set `taper_from` to bring the last bin to zero. Without a taper, all stored
frequencies have unit weight.

### Checking frequency interpolation

Use the [housing sweep](#impulse-response) to check how well a cubic spline
predicts the response between samples. The sweep has a 25 Hz spacing. Keep
every fifth frequency for the spline and compare only at the remaining
frequencies, where the solver already computed the pressure.

```python
import stl2bem as bem

table = bem.load_table("sweep.h5")
keep = table.freqs % 125 == 0
reference = table.select(freqs=~keep)
estimate = table.select(freqs=keep).interpolate_frequencies(reference.freqs)
worst = max(bem.compare_tables(estimate, reference), key=lambda row: row["relative_pct"])
print(worst["frequency_hz"], worst["microphone"], worst["relative_pct"])
```

The largest relative complex difference is about 734% at 800 Hz on
microphone 3. The 125 Hz grid misses a peak and a dip between 750 and 875 Hz.
At 775 Hz the computed pressure magnitude is 3.75 and the spline gives 1.45.
At 800 Hz the values are 0.18 and 1.28, respectively. For this housing,
compute more frequencies around the resonance before using the response.

The spline requires at least four frequencies in increasing order and never
extrapolates. Its input frequencies are in `estimate.attrs["frequency_nodes_hz"]`.

A rational fit uses a denominator shared by the microphones and directions.
Check it against the same withheld frequencies.

```python
fit = table.select(freqs=keep).interpolate_frequencies(reference.freqs, rational_order=2)
worst = max(bem.compare_tables(fit, reference), key=lambda row: row["relative_pct"])
print(worst["frequency_hz"], worst["microphone"], worst["relative_pct"])
```

With the same 125 Hz grid the largest relative difference is about 4.05%
at 800 Hz on microphone 3. Increasing the order to three gives about 53%
at that frequency. Neither fit reaches 1% here. A fit across a wide band
can also give larger errors than the spline. Select a band around each
resonance and check new frequencies near both peaks and dips.

An order of two fits one quadratic denominator and a fourth-degree numerator
per response. It needs at least six distinct frequencies, or seven for a single
response. The fit can fail if the responses do not vary enough to determine
the denominator. Both methods return the original values at the input
frequencies, so checking only those samples cannot reveal a missed peak.

With a limited number of additional solves, choose frequencies where two
fits disagree. The example uses only the 17 retained samples to select four
checks from the 25 Hz grid. The full sweep supplies the direct solutions.

```python
import numpy as np

samples = table.select(freqs=keep)
checks = samples.suggest_frequency_checks(table.freqs, count=4, rational_order=2)
print(checks)
direct = table.select(freqs=np.isin(table.freqs, checks))
predicted = samples.interpolate_frequencies(direct.freqs, rational_order=2)
for row in bem.compare_tables(predicted, direct, limits=(1., .1, 1.)):
    if row["status"] != "within":
        print(row["frequency_hz"], row["microphone"], row["status"])
```

The checks are 800, 775, 825 and 850 Hz in priority order. The relative
difference exceeds 1% on all four microphones at 775 Hz and on microphones
2 and 3 at 800 Hz. For a new sweep, compute the selected frequencies with
the same mesh and solver settings. Reserve other frequencies for a fresh
check if you add these results to the fit.

By default the selection compares a cubic spline with linear interpolation.
With `rational_order=2`, it compares quadratic and linear denominators.
Set `min_spacing` in Hz to keep the selected checks apart. Both fits can
miss the same feature. Agreement at the selected frequencies alone cannot
establish accuracy across the band.

Near a resonance, small changes in the samples can produce much larger
changes between them. To check the effect of solver precision, repeat the
sampled and intermediate frequencies with `--precision double`. Compare the
direct solutions first. Then fit each set of samples separately and compare
the predictions at the same intermediate frequencies.

### Pausing and resuming a sweep

The time shown by `--dry_run` is for the full grid on a reference machine.
To measure one solve on your own computer, specify the full grid and add
`--max_frequencies 1`. Use `stl2bem inspect` on the partial file to see the time.
The limit counts new attempts, including failed solves. Completed results are
reused on resume. The uniform plane wave at 0 Hz requires no solve and does
not count towards the limit.

Use `--time_limit 300` for a five-minute budget including setup. The solver finishes
the current frequency before pausing, so a single solve can exceed the budget.
If both limits are set, the first one reached pauses the sweep. A pause returns
a nonzero exit status. Repeat the command with `--resume` and the same output
path. Omit the limits to finish the remaining frequencies. Free-field and SOFA
export wait for the full sweep.

In Python, pass `out="table.h5"` and `time_limit=300` to `bem.simulate`. Catch
`bem.TimeLimitReached` to read `completed`, `reused`, `failed`, `pending` and
`next_frequency`. Repeat with `resume=True`. If setup consumed the whole budget,
increase it before retrying. A new file may not yet exist. For a fixed number
of solves, use `max_frequencies` and catch `bem.FrequencyLimitReached`. It reports
the same counts and next frequency.

After a pause, check which frequencies need another solve. The following commands
use the [FFT example](#frequencies-and-source-directions). They also work on a
finished table.

```bash
stl2bem inspect grid.h5
stl2bem inspect grid.h5 --progress --csv progress.csv
```

The summary gives the first frequency due on resume and reports times for
completed solves. For a paused direct sweep, `inspect` estimates the remaining
solve time from separate medians for frequencies with and without CHIEF
equations. With `--integration near`, the solver records the time to build the
centroid correction in `near_setup_seconds`. The estimate includes one rebuild
on resume. It assumes similar computing conditions and excludes other setup
and file writes. Additional retries can increase the time.

`inspect` skips the estimate if a solve failed or the backend changed.
Each group with pending frequencies needs at least five timed solves using
the same method. The 90th percentile must be at most 1.5 times the 10th
percentile, and at most 10% of solves can have required a double precision retry.

On screen, `--progress` puts incomplete frequencies first,
followed by any double precision retries. For `fallback` and `qr_retry` rows the residual
describes the last attempt with single precision factors. A completed row
contains the result of the double precision retry.
The CSV keeps the original frequency order and includes every frequency.
For a mixed precision direct solve, `refinement_tol` and `refinement_limit`
give the residual tolerance and the maximum number of corrections.
Neither command reads the pressure array.

| Status | Meaning |
|---|---|
| `complete` | The table records a finished frequency and all required checks passed. |
| `pending` | The frequency has no completed result or recorded failure. |
| `solver` | The iterative solve failed to converge or the refinement record is invalid. |
| `pressure` | The forward and adjoint pressure estimates failed their agreement check. |
| `solver+pressure` | Both checks failed. |

The time in seconds covers the last recorded attempt. Blank cells indicate
unavailable or inapplicable diagnostics. A plane wave at 0 Hz needs no solve.
When resuming, the solver also checks completed pressures for non-finite values.

### HDF5 datasets

In the table below, R is the number of microphones, D the number of sources or
directions and F the number of frequencies. N counts mesh triangles and M counts
materials. The `n_full_mesh` attribute gives N. The `n_panels` attribute gives R,
the length of the first axis of `p`. These counts differ when the table contains
only selected receivers. Other attributes record the mesh report, solver options
and phase convention.

| dataset | shape | meaning |
|---|---|---|
| `p` | (R, D, F) complex64 | total pressure at receiver r for source d at frequency f, relative to the incident pressure at the origin |
| `doa_grid` | (D, 3) | unit vectors from the origin towards the sources, in the order used by the direction axis of `p` |
| `source_positions` | (D, 3) | point sources only: their positions (m) |
| `freqs` | (F,) | Hz |
| `direct_method` | (F,) | mixed precision direct solves only. `dc` for a uniform plane wave and `double` for a double precision solve. `refined` and `qr` indicate successful LU and QR refinement. `fallback` and `qr_retry` indicate double precision retries after LU and QR refinement, respectively. |
| `refinement_steps` | (F,) | number of corrections attempted, or −1 if refinement was skipped |
| `refinement_residual` | (F,) | largest relative row residual from the last refinement attempt, including a failed attempt before a retry |
| `freq_done` | (F,) | 1 for each completed frequency, 0 otherwise |
| `frequency_seconds` | (F,) | seconds for the latest attempt, excluding setup and file writes. Missing or NaN for unrecorded times and the plane-wave sample at 0 Hz |
| `solver_pressure_ratio` | (F,) | With `--check_pressure`, largest pressure difference divided by its tolerance |
| `impedance` | (M, F) complex128 | for impedance input, Pa·s/m in frequency order, with density in the `rho` attribute (kg/m³) |
| `material_ids` | (N,) | for impedance input, one ID per triangle of the full mesh |
| `positions` | (R, 3) | receiver coordinates (m, mesh frame) in double precision, also stored as `centroids` |
| `chief_points` | (N_c, 3) | interior points in metres if available for the sweep |
| `chief_active` | (F,) | with `--chief_band`, 1 when interior points are enabled, including GMRES residual checks |
| `chief_weight` | (F,) | with `--chief_band`, multiplier for both sides of the interior equations in a direct or LSQR solve |
| `adjoint/rows` | (F, R, N + N_c) | with `--save_adjoint`, receiver rows in solver precision, including any CHIEF weights. The uniform plane wave at 0 Hz needs no rows. |
| `adjoint/points` | (N + N_c, 3) | surface centroids followed by interior points in metres |
| `adjoint/receivers`, `adjoint/scale` | (R, 3), (R,) | receiver positions in metres and direct field multipliers |
| `adjoint/normals` | (N, 3) | surface normals for Burton-Miller |
| `solver_single_products` | (F,) | single precision products in mixed precision GMRES |
| `solver_krylov`, `solver_iterations`, `solver_residual`, `solver_products`, `solver_converged`, `solver_chief_residual` | (F,) | `--solver iterative` only: method, iterations, final residual estimate, products, convergence and CHIEF probe residual per frequency |

With `--chief_band`, the attribute `chief_cutoff_hz` marks the start of the transition.
If no interior points qualify, all weights are zero.

For `spherical_doa_grid`, direction `i_az * n_el + i_el` selects azimuth index `i_az`
and elevation index `i_el`. Azimuth starts at +x and increases towards +y.
For a custom grid, read the source vector from `doa_grid[d]` for each `p[:, d, :]`.
The [directivity examples](../examples#directivity) start at −y, the front of the robot head.

With `--check_pressure`, a frequency requires both convergence and a pressure
ratio at most one. A larger ratio leaves `freq_done = 0` even when
`solver_converged = 1`. Compare that frequency with a double-precision direct
solve in a separate file. Use a new file when changing the check or tolerance.

If an iterative solve fails to converge, the file keeps the last pressure
estimate and diagnostics with `freq_done = 0`. The command finishes the other
frequencies and exits with an error before SOFA export. To retry, repeat the
command with `--resume` and a higher `--maxiter`. In Python, pass `resume=True`
and increase `maxiter`. Keep the tolerance and other problem settings unchanged.

### Using tables from earlier releases

Start a new file for surface calculations made with 0.7.1 or earlier.
The surface integration rule has changed. Single-precision field calculations
from 0.7.0 also need a new file because that version stored receiver positions
at lower precision than the solver used. Completed tables remain readable.

`load_table` checks the requested frequencies for completion and convergence
and the selected pressures for finite values. Use `load_table(path, band=(0, 1000))`
to read just the first kilohertz if it is complete. For example,
`load_table(path, receivers=[2, 0], band=(500, 1000))` reads channels 2 and 0
in that order, including both band limits at the precision of the stored
frequency grid. An empty band raises `ValueError`. So does `doa_error` when
all candidate directions have the same score, as for plane waves at DC alone.
SOFA export checks the full table.

When updating from 0.5.0, write to a new file to apply the [numerical corrections](../CHANGELOG.md)
to every frequency. These affect the NumPy double-layer kernel at small distances
and Numba's near-field search for iterative impedance solves.

### SOFA export

With the [SOFA extra](#optional-packages), add `--sofa` to the solver command or
convert a completed table with `python -m stl2bem.sofa table.h5`. The equivalent
Python call writes the same GeneralTF 2.0 data.

```python
from stl2bem.sofa import write_sofa

write_sofa("table.h5", "table.sofa")
```

In SOFA, `Data.Real` and `Data.Imag` use the order (source, receiver, frequency).
`SourcePosition` stores azimuth and elevation in degrees and distance in metres.
The distance is 1 m by convention for plane waves. For point sources it is the
distance from the origin.

### Phase convention

The time convention is $e^{+j\omega t}$. For a plane wave arriving from direction
$\mathbf{d}$, the incident pressure at $\mathbf{r}$ is $\exp(+jk\mathbf{d}\cdot\mathbf{r})$.
With the usual $e^{-j\omega t}$ kernel of a Fourier transform, multiply the source
spectrum by the response directly. For microphone `m`, direction `d` and frequency
bin `f`, the result is `S[f] * table.p[m, d, f]`. Both arrays must use the same
frequency bins and phase reference.

The default phase reference is the centre of the bounding box. `--recenter none`
keeps the CAD origin.
