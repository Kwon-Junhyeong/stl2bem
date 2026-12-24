# Usage

The [README](../README.md#quick-start) shows the command line and a table computed from Python. This page adds the
pressure around the body, the analysis of a table, the preparation of CAD assemblies and the output format.

## Optional packages

The default installation runs on the CPU. Install only the extras you need.

| Task | Installation |
|---|---|
| Merge CAD parts on a voxel grid | `python -m pip install "stl2bem[prep]"` |
| Export SOFA files | `python -m pip install "stl2bem[sofa]"` |
| Compile CPU matrix products for the iterative solver | `python -m pip install "stl2bem[numba]"` |
| Run on an NVIDIA GPU with CUDA 12 | `python -m pip install "stl2bem[gpu]"` |

For other CUDA versions, install the matching CuPy package. Use `--backend cupy` to require the GPU
or `--backend numpy` to select the CPU.

## Microphone coordinates

Use one row per microphone in the STL coordinate frame. A text file may start
with `x,y,z`. Separate the three coordinates with commas or whitespace.
Blank lines and lines starting with `#` are ignored. Row order sets channel order.

By default, `--mics` uses the STL units. For coordinates in metres and a mesh in
millimetres, pass `--mic_units m --units mm`. Check the saved `positions` in metres
after surface projection. A unit mismatch can place several microphones at the
same point.

## Pressure around the body

Use `mesh` from the [Python example](../README.md#quick-start) to compute pressure on a slice
through the housing. The [gallery](../examples#gallery-models) shows slices through six other models.

```python
from stl2bem.viz import plane_grid, field_on_points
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
`--backend cupy` explicitly for GPU runs. Both solvers require analytic integration
and the default CHIEF formulation, with or without interior points.

Create the NPZ file with `numpy.savez` using the following arrays.

| Key | Contents |
|---|---|
| `freqs` | FFT bins in Hz from `np.fft.rfftfreq(nfft, 1 / fs)`, including DC |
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
`p[:, 1::3, :]` in `cli.h5` with `p` in `pad.h5`. A single elevation selects −90°.

## Localization error of a table

Use the [quick start](../README.md#quick-start) table to estimate the azimuth of
each horizontal source with SRP-PHAT. The simulated pressures include scattering
by the housing. The steering vectors use the same microphones in free space.

```python
from stl2bem.analysis import azimuth_ring, doa_error, free_field, load_table, summarize

body = load_table("table.h5", elevations=[0], band=(500, 2000))
model = free_field(body, doa=azimuth_ring(360))
errors = doa_error(body, model, method="srp-phat", search="azimuth")
print(summarize(errors))
```

The input contains 12 horizontal sources spaced 30° apart. The estimator searches
360 azimuths at 1° intervals. Using the same 30° grid for both can hide small errors.

## Hollow bodies

For a perfectly rigid enclosure, model the surfaces in contact with the air that
connects to the source and microphones. A sealed air pocket has no effect on
exterior scattering. In a cup, bottle or duct, air can enter through the opening,
so the inside walls and the rim belong to the scattering surface. The triangles
must still form a closed boundary around the wall material.

If adjacent triangles disagree on orientation, `build_mesh` tries to repair
the winding using the facet normals. If a closed surface still has inconsistent
winding, fix the orientation in the source model and export the STL again.

If the STL includes a separate inner wall around a sealed pocket, the mesh
report flags possible enclosed shells. All triangles are retained by default.
To omit enclosed shells without changing the outer triangles, run

```bash
stl2bem --stl housing.stl --units mm --exterior_only --n_receivers 8 --dry_run
```

In Python use `build_mesh("housing.stl", units="mm", exterior_only=True)`.
Check `mesh.info["removed_shells"]` and `mesh.info["removed_triangles"]`.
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
wound shells. It checks for contact between shells and assumes each shell is
free of self-intersections. It does not model sound transmission through walls
or an independent sound field in a sealed pocket.

## Preparing CAD

The solver needs closed, consistently oriented surfaces. CAD assemblies often
contain overlapping parts. `stl2bem-prep` merges the parts:

```bash
stl2bem-prep chassis.stl board.stl battery.stl --pitch 8 --units mm --out body.stl
```

It voxelizes the parts, fills enclosed cavities and extracts a closed surface.
The pitch sets the grid spacing. Use `--keep_all` to keep disconnected bodies
and `--align_z` to keep a flat microphone board flat.

For an STL exported directly from Fusion, set the maximum edge length to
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

In the [two-chamber example](../examples#arrays-and-cavities), check each chamber
separately. A coarse grid can close the connecting bore while leaving the inlet open.

```bash
stl2bem-prep examples/devices/coupled.stl --units mm --pitch 2 --air_point 0 0 50 --air_point 0 0 17 --out coupled-merged.stl
```

Even when both points remain in air, compare the bore cross-section with the CAD model.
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

The report leaves the mesh and any `--refine_at` settings unchanged. It warns about
lost paths. Use `--air_point` to stop before writing if a particular point must stay
in air. See the [sampling limits](method.md#accuracy-guidelines).

### Refining a closed mesh

If the STL already contains the port and its inner walls, use `--max_edge`
to subdivide the surface. This takes one closed, consistently wound STL.
It preserves the existing facets and cannot restore a missing opening.

The following command limits edges to 18 mm throughout the mesh and 2 mm
near a point in the pipe. All lengths and coordinates use the input STL units.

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
    --max_gap 11 --edges_per_span 6 --max_triangles 20000 --out boat_fine.stl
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

The CLI records the STL filename in `stl_file` and `description`. It omits the directory.
Choose filenames and a body name suitable for sharing. The body name also supplies the
default SOFA title.

Tables from stl2bem 0.4.1 and earlier can contain local paths. Resuming a calculation
preserves existing metadata. To prepare a separate copy, run

```bash
python -m stl2bem.clean_paths table.h5 shared.h5
```

The destination must be new. The command copies the datasets and removes directories
from `stl_file`, `stl_path`, `mesh_file`, `sofa_file`, `body_id`, `reference_body` and
the CLI's `STL: ` description. Editing attributes in place can leave old text in unused
file space. Review custom metadata, filenames and any SOFA contact details separately.

## Output

The command writes one HDF5 file per body. Pass `--out table.h5` to set the name.
If `--out` is a directory, the filename includes the body, direction grid,
point-source distance when applicable, formulation and receiver count.
For a point source 0.5 m from the origin, add `--source_distance 0.5` to the
[quick start](../README.md#quick-start) command.

| dataset | shape | meaning |
|---|---|---|
| `p` | (R, D, F) complex64 | total pressure at receiver r for source d at frequency f, relative to the incident pressure at the origin |
| `doa_grid` | (D, 3) | unit vectors from the origin towards the sources, in the order used by the direction axis of `p` |
| `source_positions` | (D, 3) | point sources only: their positions (m) |
| `freqs` | (F,) | Hz |
| `freq_done` | (F,) | 1 for each completed frequency, 0 otherwise |
| `solver_pressure_ratio` | (F,) | With `--check_pressure`, largest pressure difference divided by its tolerance |
| `impedance` | (M, F) complex128 | for impedance input, Pa·s/m in frequency order, with density in the `rho` attribute (kg/m³) |
| `material_ids` | (N,) | for impedance input, one ID per triangle of the full mesh |
| `positions` | (R, 3) | where `p` is evaluated (m, mesh frame); `centroids` is an older name for the same array |
| `chief_points` | (N_c, 3) | only when CHIEF is used: the interior points |
| `solver_krylov`, `solver_iterations`, `solver_residual`, `solver_products`, `solver_converged`, `solver_chief_residual` | (F,) | `--solver iterative` only: method, iterations, final residual estimate, products, convergence and CHIEF probe residual per frequency |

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
On resume, the solver checks completed frequencies for non-finite pressures
and recomputes any affected frequencies.

For single-precision surface and field calculations, 0.7.0 recorded receiver
positions at lower precision than the solver used. You can read completed
tables. To restart an interrupted calculation, use a new file.

`load_table` checks the requested frequencies for completion and convergence
and the selected pressures for finite values. Use `load_table(path, band=(0, 1000))`
to read just the first kilohertz if it is complete. For example,
`load_table(path, receivers=[2, 0], band=(500, 1000))` reads channels 2 and 0
in that order, including both band limits. An empty frequency band raises
`ValueError`. SOFA export checks the full table.

When updating from 0.5.0, write to a new file to apply the [numerical corrections](../CHANGELOG.md)
to every frequency. These affect the NumPy double-layer kernel at small distances
and Numba's near-field search for iterative impedance solves.

Attributes hold the mesh report, solver options and phase convention.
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

**Convention.** e^{+jωt}, incident wave exp(+jk d⋅r). For a source signal s(t) from direction d, the FFT/STFT bin
(usual e^{-jωt} kernel) at microphone m is S(ω)⋅p[m, d, ω], so tables and FFT-domain signals combine directly
without conjugation. The phase reference is the center of the bounding box (`--recenter bbox`); `--recenter none`
keeps the CAD origin.
