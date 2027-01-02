# Usage

The [quick start](../README.md#quick-start) writes `sensor.h5` for microphones A and B, 72 horizontal directions at 5° intervals and one frequency, 2 kHz. Run the following in the folder containing that file.

```python
import stl2bem as bem

table = bem.load_table("sensor.h5")
print(table.p.shape)
print(table.spectrum(0).shape)
```

The stored array has shape `(2, 72, 1)`. The spectrum for a source on +x has shape `(2, 1)`. Each complex value is total pressure relative to the incident pressure at the phase origin.

## Pressure ratios between microphones

How does the pressure at B compare with A for the same wave? With stl2bem
0.14.0 or later, use `ratio` on the quick start file. Microphone and
source numbers start at one in both `ratio` and `pressure_ratios`.

```bash
stl2bem ratio sensor.h5 --mic 2 --reference 1 --csv ratios.csv
```

```python
import stl2bem as bem

rows = bem.pressure_ratios("sensor.h5", microphone=2, reference=1)
for row in rows:
    if row["source"] == 49:
        print(row["before_db"], row["phase_deg"])
```

At source 49 (240°), the level of B/A is about −5.45 dB. The CSV gives
the two complex pressures, their complex ratio, its level and its phase
in degrees from −180 up to 180. Read `before_*` for a single table.
The coordinates in metres refer to the first table in the phase frame.
`original_microphone` and `original_reference` identify the input rows
when you pass a selection from a larger Python table and the mapping is known.

Pass a second table to measure the change in B/A between designs. Then
`change_db` and `phase_deg` describe the new ratio divided by the old one.
Keep both microphone positions fixed. The maximum allowed displacement
defaults to 0.000001 m. Use `--max-shift` or `max_shift` in metres to
change it. Use `--frequency` or `frequency` to select one stored frequency
in Hz. Otherwise both tables must cover the same ordered frequencies.

`--floor` applies to each original pressure magnitude. If either pressure
is at or below the floor, the row is `weak`. Check `status` before using
the ratio. A weak value on a check mesh also suppresses the comparison,
even if both first-pair ratios are available. The raw pressures of the
first pair remain in the CSV. A finite level and phase can describe a ratio
too large or too small to store in complex double precision. In that case
the two ratio components are empty.

For a worked example with two designs and multiple meshes, see
[checking an increase limit](#checking-an-increase-limit).

## Four microphones on a housing

The remaining housing examples use a separate model. [Download the housing STL](../examples/array/housing.stl) and save [the four microphone positions](../examples/array/mics.csv) in the same folder. In that folder, run

```python
import numpy as np
import stl2bem as bem

table = bem.simulate(
    "housing.stl", "mics.csv", units="mm", backend="numpy",
    freqs=np.arange(100, 2100, 100), azimuths=np.arange(0, 360, 5),
    out="table.h5",
)
print(table.p.shape)
```

The result has shape `(4, 72, 20)`. Rows follow `mics.csv`. The 20 frequencies run from 100 to 2,000 Hz in 100 Hz steps. The [rigid plane](#reflection-from-a-rigid-plane) example requires 0.11.0.

Run the housing examples in [examples/array](../examples/array) with
`housing.stl`, `mics.csv` and, for STEP examples, `housing.step`.
Commands with paths starting in `examples/` run from the repository root.

- [Choose source directions and frequencies](#frequencies-and-source-directions)
- [Place microphones](#microphone-coordinates) on a [hollow body](#hollow-bodies) or in air
- [Prepare a STEP or STL model](#preparing-cad) and [check openings](#checking-straight-passages)
- [Assign surface materials](#surface-materials)
- [Compare design changes](#comparing-design-changes) at fixed microphones
- [Refine by frequency](#refining-by-frequency) or [compare meshes](#comparing-two-meshes)
- [Estimate localization error](#localization-error-of-a-table) or [read a frequency response](#frequency-response-at-one-microphone)
- [Resume a sweep](#pausing-and-resuming-a-sweep) or [export responses](#output)

## Optional packages

The default installation runs on the CPU. Install extras as needed.

| Task | Installation |
|---|---|
| Merge CAD parts on a voxel grid | `python -m pip install "stl2bem[prep]"` |
| Mesh a STEP model with Gmsh | `python -m pip install "stl2bem[step]"` |
| Export SOFA files | `python -m pip install "stl2bem[sofa]"` |
| Compile CPU kernels for matrix assembly and iterative solves | `python -m pip install "stl2bem[numba]"` |
| Run on an NVIDIA GPU with CUDA 12 | `python -m pip install "stl2bem[gpu]"` |

For other CUDA versions, install the matching CuPy package. Use `--backend cupy` to require the GPU
or `--backend numpy` to select the CPU.

Numba compiles each kernel on first use. Include this time when comparing
one-off runs. For short single precision sweeps the direct solver can use
NumPy to avoid compilation. For repeated runs, time a second sweep as well.

If your shell cannot find `stl2bem`, run `python -m stl2bem` with the same arguments
from the Python environment where you installed the package. For `stl2bem-prep`,
use `python -m stl2bem.prep`.

## Contributing

From the repository root, install an editable copy and run the tests.

```bash
python -m pip install -e ".[dev,step]"
python -m pytest -q -rs
```

The `dev` extra includes Numba, voxel preparation and SOFA support. STEP
tests need Gmsh, which can require `libglu1-mesa` on Ubuntu. GPU tests need
a compatible CuPy installation and GPU. The test summary lists skipped tests
and their reasons. For a new example, include its inputs, units, run command
and the result to check.

## Frequencies and source directions

Compute two frequencies for plane waves arriving from +x and −x.

```bash
stl2bem --stl housing.stl --units mm --mics mics.csv --frequencies 500 2000 --azimuths 0 180 --out pair.h5
stl2bem inspect pair.h5 --frequency 2000
```

Directions point toward the source. Angles are in degrees. Azimuth runs
from +x toward +y. Elevation runs from −90° at −z to 90° at +z.
`--azimuths` alone selects the horizontal plane. Add `--elevations -30 0 30`
to compute the six directions in this Python example. Elevation varies
fastest. Supply distinct CLI frequencies in Hz in increasing order.

```python
import stl2bem as bem

table = bem.simulate("housing.stl", "mics.csv", units="mm",
                     freqs=[500, 2000], azimuths=[0, 180], elevations=[-30, 0, 30])
p = table.response(frequency=2000, azimuth=180, elevation=30)
spectrum = table.spectrum(azimuth=180, elevation=30)
print(abs(p))
print(table.freqs, spectrum.shape)
```

Each complex response is the total pressure at a microphone divided by the
incident pressure at the phase origin. `table.level_db` expresses its magnitude
in dB. `p` contains four responses at 2 kHz. The spectrum has shape `(4, 2)`
with one row per microphone and columns in `table.freqs` order (500 and
2,000 Hz). Here `spectrum[:, 1]` equals `p`. Both methods look up stored
samples and report the nearest direction or frequency if a sample is absent.

For point sources, pass `source_distance=0.5` to `simulate` or
`--source_distance 0.5` to the CLI. Distances are in metres from the phase
origin, even when the model uses millimetres. If a table contains multiple
ranges on the same ray, pass `distance=0.5` to `response` or `spectrum` to
select that range. Omit `distance` for plane waves. A point source must lie
in exterior air and away from every microphone. The solver computes source
distances in double precision. Refine the mesh near a close source until the
microphone response stabilizes.

If a source is close to a triangle center and the iterative solver can
use LSQR, a single precision request runs the whole sweep in double
precision. This can increase memory use. Check `--dry_run` with the
actual sources and mesh. See [point sources and LSQR](method.md#iterative-solver)
for the distance criterion.

For an FFT grid, use `--fs` and `--nfft` in place of `--frequencies`. The following
command computes 12 azimuths, seven elevations and five bins from 0 to 2000 Hz.
Add `--dry_run` to estimate memory and time before starting a large calculation.

```bash
stl2bem --stl housing.stl --units mm --mics mics.csv --fs 4000 --nfft 8 --n_az 12 --n_el 7 --backend numpy --precision double --out grid.h5
```

For a full horizontal sweep, use `--n_az 360 --n_el 1`. To sample the direction
straight below the origin, use `--elevations -90`.

The CLI defaults to single precision for a rigid body in free space.
It defaults to double precision for impedance boundaries, a reflecting
plane (`--rigid_plane_z`), `--check_pressure`, `--reuse_adjoint`,
`--frequency_workers` above 1 or `--cpu_band_threads`.
`bem.simulate` defaults to double precision. Use `--precision double`
to match the Python example. Both store complex64 pressures.

With `--solve_per auto`, the solver normally solves per receiver when there
are fewer receivers than directions and the receiver rows fit the workspace
budget. Otherwise it solves per direction. `--save_adjoint` and
`--reuse_adjoint` select receiver solves. Check the choice with `--dry_run`.

Small components far apart and thin walls can lose detail in single precision.
The solver can move the origin internally or use double precision coordinates.
In the latter case the table records `coordinate_precision="double"`.
For thin walls or gaps the rigid direct solver can also use a double
precision matrix and receiver rows. The table then records
`matrix_precision="double"`. This can double the GPU memory for the matrix.
Use `--dry_run` to check the estimate for your mesh. It includes room
for a full double precision solve if GPU refinement fails. After the
run, `stl2bem inspect` reports the integration rule and any retries.
See [coordinate precision](method.md#single-precision-coordinates).

If the CPU detects an unstable boundary solve with CHIEF points, it can
rebuild the matrix in double precision and use QR. For single precision
runs, `stl2bem inspect FILE --progress` marks these frequencies with
`Rebuilt` set to 1. The CSV field is `matrix_rebuilt`. Use the original
mesh and interior coordinates when resuming such a table.

The default `--integration auto` selects `near` for close opposing faces or
a narrow gap above a rigid plane. Otherwise it selects `analytic` for the
conventional equation. The table records the rule used. For narrow gaps,
compare `--integration near --dyn_quad 3` with the same settings on a
[finer mesh](#refining-a-closed-mesh). More digits in the matrix cannot
resolve features missing from the mesh.

For Burton-Miller, a single narrow gap or tilted edge near a triangle
center can trigger `near`. Version 0.9.0 added the near-panel correction
to the normal derivative. The [precision check](method.md#single-precision-coordinates)
also runs with `--integration analytic`.

At low frequencies Burton-Miller scales the normal derivative separately
on each closed surface. The [coupling rule](method.md#burton-miller-experimental-option)
sets `bm_coupling="shell"` and stores one length per triangle in `bm_length_m`.
Older tables retain their original coupling when evaluating new directions.
Start a new file to apply the 0.9.0 corrections to an earlier sweep.

For large tables, the command line and `solve_table` write one frequency at a time.
`simulate` holds the full result in memory, including when saving a copy with `out`.

### Reflection from a rigid plane

Use `rigid_plane_z` for a rigid device suspended above a rigid floor or
tabletop. The plane extends indefinitely. Its height is in metres along
the z axis **after recentering**. The [housing](../examples/array)
is 20 mm tall. With the default bounding box centre at the origin,
the bottom is at −10 mm. A plane at −80 mm leaves a 70 mm air gap.

```python
import numpy as np
import stl2bem as bem

table = bem.simulate(
    "housing.stl", "mics.csv", units="mm",
    freqs=np.arange(0, 2100, 100), azimuths=[0, 90, 180, 270],
    elevations=[0, 30, 60], rigid_plane_z=-0.08,
)
above_floor = table.spectrum(90, 30)
```

Each row of `above_floor` is a microphone spectrum. The pressure includes the
incident wave, its reflection and repeated scattering between the device
and the plane. The reference is the **direct** wave at the origin. At 0 Hz
the ratio is two. `free_field` still gives the direct wave alone.

On the command line use `--rigid_plane_z -0.08`. The default elevation grid
then runs from 0° to 90°. With explicit azimuths alone the elevation is 0°.
Use the direct solver in double precision with the CHIEF formulation.
CHIEF points are optional. Both the device and all microphone evaluation
points must be strictly above the plane. A device resting on the plane,
a coated surface and a point source require different models.

In a narrow gap the pressure can change substantially under mesh refinement.
If the distance to the image of a face can be smaller than its longest edge,
the default integration switches to `near`. Refine the facing surfaces and
compare the [complex pressures](#comparing-two-meshes) before relying on
the result. The CLI time and memory estimates exclude the reflected contributions.

### Refinement near point sources

A point source can be much closer to one triangle than the wavelength.
The pressure may vary rapidly across that triangle even at low frequencies.
Use `--dry_run` to check the source clearance. If a source is closer to a
triangle than its longest edge, the warning reports the pair with the
smallest ratio of distance to edge length. Source numbers start at one.
For point sources and `receivers="field"`, the same check applies to
microphones in air. Surface and snapped microphones use a different
evaluation rule.

For the same housing, place a point source 38 mm from the origin on each
side along the x axis. Use `source_edge_ratio=1` to limit the longest edge
of each triangle to its distance from the nearest source. In field mode,
the nearest field microphone also sets a limit. The same mesh serves all
frequencies and source directions.

```python
import stl2bem as bem

options = dict(units="mm", source_distance=0.038, azimuths=[0, 180],
               source_edge_ratio=1, max_triangles=2000)
rows = bem.inspect_microphones("housing.stl", "mics.csv", **options)
table = bem.simulate("housing.stl", "mics.csv", freqs=[0, 500, 1000, 1500, 2000], **options)
```

The CLI equivalents are `--source_distance 0.038 --azimuths 0 180`,
`--source_edge_ratio 1` and `--max_triangles 2000`. Reduce the ratio
to check convergence. A finer mesh can change the nearest triangle centre
in `snap` mode. Keep the same refinement options when checking microphone
positions. The ratio limits mesh size locally. It gives no bound on the
pressure error, particularly in narrow passages or near a second wall.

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
stl2bem --stl housing.stl --units mm --mics mics.csv --fs 4000 --nfft 8 --n_az 12 --n_el 7 --backend numpy --precision mixed --out mixed_grid.h5
stl2bem inspect mixed_grid.h5 --progress
stl2bem compare mixed_grid.h5 grid.h5 --maxima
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
within `Products`. A zero is expected when `--krylov auto` selects LSQR or
GMRES requires double precision on closely spaced surfaces. Use
`--precision double` with explicit `--krylov lsqr` or `--check_pressure`. The dry run includes the extra copy of the surface
geometry in memory and estimates time for double precision. If rounding
coordinates to single precision collapses a triangle, GMRES issues a warning
and uses double precision for the mesh.

For large arrays, GMRES divides the microphones into blocks so their basis
vectors fit the workspace. Use `--dry_run` to see the number of columns per
solve and the estimated peak memory. A smaller `--budget_mb` can require
more passes over the mesh. The budget applies to individual work arrays.
The [memory estimate](method.md#iterative-solver) also includes receiver
rows, products and geometry. A large field map can use more GPU memory
when evaluating receiver pressures than when solving the surface system.
The estimate covers both stages.

If GMRES makes slow progress, the solver can process fewer microphones at a
time to keep more basis vectors per microphone. Allow extra time in that case.
For thin walls with CHIEF points, the memory estimate in automatic mode
also covers a possible switch from GMRES to LSQR.

In Python, `estimate_cost` takes mesh counts and cannot check source
distances or select integration from geometry. Its defaults are
`integration="analytic"` and `krylov="lsqr"`. The defaults in `solve_table`
are both `"auto"`. Use `--dry_run` with the mesh to see which settings apply.
Use `itemsize=16` for a sweep that runs in double precision.
Allow for the near-field factors in host RAM (`nearfield_gb`) separately
from `memory_gb`. Double precision LSQR can use larger factors across
narrow gaps. With `mixed=True`, choose `krylov="auto"` or `"gmres"`.

### Solving frequencies in parallel

For a CPU sweep, try `--frequency_workers 2` or pass `frequency_workers=2`
to `simulate` or `solve_table`. This requires the direct solver, a rigid
body, plane waves, double precision and the CHIEF formulation. The command
selects the CPU and double precision by default for multiple workers.
In Python, specify `precision="double"` with `solve_table`.

The first nonzero frequency initializes the geometry. Workers then assemble
and factor separate matrices. One thread writes the results in the original
order. Each additional worker needs room for another factorization. Check
`--dry_run` before increasing the count. The time estimate assumes one worker.
On a machine where BLAS already uses all cores, more workers can slow the
sweep. Try setting `OPENBLAS_NUM_THREADS=1` or `MKL_NUM_THREADS=1` for your
BLAS library before starting Python.

Use `--max_frequencies` to stop after a fixed number of solves. A time limit
requires one worker. To resume a parallel run with one worker, specify
`--backend numpy --precision double --resume`. Times in `frequency_seconds`
can overlap. Use `solve_seconds` for elapsed solver time.

### Assembling a frequency band in C++

For a rigid body in free space, the optional C++ extension reuses panel
geometry across frequencies. It can help when assembling the boundary
matrix takes a large share of the sweep. If factorization dominates,
compare elapsed time with [parallel frequency solves](#solving-frequencies-in-parallel)
on the same grid. The extension does not change the factorization.

Build from the source directory with CPython and a C++17 compiler.
In a POSIX shell, run

```bash
STL2BEM_BUILD_BAND=1 python -m pip install --no-cache-dir .
```

In PowerShell, run

```powershell
$env:STL2BEM_BUILD_BAND = "1"
python -m pip install --no-cache-dir .
```

Pass `cpu_band_threads=2` to `simulate` or `solve_table`, or use
`--cpu_band_threads 2`. This sets the thread count for assembly only
(1 to 64). Use the direct CPU solver in double precision, plane waves,
one frequency worker, and one or three quadrature points. The solver
accepts the conventional boundary integral equation with or without
CHIEF points. Use automatic, analytic or near integration.

Check `--dry_run` first. The geometry cache and up to four boundary
matrices must fit within `--budget_mb`. The solver needs additional
memory for factorization. In Python, `estimate_cost` reports the matrix
count in `band_slots` and their combined size with the cache in `band_bytes`.
To pause, set `--max_frequencies` and continue with `--resume`. The C++
assembly path does not accept a time limit.

### Reusing receiver solutions across frequencies

For closely spaced frequencies, try `--solver iterative --reuse_adjoint`.
This selects receiver solves and defaults to double precision. Mixed
precision is also available on rigid bodies. In Python, pass
`solver="iterative", precision="double", reuse_adjoint=True` to `simulate`,
`solve_table` or `refine_frequencies`. The default precision of `solve_table`
is single.
Use the same option on resume. A single precision request cannot use
`reuse_adjoint`, even if the solver switches to double precision.

GMRES and LSQR can use up to three previous solutions on the same mesh.
The solver checks each initial guess and keeps the original iteration
limit. Wide spacing can make this slower. The default is to solve each
frequency independently. Use `--dry_run` to see the extra memory required.
The time estimate assumes independent solves.

`inspect --progress` shows how many earlier frequencies supplied a guess
(`History`) and how many receivers used it (`Reused`). A change in solver,
CHIEF weight, impedance or frequency step clears the history. LSQR needs
more workspace to preserve the [minimum-norm solution](method.md#iterative-solver).
LSQR starts from zero when the workspace is too small or the inverse
of the near-field preconditioner amplifies the test vectors too much.

Each resumed run starts with an empty history. A frequency that missed
its iteration limit can therefore finish on resume. Results at the same
tolerance can differ slightly from an uninterrupted run. The history
exists only during a solve. Use `--save_adjoint` separately to evaluate
new plane-wave directions later.

### Checking for interior resonances

If a rigid body has no CHIEF points, the command line checks whether the
requested frequencies reach the [lower bound for the first interior mode](method.md#frequency-dependent-chief-weights).
The dry run and `stl2bem inspect` report the first sample at or above this
bound. The attribute `interior_bound_hz` gives the bound itself.

This warning identifies frequencies worth checking. A sharp peak can also
come from air in an open cavity. Keep the mesh and microphone positions
fixed and repeat the affected frequencies with CHIEF points. In Python,
check `table.attrs["use_chief"]` to see whether the solver found interior
points. If it found none, you can supply verified interior coordinates
to `solve_table` with `chief_points`. In free space you can also use the
direct Burton-Miller solver. The rigid plane requires the conventional
equation. A small residual alone cannot distinguish the two effects.

## Microphone coordinates

Different input positions can project to the same surface point.
If you see this warning, check the channel coordinates and their units
before using the table for localization.

### Head and speaker arrays

The [device example](../examples/devices/directivity.py) saves each microphone's
complex response at 5° intervals from 100 to 2,000 Hz in 100 Hz steps.
Run it from the repository root. Use `speaker` or `head` and a new file name.

```bash
python examples/devices/directivity.py speaker --out speaker-array.h5
```

Azimuth increases from +x towards +y. The script prints the magnitude at
270° (−y), the front of the example head. This head is a separate model
from the [Booster T1](t1.md).

### Coordinates and units

Enter one x, y, z row per microphone in the original CAD frame. Text files
accept commas or whitespace and an optional `x,y,z` header. Blank lines and
lines starting with `#` are ignored. Row order sets channel order. CLI
microphone numbers and the CSV `microphone` column start at 1. Array indices
and the `receivers` selection in `load_table` start at 0.

Microphone coordinates default to the model units. For positions in metres
and a model in millimetres, use `--mic_units m --units mm` or
`mic_units="m", units="mm"`. The phase origin defaults to the bounding box
center. Set `recenter="none"` to keep the CAD origin. In either case,
`table.positions` gives the evaluation points in metres relative to the
phase origin.

Starting with 0.13.0, a table from `simulate` or the model CLI also stores
`table.requested_positions` in this frame when you supply microphones.
Compare the two arrays to check for movement during snapping or projection.
For example, `1000 * (table.positions - table.requested_positions)` gives
the displacement vectors in millimetres. Calculations use `table.positions`.
To recover CAD coordinates in metres, add `table.attrs["origin_shift"]`.

Older files may have no request record. In that case the attribute is
`None` and a resumed solve can check only the evaluation points. For files
with a record, changing a requested coordinate prevents resuming even if
the new point snaps to the same panel. A frequency join keeps the requests
only if all inputs have matching records. Evaluating saved adjoint rows
with `evaluate_directions` keeps the requested positions as well.

In the [housing](../examples/array), `(12, 0, 20)` mm is in the air at the
port opening. `(23, 11, 20)` mm is microphone 3 on the lid. Check the
placement before solving.

```python
import stl2bem as bem

points = [[12, 0, 20], [23, 11, 20]]
rows = bem.inspect_microphones("housing.stl", points, units="mm")
for row in rows:
    print(row.location, round(1000 * row.distance_m, 2), row.ambiguous)

port = bem.inspect_microphones("housing.stl", points[0], units="mm", receivers="field")[0]
print(port.evaluated)
```

The port center is outside the solid. Several wall points are equally close,
about 4.96 mm away. The first row reports `outside 4.96 True`. Microphone 3
reports `surface 0.0 False`. With `receivers="field"` the port microphone stays
at the requested coordinates. Pass the same mode to `simulate` or use
`--receivers field` on the command line. The mode applies to all microphones
in one call. Run the port and lid microphones separately if they need
different modes.

| Receiver mode | Evaluation point | `distance_m` |
|---|---|---|
| `surface` (default) | Nearest surface point with a small outward offset (default 1 nm) | Distance to the surface, excluding the offset |
| `field` | Input point in exterior air | Zero |
| `snap` | Nearest unused triangle center, assigned in channel order | Distance to the assigned center |

`requested`, `projected` and `evaluated` use the CAD frame and microphone
units. `projected` always gives the nearest surface point. `position_m`
uses the frame of `table.positions`. `max_receiver_dist` limits the surface
or centroid distance in metres (default 0.05). When comparing meshes, check
both the projected coordinates and the shift. Opposite sides of a port
can have the same distance. Also compare `evaluated` across microphones.
In `surface` mode, two input points that project to the same spot sample
the same pressure even if neither projection has a tie. In `field` and
`snap` modes, the evaluation points can differ even when `projected` agrees.

For a CLI preview, run the following command in [examples/array](../examples/array).

```bash
stl2bem --stl housing.stl --units mm --mics mics.csv --frequencies 2000 --azimuths 0 --dry_run
```

The report lists evaluation points in the CAD frame and shifts in mm.
It leaves the output directory untouched. Omitting `--mics` selects 24
triangle centers by default. Set `--n_receivers` to at most the triangle count.

## Pressure around the body

This xz slice through the center of the housing uses coordinates in metres
relative to the phase origin. A plane wave arrives from +x.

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

ID 0 is rigid. IDs 1 through M select successive rows of an M × F impedance table in Pa s/m.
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

rec, weights, _ = surface_receivers([[0.1, 0., 0.], [0., 0., 0.1]], m)
for name, material in [
    ("rigid", {}),
    ("pad", dict(rho=1.2, impedance=[600 - 150j, 450 + 80j], material_ids=ids)),
]:
    solve_table(m.verts, m.tris, m.centroids, m.normals, m.areas,
                [500., 1000.], np.eye(3), f"{name}.h5", receivers=rec,
                receiver_elements=weights, precision="double", backend="numpy", **material)
```

On a flat face, a microphone close to a triangle edge can receive a contribution
from both triangles, even when they have the same material. This keeps the response
continuous across the edge. To restrict the correction to touching triangles, use
`resolve_seams=False` or `--no_resolve_seams`. Keep the setting the same in both runs.

Binary STL files store vertex coordinates in single precision. When the original
CAD position matches a vertex or a unique edge within that rounding error,
`surface_receivers` can recover the contact from the mesh. Check the returned
evaluation points if the STL origin is far from the microphones. If a custom
`offset` reaches the opposite wall of a gap, reduce it or move the microphone.

To avoid storing the full system matrix, pass `solver="iterative"` to the same CPU calls.
Use `krylov="lsqr"` for a direct comparison with a CHIEF least-squares solve. Check
`solver_converged` for frequencies with `solver_iterations >= 0`. The solver tests
its relative residual estimate against `tol`. A plane wave at DC is filled
analytically and has iteration count −1. The cost estimate for rigid bodies
does not include the extra work or near-entry storage for surface impedance.

If `inspect --progress` reports `precision`, repeat the affected band in a
new file with `--precision double`. The [solver checks](method.md#iterative-solver)
can rule out single precision on thin walls and across narrow gaps. Other
frequencies can still finish. Read a completed band with `load_table`.
Reusing single precision receiver rows with double precision plane waves
cannot correct errors in the rows.

Single precision GMRES can [correct selected solutions](method.md#iterative-solver)
using double precision residuals. In `inspect --progress`, `Corrected`
counts directions or receiver rows. `After` gives their largest residual
before the solver rounds the results for storage.
The memory estimate includes space for a full block of corrections.
The time estimate covers the initial solve.

A small residual can still give a large pressure error near a cavity resonance,
on a thin wall or where the incident and scattered fields nearly cancel.
To compare both iterative solutions, use `--solver iterative --check_pressure`.
The command selects double precision. In Python, pass `solver="iterative"`,
`precision="double"` and `check_pressure=True` to `simulate` or `solve_table`. Both solves
use the same mesh, boundary conditions and preconditioner. For many directions
the extra forward solves can dominate the cost.

LSQR also tests how closely each receiver row satisfies the original
equations. For a rigid body with active CHIEF points, if both LSQR solves
converge but either check fails, the solver [retries once](method.md#iterative-solver)
within `maxiter`. The memory estimate allows for larger sparse factors.
The time estimate covers the first attempt. Use `inspect --progress` to compare the
first and final pressure ratios. A final ratio above one or a receiver
row residual above 10⁻⁵ leaves the frequency incomplete.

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
| `impedance` | one row per material in Pa s/m, or a vector for one material |
| `material_ids` | mixed surfaces only, one integer per triangle |
| `centroids` | mixed surfaces only, `mesh.centroids` in metres from `build_mesh` with the CLI units, scale and recentering |

Supply the last two arrays together. The CLI checks the frequencies and triangle
centroids even with `--dry_run`. Regenerate the file after remeshing.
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

## Comparing a table with recordings

Record one source at a time with synchronized channels. Use the same time
window for every microphone. With an unknown source level and phase,
`compare_recordings` fits one complex amplitude per source and frequency
across all microphones. The fit removes any common gain and delay.

Pass the measured spectra in channel, source, frequency order. For plane
waves, supply the measured directions as unit vectors in `doa`. For point
sources, pass their coordinates in metres in `sources`, relative to the
table's phase origin. The source and frequency axes must match the table.
If the recorder channels differ from the microphone order, supply their
zero-based indices in model order. Pass any calibration spectra in
`channel_response` in recording order, one row per channel. Missing or
masked values in selected channels cause an error. Unused channels may
contain missing samples.

NumPy drops the mask when it saves a masked array to an NPZ file.
For floating-point or complex spectra, use `np.ma.filled(spectra, np.nan)`
before saving. Do the same for calibration data. The comparison then
rejects missing samples even after reloading the file.

For the four microphones in [the grid example](#frequencies-and-source-directions),
save your spectra, frequencies in Hz and directions as `spectra`, `freqs` and
`doa` in `recordings.npz`.

```python
import numpy as np
from stl2bem import compare_recordings

with np.load("recordings.npz") as data:
    result = compare_recordings("grid.h5", data["spectra"], freqs=data["freqs"],
                                doa=data["doa"], channels=[1, 3, 0, 2], reference=0)
print(np.nanmedian(result["relative_error"], axis=0))
```

Here `reference=0` selects the first model microphone, which uses
recording channel 1. The other channels are compared with that
reference. `level_db` and `phase_deg` give measured
minus predicted differences. Set `min_amplitude` to the recording noise
floor and check `valid` before using these ratios. The vector error
`relative_error` includes weak channels even when the reference is silent.

## Localization error of a table

### Comparing two microphone layouts

From the repository root, run the [spacing example](../examples/array/compare_layouts.py).

```bash
python examples/array/compare_layouts.py
```

It compares row spacings of 22 and 32 mm on the same lid. The four tones are
500, 1,000, 1,500 and 2,000 Hz. The second column of errors includes 800 Hz,
near a resonance of the housing. Both runs use 72 source azimuths and search
a free-field steering grid at half-degree intervals.

On the original mesh, adding 800 Hz gives mean absolute errors of 3.11°
and 0.36° for the narrow and wide layouts respectively. After reducing the
maximum edge length to 9 mm, the errors become 2.51° and 2.77°. The ranking
changes. Before choosing a spacing, [check the complex responses](#comparing-two-meshes)
around the resonance on finer meshes.

### Free-field steering

Use [the FFT grid](#frequencies-and-source-directions) to estimate the azimuth of
each horizontal source with SRP-PHAT. The simulated pressures include scattering
by the housing. The steering vectors use the same microphones in free space.

```python
from stl2bem.analysis import azimuth_ring, doa_error, free_field, load_table, summarize

body = load_table("grid.h5", elevations=[0], band=(500, 2000))
model = free_field(body, doa=azimuth_ring(360))
errors = doa_error(body, model, method="srp-phat", search="azimuth", min_separation=30)
print(summarize(errors))
print(errors["separation"], errors["score_gap"])
```

The input has 12 horizontal sources spaced 30° apart. The estimator
searches 360 azimuths at 1° intervals. A 30° search can hide smaller errors.
`search="azimuth"` adds the signed azimuth error. To test a subset, pass
zero-based indices in `sources`. The results follow that order.

Here `min_separation=30` also finds the highest scoring direction at least
30° from each estimate. `alternative` holds those unit vectors and
`separation` gives the angles in degrees. A small `score_gap` means that
two distinct directions fit the data almost equally well. Scores depend
on the estimator and frequency band.

For point sources, `free_field(body)` keeps the stored source positions.
Passing `doa` alone selects plane waves, even if the input contains point
sources. For a search circle 10 cm from the phase origin, use
`free_field(body, doa=azimuth_ring(360), source_distance=0.1)`.
To search at several distances, repeat each direction and supply its
distance in metres in the same order. Pass the same radius to `spectrum`
or `response` to select a distance. For example, if you stored a radius
as `np.float32(0.1)`, reuse that value. The Python float `0.1` specifies
a slightly different distance.

Match the frequency grid and channel order between the observation and
steering tables. `doa_error` warns if each microphone has a unique match
within 1 µm but the order differs. It keeps the supplied order. You can
compare different layouts deliberately. Check the channel mapping yourself
when positions differ or coincide. A single search direction cannot
distinguish sources.

A planar array in free space can give the same score to a source above the
array and its reflection below. `errors["ambiguous"]` marks tied directions.
`errors["angle_bounds"]` gives the smallest and largest 3D errors in degrees
among them. `errors["elevation_error"]` is positive when the estimate lies
above the source. `errors["elevation_bounds"]` gives the minimum and maximum
signed elevation errors in degrees.

The estimate uses the first maximum. Scores within
`1e-14 + 1e-12 * abs(peak)` of the maximum count as tied. Rounding a
pressure table for storage can break a tie. The bounds also
include directions whose relative microphone responses match the winner
to storage precision at every selected frequency. Rounding can still
affect the estimate and, when `min_separation` is set, `score_gap`.
These bounds do not estimate the effects of noise.

In free space, two point sources reflected across the microphone plane
have the same distance to each microphone. Their pressures can differ
by a common factor at each frequency because the origin need not lie
in that plane. More generally, two point sources give the same relative
amplitudes if the ratio of their distances is the same at every microphone.
For example, each source on the axis of a circular array is equally far
from all its microphones.

Two waves give the same relative phases if the delays between microphones
differ by whole cycles at every selected frequency. SRP-PHAT compares
relative phases. MUSIC also compares relative amplitudes. The comparison
accounts for rounding in distances and delays, including after a
frequency join.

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

If the phase changes rapidly between directions, try
`training.interpolate_azimuths(held.az_el[0], normalize=True)`. This divides
out the free-field pressure at each microphone before interpolation and
restores it at the new angles. The calculation uses the sound speed in
the table, or 343 m/s if absent. Compare both estimates on the same omitted
directions, especially at the highest frequencies.

### Evaluating new directions from saved receiver rows

To add plane-wave directions later, include `--save_adjoint` in the original
solve. This selects one solve per receiver. From `examples/array`, run

```bash
stl2bem --stl housing.stl --units mm --mics mics.csv --fs 4000 --nfft 8 \
  --azimuths 0 --elevations 0 --backend numpy --precision double --save_adjoint --out rows.h5
```

The file contains the receiver rows for each nonzero frequency. To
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

By default Python returns `complex64` pressures. It uses the stored row precision
and preserves any extra precision used for coordinates and sums in the original
calculation. With `precision="double"` the result is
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

Above a rigid plane the reflected path varies with elevation. If the phase
difference between the direct and reflected waves changes by half a cycle
or more between sampled elevations, the solver warns when you interpolate
inside that interval. Large errors are possible even below this limit.
Check a few intermediate directions with a direct solve. For many directions,
use `save_adjoint=True` and
[`evaluate_directions`](#evaluating-new-directions-from-saved-receiver-rows)
to evaluate the waves at the new angles without interpolation.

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

For a stored plane-wave sample the result retains the direction vector
that sets its phase. Earlier tables stored these vectors in single precision.
For point sources, even a small angular change can change the distance to a
nearby microphone. The default interpolation restores the incident field at
the requested source position.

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
A microphone assigned to a sealed inner wall is rejected in both `surface` and
`snap` modes. After removing a wall, check where each microphone lands with
`inspect_microphones`. Set `max_receiver_dist` in metres to limit the move.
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

### Vented housings

A narrow port can move a pressure peak when you refine the mesh. For a
rigid housing with one straight port, `simulate_vented` lets you refine
the outer surface, the cavity cross section and the port separately.

This experimental Python solver accepts a closed STL with four horizontal
levels. From bottom to top these are the base, cavity floor, cavity ceiling
and top face. The outside, cavity and port must have constant, convex cross
sections parallel to the xy plane. The port opens through the top face.
Place microphones on that face, clear of the port and outer edges.
For binary STL files, the microphone height must round to the top face
height at single precision in the original units. The solver uses the
stored face height. Check `table.positions` in metres relative to the
bounding box centre, especially for models far from the origin.

The following call uses the files in [examples/array](../examples/array).
The edge lengths and microphone coordinates are in mm.

```python
import numpy as np
import stl2bem as bem

table = bem.simulate_vented(
    "housing.stl", "mics.csv", units="mm",
    freqs=np.arange(257) * 31.25, azimuths=np.arange(0, 360, 10),
    max_edge=7, section_edge=2.3, port_layers=14, out="vented.h5",
)
```

`max_edge` limits exterior edges and `section_edge` sets the spacing
on the cavity section and subdivides long port edges. `port_layers`
counts radial intervals inside the opening. Repeat with smaller edge
lengths and more layers, using a different output file. Near a sharp
peak, check frequencies between samples as well. A warning identifies
microphones closer to the rim than the length of the nearest port
segment. At those locations, also check the field with finer rim segments.

The solver uses double precision on the CPU for incident plane waves.
It assumes rigid walls and lossless air. It rejects frequencies at or
above the first interior Dirichlet frequency of the bounding box.
This limit depends on the housing dimensions. A finer mesh does not
raise it.
`max_order` limits each dense system and transverse eigenproblem to
4,096 unknowns by default. Raising it increases memory requirements.
The output is a complete HDF5 table. This function cannot resume a
partial run. See [Vented housings](method.md#vented-housings).

## Preparing CAD

### STEP solids

The [STEP extra](#optional-packages) meshes closed solids in the same CAD frame.
From `examples/array`, calculate the response of the vented housing for four horizontal
directions at 500, 1000, 1500 and 2000 Hz.

```bash
stl2bem --step housing.step --units mm --target_edge 5 --mics mics.csv --frequencies 500 1000 1500 2000 --azimuths 0 90 180 270 --precision double --out cad.h5
```

```python
import stl2bem as bem

table = bem.simulate("housing.step", "mics.csv", units="mm", target_edge=5,
                     freqs=[500, 1000, 1500, 2000], azimuths=[0, 90, 180, 270])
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

By default, parts must be separated by air. For a sealed joint, pass
`--fuse_touching` to either command or `fuse_touching=True` to `mesh_from_step`,
`inspect_microphones`, `simulate` or `refine_frequencies`. The mesher joins parts
that share a face and leaves the STEP file unchanged. Compare `n_solids` with
`n_solids_after_fusion` in the table attributes. Use `--exterior_only` in the
solver if the joint encloses an air pocket.

Keep a gap open if sound can pass through it. Gaps below the CAD tolerance
may be indistinguishable from contact. Resolve overlaps and contacts at a
point or along an edge in CAD before meshing.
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

In the two-chamber example ([download STL](../examples/devices/coupled.stl)), the bore must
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
slotted enclosure ([download STL](../examples/devices/slit.stl)) has a 2 mm opening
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

For a small file to share, compute just 2 kHz and four horizontal directions.
Run this command in [examples/array](../examples/array).

```bash
stl2bem --stl housing.stl --units mm --mics mics.csv --frequencies 2000 --azimuths 0 90 180 270 --precision double --out high.h5
```

The CLI stores the model filename without its directory. The `description` attribute
identifies the input as STL or STEP.
Choose filenames and a body name suitable for sharing. The body name also supplies the
default SOFA title.

Tables from stl2bem 0.4.1 and earlier can contain local paths. Resuming a calculation
preserves existing metadata. To prepare a separate copy, run

```bash
python -m stl2bem.clean_paths high.h5 shared.h5
```

The destination must be new. The command copies the datasets and removes directories
from `stl_file`, `stl_path`, `step_file`, `mesh_file`, `sofa_file`, `body_id`,
`reference_body` and the CLI's STL and STEP descriptions. Editing attributes in place can leave old text in unused
file space. Review custom metadata, filenames and any SOFA contact details separately.

## Comparing design changes

A cover above a vent can change the pressure at a nearby microphone. To
measure that change, keep both microphones fixed and vary the gap above the
port. In an empty folder, put [cover.py](../examples/array/cover.py) beside
[housing.stl](../examples/array/housing.stl). With stl2bem 0.12.0 or later, run

```bash
python cover.py
stl2bem changes bare.h5 cover-4.h5 --frequency 4000 --floor 0.01 --csv gap4.csv
stl2bem changes bare.h5 cover-12.h5 --frequency 4000 --floor 0.01 --csv gap12.csv
```

The script writes three tables for the same set of plane waves. It prints the
largest absolute level change for each gap over the stored samples. The two
maxima can occur at different angles. To compare gaps at one angle, match the
same microphone, frequency and source in the CSV files. The microphone and
source numbers start at one.

If you already have two tables, start with `changes`. The first table A is
the reference. For each microphone and incident field the command reports
the complex difference B - A, the level change 20 log10(|B|/|A|) in dB and
the phase of B/A in degrees from -180 up to 180. Positive dB means a higher
pressure magnitude in B. The CSV includes the complex pressures, the
reference coordinates in metres and the largest displacement among inputs.
The example uses two exterior points and a coarse mesh. Check the mesh near
the port and repeat on finer meshes before relying on a small change.

### Checking a model change at three resolutions

How much does lifting a plate above a box change the sound at a point in
the air? Save [plate.py](../examples/devices/plate.py) in an empty folder
and run it with stl2bem 0.13.0 or later.

```bash
python plate.py
```

Open `plate/study/index.html` in a browser. The file includes the meshes,
pressure samples and decisions. You can move it on its own and use it
offline. JavaScript must be enabled. The report contains the geometry
of both designs, including the coordinates of the microphones.

The script increases the gap from 4 to 11 mm and holds four microphones
fixed. It calls `bem.check_design` with three pairs of meshes in metres,
seven frequencies and 216 incident directions. A pair consists of the
before and after design at one resolution. The first two pairs cover
every frequency. The third pair covers 2750, 6875 and 8000 Hz.

1. Rotate either model to turn both. Purple and orange show triangles
   specific to one mesh. Remeshing an unchanged surface can also produce
   these colors. Select **Side view** to see the gap. The microphone symbol
   shows a projection onto the screen.
2. Select a frequency and source direction in the map. The two plots use
   the first pair throughout. The threshold scale saturates at the chosen
   level change. Select **Full range** to see the largest differences.
   Change the mesh level to see the corresponding
   pressure level and phase differences. The third mesh can be viewed even
   at frequencies where it has no pressure samples.
3. Select **Next changed decision** to find where the third solve altered
   the two-pair verdict. **Mesh checks** gives all available pressures.
   Each decision uses the [range across all solved pairs](#checking-a-change-on-finer-meshes).
   A third pair can reveal a disagreement even if the first two agree.
   Adding a pair can widen the range. It cannot narrow it.

For example, select microphone 1, 2750 Hz and source 6 (5° azimuth,
35° elevation). The first pair gives +0.1604 dB. The first two pairs put
the change within ±0.5 dB. After the third pair, the decision interval
extends to +0.727 dB and the status becomes `recheck`.

The script also writes STL files and microphone coordinates in millimetres.
Run this smaller set of directions on the same two models with the CLI.

```bash
stl2bem study plate/before.stl plate/after.stl --mics plate/points.csv --units mm --edges 26 19 14 --frequencies 500 2750 6875 8000 --azimuths 0 90 180 270 --threshold-db 0.5 --floor 0.01 --max-checks 2 --out plate/cli
```

Use one coordinate frame. The command keeps the original origin. For STEP
files install the [STEP option](#optional-packages). The three decreasing
edge lengths set meshing targets for STEP and upper limits for STL. Splitting
flat STL triangles preserves the original facets. It cannot recover curvature
lost on export. Check panel counts and use `--max-triangles` to limit each
mesh. Both designs must gain panels at each level. Counts alone cannot
establish mesh quality or confirm that each pair represents the same change.

The default solves every frequency on all three pairs. To limit the cost
of the third pair, use one of these options.

| CLI | Python | Third pair |
| --- | --- | --- |
| `--max-checks 2` | `max_checks=2` | First and last frequencies |
| `--max-checks 0` | `max_checks=0` | No solves |
| `--check-frequencies 2750 6875` | `check_frequencies=[2750, 6875]` | Only these frequencies |

A count selects evenly spaced indices in the frequency list. One selects
index `len(freqs) // 2`. This sampling can miss narrow peaks. Choose explicit
frequencies for features you need to check. A partial third solve uses the
full band's highest frequency to choose its interior points.

Use a new directory in an existing parent. Each solved pair produces
`before-1.h5` and `after-1.h5` or the corresponding numbered files.
`changes.csv` has one row per frequency, microphone and source. Level and
phase changes refer to the first pair. `initial_status` describes the first
two pairs. `status` includes the third pair where available. A true `checked`
means the third pair was solved at that frequency. Even then, the result
can change on a finer mesh. The HTML view shows individual pairs with
usable signals even when a weak signal in another pair prevents a decision.

The study uses the direct CPU solver for rigid surfaces, plane waves and
fixed points in exterior air. The first two pairs share work where panels
match. The third pair always uses separate solves. All tables are loaded
into memory for comparison. The HTML limit is 500,000 samples and 120,000
panels across all six meshes. Use `--no-report` or `report=False` for just
the tables and CSV. The workspace limit excludes dense matrices and
results. Interrupted studies need a new run.

### Checking a change on finer meshes

Compute both designs again, preserving their physical dimensions. Use
the same phase origin, sound speed, receiver definition, channel order,
frequencies and ordered sources. A point source also needs the same distance.
Check the actual microphone coordinates after projection. The default
tolerance between any two tables is 0.001 mm. In Python, `max_shift` is in
metres. A larger tolerance admits pressure differences due to motion.

For a complete example, save [lid.py](../examples/devices/lid.py) in an empty
folder. It builds an enclosure with a flat lid and one with a 16 mm rise.
Each shape has two resolutions. Run the script there, then export the
sample changes for a threshold of 0.5 dB.

```bash
python lid.py
stl2bem changes flat.h5 raised.h5 --check flat-fine.h5 raised-fine.h5 --threshold-db 0.5 --floor 0.01 --csv checked.csv
```

The equivalent Python iterator lets you select samples that need another solve.

```python
import stl2bem as bem

rows = bem.design_changes(
    "flat.h5", "raised.h5",
    checks=[("flat-fine.h5", "raised-fine.h5")],
    threshold_db=0.5, floor=0.01,
)
for row in rows:
    if row["status"] == "recheck":
        print(row["frequency_hz"], row["microphone"], row["source"],
              row["min_db"], row["max_db"])
```

The iterator reads one frequency at a time. A corrupt value at a later
frequency can raise an error after you have seen earlier rows. Finish the
iteration before using a summary. The CLI saves the CSV only after reading
all selected frequencies.

The dB and phase changes always refer to the first pair. The range
`min_db` to `max_db` uses every combination of a supplied B magnitude and
an A magnitude, including different mesh resolutions. The classification
adds one observed range width at each end. For example, a range of +0.51
to +0.54 dB extends to +0.48 to +0.57 dB and straddles a +0.5 dB threshold.

| Status | Meaning at this sample |
|---|---|
| `observed` | No threshold was requested. |
| `sampled_increase` or `sampled_decrease` | The extended range lies entirely above the positive threshold or below the negative threshold. |
| `sampled_within` | The extended range lies between the two thresholds, including the endpoints. |
| `recheck` | The extended range crosses a decision boundary. |
| `weak` | At least one magnitude is at or below the floor. Only the complex difference and the input pressures remain usable. |

The floor is a linear magnitude relative to the incident pressure at the
origin. The default is zero. Choose a floor appropriate for the application.
A threshold requires at least one additional pair. Repeat `--check` for
more pairs. With checks, each input must be a different table. Reusing a
file, a Python table object or a solver setup fails even if you switch
the order of the designs.

New tables from `solve_table` and `solve_variants` store a `mesh_sha256`
identifier for the triangle coordinates. A check cannot reuse a mesh from
an earlier pair, even with reordered triangles or a different solver.
Both designs within one pair may share a mesh for a material change.
Older or imported tables without mesh identifiers trigger a warning.
Check that each pair really refines the same designs. A small coordinate
change can give a new identifier without improving the resolution.

The CSV includes the number of pairs, floor and threshold. Two meshes can
share the same bias. For example, two estimates
near +0.24 dB can both fall inside a 0.25 dB threshold, yet a third mesh
can give +0.26 dB. Even the sign can change. Add the third pair with another
`--check` to include it in the range. This sample range
gives no bound on discretization error or on changes between frequencies.
The threshold applies only to level. Check phase separately.

### Checking an increase limit

Can a pressure ratio increase when the pressure drops at both microphones?
Save [screen.py](../examples/devices/screen.py) in an empty folder and run
it with stl2bem 0.14.0 or later.

```bash
python screen.py
```

The two microphones sit 36 mm on either side of the centre of a rigid
screen. Its width increases from 130 to 150 mm. At 4000 Hz and 55° azimuth
the first mesh pair gives the following changes.

| Quantity | Level change |
|---|---:|
| Microphone 1 | −4.06 dB |
| Microphone 2 | −2.43 dB |
| Microphone 2 relative to 1 | +1.64 dB |

The reference pressure falls more than the numerator. The ratio increases.
The table rounds each value separately. To inspect every direction at
this frequency, run the following from the same folder.

```bash
stl2bem ratio screen/study/before-1.h5 screen/study/after-1.h5 --mic 2 --reference 1 --frequency 4000 --floor 0.01 --csv screen/ratios.csv
```

The design question is whether the level of this ratio increases by more
than 0.25 dB **anywhere on the sampled grid**. First check the two complete
pairs. Both cover eight frequencies and 72 directions.

```bash
stl2bem limits screen/study/before-1.h5 screen/study/after-1.h5 --check screen/study/before-2.h5 screen/study/after-2.h5 --mic 2 --reference 1 --limit-db 0.25 --floor 0.01
```

```python
import stl2bem as bem

result = bem.check_limits(
    "screen/study/before-1.h5", "screen/study/after-1.h5",
    checks=[("screen/study/before-2.h5", "screen/study/after-2.h5")],
    microphone=2, reference=1, limit_db=.25, floor=.01,
)
print(result["status"])
print(result["microphones"][0]["witness"])
```

Omit `reference` to test changes in individual microphone levels.
Omit `microphone` to test every microphone except the reference.
Unlike the two-sided `--threshold-db` in `changes` and `ratio`, this
limit allows a decrease of any size. Use `ratio` with repeated `--check`
pairs and `--threshold-db` for a two-sided test of each ratio change.
Use `limits` for a one-sided summary. The latter requires at least two
complete mesh pairs and defaults to zero allowed displacement.

At each sample the [decision rule](method.md#limits-on-level-increases)
extends each end of the observed range by one range width. The endpoints
can be far outside the observed changes. The test applies to the samples
and mesh levels you supply. It cannot establish convergence or rule out
a larger change between frequencies or directions.

| Status | What is known |
|---|---|
| `violation` | At least one expanded lower endpoint exceeds the limit. |
| `within` | Every sample is usable and every expanded upper endpoint is at or below the limit. |
| `unresolved` | No violation can be established and weak pressures or variation across meshes prevent a within result. |
| `pending` | Further solves can still change the answer to the requested question. |

### Rechecking a result on another mesh pair

The second part of `screen.py` calls `refine_limits`. It adds a third
pair and checks 1000 Hz first. At 30° azimuth the expanded lower endpoint
falls from about +0.255 to +0.224 dB. The earlier evidence for exceeding
0.25 dB disappears. In this example all 12 earlier violations at 1000 Hz
are withdrawn. Other frequencies can still establish a violation.

The script resumes at 4000 Hz and finds one. Open `screen/result.json`
to see which frequencies were checked, which were skipped, and examples
of the withdrawn decisions. The calculation stops with six frequencies
untested on the third pair. It answers the increase question without
finding the worst direction over the full grid.

To start from STL or STEP files, use two **complete** pairs from the
[plate study](#checking-a-model-change-at-three-resolutions). Run these
commands after `python plate.py`. Each command uses the original design
and the changed design in that order.

```bash
stl2bem limits plate/study/before-1.h5 plate/study/after-1.h5 --check plate/study/before-2.h5 plate/study/after-2.h5 --limit-db 0.5 --floor 0.01 --refine plate/before.stl plate/after.stl --units mm --edge 12 --out plate/checks --max-checks 1
stl2bem limits plate/study/before-1.h5 plate/study/after-1.h5 --check plate/study/before-2.h5 plate/study/after-2.h5 --limit-db 0.5 --floor 0.01 --refine plate/before.stl plate/after.stl --units mm --edge 12 --out plate/checks --resume --goal all --json
```

Here the STL models are the coarse exports. The additional meshes come
from splitting their triangles. The partial third pair in `plate/study`
is a separate experiment and does not enter this check.

Use the same two physical designs at every level. Each added mesh must
have more triangles than any prior mesh of that design. Use a common
unshifted frame and fixed exterior points. `--edge` gives an STL maximum or
a STEP target in model units. Use `--max-triangles` to cap the mesh size.
The supported setup is the rigid, double precision, near-integration
plane-wave study with a single quadrature point, adjoint solves and
increasing positive frequencies. The new direct solves run on the CPU.
The interior-point rule uses the highest frequency of the **original**
grid, even when checking a single sample. Inspect `use_chief` by pair.
When no interior points were found, check for sensitivity to internal
resonances. The workspace setting excludes dense matrices.

| CLI | Python | What to compute |
|---|---|---|
| `--goal any` | `goal="any"` | One overall answer. Some microphones can still be pending. |
| `--goal each` | `goal="each"` | An answer for each selected microphone. This is the default. |
| `--goal all` | `goal="all"` | Every frequency, in increasing order. |
| `--max-checks 1` | `max_checks=1` | At most one new frequency pair on this call. Zero creates the job and reports the next check. |
| `--batch-size 3` | `batch_size=3` | Save up to three frequencies together before continuing. Applies to `all` and explicit frequencies. |
| `--check-frequencies 1000 4000` | `check_frequencies=[1000, 4000]` | Only these frequencies, even if the goal is already met. Use instead of a count. |
| `--order coverage` | `order="coverage"` | Try frequencies that can affect more selected microphones first. The default `high` tries higher frequencies first. |
| `--resume` | `resume=True` | Verify and read completed pairs in the same directory. |

Choose `any` if a single violation would rule out the design. Choose
`each` to find out which microphones have evidence of a violation.
Both modes can skip frequencies. Neither can establish a within result
without testing every sample. For a full comparison, `all` can save time
by preparing both models once for a group of frequencies. Checking one
frequency at a time has extra setup and file costs.

Keep the output directory private and use one writer. A batch contains
one table per design. A stopped run retains complete batches. An interrupted
batch must be computed again. With `--goal all --max-checks 7 --batch-size 3`,
seven remaining frequencies are saved in groups of three, three and one.
Without a batch size, `all` and `--check-frequencies` save the request
as one batch. Adaptive checks save each frequency separately.
The earlier full tables, meshes and sample axes must
stay fixed. You may change the limit, floor, goal or reference on resume.
The program reuses the interior points from the first completed batch.
It checks them against the original inputs and every later batch, then
recomputes the decision from stored pressures.

For another mesh level, each earlier pair must cover the whole frequency
grid in two files, one per design. Separate batches from one refinement
are parts of a single mesh level. Passing them as separate `checks`
would count the same meshes repeatedly. If you plan to use this pair
in a later study, solve the full grid in one batch with `--goal all`.

In Python, or with `--json` on the CLI, `finished` refers to the requested
goal. `complete` means all frequencies have been checked on all pairs.
A finished result can be unresolved. `checked_counts` covers only checked
samples. `possible_violations` counts earlier witnesses at untested
frequencies. `withdrawn` counts earlier witnesses that no longer qualify.
`history` lists counts in the order of `microphones` and one withdrawal
example per affected microphone and frequency. `largest_increase` gives
the highest signed change across all combinations before expansion, only
with full coverage and no weak sample at that microphone. A successful
command exits with zero even for a violation. Use `status` to branch on
the result.

### Sharing the unchanged surface

The [cover example](../examples/array/cover.py) calls `solve_variants` with
one complete mesh per design. For two closed, rigid STL models in the same
millimetre frame the call looks like this.

```python
import stl2bem as bem

meshes = [bem.build_mesh(name, units="mm", recenter="none", verbose=False)
          for name in ("base.stl", "modified.stl")]
bem.solve_variants(
    meshes, [500, 1000, 2000], bem.direction_grid([0, 90, 180, 270]),
    ["base.h5", "modified.h5"], receivers=[[0.12, 0.0, 0.0]],
)
```

Supply meshes in metres to the solver and place each receiver in exterior
air for every design. Preserve unchanged triangles including vertex order.
Triangle order within the mesh may differ. Remeshing the entire solid can
remove all exact matches. In that case run each model with `solve_table`.
Keep distinct positive frequencies and distinct plane-wave directions.

The solver [factors the common block](method.md#sharing-a-surface-across-designs)
once per frequency on the CPU. It uses double precision, near integration,
one quadrature point and automatic CHIEF points. Check `use_chief` in
each table. A thin shell can have no suitable interior points.
The `shared_panels` attribute counts matching triangles. A true entry of
`independent_solve` means that frequency used a complete independent
factorization. Many retries or a small common surface can make separate
solves quicker. The workspace budget excludes dense factors and output
arrays. Supply fresh paths in existing directories. A filesystem error can
leave some finished files in place. These tables do not support resuming.

### Reusing factors across runs

When the same triangles stay fixed across several studies, supply a
trusted local directory with `cache_dir` in `solve_variants` or
`check_design`, or `--cache-dir` in `stl2bem study`. By default the solver
writes no cache. On a later run it can reuse the common boundary matrix
and its LU factorization, even if the changed panels, microphones or source
directions move. Keep the common triangles and their order fixed.
Extending the upper end of a sweep can change the automatically placed
CHIEF points. Even at a reused frequency the pressure can therefore
differ from a shorter sweep. Compare it with a fresh solve on the same band.

The `stl2bem-lu` subdirectory holds one entry per common block and
wavenumber. The key also depends on the calculation settings and software
versions. With caching enabled, `factor_reused` in each shared table marks
the frequencies that used a saved factor. An independent solve has a false
entry even if another design used the factor. The second run still has to
assemble and solve the changed part. Check the cost of writing and reading
the files before using the cache for a large sweep.

Each entry needs `32*N*N + 4*N + 64` bytes for N shared panels. For example,
1,000 panels need about 30.5 MiB per frequency. Set `cache_mb` or
`--cache-mb` to limit storage in MiB (default 1024). Once an entry no
longer fits, the solver keeps existing entries and skips new writes.
It recomputes an invalid entry in memory and leaves the file in place.
Partial files after an interruption count towards the limit. Close all
writers before cleaning the directory. The cache is disposable. Keep
the pressure tables outside it.

## Comparing two meshes

Use the [STEP example](#step-solids) to create `cad.h5` with a target edge length
of 5 mm. In the same folder, reduce the target to 3.5 mm. Keep the microphone
coordinates, frequencies, directions and precision fixed.

```bash
stl2bem --step housing.step --units mm --target_edge 3.5 --mics mics.csv --frequencies 500 1000 1500 2000 --azimuths 0 90 180 270 --precision double --out fine.h5
stl2bem compare cad.h5 fine.h5 --limits 1 0.1 1 --maxima --csv changes.csv
```

The second table supplies the reference pressure for relative differences.
Each of the four frequencies has one row per microphone at zero elevation
in `changes.csv`.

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
    print(row["frequency_hz"], row["microphone"], row["status"],
          row["level_db_max"], row["level_azimuth_deg"])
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
stl2bem --step housing.step --units mm --target_edge 3 --mics mics.csv --frequencies 500 1000 1500 2000 --azimuths 0 90 180 270 --precision double --out check.h5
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

Use the [single-frequency command](#sharing-tables) to create `high.h5`
at 2 kHz. In the same folder, calculate three lower frequencies.

```bash
stl2bem --stl housing.stl --units mm --mics mics.csv --frequencies 500 1000 1500 --azimuths 0 90 180 270 --precision double --out low.h5
```

```python
import stl2bem as bem

table = bem.join_frequencies("low.h5", "high.h5")
print(table.freqs)
print(table.azimuth_rms(elevation=0)[0])
```

The result holds the four frequencies in ascending order. The second line of
output gives the RMS pressure at the first microphone across the four directions.
Each frequency must occur exactly once. For overlapping bands, pass `Table`
objects selected with `load_table(..., band=(lo, hi))`. Both endpoints are included.

Use the same body and acoustic reference in each band. Microphone and
point-source coordinates, sound speed and phase origin must agree exactly.
The plane-wave vectors used for the phase must agree to double precision.
An earlier file may store only rounded vectors. If the vectors differ, use
the same direction grid to recompute both bands.

The function reads the pressures into memory and leaves the files unchanged.
For solver tables with a uniform `normalized_admittance`, it warns if the
values differ between bands. This check excludes material impedance tables.
Check the material assigned to each surface, the mesh and the CHIEF settings
in each file. The function cannot verify that two meshes represent the same
object. The highest frequency in a band can affect CHIEF point selection.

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

table = bem.join_frequencies("low.h5", "high.h5")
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

The commands below use [`high.h5`](#sharing-tables)
and `grid.h5` from the [frequency sweep](#frequencies-and-source-directions).

`stl2bem inspect` shows the dimensions, frequency range and number of completed
frequencies without loading the pressure array. Select one frequency to preview individual microphone responses.
With `--csv` alone the command requires a complete table. To export part of a paused
calculation, select a completed frequency with `--frequency`.

```bash
stl2bem inspect high.h5
stl2bem inspect high.h5 --frequency 2000 --azimuth 0
stl2bem inspect high.h5 --frequency 2000 --csv high.csv
stl2bem inspect high.h5 --frequency 2000 --relative-to-free-field --csv local.csv
stl2bem inspect grid.h5 --csv all_frequencies.csv
```

The default reference is the incident pressure at the phase origin.
With `--relative-to-free-field`, the command divides each complex pressure
by the free field at that microphone. A plane wave changes the phase
reference only. For a point source the level also changes with distance.
The five response columns in `local.csv` start with `relative_`.
This option requires `--frequency` and leaves the HDF5 file unchanged.

The CSV has one row per frequency, direction and microphone. It includes magnitude,
relative level in dB, phase in degrees and both components of the complex pressure.
Choose a new file for each export.

To keep every azimuth on the horizontal plane, use
`stl2bem inspect grid.h5 --elevation 0 --csv horizontal.csv`. Add `--frequency 2000`
to select 2 kHz. The elevation must be in the table. For point sources at several
distances, specify `--distance` in metres.

In Python, `bem.write_csv(table, "sweep.csv")` accepts a table or an HDF5 path.
Add `azimuth=0` to export one direction across the frequency sweep.
CSV and SOFA exports reject masked pressures. A zero pressure is a
valid sample and gives a level of negative infinity in the CSV file.
The `microphone` column starts at 1 in the exported table. If you change the
channel order, use `original_microphones=True` to include the input row as well.

```python
import stl2bem as bem

pair = bem.load_table("grid.h5", receivers=[2, 0])
bem.write_csv(pair, "pair.csv", original_microphones=True)
```

Here `microphone` 1 and 2 correspond to `original_microphone` 3 and 1.
The same numbers are available in `pair.original_microphones`. Repeated selections
keep their input numbers. If you supply new receiver positions to `free_field` or
join bands with different input row numbers, the mapping is unknown. The property
then returns `None` and requesting the extra column raises `ValueError`.

The CLI writes one HDF5 file per body. Pass a path ending in `.h5` to `--out` to set the name.
If `--out` is a directory, the filename includes the body, direction grid,
point-source distance when applicable, formulation and receiver count.
Choose a separate output for each solver or frequency grid. Use `--overwrite`
to replace existing files or `--resume` to continue the same calculation.
Each output must be distinct from every input and from the other outputs,
including files linked under different names.
If the solver selects near integration, the generated name includes `_near`
followed by the quadrature order. To resume a particular table, pass its
full `.h5` path to `--out`. Resuming continues only the main HDF5 file. If a requested free-field or SOFA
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
on_axis = table.spectrum(azimuth=0)
print(table.freqs, rms[1], on_axis[1])
```

For the second microphone, `rms[1]` matches the CLI magnitude statistic.
`on_axis[1]` gives the complex response to a plane wave from +x, including
phase. Both follow `table.freqs`.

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

When the sound speed is known, stl2bem checks the direct arrival and any
specular reflection from the rigid plane against the centred period.
Interpolation can hide an arrival that the original frequency grid missed.
The check excludes paths scattered by the body. Verify intermediate frequencies
with independent solves even if no warning appears.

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

On this housing mesh, the largest relative complex difference is about 734%
at 800 Hz on microphone 3. The 125 Hz grid misses a peak and a dip between
750 and 875 Hz. At 775 Hz the computed magnitude is 3.75 and the spline
gives 1.45. At 800 Hz the values are 0.18 and 1.28. When comparing layouts,
check intermediate frequencies on both meshes near the resonance.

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
To compare the same quadratic fit with a cubic denominator, set
`compare_order=3`. Set `min_spacing` in Hz to keep the selected checks
apart. Both fits can miss the same resonance. Include independent
checks near expected peaks and in each part of the band. Agreement
at the suggested points alone cannot establish an error bound.

A least-squares curve can miss a stored value even though the table
returns it at that exact frequency. For a continuous fit, set
`spline_residual=True` in both
`interpolate_frequencies` and `suggest_frequency_checks` with a rational
order. This fits a cubic spline to the numerator error at the samples.
A small denominator can amplify this correction. Check the result at
frequencies you left out of the fit.

Near a resonance, small changes in the samples can produce much larger
changes between them. To check the effect of solver precision, repeat the
sampled and intermediate frequencies with `--precision double`. Compare the
direct solutions first. Then fit each set of samples separately and compare
the predictions at the same intermediate frequencies.

### Pausing and resuming a sweep

To check an existing file, repeat the original command with
`--dry_run --resume`. The command compares the model and solver settings,
counts the frequencies by status and reports the first frequency due.
If the file is missing, the command reports that a run would start a new
file. The check leaves the output directory unchanged.

In Python, pass `resume="check"` and the existing output path to `simulate`
or `solve_table`. The result is an array of status strings in input order.
An incompatible setup raises `ValueError`. `recheck` identifies an earlier
GMRES or LSQR result that needs a new solve under the current checks.
Resume repeats single precision GMRES solves that predate the correction
check. The stored residual alone cannot identify the directions or
receiver rows that needed correction.
The other labels match `stl2bem inspect --progress`.
The check reads the stored settings and convergence records. When you
resume, the solver also reads the pressures and any saved receiver rows
and repeats frequencies with non-finite values.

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

In Python, pass a new `out` path and `time_limit=300` to `bem.simulate`. Catch
`bem.TimeLimitReached` to read `completed`, `reused`, `failed`, `pending` and
`next_frequency`. Repeat with `resume=True`. If setup consumed the whole budget,
increase it before retrying. A new file may not yet exist. For a fixed number
of solves, use `max_frequencies` and catch `bem.FrequencyLimitReached`. It reports
the same counts and next frequency.

If an iterative solve reaches its iteration limit, `simulate` raises `ValueError`
when it reads the incomplete table. The file at `out` retains completed frequencies.
For an iteration limit, retry with `resume=True` and a larger `maxiter`.
For a `precision` failure, switch to double precision in a new file.
Keep the CAD origin and length
scale unchanged. For a new calculation, `simulate` requires an unused path.
The lower-level `solve_table` accepts `overwrite=False` for the same protection.
When resuming a pressure check saved without receiver row residuals, the
solver recomputes the affected LSQR frequencies. It also repeats earlier
solves whose recorded residual exceeds the current limit.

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
| `precision` | The solver requires higher precision at this frequency. |
| `unverified` | An earlier GMRES or LSQR result may need a tighter tolerance or a precision check. Check the original setup with `--dry_run --resume`. |
| `pressure` | The pressure estimates disagree or an LSQR receiver row failed its residual check. |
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
| `doa_grid` | (D, 3) | unit vectors towards the sources in double precision, in the order used by the direction axis of `p`. Older files can use single precision. |
| `source_positions` | (D, 3) | point source coordinates in metres relative to the phase origin |
| `bm_length_m` | (N,) | equal-area sphere diameter per triangle when low-frequency Burton-Miller coupling is active |
| `freqs` | (F,) | Hz |
| `direct_method` | (F,) | Mixed precision or promoted double precision direct solves. `dc` marks a uniform plane wave at 0 Hz and `double` a double precision solve. `refined` and `qr` indicate successful LU and QR refinement. `fallback` and `qr_retry` mark double precision retries after LU and QR refinement. |
| `refinement_steps` | (F,) | number of corrections attempted, or −1 if refinement was skipped |
| `refinement_residual` | (F,) | largest relative row residual from the last refinement attempt, including a failed attempt before a retry |
| `freq_done` | (F,) | 1 for each completed frequency, 0 otherwise |
| `frequency_seconds` | (F,) | seconds for the latest attempt, excluding setup and file writes. Missing or NaN for unrecorded times and the plane-wave sample at 0 Hz |
| `solver_pressure_ratio` | (F,) | With `--check_pressure`, largest pressure difference divided by its tolerance |
| `impedance` | (M, F) complex128 | for impedance input, Pa s/m in frequency order, with density in the `rho` attribute (kg/m³) |
| `material_ids` | (N,) | for impedance input, one ID per triangle of the full mesh |
| `requested_positions` | (R, 3) | Optional input points in metres relative to the phase origin, before snapping or projection. |
| `positions` | (R, 3) | Evaluation points in metres relative to the phase origin. Since 0.9.0, `centroids` is a second HDF5 name for the same dataset. |
| `operator_origin` | (3,) | local origin in metres when a single precision solve translates the surface internally |
| `chief_points` | (N_c, 3) | interior points in metres, stored in double precision in new tables |
| `matrix_rebuilt` | (F,) | present if the CPU rebuilt a single precision CHIEF matrix in double precision. A value of 1 marks a rebuilt matrix. |
| `chief_active` | (F,) | with `--chief_band`, 1 when interior points are enabled, including GMRES residual checks |
| `chief_weight` | (F,) | with `--chief_band`, multiplier for both sides of the interior equations in a direct or LSQR solve |
| `adjoint/rows` | (F, R, N + N_c) | with `--save_adjoint`, receiver rows in solver precision, including any CHIEF weights. The uniform plane wave at 0 Hz needs no rows. |
| `adjoint/points` | (N + N_c, 3) | surface centroids followed by interior points, relative to `operator_origin` when present |
| `adjoint/receivers`, `adjoint/scale` | (R, 3), (R,) | receiver positions in the same frame as `adjoint/points` and direct field multipliers |
| `adjoint/normals` | (N, 3) | surface normals for Burton-Miller |
| `solver_single_products` | (F,) | single precision products in mixed precision GMRES |
| `solver_history_size` | (F,) | With `--reuse_adjoint`, number of earlier frequencies used to predict receiver rows, from 0 to 3. |
| `solver_reused_receivers` | (F,) | Receivers whose predicted solution passed the initial residual check. |
| `solver_krylov`, `solver_iterations`, `solver_residual`, `solver_products`, `solver_converged`, `solver_chief_residual` | (F,) | Iterative method, steps, final residual estimate, products, convergence and CHIEF probe residual per frequency. Steps sum the maximum iteration counts of each attempt. Products include retries. |
| `solver_initial_pressure_ratio` | (F,) | Present after an LSQR retry. First pressure ratio for each retried frequency and NaN elsewhere. |
| `solver_row_residual` | (F,) | With `--check_pressure`, largest receiver row residual before preconditioning for LSQR. NaN when unused. |
| `solver_initial_row_residual` | (F,) | First receiver row residual for each retried frequency and NaN elsewhere. |
| `solver_ilu_gain`, `solver_ilu_shifted` | (F,) | Initial amplification by the inverse of the near-field preconditioner and whether LSQR selected the shifted factors. |
| `solver_ilu_cutoff` | (F,) | Magnitude cutoff used when refactoring the near field across a gap. NaN elsewhere. |
| `solver_effective_tol` | (F,) | Residual tolerance for the near-field check. The attributes `gmres_tol` and `lsqr_tol` give the limits for each method when present. |
| `solver_refined_columns` | (F,) | Number of incident directions or receiver rows corrected in single precision GMRES. |
| `solver_correction_residual` | (F,) | Largest relative residual after correction and before rounding, or NaN when unused. The limit is `gmres_correction_tol`. |
| `solver_equation_residual` | (F,) | Largest LSQR residual before preconditioning for sensitive systems or when the table specifies `lsqr_row_tol` or `lsqr_normal_tol`. |

Use `solver_krylov` to see which method ran at each frequency. The method
can change after a CHIEF probe. The inverse gain and effective tolerance
are recorded for rigid bodies with [near-field checks](method.md#iterative-solver).
For these systems, double precision LSQR with `tol < 1e-5` also checks the
original equations at the requested tolerance. The file records
`lsqr_row_tol` for receiver solves or `lsqr_normal_tol` for direction solves.
A high inverse gain can impose a tighter limit. With `--check_pressure`,
the separate pressure and row checks apply. Unused entries are NaN.

For point sources with `--solver iterative --precision single`, the HDF5
attribute `precision` records the request and `solver_precision` records
the precision used for the sweep. The pressure dataset `p` remains complex64.

With `--chief_band`, the attribute `chief_cutoff_hz` marks the start of the transition.
If no interior points qualify, all weights are zero.

For plane waves, `doa_grid` retains the input directions. If rounding changed
their lengths, the solver uses unit vectors for the phase and sets the
`normalized_directions` attribute. `free_field(table)` follows the convention
of the table. If an older sweep used different lengths, start a new file
to avoid mixing phases when resuming or joining frequency bands.

For `spherical_doa_grid`, direction `i_az * n_el + i_el` selects azimuth index `i_az`
and elevation index `i_el`. Azimuth starts at +x and increases towards +y.
When a table records `n_az` and `n_el`, `load_table` and `Table.select` update
both counts if the selected directions still form a grid in this order.
For irregular selections they omit both counts from `Table.attrs`.
For a custom grid, read the source vector from `doa_grid[d]` for each `p[:, d, :]`.

With `--check_pressure`, each solve must converge and the pressure ratio
must be at most one. LSQR also requires a receiver row residual of at
most 10⁻⁵. A failed check leaves `freq_done = 0` even when
`solver_converged = 1`. Compare that frequency with a double-precision direct
solve in a separate file. Use a new file when changing the check or tolerance.

If an iterative solve fails to converge, the file keeps the last pressure
estimate and diagnostics with `freq_done = 0`. The command finishes the other
frequencies and exits with an error before SOFA export. To retry, repeat the
command with `--resume` and a higher `--maxiter`. In Python, pass `resume=True`
and increase `maxiter`. Keep the tolerance and other problem settings unchanged.
If the single precision correction check fails, use a new file with
`--precision double --check_pressure`. More iterations alone may leave
the same error.

### Using tables from earlier releases

Add `--dry_run --resume` to the original command and pass the full HDF5
path to `--out` to check the existing file.
A directory alone can select a different filename when the integration changes.
You can still read completed frequencies when a new solve requires a
different file. Choose a new output path to keep the original results.

From 0.11.0, the solver evaluates solid angles near edges and vertices
with higher precision. If the microphone weights have changed, finish a
partial table with its original version or recompute it in a new file.
Use the same `rigid_plane_z` for every band when combining tables.

For tables from 0.8.0, start a new file in these cases.

- A microphone near a triangle edge on a flat face uses a different surface
  correction. Check with `--resume --dry_run` or `resume="check"`. If the
  settings differ, choose a new `--out` or `out` path and omit the resume option.
- Single precision point sources or external receivers. Rounding the
  coordinates could change a short distance or the phase at a distant
  receiver.
- Direct CPU solves with CHIEF points and closely spaced panels.
  The earlier factorization could lose accuracy even in double precision.
  For thin walls or narrow gaps, solve again before evaluating new angles.
  Increasing the precision in `evaluate_directions` cannot repair an
  inaccurate receiver row.
- Burton-Miller solves with `near` integration or a change in the
  low-frequency coupling rule.
- A change in direction normalization, matrix or coordinate precision,
  or the integration rule.

When an earlier table contains receiver rows, the software can warn about
unusually close pairs of panel centers. The file lacks the full mesh, so
offset panels across a thin wall can escape this check.

For earlier LSQR tables, `load_table` and `evaluate_directions` can warn
about missing checks in the selected band. This includes closely spaced
rigid surfaces without active CHIEF points, even at zero CHIEF weight.
If `inspect --progress` shows `unverified`, repeat the original command
with `--dry_run --resume`. For a compatible file, `resume="check"` marks
each frequency that needs a new solve as `recheck`.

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

With the [SOFA extra](#optional-packages), add `--sofa` to the solver command
or convert [`high.h5`](#sharing-tables) with `python -m stl2bem.sofa high.h5`.
The equivalent Python call writes the same GeneralTF 2.0 data.

```python
from stl2bem.sofa import write_sofa

write_sofa("high.h5", "high.sofa")
```

In SOFA, `Data.Real` and `Data.Imag` use the order (source, receiver, frequency).
`SourcePosition` stores azimuth and elevation in degrees and distance in metres.
The distance is 1 m by convention for plane waves. For point sources it is
the distance from the phase origin.

For a large table, pass the HDF5 path to `write_sofa`. With a version of
`sofar` that supports stream verification, the exporter reads frequency
blocks for transfer functions and complete spectra in groups for impulse
responses. It replaces an existing SOFA file only after the new file is ready.
Leave space for both files during conversion.

To share the [housing impulse responses](#impulse-response), use the
same sampling rate and taper as in the Python example above.

```bash
python -m stl2bem.sofa sweep.h5 sweep.sofa --sample-rate 16000 --taper-from 1500
```

This writes a GeneralFIR 1.0 file. In Python, use
`write_sofa("sweep.h5", "sweep.sofa", sample_rate=16000, taper_from=1500)`.
The command requires `--overwrite` to replace a file. The Python function
replaces the destination only after the new file has been written.
Use an integer from 0 to 9 for the Python `compression` argument.

`Data.IR` has axes (source, receiver, sample). Add `Data.Delay` to the
zero-based sample index before dividing by `Data.SamplingRate` to recover
time in seconds. In this example each response has 640 samples and the
delay is −320 samples. A reader that ignores the delay places the arrival
at the origin 20 ms late.

### Phase convention

The time convention is $e^{+j\omega t}$. For a plane wave arriving from direction
$\mathbf{d}$, the incident pressure at $\mathbf{r}$ is $\exp(+jk\mathbf{d}\cdot\mathbf{r})$.
With the usual $e^{-j\omega t}$ kernel of a Fourier transform, let `S[f]` be
the incident pressure spectrum at the phase origin. The total pressure at
microphone `m` for direction `d` and frequency bin `f` is
`S[f] * table.p[m, d, f]`. Match frequency bins and phase references.
See [microphone coordinates](#microphone-coordinates) for the choice of origin.
