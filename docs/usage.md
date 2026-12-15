# Usage

The [README](../README.md#quick-start) shows the command line and a table computed from Python. This page adds the
pressure around the body, the analysis of a table, the preparation of CAD assemblies and the output format.

## Pressure around the body

The pressure on a plane through the body, as in the gallery of the README, for the `mesh` of the README example:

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
`solver_converged` for frequencies with `solver_iterations >= 0`. A plane wave at DC is
filled analytically and has iteration count −1. The cost estimate for rigid bodies
does not include the extra work or near-entry storage for surface impedance.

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

The localization error that the body causes for a free-field SRP-PHAT, for the table of the README example:

```python
from stl2bem.analysis import load_table, free_field, doa_error, summarize
body = load_table("table.h5", elevations=[0])
print(summarize(doa_error(body, free_field(body), band=(300, 3000), method="srp-phat", search="azimuth")))
```

## Preparing CAD

The solver needs one closed, consistently oriented surface. A single solid exported from CAD usually is one; an
assembly usually is not, because its parts overlap. `stl2bem-prep` merges the parts:

```bash
stl2bem-prep chassis.stl board.stl battery.stl --pitch 8 --units mm --out body.stl
```

It voxelizes the parts (pitch = element size), fills enclosed cavities and extracts a closed surface. Features
smaller than the pitch disappear and thin plates become one pitch thick; `--align_z` keeps a flat microphone board
flat. In Fusion, set the maximum edge length of the STL export to about λ/6 at the highest frequency; the mesh
report prints the frequency limit from the longest element edge and warns when some elements are larger than λ/6
at the highest frequency.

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

One HDF5 file per body:

| dataset | shape | meaning |
|---|---|---|
| `p` | (R, D, F) complex64 | total pressure at receiver r for source d at frequency f, relative to the incident pressure at the origin |
| `doa_grid` | (D, 3) | unit vectors towards the sources; az x el grids are stored az-major (`i_az * n_el + i_el`) |
| `source_positions` | (D, 3) | point sources only: their positions (m) |
| `freqs` | (F,) | Hz |
| `impedance` | (M, F) complex128 | for impedance input, Pa·s/m in frequency order, with density in the `rho` attribute (kg/m³) |
| `material_ids` | (N,) | for impedance input, one ID per triangle of the full mesh |
| `positions` | (R, 3) | where `p` is evaluated (m, mesh frame); `centroids` is an older name for the same array |
| `chief_points` | (N_c, 3) | only when CHIEF is used: the interior points |
| `solver_krylov`, `solver_iterations`, `solver_residual`, `solver_products`, `solver_converged`, `solver_chief_residual` | (F,) | `--solver iterative` only: method, iterations, final residual estimate, products, convergence and CHIEF probe residual per frequency |

Attributes hold the mesh report, the solver options and the convention. `--sofa` (or
`python -m stl2bem.sofa table.h5`) also writes the table as a SOFA file (AES69, GeneralTF).

**Convention.** e^{+jωt}, incident wave exp(+jk d⋅r). For a source signal s(t) from direction d, the FFT/STFT bin
(usual e^{-jωt} kernel) at microphone m is S(ω)⋅p[m, d, ω], so tables and FFT-domain signals combine directly
without conjugation. The phase reference is the center of the bounding box (`--recenter bbox`); `--recenter none`
keeps the CAD origin.
