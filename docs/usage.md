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
| `positions` | (R, 3) | where `p` is evaluated (m, mesh frame); `centroids` is an older name for the same array |
| `chief_points` | (N_c, 3) | only when CHIEF is used: the interior points |
| `solver_krylov`, `solver_iterations`, `solver_residual`, `solver_products`, `solver_converged`, `solver_chief_residual` | (F,) | `--solver iterative` only: method, iterations, final residual estimate, products, convergence and CHIEF probe residual per frequency |

Attributes hold the mesh report, the solver options and the convention. `--sofa` (or
`python -m stl2bem.sofa table.h5`) also writes the table as a SOFA file (AES69, GeneralTF).

**Convention.** e^{+jωt}, incident wave exp(+jk d⋅r). For a source signal s(t) from direction d, the FFT/STFT bin
(usual e^{-jωt} kernel) at microphone m is S(ω)⋅p[m, d, ω], so tables and FFT-domain signals combine directly
without conjugation. The phase reference is the center of the bounding box (`--recenter bbox`); `--recenter none`
keeps the CAD origin.
