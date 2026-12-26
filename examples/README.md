# Examples

Run the [quick start](../README.md#quick-start) and the microphone spacing example
in `examples/array`. Run scripts with paths starting in `examples/` from the repository root.

| Task | Example |
|---|---|
| Compute a first transfer function | [Four microphones on a ported housing](#microphone-array) |
| Compare microphone positions | [Two row spacings on the same housing](#microphone-spacing) |
| Estimate azimuth with a head model | [Booster T1 with virtual microphones](#booster-t1-head) |
| Compare directivity patterns | [Robot head and circular array](#directivity) |
| Model a narrow opening | [Slotted enclosure and coupled cavities](#arrays-and-cavities) |
| Assign surface impedance | [Absorptive pad](../docs/usage.md#absorptive-pad-example) with a [Python example](pad/run.py) |
| Inspect surface pressure | [Six CAD models](#gallery-models) |
| Check numerical accuracy | [Rigid sphere](#reproducing-the-validation-results) and [bempp-cl comparison](#comparison-with-bempp-cl) |
| Measure time and memory | [CPU and GPU benchmarks](#benchmarks) |

## Microphone array

The [STL mesh](array/housing.stl) and [microphone positions](array/mics.csv) are the inputs
to the [quick start](../README.md#quick-start). The microphone numbers follow the CSV row order.

To compute the four horizontal responses on the command line, run these commands in `examples/array`.

```bash
stl2bem --stl housing.stl --units mm --mics mics.csv --frequencies 2000 --azimuths 0 90 180 270 --precision double --out table.h5
stl2bem inspect table.h5 --frequency 2000 --azimuth 0
```

At 0° the plane wave arrives from +x and reaches microphone 2 before microphone 1.
The pressure magnitudes at microphones 1 and 2 are **0.904** and **1.034**,
respectively, relative to the incident pressure at the housing centre.

The housing measures 72 × 44 × 20 mm. The CAD origin is at the centre of the bottom face.
The quick start uses the centre of the bounding box as the phase reference.
The walls, base and lid are 4 mm thick. A 10 mm diameter port at `(12, 0)` opens into the
cavity. The four microphones sit flush with the lid at `z = 20` mm.

For this STL, `CBIE only` means the solver found no interior points far enough from
the surface to add [CHIEF equations](../docs/method.md#boundary-integral-equations).
The air inside the housing connects to the exterior through the port. Keep the inner
walls in the mesh. To study a resonance, [compare two meshes](../docs/usage.md#comparing-two-meshes)
of the [same STEP solid](array/housing.step) and sample more closely around the peak.

## Booster T1 head

Use the [Booster T1 head surface](https://github.com/BoosterRobotics/booster_assets/blob/12a97516f57469078707afb587a5f84c1cb110d1/robots/T1/meshes/H2.STL)
to compare two ways of estimating source azimuth. The free-field model uses only
the microphone positions. The other model includes scattering by the head.

Download [H2.STL](https://raw.githubusercontent.com/BoosterRobotics/booster_assets/12a97516f57469078707afb587a5f84c1cb110d1/robots/T1/meshes/H2.STL) from Booster Robotics.
The filename is the one used for the T1 head in the manufacturer's model.
From `examples/array`, run `python t1_head.py H2.STL`. If the download is in
a different directory, supply its full path. The script checks the file against
the linked revision.

[Six virtual microphones](array/t1_mics.csv) lie on the head surface.
Coordinates are in metres in the STL frame. The calculation uses the head alone
and horizontal plane waves at 500, 1000, 1500 and 2000 Hz. Azimuth increases
from +x towards +y.

Simulated source azimuths run from 1° to 359° in steps of 2°. SRP-PHAT searches
from 0° to 358° in the same steps. The closest estimate is therefore 1° away.
The mean absolute azimuth error is 1.62° with free-field steering and 1.00°
with head steering.

The observations and the head steering vectors use the same rigid mesh.
The comparison measures the effect of the steering model in this simulation.
Both the microphone positions and the observations are synthetic.

## Microphone spacing

From `examples/array`, run `python compare_layouts.py`.
The two rows of microphones on the lid are 22 mm apart. In the second layout the rows move
5 mm towards each long edge, increasing the spacing to 32 mm. The script solves for all eight
positions together and uses each layout's free-field steering vectors to estimate azimuth.

| Frequencies used for direction finding | Mean absolute azimuth error at 22 mm | At 32 mm |
|---|---:|---:|
| 500, 1000, 1500 and 2000 Hz | 1.25° | 0.44° |
| 2000 Hz alone | 0.56° | 0.84° |

Wider spacing reduces the error when the estimator uses all four frequencies. At 2 kHz alone,
the narrower spacing gives the smaller error. These results apply to this housing and a
single plane wave without noise. The simulation includes scattering by the housing.
SRP-PHAT searches the horizontal plane at 0.5° intervals for each of 72 source azimuths
spaced 5° apart.

## Arrays and cavities

![Two microphone arrays and cutaway views of a slotted enclosure and two connected chambers. Dots mark surface receivers.](devices/geometry.png)

Red dots mark surface receivers. The open circle marks the hidden microphone on the robot head.
Orange shows the cut surfaces of the two enclosures. Each CSV lists receivers in channel order,
in millimetres in the coordinate system of the STL.

| Model | Triangles | Receiver placement | Files |
|---|---:|---|---|
| Cylindrical speaker | 2,448 | Six on a 32 mm radius ring, starting at +x and spaced every 60° towards +y. | [STL](devices/speaker.stl) / [CSV](devices/speaker.csv) / [STEP](devices/speaker.step) |
| Robot head | 5,822 | Two at the centres of the side modules and two on the crown. The visor faces −y. | [STL](devices/head.stl) / [CSV](devices/head.csv) / [STEP](devices/head.step) |
| Slotted enclosure | 1,728 | Two on the lid across a 46 × 2 mm slit, then one on the cavity floor and one on the underside of the lid. | [STL](devices/slit.stl) / [CSV](devices/slit.csv) / [STEP](devices/slit.step) |
| Coupled cavities | 2,280 | One on the lid, then one on each chamber floor from top to bottom. The inlet and connecting bore are 12 and 8 mm in diameter. | [STL](devices/coupled.stl) / [CSV](devices/coupled.csv) / [STEP](devices/coupled.step) |

The speaker controls and the robot's expression are surface markings in the STEP files.
To run the rigid speaker example, start at the repository root.

```bash
cd examples/devices
stl2bem --stl speaker.stl --units mm --mics speaker.csv --recenter none --fs 4000 --nfft 8 --n_az 12 --n_el 7 --backend numpy --precision double --out speaker.h5
```

For another model, replace `speaker` in all three filenames with `head`, `slit` or `coupled`.
The command samples five frequencies at 500 Hz intervals. For cavity resonances, refine the mesh
around the openings and reduce the frequency spacing until the peak frequencies and levels converge.

### Directivity

Both animations show a 2 kHz plane wave. The radial line points towards the source.
Here azimuth starts at the front of the head (−y) and increases towards +x.
The +x source in the [housing example](#microphone-array) is at 90° in these plots.
Levels are in dB relative to the incident wave.

On the [robot head](devices/head.gif), microphone 1 (blue) is **7.86 dB** above
microphone 2 (orange) at 234°.

![Surface level and directional responses of the two side microphones on the robot head](devices/head.gif)

On the [speaker](devices/speaker.gif), microphones 4 (blue) and 1 (orange) sit on opposite
sides of the ring. The pressure level is higher at microphone 1 for a source at 90°
and at microphone 4 for a source at 270°.

![Surface level and directional responses of opposite microphones on the speaker](devices/speaker.gif)

The animations use [58,788 panels for the head](devices/dense/head.stl) and
[25,448 for the speaker](devices/dense/speaker.stl). Run from the repository root.

```bash
python examples/devices/directivity.py --dense --backend cupy
```

For a CPU run with the meshes in the table, use `python examples/devices/directivity.py`.
The [script](devices/directivity.py) writes complex pressure tables (HDF5) and microphone
levels (CSV) under `examples/devices/data/`. It samples the surface every 6° at 2 kHz
and the microphones every 2° at [four frequencies](devices/frequency.png) from 500 Hz to 2 kHz.

## Gallery models

Each animation shows the real part of the total pressure over one cycle of the incident plane wave.
The [surface levels and cavity resonances](../docs/validation.md#gallery) use the same meshes.

<table>
<tr>
<td width="33%"><img src="../docs/img/gallery_star.gif" alt="star, 4 kHz"></td>
<td width="33%"><img src="../docs/img/gallery_boat.gif" alt="toy boat, 3 kHz"></td>
<td width="33%"><img src="../docs/img/gallery_mug.gif" alt="mug, 2.5 kHz"></td>
</tr>
<tr>
<td align="center">star, 4 kHz</td><td align="center">toy boat, 3 kHz</td><td align="center">mug, 2.5 kHz</td>
</tr>
<tr>
<td><img src="../docs/img/gallery_bottle.gif" alt="wine bottle, 144 Hz"></td>
<td><img src="../docs/img/gallery_bell.gif" alt="bell, 2.5 kHz"></td>
<td><img src="../docs/img/gallery_pipe.gif" alt="elbow pipe, 1.4 kHz"></td>
</tr>
<tr>
<td align="center">wine bottle, 144 Hz</td><td align="center">bell, 2.5 kHz</td><td align="center">elbow pipe, 1.4 kHz</td>
</tr>
</table>

`gallery/models/*.stl` are the meshes used for all results, in mm, closed and consistently oriented. They were
exported from Fusion (surface deviation 0.3 mm, normal deviation 15 degrees, a maximum edge length per model).
`gallery/models/step/*.step` hold the same solids, in the same coordinates, for remeshing at another element size
in a CAD application.

| model | triangles | mean edge | longest edge |
|---|---|---|---|
| star | 3,800 | 2.9 mm | 4.2 mm |
| boat | 9,912 | 3.8 mm | 5.8 mm |
| mug | 8,400 | 4.1 mm | 5.7 mm |
| bottle | 7,006 | 6.0 mm | 8.5 mm |
| bell | 12,012 | 3.7 mm | 8.5 mm |
| pipe | 6,040 | 4.0 mm | 5.6 mm |

On the GPU of the [benchmark](../docs/validation.md#performance) one gallery object takes 3.5 s (star) to 96 s (bell,
with its frequency sweep).

## Reproducing the validation results

Run the following commands from the repository root. The [gallery](#gallery-models)
and [rigid sphere](../docs/validation.md#rigid-sphere-against-the-exact-solution)
scripts also accept `--backend numpy`. To select gallery models, add `--only star,mug`.

```bash
python examples/gallery/run.py --backend cupy
python examples/validation_sphere/run.py --backend cupy
python examples/validation_sphere/summarize.py
```

The gallery script writes the pressure arrays and `results.json` to `examples/gallery/data/`.
The sphere example writes the field slice, equatorial ring and mesh convergence data to
`examples/validation_sphere/data/`. The summary script writes `results.json` and
`results.md` there. The method key `original` denotes centroid quadrature with the
nearest element pressure. The `stl2bem` key denotes analytic integration with
surface receivers.

### Comparison with bempp-cl

Install `bempp-cl` in a separate environment for the reference calculations.
Compute the gallery first. For the bottle and elbow pipe, run
`python examples/crosscheck_bempp/ours.py --backend cupy` to obtain the
off-resonance field and probe sweeps. In an environment with bempp-cl, run

```bash
python examples/crosscheck_bempp/run.py
python examples/crosscheck_bempp/resonance.py
python examples/crosscheck_bempp/verify_peak.py
```

Back in the stl2bem environment, run
`python examples/crosscheck_bempp/formulations.py --backend cupy` to compare
the two formulations with the reference fields and resonance fits.
Both environments use `examples/crosscheck_bempp/data/` for the pressure arrays,
`results.json` and `results_formulations.json`.

### Benchmarks

The [performance section](../docs/validation.md#performance) lists the meshes,
receiver counts and memory measurements. The timing and frequency sweeps write JSON files
to `examples/benchmark/data/` by default. The reference results are in `examples/benchmark/`.
`profile_phases.py` prints timings and accepts `--out` for JSON output.

```bash
python examples/benchmark/run.py --backend numpy --n 10,15,20,25,30
python examples/benchmark/run.py --backend cupy --n 10,15,20,25,30,35
python examples/benchmark/profile_phases.py --backend cupy --n 20,25,30 --directions 6840,65160
python examples/benchmark/profile_phases.py --backend numpy --n 20,25 --directions 6840,65160 --solve_per direction
```

The [iterative benchmarks](../docs/validation.md#iterative-solver) use a GPU.
The sphere meshes `csN` have 12 N² triangles. For `thin_walls.py`, the three
frequency values are the start, stop and step in hertz. With `--no_direct`, the script
uses LSQR as the reference and reports the relative difference in `gmres_vs_lsqr`.

```bash
python examples/benchmark/iterative.py --mesh cs20,cs29 --freqs 1000,1715,2453,4000 --pool_limit_gb 1.1
python examples/benchmark/iterative.py --mesh star,boat --freqs 1000,4000,8000 --pool_limit_gb 1.1
python examples/benchmark/iterative.py --mesh cs70,cs130 --freqs 1715,4000 --solvers iterative --pool_limit_gb 1.1
python examples/benchmark/thin_walls.py star 500:12500:2000
python examples/benchmark/thin_walls.py mug 500:9500:500
python examples/benchmark/thin_walls.py boat 500:9500:500
python examples/benchmark/thin_walls.py bell 500:6500:500
```
