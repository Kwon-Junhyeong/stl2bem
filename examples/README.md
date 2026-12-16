# Examples

After installing stl2bem, run the [quick start](../README.md#quick-start) in `examples/array`
or run the scripts below from the repository root.

| folder | what |
|---|---|
| [array](array) | four microphones on a ported housing. The [STL](array/housing.stl), [microphone positions](array/mics.csv) and [STEP solid](array/housing.step) share the same origin and use millimetres. |
| [devices](#arrays-and-cavities) | a circular array, a robot head and two enclosures with receivers inside open cavities |
| [pad](pad/run.py) | change in relative microphone level and phase when a pad covers half the top of a box. Run `python examples/pad/run.py` on the CPU. See [inputs and outputs](../docs/usage.md#absorptive-pad-example). |
| [gallery](gallery) | [Pressure animations](#gallery-models) for six CAD models, surface levels and cavity resonances |
| [validation_sphere](validation_sphere) | field map, surface pressure at ka = 1, 3, 6 and mesh convergence against the exact rigid sphere solution |
| [crosscheck_bempp](crosscheck_bempp) | the gallery meshes solved again with bempp-cl (Burton-Miller, P1 elements): field differences, surface levels, the two resonances. Needs `pip install bempp-cl` (separate environment recommended). `formulations.py` compares both stl2bem formulations with bempp-cl |
| [benchmark](benchmark) | time and peak memory per frequency against the element count, CPU and GPU; `iterative.py`: the iterative solver against the direct one, and large meshes; `thin_walls.py`: LSQR against GMRES on thin-walled gallery bodies |

```bash
python examples/gallery/run.py --backend cupy          # or --backend numpy (slower), --only star,mug
python examples/validation_sphere/run.py --backend cupy
python examples/validation_sphere/summarize.py          # the numbers of results.json and results.md
python examples/crosscheck_bempp/ours.py --backend cupy        # stl2bem side for the resonators
python examples/crosscheck_bempp/run.py                        # bempp-cl environment (hours on a CPU)
python examples/crosscheck_bempp/resonance.py                  # bempp-cl environment
python examples/crosscheck_bempp/verify_peak.py                # bempp-cl environment
python examples/crosscheck_bempp/formulations.py --backend cupy  # CHIEF vs Burton-Miller
python examples/benchmark/run.py --backend cupy && python examples/benchmark/run.py --backend numpy
python examples/benchmark/iterative.py                  # iterative vs direct solver (GPU)
python examples/benchmark/thin_walls.py mug 500:9500:500  # LSQR vs GMRES on thin walls (GPU); other bodies in its header
```

## Microphone array

The housing measures 72 × 44 × 20 mm. The CAD origin is at the centre of the bottom face.
The quick start uses the centre of the bounding box as the phase reference.
The walls, base and lid are 4 mm thick. A 10 mm diameter port at `(12, 0)` opens into the
cavity. The four microphones sit flush with the lid at `z = 20` mm.

The 944-triangle mesh and five frequency bins keep the quick start small. The `CBIE only` message
is expected here. The walls are too thin for the solver to place [CHIEF points](../docs/method.md#boundary-integral-equations)
far enough from the surface. To study a resonance,
remesh the STEP solid and check convergence with finer triangles and smaller frequency steps.

## Arrays and cavities

![Two microphone arrays and cutaway views of a slotted enclosure and two connected chambers. Dots mark surface receivers.](devices/geometry.png)

The lower views are cutaways. Each CSV lists surface receivers in channel order, in millimetres
in the coordinate system of the STL.

| Model | Triangles | Receiver placement | Files |
|---|---:|---|---|
| Cylindrical speaker | 2,448 | Six on a 32 mm radius ring, starting at +x and spaced every 60° towards +y. | [STL](devices/speaker.stl) / [CSV](devices/speaker.csv) / [STEP](devices/speaker.step) |
| Robot head | 5,822 | Two at the centres of the side modules and two on the crown. The visor faces −y. | [STL](devices/head.stl) / [CSV](devices/head.csv) / [STEP](devices/head.step) |
| Slotted enclosure | 1,728 | Two on the lid across a 46 × 2 mm slit, then one on the cavity floor and one on the underside of the lid. | [STL](devices/slit.stl) / [CSV](devices/slit.csv) / [STEP](devices/slit.step) |
| Coupled cavities | 2,280 | One on the lid, then one on each chamber floor from top to bottom. The inlet and connecting bore are 12 and 8 mm in diameter. | [STL](devices/coupled.stl) / [CSV](devices/coupled.csv) / [STEP](devices/coupled.step) |

The speaker controls and the robot's expression are surface markings in the STEP files.
Run the rigid speaker example from the repository root.

```bash
cd examples/devices
stl2bem --stl speaker.stl --units mm --mics speaker.csv --recenter none --fs 4000 --nfft 8 --n_az 12 --n_el 7 --backend numpy --precision double --out speaker.h5
```

For another model, replace `speaker` in all three filenames with `head`, `slit` or `coupled`.
The command samples five frequencies at 500 Hz intervals. For cavity resonances, refine the mesh
around the openings and reduce the frequency spacing until the peak frequencies and levels converge.

### Directivity

The radial line points towards the source. Azimuth starts at the front of the head (−y)
and increases towards +x. The open circle marks the far-side microphone. Levels are in dB
relative to the incident wave.

![Surface level and side microphone responses of the robot head at 2 kHz](devices/head.gif)

![Surface level and responses of opposite microphones on the speaker at 2 kHz](devices/speaker.gif)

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
in any CAD tool.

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
