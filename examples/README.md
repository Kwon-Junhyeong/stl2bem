# Examples

Run the examples from the repository root after installing stl2bem. Each example writes its
results in its own folder by default.

| folder | what |
|---|---|
| [pad](pad/run.py) | change in relative microphone level and phase when a pad covers half the top of a box. Run `python examples/pad/run.py` on the CPU. See [inputs and outputs](../docs/usage.md#absorptive-pad-example). |
| [gallery](gallery) | six CAD objects from Fusion (star, toy boat, mug, wine bottle, bell, elbow pipe): pressure on a slice, on the surface, and inside the cavities over frequency |
| [validation_sphere](validation_sphere) | rigid sphere against the exact series solution: field map, surface pressure at ka = 1, 3, 6, convergence with the element size, comparison with the original code |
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

## Gallery models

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
