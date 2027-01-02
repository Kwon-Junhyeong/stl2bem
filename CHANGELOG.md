# Changelog

## Unreleased

## 0.14.0 - 2027-01-03

### Added

- `pressure_ratios` and `stl2bem ratio` give the complex pressure ratio
  between two microphones and its change in level and phase across
  designs. The command can export samples to CSV.
- `check_limits` and `stl2bem limits` test a one-sided limit on increases
  in microphone level or in the level of a pressure ratio. Inspect the
  evidence across two or more pairs of complete pressure tables.
- `refine_limits` and `stl2bem limits --refine` add a finer pair of rigid
  meshes. Check selected frequencies, resume from saved batches and
  see which earlier violations still hold on the sampled grid.

### Fixed

- `design_changes` and `stl2bem changes` reject text in the pressure
  dataset, including strings that look like numbers.
- `design_changes` uses a consistent pressure magnitude at the weak-signal
  floor and divides magnitudes before taking logarithms to reduce
  rounding errors at a threshold.

## 0.13.0 - 2027-01-02

### Added

- Tables from `simulate` and the model CLI record the microphone coordinates
  in `requested_positions` before surface placement. `simulate` warns about
  placement shifts of at least 0.001 mm.
- `solve_variants` accepts `cache_dir` and `cache_mb` to reuse common
  boundary matrices and LU factors across runs. With caching enabled,
  `factor_reused` records which frequencies used a saved factor.
- `check_design` and `stl2bem study` compare two rigid models at fixed
  microphones. Select frequencies for a third mesh pair and inspect
  the results in a CSV file or an interactive offline HTML report.

## 0.12.0 - 2027-01-01

### Added

- `solve_variants` shares a factorization across rigid meshes with
  unchanged triangles. It writes a pressure table for each design and
  records which frequencies required a separate solve.
- `design_changes` and `stl2bem changes` compare complex pressure at
  fixed microphones. Additional mesh pairs show how the level change
  varies with refinement. The comparison checks for repeated meshes
  using the identifiers stored by `solve_table` and `solve_variants`.
- `inspect --relative-to-free-field` reports complex pressure relative to
  the free field at each microphone for a selected frequency.

## 0.11.0 - 2026-12-31

### Added

- `rigid_plane_z` includes reflections between a rigid body and a plane
  below it. The body and microphones must be clear of the plane.
- `source_edge_ratio` refines triangles near point sources and, in field
  mode, near the microphones.
- `fuse_touching=True` joins STEP solids that share a face.
- `compare_recordings` compares synchronized spectra with a response
  table, allowing for channel order and an unknown source spectrum.
- `doa_error` can report the best alternative direction at least
  `min_separation` degrees from the estimate.
- `interpolate_frequencies` can correct a rational fit with a spline.
  `suggest_frequency_checks` accepts a second fit order for comparison.
- `cpu_band_threads` enables C++ assembly across frequencies for rigid
  bodies in free space. It requires a source build with `STL2BEM_BUILD_BAND=1`.

### Changed

- `simulate` and `solve_table` compute solid angles more accurately near
  edges and on thin triangles. Pressures can change for the same mesh.
- `simulate_vented` includes the exterior radiation load in the cavity
  and port calculation. Pressures can change near resonances for the
  same input.
- In surface mode, `simulate` and `inspect_microphones` warn when distinct
  microphone positions project to the same point. They reject microphones
  on sealed inner walls.
- `Table.impulse_response` warns when a direct or reflected arrival
  falls outside the time window.
- `write_sofa` exports spectra and impulse responses in blocks when given
  an HDF5 path and a version of `sofar` that supports stream verification.
  Pressure tables use less HDF5 padding on large direction grids.

### Fixed

- Fixed changes in the `simulate_vented` port mesh when translating a housing.
- `doa_error` accounts for directions that become indistinguishable
  at the precision of the stored table.
- `doa_error` detects mirror directions for plane waves and point sources
  in free space, including after joining frequency bands. It also checks
  delays that differ by whole cycles and point sources with proportional
  distances to the microphones.
- `simulate` rejects masked microphone positions, frequencies and angles.
  `solve_table` rejects masked mesh and boundary data.
- `azimuth_ring` requires a positive integer count and a finite elevation.
- `Table.select` rejects masked indices. `write_csv` and `write_sofa`
  reject masked pressures.
- `join_frequencies` preserves explicit point source distances.
- Memory estimates account for `--max_frequencies`. The `--resume` option
  reports a switch between receiver and direction solves.

## 0.10.0 - 2026-12-29

### Added

- `inspect_microphones` reports requested, projected and evaluated
  positions for STL and STEP models before a solve.
- `Table.spectrum` returns complex responses at all stored frequencies
  for one source direction.
- `free_field` accepts source distances for a new direction grid.
- `write_sofa` can export impulse responses in GeneralFIR format.
- `frequency_workers` sets the number of concurrent CPU factorizations
  for rigid plane waves in double precision.

### Changed

- The NumPy direct solver can reuse boundary geometry across frequencies.
  See [complete table timings](docs/validation.md#complete-microphone-tables).
- The GPU can solve for receiver rows with a small number of CHIEF
  points using LU and a row correction. It retries with QR if checks fail.
- The SOFA conversion command requires `--overwrite` to replace a file.
- `simulate` warns about ties between distinct surface projections.
  `doa_error` warns when microphone positions match in a different order.
- The array example compares two meshes and two sets of frequencies.
  The device example takes a model name and an output file. The sphere
  example compares the stored table with the exact solution over a band.

### Fixed

- Iterative solves reject fractional and Boolean iteration limits.
  `estimate_cost` handles small NumPy integer types in memory estimates.
- `evaluate_directions` checks saved double-precision microphone coordinates
  without rounding them to single precision.
- `Backend.lstsq_solve` retains fractional solutions for integer inputs.
  `interior_dirichlet_ka` searches for all requested sphere resonances.
- `stl2bem-prep` rejects an output path that points to an input mesh.
  The solver checks for input and output files that share a path or
  point to the same file. SOFA export protects the input pressure table.
  The pad example checks for existing output files before writing.
- SOFA export checks the compression level and preserves the destination
  if writing fails. Comments distinguish free-field and scattering results.
- Source lookup errors distinguish nearby angles, frequencies and distances.

### Removed

- The [0.9.0 examples](https://github.com/Kwon-Junhyeong/stl2bem/tree/v0.9.0/examples)
  retain the former benchmark scripts, model variants and reference outputs.

## 0.9.0 - 2026-12-29

### Added

- `Table.original_microphones` preserves input row numbers after channel
  selection. Use `write_csv(original_microphones=True)` to export them.
- `inspect --elevation` selects all stored azimuths at one elevation.
- `Table.interpolate_azimuths(normalize=True)` removes the free-field response
  before interpolation and restores it at the requested angles.
- `--dry_run --resume` checks a partial table without changing it.
  In Python, `resume="check"` returns the status of each frequency.
- `simulate(check_pressure=True)` compares forward and adjoint pressures
  in double precision iterative solves. For LSQR it also checks the
  receiver rows against the original equations.
- `--reuse_adjoint` starts iterative receiver solves from earlier solutions
  on a regular frequency grid. `inspect --progress` reports accepted guesses.
- `solve_table(overwrite=False)` protects existing output files.
- `rigid_sphere_point` accepts receivers at or beyond the source radius.
- `simulate_vented` computes responses on rigid housings with a single
  straight port and a cavity of constant cross section. It handles
  coincident axial resonances of the cavity and port.

### Changed

- `solve_table` can give different pressures on closely spaced opposing
  panels because it selects near integration by default.
  Specify `integration="analytic"` to retain the previous integration rule.
- `surface_receivers` shares the correction across nearby triangles on a
  flat face by default. Use `--no_resolve_seams` to restrict it to touching
  triangles.
- `solve_table` corrects the Burton-Miller normal derivative on nearby
  panels with `integration="near"` and reduces the derivative weight at
  low frequencies. Start a new file when recomputing these responses.
- `solve_table` can promote a single precision iterative sweep to double
  precision for nearby point sources. Check memory use with `--dry_run`.
- `solve_table` checks the LSQR preconditioner on rigid bodies with CHIEF
  points and across narrow gaps. High amplification can trigger another
  factorization or leave the frequency incomplete.
- `solve_table` uses tighter GMRES stopping criteria and corrects selected
  single precision solutions in double precision.
- `--resume` repeats affected solves in compatible tables that lack current
  precision or residual checks. `inspect --progress` flags unverified results.
- `--resume` reports the stored and requested precision when they differ
  for adjoint coordinates or receiver rows.
- `solve_table` uses less temporary storage for direct CPU solves and
  processes large microphone arrays in blocks with GMRES.
- `estimate_cost` includes the pressure buffer, receiver blocks and GPU
  work arrays. Specify the integration rule or use `--dry_run` with the mesh.
- In new HDF5 files, `positions` and `centroids` share one dataset.

### Fixed

- `load_table` and `Table.select` update channel, frequency and direction
  counts after selection. They reject out-of-range unsigned indices.
- `load_table` checks stored point sources against their directions.
- `write_csv` and `inspect --csv` find rounded directions when exporting
  all frequencies. Interpolation at a stored angle preserves the source
  coordinates.
- `join_frequencies` checks source coordinates, phase origin and sound speed.
  It preserves the phase of tables with rounded direction vectors.
- `surface_receivers` accounts for rounding at binary STL edges and vertices,
  including after mesh refinement. It rejects offsets that cross another wall.
- `simulate` identifies misplaced microphones by input row, coordinates
  and units. Resuming checks the CAD origin and length scale.
- `solve_table` preserves the plane wave phase on translated meshes and
  protects thin walls and narrow gaps from single precision rounding.
- `solve_table` checks the original LSQR equations for tight tolerances
  on rigid bodies with active CHIEF points or close opposing panels.
- `solve_table` rejects CHIEF points on or outside the mesh and checks
  point source separation before rounding coordinates.
- `points_inside` excludes rays that hit shared edges or vertices.
  It uses the winding number to resolve ties.
  `chief_points` samples widely separated shells individually.
- `compute_p_total_panel_major` accepts centroid data without a triangle mesh
  when CHIEF is disabled.
- `rigid_sphere` and `rigid_sphere_point` handle zero frequency, including
  the static scattered field of a point source.

## 0.8.0 - 2026-12-27

### Added

- `refine_frequencies` refines a rigid surface until microphone pressures
  agree across successive meshes at each frequency.
- `--save_adjoint` stores receiver rows for new plane-wave directions with
  `stl2bem evaluate` or `evaluate_directions`. Both can evaluate saved rows in
  double precision without another solve.
- `Table.interpolate_directions` interpolates pressures in azimuth and elevation.
- `Table.interpolate_frequencies` estimates complex pressures using cubic splines
  or a rational fit with a shared denominator.
- `Table.suggest_frequency_checks` selects frequencies for additional solves.
- `doa_error` reports signed elevation errors and the range of errors for tied directions.
- GMRES supports single precision products with double precision residual checks
  for rigid bodies (`--solver iterative --precision mixed`).
- STL errors identify the input triangles at a defective edge or surface intersection.
- `Table.impulse_response` returns the time axis and real impulse responses
  for a uniformly spaced frequency grid starting at 0 Hz.
- `join_frequencies` combines pressure tables from separate frequency bands in memory.
- `stl2bem compare --phase_step` measures differences in phase change between
  successive frequencies.
- `stl2bem compare --second_reference` and `compare_tables(second_reference=...)`
  compare all three pairs of pressure tables at the same frequencies and directions.
- `Table.interpolate_azimuths` estimates complex pressures between equally spaced
  directions at one elevation and source distance.
- `--max_frequencies` limits new solves in a sweep. Continue from the saved
  table with `--resume`.
- `stl2bem --max_edge` and `simulate(max_edge=...)` subdivide a closed STL before
  solving. `--max_triangles` limits the size of an STL or STEP mesh.
- `--integration near` corrects the leading dynamic term of the double layer
  for closely spaced surfaces. Both direct and iterative solves support it.
- `stl2bem-prep --solid` merges closed STL parts by testing voxel centres.
  For a single shell, it checks for splits and changes in the number of through holes.
- `stl2bem-prep --air_path` checks that a straight line through a passage stays in air.
- `simulate` accepts a CAD model and microphone coordinates and returns a pressure table.
  Use `Table.response` to select a source angle and frequency, or `Table.level_db` for relative levels.
- `mesh_from_step` and `--step` mesh a solid or separate bodies in one STEP file.
  `--min_circle_segments` sets a lower bound on the number of segments per circular edge.
  `stl2bem-prep --target_edge` saves the surface as STL.
- `receiver_projections` reports the nearest surface position and distance for each
  microphone and flags ties between distinct positions.
- `--frequencies`, `--azimuths` and `--elevations` select the samples to compute.
- `python -m stl2bem` runs the command line solver and table commands.
- `stl2bem inspect` lists saved frequencies and microphone responses.
  Use `--csv` or `write_csv` to export them.
- `inspect --spectrum` and `Table.azimuth_rms` give the RMS pressure over azimuth
  at each frequency for a selected elevation.
- `stl2bem compare` and `compare_tables` report pressure, level and phase differences
  by frequency, microphone and elevation. Use `--maxima` or `maxima=True` to locate
  the source of each largest difference. Select a single microphone and elevation
  with `--microphone` and `--elevation`.
- `--precision mixed` refines rigid adjoint solves with single precision LU factors
  or GPU QR factors when CHIEF equations are active. `inspect --progress` reports
  the method at each frequency and any double precision retries.
- `--chief_band` reduces the weight of interior equations at low frequencies
  on closed rigid meshes. Use `chief_band=True` in Python.
- For rigid bodies without CHIEF points, the solver and `inspect` flag sweeps
  that reach the lower bound for the first interior resonance.
- `--time_limit` pauses a sweep between frequencies. `--resume` reuses completed results.
  `inspect --progress` reports the status and duration of each frequency, including failed solves.
  For paused direct solves, `inspect` estimates the remaining time from consistent timings.

### Changed

- Iterative solve times in `estimate_cost` and `--dry_run` account for GPU
  precision, quadrature and the residual check in each GMRES cycle.
- `doa_error` reuses steering phases across source directions in SRP-PHAT.
  Invalid methods, search modes and noninteger source indices raise `ValueError`.
- `--n_el 1` and `spherical_doa_grid(n_el=1)` select the horizontal plane.
  Use `--elevations -90` for the previous direction.
- `mesh_from_arrays` orients closed components separately. Pressures can change
  for meshes with reversed shells.
- `--dry_run` shows microphone displacement in the CAD frame and flags distinct
  surface positions at the same minimum distance.
- Automatic CHIEF placement checks the distance to the nearest triangle surface.
  On thin walls, this can change the point count and the microphone responses near resonance.
- Surface pressures can change when a microphone lies at or near a quadrature
  node. Start a new file for surface calculations. Completed tables remain readable.
- The command line requires `--overwrite` to replace output files. Use `--resume`
  to continue a calculation with the same settings.
- `free_field` retains the phase origin and uses the table's sound speed unless you specify `c`.
- `--resume` leaves existing free-field and SOFA files intact.

### Fixed

- `--exterior_only` detects intersections within a shell, including overlaps
  beyond a shared edge or vertex.
- Surface receivers require analytic integration and a positive evaluation height.
- Automatic placement and `snap` reject requests for more receivers than elements.
  `--receivers field` requires microphone coordinates outside the body.
- `solve_table` and `write_free_field` reject negative or non-finite frequencies
  and store frequencies and microphone coordinates in double precision.
- `load_table` and `doa_error` include band endpoints at the precision of the
  stored frequencies. `doa_error` rejects a flat direction score.
- `solve_table` rejects field receivers and point sources on the mesh or inside sealed cavities.
- `estimate_cost` accounts for the GMRES basis and its conjugate during the restart cycle.
- `double_layer_apply` handles empty products and avoids overflow near quadrature nodes.
- `load_table` and `--resume` check stored convergence flags and residuals.
- `write_sofa` checks source distances, directions and pressure dimensions before export.
- `clean_paths` copies stored adjoint rows with the pressure table.

## 0.7.1 - 2026-12-25

### Fixed

- `load_table` reads only the selected pressure blocks and preserves the
  requested receiver order, including repeated channels.
- `load_table` and `doa_error` reject bands that contain no frequencies.
  `doa_error` also checks that the frequency arrays have the same length.
- `load_mic_positions` rejects malformed rows and non-finite coordinates.
  For text files, the error identifies the row.
- `solve_table` and `write_free_field` reject non-finite coordinates.
  Point sources cannot coincide with a receiver or the origin.
- `solve_table` stops a direct solve if a pressure is NaN or infinite.
  On resume, it recomputes frequencies with non-finite pressures.
- `solve_table` checks receiver positions and surface weights at full precision
  on resume. Single-precision surface and field tables from 0.7.0 remain
  readable but cannot be resumed.

## 0.7.0 - 2026-12-21

### Added

- `solve_table(check_pressure=True)` and `--check_pressure` compare forward
  and adjoint pressures in double precision. The file records the largest
  ratio of the pressure difference to its tolerance at each frequency.
- `NearField(mesh)` in `stl2bem.iterative` stores near-field pairs for reuse.
  `estimate_cost` accepts their matrix entry count as `nearfield_nnz`.

### Changed

- The iterative command uses the mesh's near-field matrix size for its
  resource estimate and reuses the pairs during the solve.
- The Numba adjoint kernel skips the single-layer term on rigid elements
  of a partially coated surface.

## 0.6.0 - 2026-12-16

### Added

- The [example meshes](examples) include a ported housing,
  two microphone arrays and two enclosures with open cavities.
- [`stl2bem-prep --report_passages`](docs/usage.md#checking-straight-passages)
  locates straight openings in a closed STL. With `--pitch` it also checks
  which sampled paths remain clear after voxelization.
- The mesh report flags possible enclosed shells. To omit them without
  remeshing, use [`--exterior_only`](docs/usage.md#hollow-bodies) or pass
  `exterior_only=True` to `build_mesh` or `mesh_from_arrays`.
- `Mesh.source_triangle_indices` maps retained triangles to their input facets.
- [Local mesh refinement](docs/usage.md#refining-a-closed-mesh) splits triangles
  near ports or microphones while preserving the original surface. Use
  `stl2bem-prep --max_edge` or `stl2bem.prep.refine_mesh`.
- `stl2bem-prep --max_gap` and `--max_wall` can [locate refinement regions](docs/usage.md#finding-gaps-and-thin-walls)
  on opposite sides of a narrow air gap or a thin wall.
- [Edge limits](docs/usage.md#sizing-edges-by-frequency-and-width) can follow the
  highest frequency (`--f_max`) and the width of each sampled gap or wall
  (`--edges_per_span`).
- [`stl2bem-prep`](docs/usage.md#preparing-cad) checks for lost air spaces and
  changes in through holes on single closed shells. Use `--air_point X Y Z`
  to stop before writing if a point falls on or inside the prepared body.

### Changed

- The NumPy double-layer kernel evaluates the small-distance series without
  dividing by tiny squared distances. This prevents overflow near a quadrature
  point and can change the last digits of stored pressures.
- Iterative impedance solves with Numba include triangle pairs that rounding
  could exclude at the near-field cutoff in 0.5.0. To apply both corrections
  at every frequency, write to a new file. `--resume` keeps completed frequencies.
- The mesh reports use the longest edge for the λ/6 guideline.
- The command exits with an error if any iterative solve fails to converge.
  The HDF5 file retains the last estimates for diagnosis. Use `--resume` with
  a higher `--maxiter` to retry only unfinished or unconverged frequencies.
- `load_table` and SOFA export reject incomplete or unconverged results and
  non-finite pressures. A completed band can still be read with `load_table`.

### Fixed

- After repairing triangle winding from the STL normals, the loader rechecks
  the surface before identifying enclosed shells. It rejects closed surfaces
  with inconsistent winding, non-finite vertices and meshes with no usable triangles.
- The CPU kernels let Numba decide when to inline the sine and cosine helpers
  to avoid compiler warnings.
- During mesh refinement, `--air_point` rejects points inside sealed cavities
  even when the inner and outer walls have opposite orientations.
- With `--keep_all`, `stl2bem-prep` omits the warning about discarded bodies
  when all disconnected bodies are retained.

## 0.5.0 - 2026-12-15

### Added

- `solve_table` accepts [frequency-dependent surface impedance](docs/usage.md#surface-materials)
  per material or a uniform `normalized_admittance` with field, element or corrected surface
  receivers. Direct and iterative solves support double precision on the CPU and both
  precisions on the GPU. The default remains a rigid boundary.
- The CLI accepts `--impedance` for a uniform surface or `--materials` for an NPZ table.
  The [pad example](examples/pad/run.py) compares microphone levels and phases with and without an absorptive pad.
- `surface_receivers(..., resolve_seams=True)` uses the evaluation height to split the
  correction between neighbouring triangles near a material interface on a flat face.

### Changed

- Large pressure tables use HDF5 chunks aligned with the frequency writes. The array
  shape and indexing stay the same. Existing contiguous tables can still be resumed.

### Fixed

- The CLI omits directories from STL metadata and file reports. `mesh.info["stl_path"]`
  holds the filename. Use [`stl2bem.clean_paths`](docs/usage.md#sharing-tables) to copy
  older HDF5 tables before sharing them.

## 0.4.1 - 2026-12-14

### Changed

- `solve_table` uses dedicated GPU kernels for 8, 9, 16 and 17 active columns in single-precision
  iterative solves with the default integration. The 17-column product runs in one pass.
- `estimate_cost` accepts `dyn_quad` and accounts for the GPU pass width in time and memory estimates.

## 0.4.0 - 2026-12-14

### Added

- The attribute `solver_kernels` names the implementation of the products of the iterative solver (`numpy`,
  `numba` or `cuda`), joined by `+` when a resumed table was finished with another one.
- `estimate_cost(integration=...)`: the CPU estimate of the iterative solver uses the compiled products only for
  the analytic integration, as `solve_table` does.

### Changed

- The iterative solver computes its products on the CPU with compiled, vectorized kernels when Numba is installed
  (`pip install "stl2bem[numba]"`). The tables agree with the NumPy path to the solver tolerance.

## 0.3.1 - 2026-12-13

### Fixed

- `--chief_rule parts` reports when it places no CHIEF points; version 0.3.0 went on without them silently.
- The attribute `solver_method` names GMRES when the iterative solver uses it; `solver_krylov` still gives the method
  of every frequency.

## 0.3.0 - 2026-12-07

### Added

- Matrix-free iterative solver for meshes whose matrix does not fit in memory: LSQR, or GMRES for thin-walled
  bodies (`--solver iterative`, `--krylov`; `solve_table(..., solver="iterative")`). Its tables store the method,
  iterations, residual and convergence of every frequency in the `solver_*` datasets.
- CHIEF rule that gives every thick part of the body its own points (`--chief_rule parts`).
- `estimate_cost` and the dry run cover the iterative solver.

### Changed

- Microphones on edges and vertices use the solid-angle fractions of the touching elements, and on concave edges
  and vertices they are evaluated on the open side of the surface. Tables change for these microphones;
  microphones inside an element keep their values. `surface_receivers` raises a `ValueError` for a microphone where
  no evaluation direction exists.
- The CHIEF point count grows with the highest frequency. Tables change for bodies large against the wavelength.
- The solve per microphone frees the factorization before the directions, which lowers the peak GPU memory, and
  the inside test of points uses less memory.
- `estimate_cost` is refitted (docs/validation.md).
- The package is described as computing the transfer functions of microphones on rigid bodies.
- The example results are recomputed with version 0.3.0, the bempp-cl comparison included.

### Fixed

- The sphere series solutions no longer overflow at small ka.

## 0.2.2

By default, version 0.2.2 evaluates surface microphones 1 nm above the mesh instead of 1 µm, and it computes the
surface's contribution at microphones and field points from double-precision coordinates, also in single-precision
runs. The surface correction that stl2bem applies to these microphones is derived for zero height, and the error of
evaluating just above the mesh grows roughly in proportion to the height. This error falls much more slowly with
the element size than the discretization error, so the change matters most on fine meshes. On the sphere meshes of
the validation the mean errors against the exact solution increased slightly (1,280 elements at 2 kHz: 0.74 % →
0.75 %; 5,120 elements at 500 Hz: 0.036 % → 0.037 %), because the old height happened to offset a little of the
discretization error. Near the surface the improvement is large: on the field map of the 5,120-element sphere at
2 kHz, the largest error fell from 0.94 to 0.05 of the incident amplitude. See the
[solver validation](docs/validation.md#rigid-sphere-against-the-exact-solution) and
[method](docs/method.md#discretization).

Tables computed with 0.2.1 change: on the 1,280-element sphere, the mean change of the surface-microphone table was
about 6 × 10⁻⁵ (500 Hz) and 1.8 × 10⁻⁴ (2 kHz) of the mean pressure magnitude, and the largest change of a single
entry (one microphone and one direction) 3 × 10⁻³ of the largest magnitude, at 2 kHz; with 5,120 elements at 2 kHz
the mean change was 1.3 × 10⁻⁴. To regenerate a 0.2.1 surface-microphone table with the new defaults, start a new
output file: resuming a 0.2.1 file may be refused because the setup changed, and where it is accepted the
frequencies already computed keep their 0.2.1 values.

- **Microphones 1 nm above the surface.** `surface_receivers`, `project_to_surface` and `--surface_offset` default
  to 1e-9 m instead of 1e-6 m (`--surface_offset` still takes metres; the projection message now prints the
  height in nanometres).
- **Double-precision receiver rows.** In single-precision runs `solve_table` computes the double-layer rows of
  surface microphones and field points from double-precision coordinates, when solving per microphone and per
  direction; per direction, these rows are processed in smaller batches when the memory budget requires it. A
  nanometre is below the rounding of single-precision coordinates, and the same rounding put field points very close
  to an element on its wrong side, which caused the old 0.94 maximum of the field map; its median (8.6 × 10⁻⁴ of the
  incident amplitude) is unchanged.
- **Tests.** On the test sphere, for both ways of solving, the 1 nm double-precision table differs from a 0.01 nm
  reference by less than 10⁻⁵ of the largest reference magnitude and the 1 nm single-precision table by less than
  3 × 10⁻⁵; the new defaults are checked.
- **Unchanged:** element values (`--receivers snap`); the gallery resonances, whose pressure at the cavity probe
  changed by less than 10⁻⁷ at the checked peak frequencies of the bottle, pipe and mug; the bempp-cl comparison of
  surface levels, which uses element values (its field maps were not recomputed).
- **Updated documents:** the sphere validation numbers in docs/validation.md, examples/validation_sphere/results.json
  and results.md, and the surface-pressure and convergence figure docs/img/fig_sphere_accuracy.png; the field-map
  illustration docs/img/fig_sphere_field.png is from the earlier run. The README and the method guide describe
  memory use and timings without hardware model names.
- **Also in this version, from the main branch since 0.2.1:**
  - CPU least squares keeps the imaginary parts when a real matrix meets complex right-hand sides or complex
    adjoint rows, and a complex matrix gives a complex solution for real right-hand sides. `double_layer` checks,
    on both backends, that the targets are (T, 3) points and that a given output array belongs to the selected
    backend before assembly.
  - The figure-building files are removed (docs/figures with its TeX sources, data and build script, the examples'
    export scripts and examples/gallery/water_slice.py), as are three unused images (fig_gallery.png,
    social_preview.png, sphere_wave.gif); examples/validation_sphere/summarize.py produces the numerical summaries
    of that example. `stl2bem.viz` keeps the pressure on points and elements; the plotting helpers
    `animate_field` and `section_segments` and the `plot` extra are removed, and matplotlib and Pillow are no
    longer in the `dev` extra.
  - The gallery resonance figure uses the run reported in examples/gallery/results.json; Zenodo deposit metadata
    (.zenodo.json) was added and the introduction of the 0.2.1 entry below revised.

## 0.2.1

Version 0.2.1 can solve once per microphone at each frequency and reuse those solves across source directions. In
double-precision CPU tests in v0.2.1, the saved results from the per-microphone and per-direction solves differed by
less than 10⁻⁹ of the largest reference magnitude. In a 1 kHz benchmark on a box with 8 microphones, the default
solver reduced time per frequency by factors of about 7–17 on the GPU and 5–19 on the CPU compared with v0.1.1. Both
backends were profiled with 4,800 and 7,500 triangles, and the GPU was also profiled with 10,800. Each mesh was tested
with 6,840 and 65,160 plane-wave directions.
See the [solver validation](docs/validation.md#performance) and
[timing profiles](https://github.com/Kwon-Junhyeong/stl2bem/blob/v0.9.0/examples/benchmark/profile.json).

- **One solve per microphone.** The microphone values are linear in the surface solution, so the transposed system
  is solved once per microphone, W = t A⁺, and every direction costs one product W b instead of a solve. Chosen
  when there are fewer microphones than directions (`solve_table(..., adjoint="auto")`, `--solve_per auto`); field
  maps with many points are still solved per direction. The output file records `adjoint`. See
  [docs/method.md](docs/method.md#solves-per-receiver).
- **Assembly in one CUDA kernel.** On the GPU the double-layer rows (matrix, CHIEF points, receivers) are computed by
  one kernel, a thread per pair of target and element, and written straight into the system matrix, instead of
  array expressions on (tile × N × 3) temporaries: 3.2 s → 0.006 s for 10,800 elements. `double_layer(...,
  fused=False)` keeps the array expressions.
- **QR in place, Q never formed.** The system matrix is assembled column-major and factorized in place (cuSOLVER
  geqrf); Q is applied in blocks of 256 reflectors (unmqr). Factorization 1.45 s → 0.75 s for 10,800 elements, GPU
  memory with CHIEF points about 0.7 GB + 8 bytes × N² plus the block of directions, instead of 2.5 GB + 20 bytes ×
  N²: 24,300 elements took 6.0 GB and 8 s per frequency with 6,840 directions on an 8 GB GPU, where about 15,000 fit
  before.
- **CPU.** The Gram matrix of the normal equations is a Hermitian rank-k update (herk, half the arithmetic of the
  general product), the incident fields use up to 16 threads, and Aᴴb no longer copies A for every block of directions.
  RAM about 0.5 GB + 40 bytes × N² instead of 1.5 GB + 55 bytes × N².
- The dry-run estimate is refitted. `examples/benchmark/profile_phases.py` splits the time of a frequency into
  assembly, factorization, incident fields and solves; `tests/test_gpu.py` checks the GPU paths against the array
  expressions and the CPU (skipped without a GPU).
- **Resume checks the whole problem.** `solve_table` stores a SHA-256 fingerprint of the mesh, CHIEF points,
  receivers, frequencies, directions or sources, speed of sound and solver settings, each array in the precision
  the solver uses, and refuses to resume a table whose fingerprint differs or is missing (tables written before),
  so two problems are never mixed in one file. `extra_metadata` cannot replace the solver's attributes.
- **`--n_chief 0`** (`chief_points(n <= 0)`) places no CHIEF point; it placed one.
- **Dry-run estimate.** `estimate_cost` picks the solve as `solve_table` does (receiver-row budget), counts the
  CHIEF rows, the Burton-Miller matrix, the LU copy, the receiver rows, the QR workspace and the right-hand sides,
  and only the frequencies that are solved; the dry run prints the chosen solve and compares free GPU memory in
  GB (10⁹ bytes), the unit of the estimate.
- The warning for point sources near the surface no longer builds a sources × elements × 3 array at once, and the
  estimate counts the incident fields of point sources.
- **`doa_chunk` must be positive.** A value of 0 or less wrote a table of uninitialized values marked done.
- **Odd `--nfft`.** The frequencies are the bins k fs / nfft of a real FFT; for an odd nfft they ended at fs/2.

## 0.1.1

- **Mesh check by the largest element.** The mesh report and the dry run derive the frequency limit from the longest
  edge of the largest element instead of the mean edge length. The report also warns with the number and share of
  elements larger than λ/6 at the highest frequency, and prints the limit for 95 % of the elements. The mean hid a
  few large triangles, which CAD exports often have: on the gallery meshes it gave limits 1.4-2.3 times higher than
  their largest elements allow (bell: 15.5 kHz by the mean edge, 6.8 kHz by the largest element). All gallery
  results lie well within the new limits.
- `valid_up_to_hz(mesh, stat=...)`: `"max"` (default), `"p95"`, or `"mean"` for the check of 0.1.0. The mesh info has
  `edge_p95_m` (95th percentile of the longest edge of each element); `stl2bem.stl_io.element_sizes(mesh)` returns
  the element sizes.

## 0.1.0 (first public release)

stl2bem grew from an unreleased GPU solver ("original code" below): STL -> HDF5 tables of the total pressure at
microphones, CBIE + CHIEF on the GPU (CuPy), one-point kernel integration, microphones snapped to the nearest
element centroid.

### Solver
- **Exact integration of the singular part.** The static part 1/(4 pi r) of the double-layer kernel is integrated
  exactly over every triangle (signed solid angle, Van Oosterom & Strackee 1983); the smooth remainder G - G0 uses
  a 1-, 3- or 7-point rule. The original code took the whole kernel at the element centroid, which breaks down when
  elements are close (neighbors at sharp edges, the two faces of thin walls). `--integration centroid` keeps the
  original rule.
- **Receivers at their exact positions, second-order accurate.** Microphones are projected onto the surface and
  evaluated with the corrected representation 2 (p_inc - M p)(x) - p_j, instead of taking the value of the nearest
  element centroid (2-4 mm away on typical meshes, first-order accurate). On a rigid sphere the error is 6-50 times
  smaller on the same mesh, and 320 elements are more accurate than the original code with 5,120
  (examples/validation_sphere).
  `--receivers snap` keeps the original behavior; `--receivers field` evaluates exterior points.
- **Microphones on edges and vertices.** The surface correction uses the solid-angle-weighted mean of all
  elements meeting at the point (a microphone placed on a CAD vertex otherwise kept a first-order error).
- **Minimum distance of the CHIEF points** from the element centroids (0.75 mean edges by default). Points close to the surface gave
  inaccurate CHIEF rows that distorted resonances of thin-walled bodies; such bodies are solved with the CBIE alone
  (their irregular frequencies lie far above the resolved band).
- **Point sources (near field).** `solve_table(..., sources=)`, `--source_distance`; tables relative to the free
  field at the origin; they converge to the plane-wave tables as the source distance grows. The dry run prints the Fraunhofer distance
  2D²/λ of the body.
- **Burton-Miller (experimental option).** `--formulation burton-miller`: hypersingular operator with the static
  part exact (gradient of the solid angle) and the 1/r part of the self term analytic. Compared with the default
  on the gallery against bempp-cl (examples/crosscheck_bempp/formulations.py); the default stays CBIE + CHIEF.
- **CHIEF points are chosen automatically** by `solve_table` when none are given, as on the command line.
- **CPU backend.** NumPy/SciPy when no GPU can be used; the matrix is assembled in parallel tiles and the CHIEF
  least-squares system is solved through the normal equations in double precision (Cholesky). `backend="auto"`
  checks that the GPU can run and otherwise falls back to the CPU and reports why.

### Command line
- `--units` is required (STL files do not store units); open or non-manifold surfaces stop the run unless
  `--allow_open_mesh` is given; `--resume` refuses a table computed with other settings; `--n_receivers`
  replaces `--n_panels` (kept as an alias); the dry run estimates the run time; `--sofa` checks for sofar
  before solving.

### Tools
- SOFA export (AES69, GeneralTF 2.0): `--sofa`, `python -m stl2bem.sofa`, `stl2bem.sofa.write_sofa`.
- `stl2bem.prep`: several overlapping CAD parts -> one closed surface (voxel union + marching cubes).
- `stl2bem.analysis`: table loading, free-field tables, localization error of SRP-PHAT / MUSIC caused by the body.
- `stl2bem.analytic`: rigid-sphere series solutions for plane waves and point sources, irregular frequencies of a
  sphere.
- `stl2bem.shapes`: closed test shapes (sphere, box, cylinder, plate).

### Validation, examples, documentation
- Examples: a gallery of six CAD objects (field, surface, cavity resonances), the rigid-sphere validation, a
  cross-check against bempp-cl on the gallery meshes, and a benchmark of time and memory. Figures drawn with
  pgfplots (docs/figures).
- Tests (CPU) and continuous integration; `CITATION.cff`.
- Phase convention clarified: with the package's e^{+jwt} convention, positive-frequency STFT bins (e^{-jwt}
  kernel) of a delayed signal have the same phase as the table; no conjugation is needed (the original README said
  conj() was required).

### Reproducing the original code
`--integration centroid --receivers snap` reproduces the original tables.
