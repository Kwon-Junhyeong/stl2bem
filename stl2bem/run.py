"""Compute microphone transfer functions from STL or STEP geometry."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import sys
import time
from pathlib import Path
from zipfile import BadZipFile

import h5py
import numpy as np

from .kernels import count_correction_pairs
from ._metadata import file_error, file_label
from .backend import Backend, BackendUnavailable
from ._cost import krylov_limit
from ._field import check_field_points, warn_resolution
from ._inputs import (axis_value, bm_lengths, check_source_distance, frequencies, material_table,
                      operator_frame, panel_integration, point_solve_precision,
                      surface_vertices, workspace_mb)
from ._plane import plane_gap, plane_height, plane_options
from ._table_io import (frequency_status, krylov_failure, new_output, precision_failure,
                        pressure_bytes)
from .bem_core import (_SolveBudget, _format_size, FrequencyLimitReached, TimeLimitReached,
                       direction_grid, estimate_cost, solve_table, write_free_field)
from .chief import _chief_cutoff, _interior_bound, _interior_notice, chief_points
from .panels import auto_panel_targets, receiver_projections
from .simulation import (mesh_metadata, microphone_errors, microphone_positions, model_mesh,
                         receiver_setup)
from .stl_io import valid_up_to_hz


def _positive_int(text):
    """Argument type: an integer of at least 1."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, not {text}")
    return value


def body_size(verts) -> float:
    """Largest dimension of a body: the greatest distance between two of its vertices.

    Parameters
    ----------
    verts : array_like, shape (V, 3)
        Vertices [m].

    Returns
    -------
    size : float
        Distance [m], from at most 4000 vertices of the convex hull.
    """
    from scipy.spatial import ConvexHull
    from scipy.spatial.distance import pdist
    v = np.asarray(verts, np.float64)
    try:
        v = v[ConvexHull(v).vertices]
    except Exception:  # flat or degenerate input: all vertices
        pass
    if len(v) > 4000:
        v = v[np.random.default_rng(0).choice(len(v), 4000, replace=False)]
    return float(pdist(v).max())


class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    def _get_help_string(self, action):
        if action.default is None or action.default is False:
            return action.help
        return super()._get_help_string(action)


def build_parser():
    """Argument parser of ``stl2bem``."""
    p = argparse.ArgumentParser(
        "stl2bem", formatter_class=_HelpFormatter,
        description="Compute microphone transfer functions from STL or STEP geometry.",
        epilog="Read a saved table with stl2bem inspect table.h5. "
               "Compare responses with stl2bem compare table.h5 reference.h5. "
               "Measure signed differences with stl2bem changes before.h5 after.h5. "
               "Compare two microphones with stl2bem ratio table.h5 --mic 2 --reference 1. "
               "Check an increase limit with stl2bem limits --help. "
               "Use stl2bem study --help to compare two models on three mesh pairs. "
               "Use stl2bem evaluate --help to add directions from saved adjoint rows.")
    g = p.add_argument_group("body")
    source = g.add_mutually_exclusive_group(required=True)
    source.add_argument("--stl", help="closed STL surface")
    source.add_argument("--step",
                        help="STEP file containing closed solids, requires stl2bem[step]")
    g.add_argument("--max_edge", type=float,
                   help="subdivide a closed STL to this maximum edge length in STL units")
    g.add_argument("--target_edge", type=float, help="target edge length for STEP meshing")
    g.add_argument("--max_triangles", type=int,
                   help="limit the number of triangles in the STL or STEP mesh")
    g.add_argument("--fuse_touching", action="store_true",
                   help="join STEP solids that share a face before meshing")
    g.add_argument("--min_circle_segments", type=int,
                   help="minimum segments per full circular edge in a STEP file")
    g.add_argument("--units", required=True, choices=["m", "cm", "mm"],
                   help="units of STL coordinates or STEP target edge, and of the microphones")
    g.add_argument("--scale", type=float, default=None, help="factor to meters; overrides --units")
    g.add_argument("--recenter", default="bbox", choices=["bbox", "centroid", "none"],
                   help="origin of the output and phase reference: bounding-box center (bbox), "
                        "surface centroid (centroid) or CAD origin (none); --mics stay in the "
                        "original CAD frame")
    topology = g.add_mutually_exclusive_group()
    topology.add_argument("--allow_open_mesh", action="store_true",
                          help="solve even if the surface has open or non-manifold edges "
                               "(results may be wrong)")
    topology.add_argument("--exterior_only", action="store_true",
                          help="omit enclosed shells for exterior scattering on disjoint "
                               "closed surfaces")
    g.add_argument("--name", default=None,
                   help="body name in the output file (default: model name without extension)")

    g = p.add_argument_group("surface materials (default: rigid)")
    choice = g.add_mutually_exclusive_group()
    choice.add_argument("--impedance", type=complex,
                        help="uniform surface impedance [Pa s/m], e.g. 600-150j")
    choice.add_argument("--materials", help="NPZ with freqs and impedance, plus material_ids "
                        "and centroids for mixed surfaces (see docs/usage.md)")
    g.add_argument("--rho", type=float, help="air density [kg/m^3], required with impedance")

    g = p.add_argument_group("receivers")
    g.add_argument("--mics", default=None,
                   help="receiver positions, one x, y, z row each (csv, txt or json)")
    g.add_argument("--mic_units", default=None, choices=["m", "cm", "mm"],
                   help="units of --mics (default: --units)")
    g.add_argument("--n_receivers", "--n_panels", dest="n_receivers", type=int, default=24,
                   help="receivers spread over the surface when --mics is not given")
    g.add_argument("--receivers", default="surface", choices=["surface", "field", "snap"],
                   help="surface: closest surface point, field: given points in the air, "
                        "snap: nearest unused element centroid in input order")
    g.add_argument("--max_receiver_dist", "--max_panel_dist", dest="max_receiver_dist", type=float,
                   default=0.05,
                   help="maximum distance to the surface or, for snap, to the assigned "
                        "triangle center [m]. Unused for field receivers")
    g.add_argument("--surface_offset", type=float, default=1e-9,
                   help="evaluation height above the surface [m]")
    seams = g.add_mutually_exclusive_group()
    seams.add_argument("--resolve_seams", action="store_true", default=None,
                       help="share the surface correction across flat seams (default)")
    seams.add_argument("--no_resolve_seams", action="store_false", dest="resolve_seams",
                       default=None, help="use only triangles touching the microphone")

    g = p.add_argument_group("sources and frequencies")
    az = g.add_mutually_exclusive_group()
    az.add_argument("--azimuths", type=float, nargs="+", metavar="DEG",
                    help="azimuths from +x towards +y, e.g. 0 90 180 270")
    az.add_argument("--n_az", type=_positive_int, help="equally spaced azimuths (default 360)")
    el = g.add_mutually_exclusive_group()
    el.add_argument("--elevations", type=float, nargs="+", metavar="DEG",
                    help="elevations above the xy plane, e.g. -30 0 30")
    el.add_argument("--n_el", type=_positive_int,
                    help="elevations from -90 to 90 deg, or 1 for the horizontal plane "
                         "(default 181, 0 to 90 deg in 91 steps with --rigid_plane_z, "
                         "or 1 with --azimuths)")
    g.add_argument("--frequencies", "--freqs", type=float, nargs="+", metavar="HZ",
                   help="solve only these frequencies in Hz, e.g. 500 1000 2000")
    g.add_argument("--source_distance", type=float, default=None,
                   help="point sources at this distance [m] on the direction grid (near field); "
                        "without it: plane waves (far field)")
    g.add_argument("--source_edge_ratio", type=float, metavar="R",
                   help="limit each triangle edge to R times the distance from the triangle "
                        "to the nearest point source or field microphone "
                        "(requires --source_distance)")
    g.add_argument("--rigid_plane_z", type=float, metavar="M",
                   help="height in metres of a rigid reflecting plane after recentering "
                        "(rigid body, plane waves from above, double precision)")
    g.add_argument("--fs", type=float,
                   help="sampling rate for an FFT grid [Hz] (default 16000)")
    g.add_argument("--nfft", type=_positive_int,
                   help="length of the real FFT (default 512)")
    g.add_argument("--c_sound", type=float, default=343.0, help="speed of sound [m/s]")

    g = p.add_argument_group("solver")
    g.add_argument("--formulation", default="chief", choices=["chief", "burton-miller"],
                   help="chief: CBIE + CHIEF interior points; burton-miller: CBIE + "
                        "normal-derivative equation (experimental, see docs/method.md)")
    g.add_argument("--n_chief", type=int, default=20,
                   help="requested interior point count (0 disables CHIEF). The solver "
                        "can increase the count at high frequencies or use fewer points "
                        "if too few candidates are far enough from the surface")
    g.add_argument("--chief_band", action="store_true",
                   help="omit interior constraints at low frequencies and increase their "
                        "weight gradually on a closed rigid mesh")
    g.add_argument("--chief_seed", type=int, default=0,
                   help="random seed of the CHIEF point search")
    g.add_argument("--chief_oversample", type=int, default=60,
                   help="candidate points per CHIEF point")
    g.add_argument("--chief_rule", default="depth", choices=["depth", "parts"],
                   help="depth: count from the depth of the body; parts: count per thick "
                        "part, from its volume (bodies with several thick parts, see "
                        "docs/method.md)")
    g.add_argument("--no_chief", action="store_true",
                   help="CBIE only (wrong near the irregular frequencies)")
    g.add_argument("--integration", default="auto",
                   choices=["auto", "analytic", "near", "centroid"],
                   help="auto selects near for close opposing panels, a narrow gap above "
                        "a rigid plane or nearby tilted edges with Burton-Miller. "
                        "Otherwise it selects analytic. "
                        "Analytic integrates the static term exactly, near also "
                        "corrects the dynamic term on close triangles, centroid samples "
                        "the whole kernel once per triangle")
    g.add_argument("--dyn_quad", type=int, default=1, choices=[1, 3, 7],
                   help="points per triangle for the dynamic term")
    g.add_argument("--backend", default="auto", choices=["auto", "cupy", "numpy"],
                   help="auto: CPU for impedance, parallel frequencies or --cpu_band_threads, "
                        "otherwise GPU if available")
    g.add_argument("--precision", default=None, choices=["single", "double", "mixed"],
                   help="mixed uses single precision LU or GPU QR factors for direct "
                        "refinement or single precision GMRES products with double precision "
                        "residuals for rigid bodies "
                        "(default: double for impedance, --rigid_plane_z, --check_pressure, "
                        "--reuse_adjoint, --frequency_workers above 1 or --cpu_band_threads, "
                        "single otherwise)")
    g.add_argument("--dtype", default=None, choices=["c64", "c128"],
                   help="c64 selects single precision and c128 selects double")
    g.add_argument("--doa_chunk", type=_positive_int, default=4096,
                   help="directions solved at once (memory)")
    g.add_argument("--budget_mb", type=float, default=256.0,
                   help="workspace for assembly and iterative solves [MiB]")
    g.add_argument("--save_adjoint", action="store_true",
                   help="save receiver rows for additional plane-wave directions")
    g.add_argument("--frequency_workers", type=_positive_int, default=1, metavar="N",
                   help="concurrent CPU factorizations for plane waves incident on a rigid "
                        "body (direct, double precision)")
    g.add_argument("--cpu_band_threads", type=_positive_int, metavar="N",
                   help="1 to 64 threads for the optional C++ band extension "
                        "(direct CPU, double precision, plane waves incident on a rigid body "
                        "in free space, one frequency worker, --dyn_quad 1 or 3, no time limit)")
    g.add_argument("--reuse_adjoint", action="store_true",
                   help="start from previous receiver solutions at equally spaced "
                        "frequencies (iterative solver, double or mixed precision)")
    g.add_argument("--solve_per", default="auto", choices=["auto", "receiver", "direction"],
                   help="auto selects receiver solves for --save_adjoint, --reuse_adjoint "
                        "or when receivers are fewer than directions and the receiver "
                        "rows fit the memory budget")
    g.add_argument("--solver", default="direct", choices=["direct", "iterative"],
                   help="direct: assemble and factorize the matrix (memory ~ N^2); iterative: "
                        "matrix-free LSQR or GMRES (--krylov) with a near-field preconditioner "
                        "(memory ~ N, see docs/method.md)")
    g.add_argument("--check_pressure", action="store_true",
                   help="compare forward and adjoint pressures at every frequency "
                        "(iterative solver, double precision)")
    g.add_argument("--tol", type=float, default=1e-5,
                   help="relative residual estimate for --solver iterative")
    g.add_argument("--maxiter", type=_positive_int, default=1000,
                   help="iterations per solve of --solver iterative")
    g.add_argument("--krylov", default="auto", choices=["auto", "lsqr", "gmres"],
                   help="method of --solver iterative: LSQR (least squares with the CHIEF rows), "
                        "GMRES (square CBIE, CHIEF rows as a check); auto: GMRES for thin-walled "
                        "bodies or without CHIEF points")
    g.add_argument("--tile", type=int, default=None, help=argparse.SUPPRESS)

    g = p.add_argument_group("output")
    g.add_argument("--out", default="out", help="output folder, or a .h5 file path")
    g.add_argument("--free_field", action="store_true",
                   help="also write the direct wave without the body or reflecting plane")
    g.add_argument("--sofa", action="store_true",
                   help="also write the table(s) as SOFA (GeneralTF; needs sofar)")
    existing = g.add_mutually_exclusive_group()
    existing.add_argument("--resume", action="store_true",
                          help="retry incomplete frequencies with the same settings or a higher "
                               "--maxiter. With --dry_run, check the file without changing it")
    existing.add_argument("--overwrite", action="store_true",
                          help="replace existing output files")
    g.add_argument("--max_frequencies", type=_positive_int, metavar="N",
                   help="attempt N new frequency solves at most, then pause for --resume")
    g.add_argument("--time_limit", type=float, metavar="SECONDS",
                   help="stop before the next frequency once the time limit is reached, "
                        "including preparation (continue with --resume)")
    g.add_argument("--dry_run", action="store_true",
                   help="check the mesh, receivers and resources, then stop")
    return p


def _load_materials(path, freqs, mesh):
    """Check the frequency grid and triangle order before assigning material rows."""
    with open(path, "rb") as stream:
        data = np.load(stream, allow_pickle=False)
        if not isinstance(data, np.lib.npyio.NpzFile):
            raise ValueError("--materials expects an NPZ file")
        with data:
            keys = set(data.files)
            required = {"freqs", "impedance"}
            if keys != required and keys != required | {"material_ids", "centroids"}:
                raise ValueError("expected freqs and impedance, plus both material_ids and "
                                 "centroids for a mixed surface")
            hz = data["freqs"]
            if (hz.dtype.kind not in "iuf" or hz.shape != freqs.shape
                    or not np.allclose(hz, freqs, rtol=1e-10, atol=1e-10)):
                raise ValueError("material frequencies must match the list or FFT bins in Hz")
            if "material_ids" not in keys:
                return data["impedance"], None
            centers = data["centroids"]
            if (centers.dtype.kind not in "iuf" or centers.shape != mesh.centroids.shape
                    or not np.allclose(centers, mesh.centroids, rtol=0, atol=1e-12)):
                raise ValueError("centroids do not match the final mesh in triangle order")
            return data["impedance"], data["material_ids"]


def _evaluate(argv):
    from .report import _write_directions

    p = argparse.ArgumentParser(
        "stl2bem evaluate",
        description="Compute new plane-wave directions from a table saved with --save_adjoint.")
    p.add_argument("table", type=Path, help="HDF5 file with adjoint rows")
    p.add_argument("--azimuths", nargs="+", type=float, required=True, help="azimuths in degrees")
    p.add_argument("--elevations", nargs="+", type=float, default=[0.],
                   help="elevations in degrees (default 0)")
    p.add_argument("--band", type=float, nargs=2, metavar=("LOW", "HIGH"),
                   help="inclusive frequency range in Hz")
    p.add_argument("--backend", choices=("numpy", "cupy", "auto"), default="numpy",
                   help="array library (default numpy)")
    p.add_argument("--precision", choices=("stored", "double"), default="stored",
                   help="use the saved row precision (default) or double precision for evaluation")
    p.add_argument("--doa_chunk", type=_positive_int, default=128,
                   help="directions per batch (default 128)")
    p.add_argument("--csv", required=True, type=Path, help="new CSV file for microphone responses")
    args = p.parse_args(argv)
    if args.csv.exists():
        raise ValueError(f"{file_label(args.csv)} already exists")
    count = _write_directions(args)
    print(f"Wrote {count} responses to {file_label(args.csv)}")
    return 0


def main(argv=None):
    """Compute, inspect or compare microphone pressure tables.

    Parameters
    ----------
    argv : list of str, optional
        Arguments excluding the program name. Defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        Zero on success.
    """
    args = sys.argv[1:] if argv is None else argv
    try:
        if args and args[0] == "inspect":
            from .report import main as inspect_table
            return inspect_table(args[1:])
        if args and args[0] == "evaluate":
            return _evaluate(args[1:])
        if args and args[0] == "study":
            from .study import main as study
            return study(args[1:])
        if args and args[0] == "changes":
            from .changes import main as changes
            return changes(args[1:])
        if args and args[0] == "ratio":
            from .ratios import main as ratio
            return ratio(args[1:])
        if args and args[0] == "limits":
            from .limits import main as limits
            return limits(args[1:])
        if args and args[0] == "compare":
            from .comparison import main as compare
            return compare(args[1:])
        return _run(build_parser().parse_args(args))
    except FrequencyLimitReached as exc:
        raise SystemExit(f"{exc} Continue with --resume and omit --max_frequencies "
                         "to finish the sweep.") from None
    except TimeLimitReached as exc:
        raise SystemExit(f"{exc} Repeat with --resume to continue.") from None
    except OSError as exc:
        raise SystemExit(file_error(exc)) from None
    except (ValueError, BackendUnavailable) as exc:
        raise SystemExit(str(exc)) from None


def _placement_changes(mesh, targets, positions, mode):
    """Report surface projections and snapped positions in microphone order."""
    if mode == "field":
        return
    for i, row in enumerate(receiver_projections(targets, mesh)):
        if mode == "surface":
            if row.location == "surface":
                continue
            delta = row.delta
        else:
            delta = positions[i] - targets[i]
            if not delta.any():
                continue
        dx, dy, dz = 1000 * delta
        print(f"  Mic {i + 1}: input {row.location}, "
              f"shift (x, y, z) = ({dx:.6g}, {dy:.6g}, {dz:.6g}) mm")
        if mode == "surface" and row.ambiguous:
            print("    Several surface positions are equally close. "
                  "Specify the intended position on the mesh.")


def _microphone_report(mesh, positions, distance, dry_run, targets, mode):
    """Show the evaluated coordinates in the input frame and distance from each target."""
    scale = mesh.info["scale_to_m"]
    unit = mesh.info["units"]
    cad = (positions + mesh.info["origin_shift"]) / scale
    shift_mm = 1000 * distance
    if dry_run:
        print(f"  Evaluation points in the CAD frame ({unit})")
        print("  Mic             x             y             z     Shift (mm)")
        for i, ((x, y, z), dist) in enumerate(zip(cad, shift_mm), 1):
            print(f"{i:5d} {x:13.7g} {y:13.7g} {z:13.7g} {dist:13.6f}")
        _placement_changes(mesh, targets, positions, mode)
    elif len(positions):
        i = int(np.argmax(shift_mm))
        if shift_mm[i] >= 0.001:
            print(f"  placement: microphone {i + 1} moved {shift_mm[i]:.4g} mm. "
                  "Use --dry_run for all positions.")
    # Surface projection already checks distinct inputs that become coincident.
    coords = targets if mode == "surface" else positions
    _, groups, counts = np.unique(coords, axis=0, return_inverse=True, return_counts=True)
    if (counts > 1).any():
        ids = np.flatnonzero(groups == counts.argmax()) + 1
        channels = ", ".join(str(i) for i in ids[:8])
        print(f"  [WARN] Microphones {channels} have identical stored coordinates. "
              "Check the microphone units and placement.")


def _sampling(args):
    """Use the requested samples, falling back to the full sphere and real FFT bins."""
    if args.frequencies is None:
        if args.fs is None:
            args.fs = 16000.
        if args.nfft is None:
            args.nfft = 512
        if not np.isfinite(args.fs) or args.fs <= 0:
            raise ValueError("--fs must be positive and finite")
        freqs = np.fft.rfftfreq(args.nfft, 1.0 / args.fs)
    else:
        if args.fs is not None or args.nfft is not None:
            raise ValueError("choose either --frequencies or an FFT grid with --fs and --nfft")
        freqs = frequencies(args.frequencies)
        if np.any(np.diff(freqs) <= 0):
            raise ValueError("--frequencies must be in increasing order without duplicates")
    az = args.azimuths
    if az is None:
        az = np.linspace(0, 360, args.n_az or 360, endpoint=False)
    el = args.elevations
    if el is None:
        first = 0 if args.rigid_plane_z is not None else -90
        n_el = args.n_el or (1 if args.azimuths is not None else 91 - first)
        el = np.linspace(first, 90, n_el) if n_el > 1 else [0.]
    args.n_az, args.n_el = len(az), len(el)
    return freqs, direction_grid(az, el)


def _check_output_paths(outputs, *inputs):
    """Check all exports before replacing the first file."""
    seen = [Path(src) for src in inputs if src is not None]
    for path in outputs:
        target = path.resolve()
        for other in seen:
            linked = path.exists() and other.exists() and path.samefile(other)
            if linked or target == other.resolve():
                raise SystemExit(f"{file_label(path)}: input and output files must be distinct")
        seen.append(path)


@contextmanager
def _sweep_errors(path, freqs):
    """Distinguish a precision failure from a pause between solves."""
    try:
        yield
    except (FrequencyLimitReached, TimeLimitReached) as exc:
        if exc.failed:
            with h5py.File(path, "r") as table:
                failed = np.flatnonzero(table["freq_done"][:] != 1)
                for i in failed[:exc.failed]:
                    if precision_failure(table, i):
                        reason = krylov_failure(table, i, cli=True)
                        raise SystemExit(f"{exc} {axis_value(freqs[i])} Hz failed. "
                                         f"{reason}") from None
        raise


def _run(args):
    t0 = time.perf_counter()
    budget = _SolveBudget.begin(args.time_limit)
    args.budget_mb = workspace_mb(args.budget_mb)
    model = args.step or args.stl
    is_step = Path(model).suffix.lower() in (".step", ".stp")
    if is_step != bool(args.step):
        raise SystemExit("use --step for .step or .stp input and --stl for a triangle mesh")
    if args.step and args.target_edge is None:
        raise SystemExit("--step requires --target_edge")
    freqs, doa_grid = _sampling(args)
    f_max = float(freqs[-1])
    if args.source_distance is not None and (
            not np.isfinite(args.source_distance) or args.source_distance <= 0):
        raise SystemExit("--source_distance must be positive and finite")
    sources = None if args.source_distance is None else args.source_distance * doa_grid
    if not np.isfinite(args.c_sound) or args.c_sound <= 0:
        raise SystemExit("--c_sound must be positive and finite")
    if not np.isfinite(args.max_receiver_dist) or args.max_receiver_dist < 0:
        raise SystemExit("--max_receiver_dist must be finite and nonnegative")
    if args.save_adjoint:
        if args.source_distance is not None or args.solve_per == "direction":
            raise SystemExit("--save_adjoint requires plane waves and solves per receiver")
        args.solve_per = "receiver"
    if args.receivers == "field" and not args.mics:
        raise SystemExit("--receivers field requires --mics with exterior coordinates")
    if args.receivers == "surface" and args.integration == "centroid":
        raise SystemExit("--receivers surface requires --integration auto, analytic or near")
    if args.name and file_label(args.name) != args.name:
        raise SystemExit("--name must be a label without a directory")
    name = args.name or Path(file_label(model)).stem
    if args.solver == "iterative" and args.formulation != "chief":
        raise SystemExit("--solver iterative solves the CHIEF formulation (or --no_chief), not "
                         "Burton-Miller")
    if args.solver == "iterative" and not 0 < args.tol < 1:
        raise SystemExit(f"--tol must lie between 0 and 1, not {args.tol:g}")
    use_chief = not args.no_chief and args.formulation == "chief"
    coated = args.impedance is not None or args.materials is not None
    if args.chief_band and (not use_chief or args.n_chief <= 0 or coated):
        raise SystemExit("--chief_band requires a rigid boundary and CHIEF points")
    if coated != (args.rho is not None):
        raise SystemExit("supply --rho together with --impedance or --materials")
    if args.resolve_seams is not None and args.receivers != "surface":
        raise SystemExit("--resolve_seams and --no_resolve_seams require --receivers surface")
    precision = args.precision or {"c64": "single", "c128": "double"}.get(args.dtype)
    cpu_band = args.cpu_band_threads is not None
    if cpu_band and (args.cpu_band_threads > 64 or args.frequency_workers != 1
                     or args.integration == "centroid" or args.dyn_quad not in (1, 3)
                     or args.rigid_plane_z is not None):
        raise SystemExit("--cpu_band_threads requires 1 to 64 threads, --frequency_workers 1, "
                         "--integration auto, analytic or near, --dyn_quad 1 or 3 "
                         "and no reflecting plane")
    if args.frequency_workers > 1 or cpu_band:
        if (args.backend == "cupy" or args.solver != "direct" or coated
                or args.formulation != "chief" or precision not in (None, "double")
                or args.source_distance is not None or budget):
            option = "--cpu_band_threads" if cpu_band else "--frequency_workers above 1"
            raise SystemExit(f"{option} requires direct CPU solves for "
                             "plane waves on a rigid body in double precision "
                             "with --formulation chief and no --time_limit")
        args.backend = "numpy"
        precision = "double"
    if cpu_band:
        from ._band import _extension
        try:
            _extension()
        except (ImportError, RuntimeError) as exc:
            raise SystemExit(str(exc)) from None
    precise = coated or args.check_pressure or args.reuse_adjoint or args.rigid_plane_z is not None
    precision = precision or ("double" if precise else "single")
    if args.rigid_plane_z is not None:
        plane_options(args.source_distance is not None, args.solver == "iterative",
                      args.formulation, coated, precision, args.integration)
    if args.reuse_adjoint:
        if (args.solver != "iterative" or args.solve_per == "direction"
                or precision == "single"):
            raise SystemExit("--reuse_adjoint requires --solver iterative, receiver "
                             "solves and double or mixed precision")
        args.solve_per = "receiver"
    if precision == "mixed" and (coated or args.formulation != "chief"):
        raise SystemExit("mixed precision requires rigid boundaries and CBIE")
    if precision == "mixed" and args.solver == "iterative" and args.krylov == "lsqr":
        raise SystemExit("mixed precision requires --krylov auto or gmres")
    if args.check_pressure and (args.solver != "iterative" or precision != "double"):
        raise SystemExit("--check_pressure requires --solver iterative and --precision double")
    if coated:
        if args.formulation != "chief" or args.integration == "centroid":
            raise SystemExit("impedance requires --formulation chief and --integration "
                             "auto, analytic or near")
        if args.backend == "auto":
            args.backend = "numpy"
        if precision == "single" and args.backend != "cupy":
            raise SystemExit("single precision with impedance requires --backend cupy")
    if args.sofa:
        import importlib.util
        if importlib.util.find_spec("sofar") is None:
            raise SystemExit("--sofa needs the sofar package: pip install sofar")
    bk = Backend(args.backend)

    print("=" * 70)
    note = f"; GPU not used: {bk.fallback_reason}" if bk.fallback_reason else ""
    print(f"[stl2bem] {name}  (backend {bk.name}{note})")
    print("=" * 70)

    try:
        mesh = model_mesh(model, units=args.units, scale=args.scale, recenter=args.recenter,
                          c=args.c_sound, f_max=f_max, allow_open=args.allow_open_mesh,
                          exterior_only=args.exterior_only, target_edge=args.target_edge,
                          min_circle_segments=args.min_circle_segments, max_edge=args.max_edge,
                          max_triangles=args.max_triangles, verbose=True, sources=sources,
                          fuse_touching=args.fuse_touching,
                          source_edge_ratio=args.source_edge_ratio,
                          field_mics=(args.mics, args.mic_units)
                          if args.receivers == "field" else None)
    except (ImportError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc
    if mesh.info["edge_mean_m"] <= 0:
        raise SystemExit("could not compute the element size")

    material = {}
    if coated:
        z, ids = args.impedance, None
        try:
            if args.materials is not None:
                z, ids = _load_materials(args.materials, freqs, mesh)
            table, labels, _ = material_table(z, ids, args.rho, args.c_sound, freqs,
                                                len(mesh.tris))
        except OSError as exc:
            raise SystemExit(f"surface materials: {file_error(exc)}") from None
        except (EOFError, ValueError, BadZipFile) as exc:
            raise SystemExit(f"surface materials: {exc}") from exc
        material = dict(impedance=z, material_ids=ids, rho=args.rho)
        print(f"  material : {len(table)} impedance row(s), {np.count_nonzero(labels)} of "
              f"{len(labels)} triangles coated, {precision} precision")
        print("  estimates exclude the extra work and storage for impedance")
    print(f"  doa      : {len(doa_grid)} ({args.n_az} x {args.n_el})"
          + (f", point sources at {args.source_distance:g} m" if sources is not None
             else ", plane waves"))
    if args.frequencies is not None and len(freqs) <= 8:
        print("  freq     : " + ", ".join(axis_value(f) for f in freqs) + " Hz")
    else:
        print(f"  freq     : {len(freqs)} frequencies "
              f"({axis_value(freqs[0])} to {axis_value(f_max)} Hz)")
    print(f"  lambda/6 : ~{valid_up_to_hz(mesh, args.c_sound):.0f} Hz "
          f"(guideline based on the longest edge)")
    used = surface_vertices(mesh.verts, mesh.tris)
    size = body_size(used)
    wide = promote = False
    direct = args.solver == "direct" and not coated
    automatic = args.integration == "auto"
    gmres_possible = args.solver == "iterative" and args.krylov != "lsqr"
    args.integration, opposing, tight_pair, contact = panel_integration(
        mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
        args.integration, direct and precision == "single",
        normal_derivative=args.formulation == "burton-miller",
        check_iterative=args.solver == "iterative" and not coated)
    narrow = False
    if args.rigid_plane_z is not None:
        if mesh.info["open_edges"] or not mesh.info["winding_consistent"]:
            raise SystemExit("--rigid_plane_z requires a closed, consistently oriented mesh")
        z_plane = plane_height(args.rigid_plane_z, used, doa_grid)
        narrow = plane_gap(mesh.verts, mesh.tris, z_plane,
                           warn=False)
        print(f"  plane    : rigid at z = {z_plane:g} m, "
              f"minimum gap {(used[:, 2].min() - z_plane) * 1000:.4g} mm")
        if automatic and narrow:
            args.integration = "near"
    if automatic and args.integration == "near":
        if narrow:
            reason = "a narrow gap above the rigid plane"
        elif args.formulation == "burton-miller":
            reason = "close panels"
        else:
            reason = "close opposing panels"
        print(f"  integration: near for {reason}. Check mesh convergence.")
    if precision == "single":
        _, wide, promote = operator_frame(mesh.verts, mesh.tris, mesh.centroids, mesh.areas,
                                         2 * np.pi * f_max / args.c_sound, opposing, tight_pair)
    single = precision == "single" and not promote
    if promote:
        print("  geometry : thin walls or gaps, double precision matrix and receiver rows")
    elif wide:
        print("  geometry : double precision coordinates and incident phases, "
              "single precision products")
    if f_max:
        d_far = 2 * size ** 2 * f_max / args.c_sound
        print(f"  far field: 2D^2/lambda = {d_far:.2f} m at {axis_value(f_max)} Hz "
              f"(D = {size * 100:.1f} cm, largest dimension)")

    cutoff = None
    if args.chief_band:
        if mesh.info["open_edges"] or not mesh.info["winding_consistent"]:
            raise SystemExit("--chief_band requires a closed, consistently oriented mesh")
        cutoff = _chief_cutoff(used, args.c_sound)
        use_chief = f_max > cutoff
    pts = None
    if use_chief:
        pts = chief_points(mesh, n=args.n_chief, seed=args.chief_seed,
                           oversample=args.chief_oversample, use_gpu=bk.gpu,
                           k_max=2 * np.pi * float(freqs.max()) / args.c_sound,
                           rule=args.chief_rule)
        if len(pts) == 0:  # thin-walled body: the CBIE alone (chief_points says why)
            use_chief = False
    if cutoff is not None:
        if use_chief:
            print(f"  CHIEF weight: zero up to {cutoff:.6g} Hz, "
                  f"full from {1.5 * cutoff:.6g} Hz")
        else:
            print("  CHIEF weight: zero at every requested frequency")

    if args.mics:
        targets, inputs = microphone_positions(mesh, args.mics, args.mic_units)
        print(f"  mics     : {len(targets)} from {file_label(args.mics)}")
    else:
        inputs = None
        targets = auto_panel_targets(mesh, n=args.n_receivers)
        print(f"  mics     : {len(targets)} spread over the surface")
    with microphone_errors(inputs, cli=True):
        positions, receiver_args, distance = receiver_setup(
            mesh, targets, args.receivers, args.max_receiver_dist, offset=args.surface_offset,
            resolve_seams=args.resolve_seams is not False, verbose=True)

    if args.rigid_plane_z is not None:
        plane_height(z_plane, used, doa_grid, positions)
    n_chief = len(pts) if use_chief else 0
    if not n_chief and not coated and args.formulation == "chief":
        bound = _interior_bound(used, args.c_sound)
        plane = args.rigid_plane_z is not None
        notice = _interior_notice(bound, freqs, rigid_plane=plane)
        if notice and (args.dry_run or not plane):
            print(f"  [WARN] {notice}")
    krylov = args.krylov
    nearfield = None
    if args.solver == "iterative":
        from .iterative import NearField, THIN_FRACTION
        nearfield = NearField(mesh, store_pairs=False)
    if nearfield is not None and krylov == "auto":
        thin = nearfield.thin_fraction
        krylov = "gmres" if (n_chief == 0 or thin >= THIN_FRACTION) else "lsqr"
        label = krylov
        if cutoff is not None and freqs[0] <= cutoff and krylov == "lsqr":
            label = "gmres below the CHIEF band, lsqr above"
        print(f"  krylov   : {label} ({100 * thin:.0f} % of the elements in thin walls"
              f"{', no CHIEF points' if n_chief == 0 else ''})")

    correction = None
    if args.integration == "near":
        targets_near = None if args.receivers == "snap" else positions
        correction = count_correction_pairs(mesh, targets_near)

    multiprocessors = None
    if bk.gpu and args.solver == "iterative":
        from .cuda_kernels import _sm_count
        multiprocessors = _sm_count(bk.xp.cuda.runtime.getDevice())

    source_peak = 0.
    if sources is not None and args.solver == "iterative":
        try:
            edge = float(np.sqrt(2 * np.mean(mesh.areas)))
            peaks = check_source_distance(sources, mesh.centroids, "centroids",
                                          within=2 * edge, peaks=True)
            source_peak = float(peaks.max())
        except ValueError as exc:
            raise SystemExit(f"--source_distance {args.source_distance:g} m: {exc}") from exc
    working = point_solve_precision(precision, args.krylov, n_chief, source_peak)
    if working != precision:
        single = wide = False
        print("  precision: double for nearby point sources when LSQR is possible")

    def worker_count(grid):
        solves = np.count_nonzero(grid)
        if args.max_frequencies is not None:
            solves = min(solves, args.max_frequencies)
        # The first solve initializes the shared geometry.
        return max(1, min(args.frequency_workers, solves - 1))

    workers = worker_count(freqs)

    def estimate(grid, count, method):
        target = args.tol
        if source_peak and not single:
            target = min(target, krylov_limit(working, source_peak))
        if method == "lsqr" and precision == "mixed" and args.solver == "iterative":
            # Automatic switching can keep the single precision surface from GMRES.
            method = "auto"
        return estimate_cost(
            len(mesh.centroids), count, len(doa_grid), len(grid), len(positions), args.doa_chunk,
            itemsize=8 if single else 16, gpu=bk.gpu,
            gpu_multiprocessors=multiprocessors, double_coordinates=wide,
            adjoint={"auto": None, "receiver": True, "direction": False}[args.solve_per],
            formulation=args.formulation, budget_mb=args.budget_mb,
            n_free=int(sources is None and grid[0] == 0.0),
            incidence="plane" if sources is None else "point", solver=args.solver,
            ka_max=np.pi * grid.max() * size / args.c_sound, tol=target, maxiter=args.maxiter,
            krylov=method, integration=args.integration, dyn_quad=args.dyn_quad,
            nearfield_nnz=nearfield.nnz if nearfield is not None else None,
            check_pressure=args.check_pressure, mixed=precision == "mixed",
            correction_nnz=correction, reuse_adjoint=args.reuse_adjoint,
            frequency_workers=workers, cpu_band_threads=args.cpu_band_threads,
            max_frequencies=args.max_frequencies)

    low = None
    if cutoff is not None and n_chief and freqs[0] <= cutoff:
        low_method = "gmres" if args.krylov == "auto" else args.krylov
        low = estimate(freqs[freqs <= cutoff], 0, low_method)
        est = estimate(freqs[freqs > cutoff], n_chief, krylov)
        est["file_mb"] += low["file_mb"]
        est["seconds"] += low["seconds"] - low.get("source_check_seconds", 0.)
        if precision == "mixed" and args.solver == "direct":
            est["double_memory_gb"] = max(s.get("double_memory_gb", s["memory_gb"])
                                          for s in (low, est))
        for key in ("memory_gb", "gpu_gb"):
            est[key] = max(est[key], low[key])
        if workers > 1 or cpu_band:
            # Simultaneous factorizations or cached matrices can span the cutoff.
            combined = estimate(freqs, n_chief, krylov)
            est["memory_gb"] = max(est["memory_gb"], combined["memory_gb"])
            if cpu_band:
                est.update(band_slots=combined["band_slots"], band_bytes=combined["band_bytes"])
    else:
        est = estimate(freqs, n_chief, krylov)
    if (args.solver == "iterative" and args.krylov == "auto"
            and krylov == "gmres" and n_chief):
        high = freqs if low is None else freqs[freqs > cutoff]
        alternate = estimate(high, n_chief, "lsqr")
        for key in ("memory_gb", "gpu_gb", "nearfield_gb", "history_capacity", "history_bytes"):
            if key in alternate:
                est[key] = max(est[key], alternate[key])
        print("             The memory estimate includes LSQR if GMRES fails the CHIEF check.")
    active = (freqs > 0) | (sources is not None)
    below = (freqs <= cutoff) if cutoff is not None else np.zeros_like(active)
    uses_gmres = gmres_possible and (krylov == "gmres" or np.any(active & below))
    tight = contact.tight and uses_gmres and np.any(active)
    blocked = tight and single
    if blocked:
        # With CHIEF, an automatic solve can switch to LSQR after the probe.
        fixed = active if not n_chief or args.krylov == "gmres" else active & below
        if fixed.any():
            first = axis_value(freqs[fixed][0])
            print(f"  [WARN] Single precision GMRES will skip {fixed.sum()} "
                  f"of {active.sum()} solves on this grid, starting at {first} Hz. "
                  "The panels are too close together.")
        if np.any(active & ~fixed) and krylov == "gmres":
            print("  [WARN] With CHIEF, only solves that switch to LSQR can proceed "
                  "in single precision on these closely spaced panels.")
        print("         Use --precision double with a new --out file.")
    t = est["seconds"] - est.get("source_check_seconds", 0.)
    when = (f"{t:.0f} s" if t < 120 else
            f"{t / 60:.0f} min" if t < 7200 else f"{t / 3600:.1f} h")
    if 0 < t < 1:
        when = "<1 s"
    size = pressure_bytes(len(positions), len(doa_grid), len(freqs))
    if args.free_field:
        size *= 2
    arrays = "both pressure arrays" if args.free_field else "pressure array"
    solves = ("forward and adjoint" if args.check_pressure else
              "per receiver" if est["adjoint"] else "per direction")
    print(f"  estimate : {'GPU memory' if bk.gpu else 'RAM'} ~ {est['memory_gb']:.1f} GB, "
          f"{arrays} {_format_size(size)} excluding metadata and SOFA, solves {solves}")
    if bk.gpu:
        buf_size = _format_size(est["pressure_buffer_gb"] * 1e9)
        print(f"             pressure buffer in RAM: {buf_size}")
    if not blocked:
        print(f"  reference: solve time {when} for the full grid excluding setup and output "
              f"({'GPU' if bk.gpu else 'CPU'} in docs/validation.md)")
    if args.frequency_workers > 1:
        if args.resume:
            print("             memory estimate assumes a fresh run, time is for one worker")
        elif workers > 1:
            print(f"             up to {workers} simultaneous factorizations, "
                  "time estimate for one worker")
        else:
            print("             too few solves for concurrent factorizations")
    if cpu_band:
        print(f"  CPU band : {args.cpu_band_threads} assembly thread(s), "
              f"{est['band_slots']} matrix slot(s), {_format_size(est['band_bytes'])} "
              "including geometry")
        print("             time estimate assumes default CPU assembly")
        if args.resume:
            print("             memory estimate assumes a fresh run")
    if args.rigid_plane_z is not None:
        print("             time and memory estimates exclude the reflected field and image rows")
    if wide and single:
        print("             time estimate excludes the cost of double precision coordinates")
    if args.reuse_adjoint:
        forecasts = (low, est) if low is not None else (est,)
        count = max(s.get("history_capacity", 0) for s in forecasts)
        size = max(s.get("history_bytes", 0) for s in forecasts)
        if count:
            print(f"  history  : up to {count} previous receiver solves, "
                  f"{_format_size(size)} including workspace")
            print("             time estimate assumes independent solves")
        else:
            print("  history  : no space or no consecutive frequencies to reuse")
    if args.save_adjoint:
        from .adjoint import _storage_bytes
        extra = _storage_bytes(len(mesh.centroids), n_chief, len(positions),
                               np.count_nonzero(freqs), single,
                               args.formulation == "burton-miller", wide=wide or uses_gmres)
        print(f"  adjoint  : {_format_size(extra)} additional data for new directions")
    if args.dry_run and len(freqs) > 1 and not blocked and not args.resume:
        print("             use --max_frequencies 1 to time the first solve on this machine")
    if correction is not None:
        print(f"  near     : {correction} candidate pairs before CHIEF rows, "
              "correction time excluded from estimate")
    if uses_gmres and not args.check_pressure and not blocked:
        limit = min(args.tol, krylov_limit(working, source_peak))
        print(f"             GMRES residual target at most {limit:g}")
        if single:
            print("             memory includes corrections in double precision. "
                  "Time covers the initial solve.")
    uses_lsqr = krylov == "lsqr" or (args.krylov == "auto" and n_chief)
    if args.solver == "iterative" and uses_lsqr and not single and not args.check_pressure:
        limit = min(args.tol, krylov_limit(working, source_peak))
        print(f"             LSQR residual target at most {limit:g}")
    if precision == "mixed" and args.solver == "iterative":
        if tight:
            print("             closely spaced panels, GMRES and LSQR use double precision")
        elif uses_gmres:
            print("             single precision GMRES products when possible, "
                  "double precision residuals and LSQR")
        else:
            print("             double precision LSQR")
        print("             time estimate assumes double precision")
    if precision == "mixed" and args.solver == "direct":
        solved = freqs if sources is not None else freqs[freqs > 0]
        constrained = (len(solved) if cutoff is None else int(np.sum(solved > cutoff)))
        if not n_chief:
            constrained = 0
        lu = len(solved) - constrained if est["adjoint"] else 0
        qr = constrained if bk.gpu and est["adjoint"] else 0
        print(f"  frequencies by method: LU refinement {lu}, QR refinement {qr}, "
              f"double precision {len(solved) - lu - qr}")
        if lu or qr:
            print("             time estimate assumes double precision")
            double = est.get("double_memory_gb", est["memory_gb"])
            if est["memory_gb"] - double >= 0.01:
                print(f"             --precision double needs ~ {double:.2f} GB "
                      "without the extra factors")
    if args.solver == "iterative":
        size_gb = max(est["nearfield_gb"], low["nearfield_gb"] if low else 0.)
        size_text = f"{size_gb * 1000:.3g} MB" if size_gb < 1 else f"{size_gb:.2f} GB"
        if args.check_pressure:
            print("             pressure check: forward and adjoint solves in double precision")
        for cost in (low, est):
            if cost is None or cost.get("krylov") != "gmres":
                continue
            width = cost.get("receiver_columns", len(positions))
            if width < len(positions):
                count = (len(positions) + width - 1) // width
                print(f"             GMRES divides {len(positions)} receivers into {count} "
                      f"blocks of up to {width} to fit the basis vectors in memory.")
                break
        if not blocked:
            if low is not None:
                print(f"             up to {cutoff:.6g} Hz: ~{low['iterations']:.0f} "
                      f"{low_method.upper()} iterations per solve")
            band = f"above {cutoff:.6g} Hz" if low is not None else "iterative solver"
            print(f"             {band}: ~{est['iterations']:.0f} {krylov.upper()} "
                  f"iterations per solve on average, {est['columns']} column(s) per solve")
        print(f"             near-field matrix: {est['nearfield_nnz']} entries, "
              f"preconditioner ~ {size_text} of additional RAM")
    free = bk.free_memory_gb()
    if free is not None and est["gpu_gb"] > free:
        if args.solver == "iterative":
            advice = "Try a smaller mesh or a smaller --doa_chunk."
        elif args.rigid_plane_z is not None or args.formulation == "burton-miller":
            advice = "Estimate CPU memory use with --backend numpy --dry_run."
        else:
            advice = "Check --solver iterative before allocating the dense matrix."
        print(f"  [WARN] free GPU memory {free:.1f} GB < estimate {est['gpu_gb']:.1f} GB. {advice}")

    out = Path(args.out)
    if out.suffix.lower() == ".h5":
        out_path = out
    else:
        tag = ("burton-miller" if args.formulation == "burton-miller"
               else ("chief" if use_chief else "cbie"))
        if args.chief_band:
            tag = "chief_band"
        dist = "" if sources is None else f"_r{args.source_distance:g}m"
        if coated:
            tag += "_impedance"
        if args.source_edge_ratio is not None:
            tag += f"_ratio{args.source_edge_ratio}"
        if args.rigid_plane_z is not None:
            tag += f"_plane{z_plane}m"
        if args.integration == "near":
            tag += f"_near{args.dyn_quad}"
        out_path = out / (f"p_total_{name}_az{args.n_az}el{args.n_el}{dist}_{tag}_"
                          f"{len(positions)}receivers.h5")
    print(f"  output   : {file_label(out_path)}")
    _microphone_report(mesh, positions, distance, args.dry_run, targets, args.receivers)

    outputs = [out_path]
    if args.free_field:
        stem = out_path.stem
        ff_stem = (stem.replace("p_total_", "p_total_free_field_", 1)
                   if stem.startswith("p_total_") else stem + "_free_field")
        ff_path = out_path.with_name(ff_stem + out_path.suffix)
        outputs.append(ff_path)
    if args.sofa:
        outputs += [path.with_suffix(".sofa") for path in outputs]
    if args.overwrite or args.resume:
        _check_output_paths(outputs, model, args.mics, args.materials)
    if not args.overwrite:
        for path in outputs:
            if args.resume and path == out_path:
                continue
            if path.exists() or path.is_symlink():
                if args.resume:
                    raise SystemExit(f"{file_label(path)} already exists. Move the export or "
                                     "omit its option before resuming.")
                message = (f"{file_label(path)} already exists. Choose a new --out or "
                           "use --overwrite to replace existing files.")
                if args.dry_run:
                    print(f"  [WARN] {message}")
                else:
                    raise SystemExit(message)

    if args.dry_run and not (args.resume and out_path.exists()):
        if cpu_band and f_max:
            from ._band import _check_amplification
            from .kernels import Elements
            selected = freqs[freqs != 0][:args.max_frequencies]
            el = Elements(bk, mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas,
                          dyn_quad=args.dyn_quad, real_dtype=np.float64)
            _check_amplification(el, 2 * np.pi * selected.max() / args.c_sound)
        if args.formulation == "burton-miller":
            bm_lengths(mesh.verts, mesh.tris, mesh.areas, freqs, args.c_sound)
        if args.rigid_plane_z is not None and narrow:
            plane_gap(mesh.verts, mesh.tris, z_plane)
        if args.receivers == "field":
            try:
                with microphone_errors(inputs, cli=True):
                    check_field_points(positions, mesh.verts, mesh.tris, use_gpu=bk.gpu)
            except ValueError as exc:
                raise SystemExit(f"--receivers field: {exc}") from exc
        if sources is not None:
            try:
                check_field_points(sources, mesh.verts, mesh.tris, use_gpu=bk.gpu,
                                   name="point source")
                check_source_distance(sources, positions)
                if args.receivers == "field":
                    warn_resolution(positions, mesh.verts, mesh.tris, receiver=True)
                if args.solver != "iterative":
                    check_source_distance(sources, mesh.centroids, "centroids")
                if use_chief:
                    check_source_distance(sources, pts, "CHIEF points")
            except ValueError as exc:
                raise SystemExit(f"--source_distance {args.source_distance:g} m: {exc}") from exc
        if args.resume:
            print("  resume   : no existing table. A run would start a new file.")
        print("\n[dry_run] no solve.")
        return 0

    def export(path):
        return nullcontext(path) if args.overwrite else new_output(path)

    if not args.dry_run:
        out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = mesh_metadata(mesh, model, name, args.recenter, args.n_az, args.n_el,
                         args.source_distance)
    meta.update(n_chief=n_chief, formulation=args.formulation)
    if args.frequencies is None:
        meta.update(fs=args.fs, nfft=args.nfft)
    if args.chief_rule != "depth":
        meta.update(chief_rule=args.chief_rule)

    with microphone_errors(inputs, cli=True), _sweep_errors(out_path, freqs):
        result = solve_table(
            mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas, freqs,
            doa_grid if sources is None else None, str(out_path), sources=sources,
            requested_positions=targets,
            chief_points=pts, use_chief=use_chief or args.chief_band,
            chief_band=args.chief_band, c=args.c_sound,
            doa_chunk=args.doa_chunk, precision=precision, backend=bk.name,
            integration=args.integration, dyn_quad=args.dyn_quad, formulation=args.formulation,
            budget_mb=args.budget_mb, extra_metadata=meta, overwrite=args.overwrite,
            resume="check" if args.dry_run else args.resume, verbose=not args.dry_run,
            adjoint={"auto": "auto", "receiver": True, "direction": False}[args.solve_per],
            solver=args.solver, tol=args.tol, maxiter=args.maxiter, krylov=args.krylov,
            nearfield=nearfield, check_pressure=args.check_pressure, time_limit=budget,
            max_frequencies=args.max_frequencies, save_adjoint=args.save_adjoint,
            reuse_adjoint=args.reuse_adjoint, frequency_workers=args.frequency_workers,
            rigid_plane_z=args.rigid_plane_z, cpu_band_threads=args.cpu_band_threads,
            **receiver_args, **material)
    if args.dry_run:
        labels, counts = np.unique(result, return_counts=True)
        print("  resume   : " + ", ".join(f"{n} {name}" for name, n in zip(labels, counts)))
        remaining = np.flatnonzero(result != "complete")
        if remaining.size:
            i = remaining[0]
            print(f"             next frequency {axis_value(freqs[i])} Hz ({result[i]})")
            if result[i] == "precision":
                print("             This frequency failed the precision check. "
                      "Use --precision double with a new --out file.")
            if args.frequency_workers > 1 and np.any(freqs[remaining]):
                count = worker_count(freqs[remaining])
                print(f"             remaining solves use up to {count} "
                      f"worker{'s' if count > 1 else ''}")
        if "recheck" in labels:
            print("             repeat frequencies missing solver checks")
        print("\n[dry_run] Settings match. Pressure values are checked on resume.")
        return 0

    if args.solver == "iterative":
        with h5py.File(out_path, "r") as f:
            done, unconverged, bad_ratio = frequency_status(f, freqs)
            failed = np.flatnonzero(~done)
            if args.check_pressure and failed.size:
                mismatch = np.flatnonzero(bad_ratio & ~unconverged)
                if mismatch.size:
                    raise SystemExit("Pressure check failed at "
                                     f"{axis_value(freqs[mismatch[0]])} Hz. "
                                     "Check the result with the direct solver in a new file.")
            if failed.size:
                detail = krylov_failure(f, failed[0], cli=True)
                message = ("Incomplete iterative result" if precision_failure(f, failed[0])
                           else "Iterative solver did not converge")
                detail = detail or "Retry with --resume and a higher --maxiter."
                raise SystemExit(f"{message} at {axis_value(freqs[failed[0]])} Hz "
                                 f"({failed.size} of {len(freqs)} frequencies incomplete). "
                                 f"{detail}")

    written = [out_path]
    if args.free_field:
        with export(ff_path) as dest:
            write_free_field(positions, doa_grid, freqs, str(dest), sources=sources,
                             c=args.c_sound, verbose=False,
                             extra_metadata={**meta, "body_id": f"free_field_{name}",
                                             "reference_body": name})
        print(f"  free field: {file_label(ff_path)}")
        written.append(ff_path)
    if args.sofa:
        from .sofa import write_sofa
        for h5 in written:
            saved = h5.with_suffix(".sofa")
            with export(saved) as dest:
                write_sofa(h5, dest)
            print(f"  sofa     : {file_label(saved)}")
    print(f"done ({time.perf_counter() - t0:.1f} s)")
    if args.frequencies is not None:
        print(f'  From the output directory, run stl2bem inspect "{file_label(out_path)}" '
              f'--frequency {axis_value(freqs[-1])}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
