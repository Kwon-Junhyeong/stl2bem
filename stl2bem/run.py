"""Compute microphone transfer functions from an STL mesh on the command line."""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from zipfile import BadZipFile

import h5py
import numpy as np

from ._metadata import file_error, file_label
from .backend import Backend
from .bem_core import (_material_table, estimate_cost, solve_table, spherical_doa_grid,
                       write_free_field)
from .chief import chief_points
from .panels import auto_panel_targets, load_mic_positions, map_to_elements, surface_receivers
from .stl_io import build_mesh, valid_up_to_hz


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


def build_parser():
    """Argument parser of ``stl2bem``."""
    p = argparse.ArgumentParser(
        "stl2bem", formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Compute microphone transfer functions from a closed STL mesh (BEM).")
    g = p.add_argument_group("body")
    g.add_argument("--stl", required=True, help="closed STL surface of the body")
    g.add_argument("--units", required=True, choices=["m", "cm", "mm"],
                   help="units of the STL coordinates (STL files do not store them)")
    g.add_argument("--scale", type=float, default=None, help="factor to meters; overrides --units")
    g.add_argument("--recenter", default="bbox", choices=["bbox", "centroid", "none"],
                   help="origin of the output and phase reference: bounding-box center (bbox), "
                        "surface centroid (centroid) or CAD origin (none); --mics stay in the "
                        "coordinates of the STL")
    topology = g.add_mutually_exclusive_group()
    topology.add_argument("--allow_open_mesh", action="store_true",
                          help="solve even if the surface has open or non-manifold edges "
                               "(results may be wrong)")
    topology.add_argument("--exterior_only", action="store_true",
                          help="omit enclosed shells for exterior scattering on disjoint "
                               "closed surfaces")
    g.add_argument("--name", default=None,
                   help="body name in the output file (default: STL file name)")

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
                   help="units of --mics (default: as the STL)")
    g.add_argument("--n_receivers", "--n_panels", dest="n_receivers", type=int, default=24,
                   help="receivers spread over the surface when --mics is not given")
    g.add_argument("--receivers", default="surface", choices=["surface", "field", "snap"],
                   help="surface: on the closest surface point (second-order accurate); field: at "
                        "the given points in the air; snap: value of the nearest element")
    g.add_argument("--max_receiver_dist", "--max_panel_dist", dest="max_receiver_dist", type=float,
                   default=0.05,
                   help="largest allowed distance between a given receiver and the surface [m]")
    g.add_argument("--surface_offset", type=float, default=1e-9,
                   help="evaluation height above the surface [m]")
    g.add_argument("--resolve_seams", action="store_true",
                   help="split the surface correction near material seams on flat faces")

    g = p.add_argument_group("sources and frequencies")
    g.add_argument("--n_az", type=int, default=360,
                   help="azimuths of the direction grid (0 to 360 deg)")
    g.add_argument("--n_el", type=int, default=181,
                   help="elevations of the direction grid (-90 to 90 deg)")
    g.add_argument("--source_distance", type=float, default=None,
                   help="point sources at this distance [m] on the direction grid (near field); "
                        "without it: plane waves (far field)")
    g.add_argument("--fs", type=float, default=16000.0,
                   help="sampling rate [Hz]; frequencies are the FFT bins")
    g.add_argument("--nfft", type=int, default=512,
                   help="FFT length; the nfft // 2 + 1 bins k fs / nfft of a real FFT")
    g.add_argument("--c_sound", type=float, default=343.0, help="speed of sound [m/s]")

    g = p.add_argument_group("solver")
    g.add_argument("--formulation", default="chief", choices=["chief", "burton-miller"],
                   help="chief: CBIE + CHIEF interior points; burton-miller: CBIE + "
                        "normal-derivative equation (experimental, see docs/method.md)")
    g.add_argument("--n_chief", type=int, default=20,
                   help="CHIEF interior points, at least (more for bodies large against the "
                        "wavelength: 0.25 (kR)^2, R the depth of the body; fewer if the body is "
                        "thin; 0 = none)")
    g.add_argument("--chief_seed", type=int, default=0,
                   help="random seed of the CHIEF point search")
    g.add_argument("--chief_oversample", type=int, default=60,
                   help="candidate points per CHIEF point")
    g.add_argument("--chief_rule", default="depth", choices=["depth", "parts"],
                   help="depth: count from the depth of the body (default); parts: count per thick "
                        "part, from its volume (bodies with several thick parts, see "
                        "docs/method.md)")
    g.add_argument("--no_chief", action="store_true",
                   help="CBIE only (wrong near the irregular frequencies)")
    g.add_argument("--integration", default="analytic", choices=["analytic", "centroid"],
                   help="integrate the singular part analytically or use centroid quadrature")
    g.add_argument("--dyn_quad", type=int, default=1, choices=[1, 3, 7],
                   help="quadrature points for the smooth part of the kernel")
    g.add_argument("--backend", default="auto", choices=["auto", "cupy", "numpy"],
                   help="auto: CPU for impedance, otherwise GPU if available")
    g.add_argument("--precision", default=None, choices=["single", "double"],
                   help="default: double for impedance, single for rigid bodies")
    g.add_argument("--dtype", default=None, choices=["c64", "c128"],
                   help="older name of --precision")
    g.add_argument("--doa_chunk", type=_positive_int, default=4096,
                   help="directions solved at once (memory)")
    g.add_argument("--budget_mb", type=float, default=256.0,
                   help="memory for assembly temporaries [MB]")
    g.add_argument("--solve_per", default="auto", choices=["auto", "receiver", "direction"],
                   help="one adjoint solve per receiver (minimum-norm) or one solve per direction; "
                        "auto: per receiver when there are fewer receivers than directions")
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
                   help="also write the table without the body")
    g.add_argument("--sofa", action="store_true",
                   help="also write the table(s) as SOFA (GeneralTF; needs sofar)")
    g.add_argument("--resume", action="store_true",
                   help="retry incomplete and unconverged frequencies with the same settings "
                        "or a higher --maxiter")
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
                raise ValueError("freqs must match the FFT bins from --nfft and --fs, including DC")
            if "material_ids" not in keys:
                return data["impedance"], None
            centers = data["centroids"]
            if (centers.dtype.kind not in "iuf" or centers.shape != mesh.centroids.shape
                    or not np.allclose(centers, mesh.centroids, rtol=0, atol=1e-12)):
                raise ValueError("centroids do not match the final mesh in triangle order")
            return data["impedance"], data["material_ids"]


def main(argv=None):
    """Compute a pressure table from an STL mesh.

    Parameters
    ----------
    argv : list of str, optional
        Arguments excluding the program name. Defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        Zero on success.
    """
    args = build_parser().parse_args(argv)
    try:
        return _run(args)
    except OSError as exc:
        raise SystemExit(file_error(exc)) from None
    except ValueError as exc:
        raise SystemExit(str(exc)) from None


def _run(args):
    t0 = time.time()
    stl_file = file_label(args.stl)
    if args.name and file_label(args.name) != args.name:
        raise SystemExit("--name must be a label without a directory")
    name = args.name or Path(stl_file).stem
    if args.solver == "iterative" and args.formulation != "chief":
        raise SystemExit("--solver iterative solves the CHIEF formulation (or --no_chief), not "
                         "Burton-Miller")
    if args.solver == "iterative" and not 0 < args.tol < 1:
        raise SystemExit(f"--tol must lie between 0 and 1, not {args.tol:g}")
    use_chief = not args.no_chief and args.formulation == "chief"
    coated = args.impedance is not None or args.materials is not None
    if coated != (args.rho is not None):
        raise SystemExit("supply --rho together with --impedance or --materials")
    if args.resolve_seams and args.receivers != "surface":
        raise SystemExit("--resolve_seams requires --receivers surface")
    precision = args.precision or {"c64": "single", "c128": "double"}.get(args.dtype)
    precision = precision or ("double" if coated or args.check_pressure else "single")
    if args.check_pressure and (args.solver != "iterative" or precision != "double"):
        raise SystemExit("--check_pressure requires --solver iterative and --precision double")
    if coated:
        if args.formulation != "chief" or args.integration != "analytic":
            raise SystemExit("impedance requires --formulation chief and --integration analytic")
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

    mesh = build_mesh(args.stl, units=args.units, scale=args.scale, recenter=args.recenter,
                      c=args.c_sound, f_max=args.fs / 2, allow_open=args.allow_open_mesh,
                      exterior_only=args.exterior_only)
    if mesh.info["edge_mean_m"] <= 0:
        raise SystemExit("could not compute the element size")

    doa_grid, _, _ = spherical_doa_grid(args.n_az, args.n_el)
    freqs = np.fft.rfftfreq(args.nfft, 1.0 / args.fs)  # the bins of a real FFT, also for odd nfft
    material = {}
    if coated:
        z, ids = args.impedance, None
        try:
            if args.materials is not None:
                z, ids = _load_materials(args.materials, freqs, mesh)
            table, labels, _ = _material_table(z, ids, args.rho, args.c_sound, freqs,
                                                len(mesh.tris))
        except OSError as exc:
            raise SystemExit(f"surface materials: {file_error(exc)}") from None
        except (EOFError, ValueError, BadZipFile) as exc:
            raise SystemExit(f"surface materials: {exc}") from exc
        material = dict(impedance=z, material_ids=ids, rho=args.rho)
        print(f"  material : {len(table)} impedance row(s), {np.count_nonzero(labels)} of "
              f"{len(labels)} triangles coated, {precision} precision")
        print("  estimates exclude the extra work and storage for impedance")
    sources = None if args.source_distance is None else args.source_distance * doa_grid
    print(f"  doa      : {len(doa_grid)} ({args.n_az} x {args.n_el})"
          + (f", point sources at {args.source_distance:g} m" if sources is not None
             else ", plane waves"))
    print(f"  freq     : {len(freqs)} bins (0 ~ {args.fs / 2:.0f} Hz)")
    print(f"  lambda/6 : ~{valid_up_to_hz(mesh, args.c_sound):.0f} Hz "
          f"(guideline based on the longest edge)")
    size = body_size(mesh.verts)
    d_far = 2 * size ** 2 / (args.c_sound / (args.fs / 2))  # Fraunhofer distance 2 D^2 / lambda
    print(f"  far field: plane waves are accurate for sources beyond 2D^2/lambda = {d_far:.2f} m "
          f"at {args.fs / 2:.0f} Hz")
    print(f"             (D = {size * 100:.1f} cm, largest dimension); closer sources need "
          f"--source_distance")
    if sources is not None:
        from .chief import points_inside
        if points_inside(sources, mesh.verts, mesh.tris, use_gpu=bk.gpu).any():
            raise SystemExit(f"--source_distance {args.source_distance:g} m puts sources inside "
                             f"the body")

    pts = None
    if use_chief:
        pts = chief_points(mesh, n=args.n_chief, seed=args.chief_seed,
                           oversample=args.chief_oversample, use_gpu=bk.gpu,
                           k_max=2 * np.pi * float(freqs.max()) / args.c_sound,
                           rule=args.chief_rule)
        if len(pts) == 0:  # thin-walled body: the CBIE alone (chief_points says why)
            use_chief = False

    if args.mics:
        mscale = ({"m": 1.0, "cm": 0.01, "mm": 0.001}[args.mic_units]
                  if args.mic_units else mesh.info["scale_to_m"])
        targets = load_mic_positions(args.mics, scale=mscale, shift=mesh.info["origin_shift"])
        print(f"  mics     : {len(targets)} from {file_label(args.mics)} (x{mscale:g})")
    else:
        targets = auto_panel_targets(mesh, n=args.n_receivers)
        print(f"  mics     : {len(targets)} spread over the surface")
    receivers = panel_idx = rec_elem = None
    if args.receivers == "snap":
        panel_idx = map_to_elements(targets, mesh, max_dist=args.max_receiver_dist)
        positions = mesh.centroids[panel_idx]
    elif args.receivers == "surface":
        receivers, rec_elem, _ = surface_receivers(targets, mesh, max_dist=args.max_receiver_dist,
                                                   offset=args.surface_offset,
                                                   resolve_seams=args.resolve_seams)
        positions = receivers
    else:
        from .chief import points_inside
        inside = points_inside(targets, mesh.verts, mesh.tris, use_gpu=bk.gpu)
        if inside.any():
            raise SystemExit(f"--receivers field: receivers {np.nonzero(inside)[0].tolist()} are "
                             f"inside the body")
        receivers = positions = targets
        print(f"  receivers: {len(receivers)} field points")

    n_chief = len(pts) if use_chief else 0
    krylov = args.krylov
    nearfield = None
    if args.solver == "iterative":
        from .iterative import NearField, THIN_FRACTION
        nearfield = NearField(mesh)
    if nearfield is not None and krylov == "auto":
        thin = nearfield.thin_fraction
        krylov = "gmres" if (n_chief == 0 or thin >= THIN_FRACTION) else "lsqr"
        print(f"  krylov   : {krylov} ({100 * thin:.0f} % of the elements in thin walls"
              f"{', no CHIEF points' if n_chief == 0 else ''})")
    est = estimate_cost(
        len(mesh.centroids), n_chief, len(doa_grid), len(freqs), len(positions), args.doa_chunk,
        itemsize=8 if precision == "single" else 16, gpu=bk.gpu,
        adjoint={"auto": None, "receiver": True, "direction": False}[args.solve_per],
        formulation=args.formulation, budget_mb=args.budget_mb,
        # plane waves at 0 Hz cost nothing
        n_free=int(sources is None and float(freqs[0]) == 0.0),
        incidence="plane" if sources is None else "point", solver=args.solver,
        ka_max=np.pi * (args.fs / 2) * size / args.c_sound, tol=args.tol, maxiter=args.maxiter,
        krylov=krylov, integration=args.integration, dyn_quad=args.dyn_quad,
        nearfield_nnz=nearfield.nnz if nearfield is not None else None,
        check_pressure=args.check_pressure)
    t = est["seconds"]
    when = f"{t:.0f} s" if t < 120 else (f"{t / 60:.0f} min" if t < 7200 else f"{t / 3600:.1f} h")
    solves = ("forward and adjoint" if args.check_pressure else
              "per receiver" if est["adjoint"] else "per direction")
    print(f"  estimate : {'GPU memory' if bk.gpu else 'RAM'} ~ {est['memory_gb']:.1f} GB, "
          f"file ~ {est['file_mb']:.0f} MB, "
          f"solves {solves}, time ~ {when} "
          f"({'GPU' if bk.gpu else 'CPU'} of the reference machine in docs/validation.md; "
          f"fewer --n_az/--n_el or --nfft is faster)")
    if args.solver == "iterative":
        size_gb = est["nearfield_gb"]
        size_text = f"{size_gb * 1000:.3g} MB" if size_gb < 1 else f"{size_gb:.2f} GB"
        if args.check_pressure:
            print("             pressure check: forward and adjoint solves in double precision")
        print(f"             iterative solver: ~{est['iterations']:.0f} {krylov.upper()} "
              f"iterations per solve on average (an estimate: the real count depends on the body "
              f"and on interior resonances), {est['columns']} column(s) per solve; "
              f"near-field matrix: {est['nearfield_nnz']} entries, "
              f"preconditioner ~ {size_text} of RAM")
    free = bk.free_memory_gb()
    if free is not None and est["gpu_gb"] > free:
        grows = ("linearly with the element count" if args.solver == "iterative"
                 else "with the square of the element count; --solver iterative needs memory ~ N")
        print(f"  [WARN] free GPU memory {free:.1f} GB < estimate {est['gpu_gb']:.1f} GB: use "
              f"fewer elements or a smaller --doa_chunk (memory grows {grows})")

    out = Path(args.out)
    if out.suffix == ".h5":
        out.parent.mkdir(parents=True, exist_ok=True)
        out_path = out
    else:
        out.mkdir(parents=True, exist_ok=True)
        tag = ("burton-miller" if args.formulation == "burton-miller"
               else ("chief" if use_chief else "cbie"))
        dist = "" if sources is None else f"_r{args.source_distance:g}m"
        if coated:
            tag += "_impedance"
        out_path = out / (f"p_total_{name}_az{args.n_az}el{args.n_el}{dist}_{tag}_"
                          f"{len(positions)}receivers.h5")
    print(f"  output   : {file_label(out_path)}")
    for i, c in enumerate(positions):
        print(f"    receiver {i:>2d}: "
              f"({c[0] * 100:>+7.2f}, {c[1] * 100:>+7.2f}, {c[2] * 100:>+7.2f}) cm")

    if args.dry_run:
        print("\n[dry_run] no solve.")
        return 0

    meta = {"body_id": name, "mesh_type": "stl", "description": f"STL: {stl_file}",
            "n_az": args.n_az, "n_el": args.n_el, "fs": args.fs, "nfft": args.nfft,
            "n_chief": n_chief, "recenter": args.recenter, "formulation": args.formulation,
            "source_distance_m": -1.0 if sources is None else args.source_distance,
            **{k: (v.tolist() if isinstance(v, np.ndarray) else v)
               for k, v in mesh.info.items() if k != "stl_path"},
            "stl_file": stl_file,
            **({"chief_rule": args.chief_rule} if args.chief_rule != "depth" else {})}

    solve_table(mesh.verts, mesh.tris, mesh.centroids, mesh.normals, mesh.areas, freqs,
                doa_grid if sources is None else None, str(out_path), sources=sources,
                receivers=receivers, panel_indices=panel_idx, receiver_elements=rec_elem,
                chief_points=pts if use_chief else None, use_chief=use_chief, c=args.c_sound,
                doa_chunk=args.doa_chunk, precision=precision, backend=bk.name,
                integration=args.integration, dyn_quad=args.dyn_quad, formulation=args.formulation,
                budget_mb=args.budget_mb,
                extra_metadata=meta, resume=args.resume,
                adjoint={"auto": "auto", "receiver": True, "direction": False}[args.solve_per],
                solver=args.solver, tol=args.tol, maxiter=args.maxiter, krylov=args.krylov,
                nearfield=nearfield, check_pressure=args.check_pressure, **material)

    if args.solver == "iterative":
        with h5py.File(out_path, "r") as f:
            failed = np.flatnonzero(f["freq_done"][:] == 0)
            if args.check_pressure and failed.size:
                ratios = f["solver_pressure_ratio"][:]
                mismatch = failed[(ratios[failed] > 1) & (f["solver_converged"][:][failed] == 1)]
                if mismatch.size:
                    raise SystemExit(f"Pressure check failed at {freqs[mismatch[0]]:g} Hz. "
                                     "Check the result with the direct solver in a new file.")
        if failed.size:
            raise SystemExit(f"Iterative solver did not converge at {freqs[failed[0]]:g} Hz "
                             f"({failed.size} of {len(freqs)} frequencies incomplete). "
                             "Retry with --resume and a higher --maxiter.")

    written = [out_path]
    if args.free_field:
        stem = out_path.stem
        ff_stem = (stem.replace("p_total_", "p_total_free_field_", 1)
                   if stem.startswith("p_total_") else stem + "_free_field")
        ff_path = out_path.with_name(ff_stem + out_path.suffix)
        write_free_field(positions, doa_grid, freqs, str(ff_path), sources=sources,
                         c=args.c_sound, extra_metadata={**meta, "body_id": f"free_field_{name}",
                                                         "reference_body": name})
        written.append(ff_path)
    if args.sofa:
        from .sofa import write_sofa
        for h5 in written:
            saved = write_sofa(h5, h5.with_suffix(".sofa"))
            print(f"  sofa     : {file_label(saved)}")
    print(f"done ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
