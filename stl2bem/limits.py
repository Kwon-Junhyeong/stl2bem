"""Check a limit on level increases across a fixed set of sampled pressures."""
from __future__ import annotations

from ._limit_state import Survey
from .changes import _matched, _number


def _inputs(before, after, checks):
    inputs = [before, after]
    for p, q in checks:
        inputs.extend([p, q])
    if len(inputs) == 2:
        raise ValueError("a limit requires at least one additional pair of tables")
    return inputs


def _chief(tables):
    """Return one pair of flags per level. Preserve missing information."""
    import numpy as np

    def flag(t):
        value = t.attrs.get("use_chief")
        if t.attrs.get("formulation") == "chief" and isinstance(value, (bool, np.bool_)):
            return bool(value)
        return None

    return [[flag(a), flag(b)] for a, b in zip(tables[::2], tables[1::2])]


def check_limits(before, after, *, checks, limit_db, floor=0., max_shift=0.,
                 microphone=None, reference=None):
    """Check a one-sided increase limit on every stored microphone, source and frequency.

    Parameters
    ----------
    before, after : Table or path
        Complete pressure tables in a common frame. Use identical sample axes.
    checks : iterable of pairs
        At least one additional pair of complete tables for the same designs
        on different meshes, in before, after order.
    limit_db : float
        Largest allowed increase in dB, nonnegative. Decreases are allowed.
    floor : float, optional
        A magnitude at or below this floor in any table makes that sample weak.
    max_shift : float, optional
        Allowed displacement between any two microphone positions in metres.
    microphone, reference : int, optional
        One-based microphone rows. Select one microphone or test them all.
        With a reference, exclude that row and test changes in each pressure
        ratio to it. Compute the ratio within each table before combining
        meshes. Apply the floor to both original pressures.

    Returns
    -------
    dict
        Overall status and a microphones list with counts and examples.
        A violation has a lower endpoint strictly above the limit. Within
        requires every upper endpoint to be at or below it. Otherwise the
        answer is unresolved. A weak sample prevents a within result.
        The largest increase is the largest observed cross-mesh change,
        before expansion. It is omitted if any sample at that point is weak.
        The use_chief list gives before and after flags by mesh level, or
        None for unknown settings and other formulations.

    Notes
    -----
    At each sample, take the range of all after versus before changes and extend
    each end by one range width, as in design_changes. Only the sampled grid
    is tested. The endpoints do not bound mesh error or intervening frequencies.
    """
    inputs = _inputs(before, after, checks)
    limit = _number(limit_db, "limit_db")
    floor = _number(floor, "floor")
    shift = _number(max_shift, "max_shift")
    with _matched(inputs, None, shift) as (tables, displacement, samples):
        survey = Survey(tables[0], len(inputs) // 2, limit, floor, displacement, extending=False,
                        microphone=microphone, reference=reference)
        for k, (_, values) in enumerate(samples):
            survey.record(k, values)
        return dict(survey.summary("all", "high"), use_chief=_chief(tables))


def refine_limits(before, after, *, checks, meshes, directory, limit_db, floor=0.,
                  goal="each", order="high", max_checks=None, check_frequencies=None,
                  resume=False, budget_mb=128., microphone=None, reference=None,
                  batch_size=None):
    """Recheck a sampled increase limit on one additional pair of rigid meshes.

    Parameters
    ----------
    before, after : path
        Complete HDF5 tables from a fixed-point design study. Use increasing
        positive frequencies and a common frame with no recentering.
    checks : iterable of pairs of paths
        Additional complete pairs of HDF5 files, at least one. Retain every
        earlier level. Each table must use a distinct mesh.
    meshes : pair of Mesh
        Finer before and after models of the same designs. Each must have more
        panels than all earlier levels of that design. Verify units and shape.
    directory : path
        New directory for complete pairs of HDF5 tables, or a trusted directory
        from a previous call when resuming. Use one writer at a time.
    limit_db, floor : float
        One-sided increase limit and weak-signal floor as in check_limits.
    goal : {"each", "any", "all"}, optional
        Stop at an answer per microphone, a single overall answer, or after
        solving every frequency. Even a finished check can be unresolved.
    order : {"high", "coverage"}, optional
        Try higher frequencies first or prioritize frequencies that can
        affect more microphones, breaking ties by higher frequency. For all,
        solve in increasing order.
    max_checks : int, optional
        Maximum number of new frequency pairs in this call. Zero reports
        what would be checked next. By default run until the goal is met.
    check_frequencies : array_like, optional
        Solve only these frequencies in this call, even if the goal has been
        met. Skip completed pairs. Use instead of max_checks to revisit a
        specific observation before continuing with the chosen goal.
    batch_size : int, optional
        Save at most this many new frequency pairs at a time. With goal
        "all" or explicit frequencies, the default is one batch for the
        whole request. Adaptive checks save each frequency separately.
        On interruption only the unfinished batch needs to be repeated.
    resume : bool, optional
        Validate and reuse completed pairs. Thresholds, goal, order and
        budget can change. Decisions are computed again from the pressures.
    budget_mb : float, optional
        Assembly workspace in MiB, excluding solver matrices and table data.
    microphone, reference : int, optional
        Test one row or use pressure ratios as in check_limits. All microphones
        remain in the output tables. You can change the selection on resume.

    Returns
    -------
    dict
        As in check_limits with previous decisions, counts of withdrawn
        violations and the list of newly computed or reused batches.
        A pending answer needs further solves. Finished refers to the goal,
        complete to coverage of the entire grid on the new meshes.

    Notes
    -----
    Adding levels can only widen the extended range or turn a sample weak.
    Only an earlier violation can still violate. A within result always
    requires complete coverage. A previous unresolved answer stays unresolved.
    The CPU direct solves use near integration and choose interior points
    from the highest frequency of the original grid. As in check_design,
    results need independent checks for convergence.
    """
    import numpy as np

    from ._inputs import positive_count, workspace_mb
    from ._limit_files import Refinement
    from .analysis import Table
    from .study import _selection

    inputs = _inputs(before, after, checks)
    if any(isinstance(t, Table) for t in inputs):
        raise ValueError("use saved HDF5 tables for refinement")
    if goal not in ("any", "each", "all"):
        raise ValueError("goal must be any, each or all")
    if order not in ("high", "coverage"):
        raise ValueError("order must be high or coverage")
    if not isinstance(resume, (bool, np.bool_)):
        raise ValueError("resume must be a boolean")
    limit = _number(limit_db, "limit_db")
    floor = _number(floor, "floor")
    budget = workspace_mb(budget_mb)
    if batch_size is not None:
        batch_size = positive_count(batch_size, "batch_size")
    with _matched(inputs, None, 0.) as (tables, shift, samples):
        requested = _selection(tables[0].freqs, max_checks, check_frequencies)
        survey = Survey(tables[0], len(tables) // 2 + 1, limit, floor, shift, extending=True,
                        microphone=microphone, reference=reference)
        work = Refinement(directory, tables, meshes, budget, resume=resume)
        for k, (hz, values) in enumerate(samples):
            survey.candidates[:, k] = survey.initial.add(hz, values)
            work.update(*values)
        work.open(survey, resume)
        reused = int(survey.checked.sum())
        left = len(requested)
        if check_frequencies is not None:
            pending = requested[~survey.checked[requested]]
            if len(pending):
                work.solve(pending, survey, batch_size)
            left = 0
        while left:
            options = survey.remaining(goal, order)
            if not len(options):
                break
            selection = options[:left if goal == "all" else 1]
            work.solve(selection, survey, batch_size)
            left -= len(selection)
        chief = _chief(tables) + [[bool(len(points)) for points in work.interior]]
        return dict(survey.summary(goal, order), batches=work.batches, reused=reused,
                    use_chief=chief)


def _print_summary(result):
    from ._inputs import axis_value

    def location(item):
        text = (f"{axis_value(item['frequency_hz'])} Hz, source {item['source']}"
                f", azimuth {item['azimuth_deg']:g} deg, elevation {item['elevation_deg']:g} deg")
        if item["distance_m"] is not None:
            text += f", distance {axis_value(item['distance_m'])} m"
        return text

    def endpoint(db):
        rounded = f"{db:.8g}"
        return rounded if float(rounded) > result["limit_db"] else axis_value(db)

    n = len(result["checked_hz"])
    total = n + len(result["unchecked_hz"])
    sources = "source" if result["sources"] == 1 else "sources"
    if result["reference"] is not None:
        print(f"Pressure ratios relative to microphone {result['reference']}")
    print(f"Increase limit {axis_value(result['limit_db'])} dB: {result['status']}")
    print(f"Checked {n} of {total} frequencies on all {result['pairs']} mesh pairs,"
          f" {result['sources']} {sources} per frequency.")
    for row in result["microphones"]:
        text = f"Mic {row['microphone']}: {row['status']}"
        witness = row["witness"]
        if witness:
            text += (f" at {location(witness)}"
                     f" (lower endpoint {endpoint(witness['lower_db'])} dB)")
        elif row["status"] == "unresolved":
            sample = row["ambiguity"] or row.get("previous_ambiguity")
            if sample:
                which = "earlier meshes, " if not row["ambiguity"] else ""
                text += f" ({which}{location(sample)}"
                if sample["weak"]:
                    text += ", weak pressure)"
                else:
                    upper = endpoint(sample["upper_db"])
                    text += (f", observed {sample['min_db']:.8g} to {sample['max_db']:.8g} dB"
                             f", expanded upper endpoint {upper} dB)")
        if row.get("withdrawn"):
            text += f", {row['withdrawn']} earlier violations withdrawn"
        print(text)
    if result["next_hz"] is not None:
        print(f"Next check: {axis_value(result['next_hz'])} Hz.")
    if not result["complete"]:
        print("Partial coverage. No full-grid counts or maximum.")
    missing = [str(i + 1) for i, pair in enumerate(result["use_chief"]) if False in pair]
    if missing:
        print("No CHIEF points on one or both meshes of pair(s) " + ", ".join(missing) + ".")
    print("Applies only to the sampled pressures. Check mesh and frequency spacing separately.")


def main(argv=None):
    """Summarize stored pairs or check an additional pair of rigid bodies.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments following the limits command.

    Returns
    -------
    int
        Zero if the check completed, including violations and partial results.
    """
    import argparse
    import json
    from pathlib import Path

    from .changes import _open_pressure
    from .simulation import model_mesh

    parser = argparse.ArgumentParser("stl2bem limits", description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--check", type=Path, nargs=2, action="append", required=True,
                        metavar=("BEFORE", "AFTER"), help="another complete HDF5 pair (repeatable)")
    parser.add_argument("--limit-db", type=float, required=True, help="largest allowed increase")
    parser.add_argument("--floor", type=float, default=0., help="minimum usable magnitude")
    parser.add_argument("--mic", type=int, help="test only this microphone (one-based)")
    parser.add_argument("--reference", type=int, help="test ratios to this microphone (one-based)")
    parser.add_argument("--json", action="store_true", help="write the full summary to stdout")
    add = parser.add_argument_group("recheck on finer meshes")
    add.add_argument("--refine", type=Path, nargs=2, metavar=("BEFORE", "AFTER"),
                     help="STL or STEP models of the same designs")
    add.add_argument("--edge", type=float, help="STL edge limit or STEP target in model units")
    add.add_argument("--units", choices=("m", "cm", "mm"))
    add.add_argument("--max-triangles", type=int, help="panel limit per mesh")
    add.add_argument("--out", type=Path, help="directory for new pairs")
    add.add_argument("--resume", action="store_true", help="reuse complete pairs in --out")
    add.add_argument("--batch-size", type=int, help="maximum frequencies saved together")
    add.add_argument("--goal", choices=("each", "any", "all"),
                     help="answer per microphone (default), overall, or solve all")
    add.add_argument("--order", choices=("high", "coverage"),
                     help="prefer high frequencies (default) or more microphones")
    selection = add.add_mutually_exclusive_group()
    selection.add_argument("--max-checks", type=int, help="new frequency pairs, zero for a preview")
    selection.add_argument("--check-frequencies", type=float, nargs="+",
                           help="only solve these frequencies in this call")
    add.add_argument("--budget-mb", type=float, help="assembly workspace in MiB")
    args = parser.parse_args(argv)
    options = dict(checks=args.check, limit_db=args.limit_db, floor=args.floor,
                   microphone=args.mic, reference=args.reference)
    if args.refine is None:
        settings = (args.edge, args.units, args.max_triangles, args.out, args.goal, args.order,
                    args.max_checks, args.check_frequencies, args.budget_mb, args.batch_size)
        if any(x is not None for x in settings) or args.resume:
            parser.error("recheck options require --refine")
        result = check_limits(args.before, args.after, **options)
    else:
        if args.edge is None or args.units is None or args.out is None:
            parser.error("--refine requires --edge, --units and --out")
        if args.out.exists() and not args.resume:
            parser.error("--out exists. Choose a new directory or resume with --resume.")
        with _open_pressure(args.before) as (base, _):
            c = float(base.attrs.get("c_sound", 343.))
            highest = float(max(base.freqs))

        def body(path):
            suffix = path.suffix.lower()
            if suffix not in (".stl", ".step", ".stp"):
                parser.error("use STL or STEP models")
            return model_mesh(path, units=args.units, recenter="none", exterior_only=True,
                              target_edge=None if suffix == ".stl" else args.edge,
                              max_edge=args.edge if suffix == ".stl" else None, c=c,
                              f_max=highest, max_triangles=args.max_triangles)

        result = refine_limits(args.before, args.after, **options,
                               meshes=tuple(map(body, args.refine)), directory=args.out,
                               resume=args.resume, max_checks=args.max_checks,
                               batch_size=args.batch_size,
                               check_frequencies=args.check_frequencies,
                               goal=args.goal or "each", order=args.order or "high",
                               budget_mb=128. if args.budget_mb is None else args.budget_mb)
    if args.json:
        print(json.dumps(result, allow_nan=False))
    else:
        _print_summary(result)
    return 0
