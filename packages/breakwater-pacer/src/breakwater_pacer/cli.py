"""The `breakwater research` commands: PACER archive checks, frozen protocols and the decision report.

`breakwater_qec.cli` calls `add_commands` when this package is installed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from breakwater_pacer import golden
from breakwater_pacer.archive import ENV_VAR, POPULATION_ENV_VAR, find_archive, find_population_export


def _verify(args: argparse.Namespace) -> int:
    archive = find_archive(args.archive)
    if archive is None:
        print(
            f"PACER archive not found. Pass --archive, or set ${ENV_VAR} to a checkout of\n"
            "Noro-Official/lattice-surgery-burst-protection.",
            file=sys.stderr,
        )
        return 2
    population = find_population_export(args.population)
    print(f"archive:    {archive}")
    print(f"population: {population or f'not found (set ${POPULATION_ENV_VAR} to include it)'}")
    failed = 0
    for r in golden.run_all(archive, population):
        mark = "PASS" if r.passed else "FAIL"
        print(
            f"  {mark}  {r.name:<15} {r.compared:>4} quantities recomputed, {len(r.differences)} differences"
        )
        for line in r.differences[: args.show]:
            print(f"        {line}")
        failed += not r.passed
    return 1 if failed else 0


def _regenerate(args: argparse.Namespace) -> int:
    from breakwater_pacer import regenerate

    archive = find_archive(args.archive)
    if archive is None:
        print("PACER archive not found; pass --archive.", file=sys.stderr)
        return 2
    report = regenerate.run(archive.parent / "count_sweep", args.sim, n_events=args.events, alpha=args.alpha)
    print(f"tasks: {len(report.tasks)}, failures new/archived: {report.pooled_new}/{report.pooled_archived}")
    print(f"pooled exact binomial p = {report.pooled_p:.4g}")
    print(
        f"dispersion chi2 = {report.dispersion_chi2:.2f} on {report.dispersion_df} df, p = {report.dispersion_p:.4g}"
    )
    print(
        f"identical histograms: {100 * report.identical_fraction:.0f}% (informational; exact match not expected)"
    )
    print(f"source hashes ok: {report.source_hashes_ok}, mask hashes ok: {report.mask_hashes_ok}")
    for line in report.failures:
        print(f"  FAIL  {line}")
    print("PASS" if report.passed else "FAIL", f"({report.seconds:.0f} s)")
    if args.out:
        from pathlib import Path

        Path(args.out).write_text(report.to_json())
    return 0 if report.passed else 1


def _robustness(args: argparse.Namespace) -> int:
    from pathlib import Path

    from breakwater_pacer import robustness

    archive = find_archive(args.archive)
    if archive is None:
        print("PACER archive not found; pass --archive.", file=sys.stderr)
        return 2
    population = find_population_export(args.population) if args.population else None
    verdicts, crit = robustness.build(archive, population, within_event=args.within_event)
    note = (
        "Includes the d = 13 population study (research-branch data)."
        if population
        else "Built from the public reproducibility package only."
    )
    md = robustness.to_markdown(verdicts, crit, note)
    md += "\n" + robustness.information_markdown(
        robustness.information_interactions(archive, population, within_event=args.within_event)
    )
    results_dir = Path(__file__).resolve().parents[4] / "docs" / "results"
    conf = robustness.confirmatory_markdown(results_dir)
    if conf:
        md += "\n" + conf
    print(md)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        stem = "robustness_map_with_population" if population else "robustness_map"
        (out / f"{stem}.md").write_text(md + "\n")
        (out / f"{stem}.json").write_text(robustness.to_json(verdicts, crit) + "\n")
    return 0


def _coupling(args: argparse.Namespace) -> int:
    from breakwater_pacer.coupling import population_coupling

    export = find_population_export(args.population)
    if export is None:
        print(f"population export not found; pass --population or set ${POPULATION_ENV_VAR}", file=sys.stderr)
        return 2
    print("| pair | tasks | shots | joint failures | expected if independent | ratio | phi (within task) |")
    print("|---|---|---|---|---|---|---|")
    for r in population_coupling(export):
        print(
            f"| {r.label} | {r.tasks} | {r.shots:,} | {r.joint_observed:,} | "
            f"{r.joint_expected_if_independent:,.0f} | {r.ratio:.3f} | {r.phi_within_task:.3f} |"
        )
    return 0


def _rerun_pilot(args: argparse.Namespace) -> int:
    from pathlib import Path

    from breakwater_pacer import rerun

    archive = find_archive(args.archive)
    if archive is None:
        print("PACER archive not found; pass --archive.", file=sys.stderr)
        return 2
    res = rerun.pilot(archive, args.sim, n_events=args.events, shots=args.shots)
    for line in res.failures:
        print(f"  FAIL  {line}")
    if res.rows:
        per = sorted(r.seconds for r in res.rows)
        print(
            f"tasks: {len(res.rows)}, median {per[len(per) // 2]:.1f} s per task at {res.shots} shots, total {res.seconds:.0f} s"
        )
    if args.out:
        Path(args.out).write_text(res.to_json())
    return 0 if res.mask_hashes_ok and not res.failures else 1


def _confirm(args: argparse.Namespace) -> int:
    from pathlib import Path

    from breakwater_pacer import rerun

    protocol = rerun.load_protocol(args.protocol)
    archive = find_archive(args.archive)
    if archive is None:
        print("PACER archive not found; pass --archive.", file=sys.stderr)
        return 2
    count_dir = archive.parent / "count_sweep"
    if args.stage == "events":
        print(rerun.build_event_bank(protocol, count_dir, args.sim, args.events_file))
        return 0
    if args.stage == "shard":
        res = rerun.run_shard(
            protocol, count_dir, args.sim, args.events_file, args.shard, workers=args.workers
        )
        Path(args.out).write_text(json.dumps(res))
        return 0 if res["mask_hashes_ok"] and not res["failures"] else 1
    result = rerun.analyze(
        protocol, sorted(Path(args.shards_dir).glob("*.json")), args.events_file, archive / "quiet_d9.json"
    )
    md = rerun.report_markdown(result)
    print(md)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{protocol['name']}_result.json").write_text(json.dumps(result, indent=1))
    (out / f"{protocol['name']}_result.md").write_text(md)
    return 0 if result["valid"] else 1


def _headroom(args: argparse.Namespace) -> int:
    from breakwater_pacer import headroom as hr

    s = hr.load_stage13(args.stage13)
    r = hr.stage13_risks(s)
    print("| information | Bayes risk | headroom vs syndrome only (SE) |")
    print("|---|---|---|")
    for name in (
        "syndrome_only",
        "perfect_presence",
        "perfect_presence_and_location",
        "full_event",
        "two_witnesses",
    ):
        h = hr.headroom(r, name) if name != "syndrome_only" else None
        extra = f"{h.mean:.2e} ({h.standard_error:.1e})" if h else "—"
        print(f"| {name} | {r[name].mean():.4%} | {extra} |")
    disc = args.discordance if args.discordance is not None else hr.observed_discordance(s)
    check = hr.check_campaign(hr.headroom(r, args.information), args.records, discordance=disc)
    print(f"\ncampaign of {args.records:,} records, information {args.information}: {check.verdict.upper()}")
    print(f"  {check.reason}")
    print(f"  best case needs about {check.records_needed_best_case:,.0f} records")
    return 0


def _campaign(args, kind: str, program: str) -> int:
    from . import campaigns

    if args.step != "analyze" and not args.bundle:
        raise SystemExit("--bundle is required for every step except analyze")
    return campaigns.run_step(
        args.bundle,
        args.out,
        args.step,
        kind,
        program,
        args.pilot,
        args.workers,
        args.limit,
        args.shard,
        args.of,
    )


def _m3(args) -> int:
    return _campaign(args, "m3", "m3")


def _m4(args) -> int:
    return _campaign(args, args.form, args.program)


def _status(args) -> int:
    import json as _json

    from . import campaigns

    rep = campaigns.status(Path(args.out))
    print(_json.dumps(rep, indent=1) if args.json else campaigns.status_text(rep))
    return 0


def _ingest(args) -> int:
    import json as _json

    from . import ingest

    m = ingest.ingest(args.results, args.out, args.recompute, args.open_run, args.hal_run)
    print(_json.dumps({k: (v.get("status") if isinstance(v, dict) else v) for k, v in m.items()}, indent=1))
    return 1 if m["refused"] else 0


def _anchor(args) -> int:
    import json as _json

    from breakwater_qec import physics_ranges

    from .report import _repo_path

    path = Path(args.map) if args.map else _repo_path("docs/results") / "robustness_map.json"
    text = physics_ranges.markdown(_json.loads(path.read_text()))
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text)
    return 0


def _report(args) -> int:
    from .report import build

    text = build(results=args.results, runs=args.runs, ingested=not args.runs).to_markdown()
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text)
    return 0


def add_commands(rsub) -> None:
    """Add every research command to an argparse sub-parser collection."""
    v = rsub.add_parser("verify", help="recompute archived PACER analyses from per-event data")
    v.add_argument("--archive", help="path to the reproducibility repo or its data/p1_archive folder")
    v.add_argument("--population", help="path to the d = 13 population study export (decoder_population_v1)")
    v.add_argument("--show", type=int, default=10, help="differences to print per cohort")
    v.set_defaults(func=_verify)
    m = rsub.add_parser(
        "robustness", help="map where typed protection holds across the archived physical models"
    )
    m.add_argument("--archive", help="path to the reproducibility repo or its data/p1_archive folder")
    m.add_argument("--out", help="folder to write the map as Markdown and JSON")
    m.add_argument("--population", help="include the d = 13 population study export")
    m.add_argument(
        "--within-event",
        default="binomial",
        choices=("binomial", "none"),
        help="within-event resampling (default binomial; none = archived method)",
    )
    m.set_defaults(func=_robustness)
    k = rsub.add_parser("coupling", help="measure shot-level coupling between arms from per-shot records")
    k.add_argument("--population", help="the d = 13 population study export")
    k.set_defaults(func=_coupling)
    pl = rsub.add_parser("rerun-pilot", help="time the five-round arms at a larger shot count (cost pilot)")
    pl.add_argument("--sim", required=True, help="checkout of the PACER research repository")
    pl.add_argument("--archive", help="path to the reproducibility repo or its data/p1_archive folder")
    pl.add_argument("--events", type=int, default=8)
    pl.add_argument("--shots", type=int, default=4096)
    pl.add_argument("--out", help="write the result as JSON")
    pl.set_defaults(func=_rerun_pilot)
    hd = rsub.add_parser("headroom", help="perfect-information headroom and a campaign go/warn/block check")
    hd.add_argument("--stage13", required=True, help="stage-13 information_diagnostic results folder")
    hd.add_argument("--records", type=int, default=8192, help="planned paired records")
    hd.add_argument("--information", default="full_event", help="information set the campaign would add")
    hd.add_argument(
        "--discordance", type=float, help="expected decoder disagreement rate (default: observed)"
    )
    hd.set_defaults(func=_headroom)
    cf = rsub.add_parser("confirm", help="run a frozen confirmatory protocol: events, shard or analyze")
    cf.add_argument("stage", choices=("events", "shard", "analyze"))
    cf.add_argument("--protocol", required=True)
    cf.add_argument("--sim", help="checkout of the PACER research repository (events, shard)")
    cf.add_argument("--archive", help="path to the reproducibility repo or its data/p1_archive folder")
    cf.add_argument("--events-file", required=True)
    cf.add_argument("--shard", type=int, default=0)
    cf.add_argument("--workers", type=int, default=2)
    cf.add_argument("--shards-dir", help="folder of shard JSON files (analyze)")
    cf.add_argument("--out", help="shard JSON file (shard) or output folder (analyze)")
    cf.set_defaults(func=_confirm)
    steps = ("check", "events", "quiet", "blocks", "analyze")
    m3p = rsub.add_parser("m3", help="run or analyse the M3 second-operation study (resumable)")
    m3p.add_argument("step", choices=steps)
    m4p = rsub.add_parser("m4", help="run or analyse the M4 form M3 selected (resumable)")
    m4p.add_argument("step", choices=steps)
    m4p.add_argument("--form", required=True, choices=("fabricate", "sensing"))
    m4p.add_argument("--program", default="m3", help="fabricate-once program (see chain_campaign.PROGRAMS)")
    for p_ in (m3p, m4p):
        p_.add_argument(
            "--bundle", help="folder holding pacer-research/ and lattice-surgery-burst-protection/"
        )
        p_.add_argument("--out", required=True, help="campaign output folder")
        p_.add_argument("--pilot", action="store_true")
        p_.add_argument("--workers", type=int, default=2)
        p_.add_argument("--limit", type=int, default=0, help="run at most this many blocks")
        p_.add_argument("--shard", type=int, default=0, help="run only blocks i with i %% of == shard")
        p_.add_argument("--of", type=int, default=1, help="number of shards")
    m3p.set_defaults(func=_m3)
    m4p.set_defaults(func=_m4)
    st = rsub.add_parser("status", help="progress of M3/M4 runs and which M4 form is unlocked")
    st.add_argument("--out", required=True)
    st.add_argument("--json", action="store_true")
    st.set_defaults(func=_status)
    ig = rsub.add_parser(
        "ingest", help="check certificates in a results tree and regenerate every result page"
    )
    ig.add_argument("results", help="checkout of the results branch (or a folder with its layout)")
    ig.add_argument("--out", help="where to write pages (default: docs/results of this checkout)")
    ig.add_argument("--recompute", action="store_true", help="re-run each certified analysis from its inputs")
    ig.add_argument("--open-run", help="open-model run folder (default: newest under open_model/)")
    ig.add_argument("--hal-run", help="HAL-RISE run folder (default: newest under hal_rise/)")
    ig.set_defaults(func=_ingest)
    an = rsub.add_parser(
        "anchor", help="robustness map restricted to the ranges published measurements support"
    )
    an.add_argument(
        "--map", default=None, help="robustness_map.json (default: docs/results of this checkout)"
    )
    an.add_argument("--out", help="write markdown here (default: print)")
    an.set_defaults(func=_anchor)
    rp = rsub.add_parser("report", help="the decision report, built from stored results only")
    rp.add_argument("--runs", help="folder of M3/M4 run outputs (the runner's OUT), if any")
    rp.add_argument("--out", help="write markdown here (default: print)")
    rp.add_argument("--results", help="stored results folder (default: docs/results of this checkout)")
    rp.set_defaults(func=_report)
    r = rsub.add_parser("regenerate", help="rerun sampled archived tasks through the native PACER simulator")
    r.add_argument(
        "--sim", required=True, help="checkout of the PACER research repository (scripts/, src/, configs/)"
    )
    r.add_argument("--archive", help="path to the reproducibility repo or its data/p1_archive folder")
    r.add_argument("--events", type=int, default=8, help="events sampled from stratum 0, in bank order")
    r.add_argument("--alpha", type=float, default=0.001, help="significance level of each statistical test")
    r.add_argument("--out", help="write the full report as JSON")
    r.set_defaults(func=_regenerate)
