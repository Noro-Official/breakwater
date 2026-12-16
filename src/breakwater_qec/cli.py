"""Breakwater command line: burst exposure, reliability, burst fitting, benchmarks and result certificates. PACER research workflows are under `breakwater research`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from breakwater_qec import golden
from breakwater_qec.archive import ENV_VAR, POPULATION_ENV_VAR, find_archive, find_population_export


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
    from breakwater_qec import regenerate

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

    from breakwater_qec import robustness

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
    results_dir = Path(__file__).resolve().parents[2] / "docs" / "results"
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
    from breakwater_qec.coupling import population_coupling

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

    from breakwater_qec import rerun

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
    import json
    from pathlib import Path

    from breakwater_qec import rerun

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
    from breakwater_qec import headroom as hr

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


def _exposure(args) -> int:
    from . import operations as ops

    names = tuple(args.operation or ("cnot", "parity2", "parity3", "parity4"))
    ds = tuple(args.distance or (9, 13))
    text = ops.report_markdown(names, ds, args.w)
    if args.annotation:
        Path(args.annotation).write_text(ops.builtin(names[0], ds[0]).to_json())
    if args.out:
        Path(args.out).write_text(text + "\n")
    else:
        print(text)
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


def _presets(args) -> int:
    from . import burst_presets

    print(burst_presets.table())
    for p in burst_presets.PRESETS.values():
        print(f"\n{p.name}: {p.description}")
        for n in p.notes:
            print(f"  - {n}")
    return 0


from .burst_reliability import parse_duration as _duration  # noqa: E402
from .burst_reliability import parse_quantity as _quantity  # noqa: E402


def _run(args) -> int:
    from . import api

    try:
        r = api.run(args.spec)
    except api.SpecError as e:
        raise SystemExit(f"experiment: {e}") from None
    if args.out:
        out = r.save(args.out)
        print(f"wrote {out} ({', '.join(sorted(p.name for p in out.iterdir()))})")
    print(r.report())
    return 0


def _new(args) -> int:
    from . import api

    print(json.dumps(api.template(args.task), indent=1))
    return 0


def _reliability(args) -> int:
    from . import burst_presets
    from .burst_reliability import Chip, compare, to_markdown

    cycle = args.cycle_time_us * 1e-6
    if args.preset:
        rate = burst_presets.bursts_per_round(args.preset, cycle, args.area_cm2) / cycle
    elif args.rate:
        rate = _quantity(args.rate, "rate")
    else:
        raise SystemExit("give --rate or --preset")
    designs = dict(d.split("=", 1) for d in args.design) if args.design else {"design": args.burst_failure}
    if any(v is None for v in designs.values()):
        raise SystemExit("give --burst-failure or one or more --design NAME=FAILURE")
    chips = {
        k: Chip(cycle, rate, _quantity(v, "prob"), _quantity(args.background, "prob"), args.flagged)
        for k, v in designs.items()
    }
    T = _duration(args.duration)
    print(to_markdown(compare(chips, T, seed=args.seed), target=args.target, chips=chips))
    return 0


def _power(args) -> int:
    from . import power

    if args.what == "ratio":
        n = power.shots_for_ratio(args.p_a, args.p_b, args.alpha, args.power)
        r = power.ratio_power(args.p_a, args.p_b, n, args.alpha)
        print(
            f"{n} shots per arm resolve a ratio of {r['ratio']:.3g} with power {r['power']:.2f} at level "
            f"{args.alpha} (expected interval {r['expected_interval'][0]:.3g} to {r['expected_interval'][1]:.3g}; "
            f"about {r['expected_failures'][0]:.0f} and {r['expected_failures'][1]:.0f} failures). "
            "Independent arms; decoding both arms on the same shots needs fewer."
        )
    elif args.what == "rate":
        r = power.exposure_for_rate(args.rate, args.rel_width)
        print(
            f"{r['events']} bursts give a rate to within ±{args.rel_width:.0%} (95%); at {args.rate:.3g} per "
            f"{args.unit} that takes {r['exposure']:.3g} {args.unit}s."
        )
    else:
        r = power.events_for_holdout(args.tau_ratio, args.power, sims=args.sims)
        for t in r["tried"]:
            print(f"{t['per_half']} bursts per half: power {t['power']:.2f}")
        print(
            "not reached in the candidates tried"
            if r["per_half"] is None
            else f"{r['total_events']} bursts in all ({r['per_half']} per half) catch a decay time off by "
            f"{args.tau_ratio}x with power >= {args.power} (synthetic events: 15% scatter in decay time)."
        )
    return 0


def _fit_bursts(args) -> int:
    import json as _json

    import stim

    from . import burst_fit

    c = stim.Circuit.from_file(args.circuit)
    chunks = (
        burst_fit.iter_b8(args.events, c.num_detectors)
        if args.events.endswith(".b8")
        else burst_fit.iter_01(args.events)
    )
    s = burst_fit.fit(
        c,
        chunks,
        cycle_time_s=args.cycle_time_us * 1e-6 if args.cycle_time_us else None,
        unit_mm=args.unit_mm,
    )
    text = _json.dumps(s, indent=1, default=float)
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text)
    return 0


def _monitor(args) -> int:
    import json as _json

    from . import monitoring

    if args.synthetic:
        rec = monitoring.synthetic(seed=args.seed)
    elif args.record:
        rec = monitoring.load(
            args.record,
            round_time_s=args.round_time_us * 1e-6 if args.round_time_us else None,
            coords=args.coords,
            sensors=args.sensors,
            mode=args.mode,
        )
    else:
        print("give a monitoring record, or --synthetic", file=sys.stderr)
        return 2
    cat = monitoring.find(
        rec,
        z=args.z,
        window=args.window,
        affected_z=args.affected_z,
        coincidence_s=args.coincidence_us * 1e-6,
    )
    print(cat.report())
    if args.cycle_time_us:
        p = cat.to_preset()
        print(f"As a preset for a circuit with a {args.cycle_time_us:g} us cycle:")
        print(_json.dumps({k: v for k, v in vars(p).items() if k not in ("sources",)}, indent=1, default=str))
        if cat.bursts:
            print(f"peak flip probability per cycle: {cat.flip_per_cycle(args.cycle_time_us * 1e-6):.4g}")
    if args.out:
        print(f"wrote {cat.save(args.out)}")
    return 0


def _ingest(args) -> int:
    import json as _json

    from . import ingest

    m = ingest.ingest(args.results, args.out, args.recompute, args.open_run, args.hal_run)
    print(_json.dumps({k: (v.get("status") if isinstance(v, dict) else v) for k, v in m.items()}, indent=1))
    return 1 if m["refused"] else 0


def _bench_run(args) -> int:
    import json as _json

    from .open_model import benchmark

    r = benchmark.run(args.policy, args.out, args.tier, args.split, args.scenario)
    print(_json.dumps(r["headline"], indent=1))
    return 0


def _bench_run_decoder(args) -> int:
    import json as _json

    from .open_model import benchmark

    r = benchmark.run_decoder(args.decoder, args.out, args.tier, args.split, args.scenario)
    print(_json.dumps(r["headline"], indent=1))
    return 0


def _bench_validate(args) -> int:
    import json as _json

    from .open_model import benchmark

    v = benchmark.validate(args.run)
    print(_json.dumps(v, indent=1))
    return 0 if v["valid"] else 1


def _bench_leaderboard(args) -> int:
    from .open_model import benchmark

    print(benchmark.leaderboard(args.runs))
    return 0


def _bench_table(args) -> int:
    from .open_model import benchmark

    print(benchmark.table(args.runs))
    return 0


def _certify(args) -> int:
    from . import certify

    c = certify.certify(args.folder, args.kind, recompute=not args.no_recompute)
    print(f"certified {len(c['files'])} files; chain root {c['chain_root']}")
    return 0


def _check_cert(args) -> int:
    import json as _json

    from . import certify

    r = certify.verify(args.folder, recompute=args.recompute)
    print(_json.dumps(r, indent=1))
    return 0 if r["valid"] else 1


def _anchor(args) -> int:
    import json as _json

    from . import physics_ranges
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


def _hal_rise(args) -> int:
    from .hal_rise import sweep

    try:
        sweep.main(
            args.layouts,
            args.out,
            require_routed=args.require_routed,
            common_grid=args.common_grid,
            grid_divisions=args.grid_divisions,
        )
    except ValueError as exc:
        print(f"HAL-RISE: {exc}", file=sys.stderr)
        return 2
    print(f"wrote HAL-RISE sweep and fixed-budget comparison to {args.out}")
    return 0


# PACER research commands live under `breakwater research`; the bare names keep working for existing scripts.
RESEARCH_COMMANDS = frozenset(
    (
        "verify",
        "robustness",
        "coupling",
        "rerun-pilot",
        "headroom",
        "confirm",
        "m3",
        "m4",
        "status",
        "ingest",
        "anchor",
        "report",
        "regenerate",
    )
)


def _hold_plan(args: argparse.Namespace) -> int:
    from breakwater_qec import hold

    sched = hold.HoldScheduler(args.distance, hold=args.hold)
    burst = hold.BurstConditions(args.amplitude, args.tau, args.q_phi)
    onset = args.onset
    print(sched.standard.timeline(args.tau, onset))
    print(sched.held.timeline(args.tau, onset))
    std, held = (
        sched.standard.excess_at_xx_start(args.tau, onset),
        sched.held.excess_at_xx_start(args.tau, onset),
    )
    print(f"XX merge starts at {held:.2f} of the peak burst excess with the hold, {std:.2f} without")
    c = hold.cost(args.distance, args.hold, args.bursts_per_minute, args.false_triggers, args.cycle_us)
    print(
        f"cost: +{c.rounds_added} rounds per held CNOT ({c.duration_ratio:.2f}x its duration; {c.note}); "
        f"{c.runtime_fraction:.2g} of runtime at {args.bursts_per_minute:g} bursts/min and "
        f"{args.false_triggers:g} false triggers per burst"
    )
    print(hold.regime(args.distance, burst, args.hold).report())
    return 0


def _hold_reproduce(args: argparse.Namespace) -> int:
    from breakwater_qec import hold

    r = hold.flagship(replicates=args.replicates, seed=args.seed)
    print(r.report())
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "hold_flagship.json").write_text(json.dumps(r.to_dict(), indent=1, default=str) + "\n")
        (out / "hold_flagship.md").write_text(r.report() + "\n")
        if args.plot:
            r.plot(str(out / "hold_flagship.png"))
        print(f"wrote {out}")
    elif args.plot:
        print("--plot needs --out", file=sys.stderr)
        return 2
    return 0 if r.passed else 1


def _hold_rerun(args: argparse.Namespace) -> int:
    from breakwater_qec import hold

    try:
        r = hold.rerun(args.distance, args.impact, args.simulator, alpha=args.alpha)
    except (FileNotFoundError, ModuleNotFoundError) as e:
        print(e, file=sys.stderr)
        return 2
    print(r.report())
    if args.out:
        Path(args.out).write_text(
            json.dumps(
                {k: v for k, v in r.__dict__.items() if k != "cells"}
                | {"cells": [c.__dict__ for c in r.cells], "passed": r.passed},
                indent=1,
            )
            + "\n"
        )
    return 0 if r.passed else 1


def _hold_assess(args: argparse.Namespace) -> int:
    from breakwater_qec.hold import own_data as od

    per: int | None
    if args.synthetic:
        counts, per = od.synthetic_counts(seed=args.seed), 80
    elif args.events:
        counts, per = od.load_counts(args.events, circuit=args.circuit, fmt=args.format)
    else:
        print(
            "give --events FILE (with --circuit for Stim detection events), or --synthetic", file=sys.stderr
        )
        return 2
    per = args.detectors_per_round or per
    if not per:
        print("--detectors-per-round is needed for a plain counts file", file=sys.stderr)
        return 2
    quiet = od.load_counts(args.quiet, circuit=args.circuit, fmt=args.format)[0] if args.quiet else None
    replay = (
        False
        if args.no_replay
        else od.ReplayConfig(
            distance=args.distance,
            hold=args.hold,
            p=args.p,
            shots=args.shots,
            max_bursts=args.max_bursts,
            length_mm=args.length_mm,
            q_phi=args.q_phi,
        )
    )
    a = od.assess(
        counts,
        per,
        quiet=quiet,
        distance=args.distance,
        hold=args.hold,
        max_false_trigger=args.false_trigger,
        replay=replay,
        z=args.z,
        progress=lambda i, n: print(f"  replayed burst {i}/{n}", file=sys.stderr, flush=True),
    )
    print(a.report())
    if args.out:
        od.save(a, args.out)
        print(f"wrote {args.out}")
    return 0


def _hold_decoders(args: argparse.Namespace) -> int:
    from breakwater_qec.hold import decoders as hd
    from breakwater_qec.hold.own_data import ReplayConfig

    cfg = ReplayConfig(
        distance=args.distance,
        hold=args.hold,
        p=args.p,
        shots=args.shots,
        length_mm=args.length_mm,
        q_phi=args.q_phi,
    )
    if args.assessment:
        bursts = json.loads(Path(args.assessment).read_text())["bursts"]
        pe = [(b["tau_rounds"], b["peak_excess"]) for b in bursts if b.get("tau_rounds")][: args.max_bursts]
    else:
        pe = [(args.tau, args.peak_excess)] * args.bursts
    if not pe:
        print("no bursts with a fitted decay time", file=sys.stderr)
        return 2
    r = hd.compare(
        args.decoder or ["D0"],
        peak_excess=pe,
        config=cfg,
        progress=lambda i, n: print(f"  burst {i}/{n}", file=sys.stderr, flush=True),
    )
    print(r.report())
    if args.out:
        Path(args.out).write_text(json.dumps(r.to_dict(), indent=1, default=float) + "\n")
    return 0


def _hold_sweep(args: argparse.Namespace) -> int:
    from breakwater_qec.hold.sweep import sweep, t6

    holds = [int(x) for x in args.holds.split(",") if x.strip()]
    r = sweep(
        args.distance,
        holds,
        p=args.p,
        shots=args.shots,
        basis=args.basis,
        report_channel=None if args.no_report_channel else t6,
        correlated=not args.uncorrelated,
        seed=args.seed,
    )
    print(r.table())
    if args.out:
        from dataclasses import asdict

        out = asdict(r)
        out["provenance"] = _sweep_provenance(args)
        Path(args.out).write_text(json.dumps(out, indent=1, default=str) + "\n")
    return 0


def _sweep_provenance(args: argparse.Namespace) -> dict:
    """What a `hold sweep` result needs to be rerun: command, seeds, versions and where it ran."""
    import platform
    import time

    from breakwater_qec import __version__
    from breakwater_qec.certify import _commit

    versions: dict[str, str | None] = {"breakwater_qec": __version__, "python": platform.python_version()}
    for mod in ("numpy", "scipy", "stim", "pymatching"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            versions[mod] = None
    cmd = f"breakwater hold sweep -d {args.distance} --holds {args.holds} --p {args.p!r} --shots {args.shots}"
    cmd += f" --basis {args.basis} --seed {args.seed}"
    if args.no_report_channel:
        cmd += " --no-report-channel"
    if args.uncorrelated:
        cmd += " --uncorrelated"
    return {
        "command": cmd,
        "seed": args.seed,
        "seed_rule": "arm k samples with seed + k: standard A k = 0; hold i (0-based): B 1 + 2i, C 2 + 2i",
        "model": "breakwater open-model CNOT (operations.cnot), not PACER V14's simulator",
        "versions": versions,
        "commit": _commit(),
        "platform": platform.platform(),
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _hold_need(args: argparse.Namespace) -> int:
    from breakwater_qec.theory.planner import required_hold, seam_dead_time
    from breakwater_qec.theory.tracks import RecoveryProfile

    if args.profile == "t6":
        prof = RecoveryProfile.v14_t6()
    elif args.profile == "exponential":
        prof = RecoveryProfile.exponential(args.q0, args.tau, args.t0)
    else:
        prof = RecoveryProfile.power(args.c, args.beta, args.tau, args.b0)
    m = args.tracks or args.distance + 1
    for eps in args.eps:
        print(required_hold(prof, m, eps).report())
    if args.p_seam:
        dt = seam_dead_time(args.p_seam, args.tau, m)
        print(
            f"hidden seam faults at {args.p_seam:g} per pair per round add about {dt.fit:.0f} rounds "
            f"(closed form {dt.closed_form:.0f}); {dt.note}"
        )
    return 0


def _hold_confirm(args: argparse.Namespace) -> int:
    from breakwater_qec.hold import confirm as hc

    if args.step == "protocol":
        print(hc.protocol_bytes().decode().rstrip())
        print(f"\nprotocol sha256 {hc.protocol_sha256()}")
        print(f"driver   sha256 {hc.driver_sha256()}")
        return 0
    if args.step == "timing":
        t = hc.timing(hc.Simulator(args.simulator), args.distance or 17, args.timing_shots)
        print(
            f"d = {t['distance']}: setup {t['setup_s'] / 60:.1f} min, {t['seconds_per_shot'] * 1e3:.2f} ms/shot, "
            f"{t['impact_minutes']:.1f} min per impact, {t['distance_cpu_hours']:.1f} CPU-hours for the distance"
        )
        return 0
    out = Path(args.out)
    if args.step == "analyze":
        r = hc.analyze(out)
        lam = r["lambda"]
        for k in ("held", "normal"):
            lo, hi = lam[k]["lambda_95pct"]
            print(f"Lambda {k:6s} {lam[k]['lambda']:.2f} [{lo:.2f}, {hi:.2f}]")
        lo, hi = lam["held_over_normal"]["ratio_95pct"]
        print(f"held / normal {lam['held_over_normal']['ratio']:.2f} [{lo:.2f}, {hi:.2f}]")
        print(f"rule {r['decision_rule']}: {r['verdict']}")
        return 0
    if not args.registered:
        print("--registered COMMIT is required: the main commit that carries this protocol", file=sys.stderr)
        return 2
    try:
        reg = hc.check_registration(args.registered)
    except hc.NotRegistered as e:
        print(f"not registered: {e}", file=sys.stderr)
        return 2
    sim = hc.Simulator(args.simulator)
    if args.step == "select":
        r = hc.select(out, reg, sim)
        for d, v in r["per_distance"].items():
            print(f"d = {d}: max |log10 dose gap| {v['max_abs_log10_dose_gap']:.3f}")
        return 0
    if args.distance is None:
        print("run needs --distance", file=sys.stderr)
        return 2
    part, parts = (int(x) for x in args.shard.split("/"))
    st = hc.run(out, reg, sim, args.distance, part - 1, parts, args.max_minutes)
    print(
        f"d = {args.distance} shard {part}/{parts}: {len(st['rows'])} impacts done, complete={st['complete']}"
    )
    return 0


def _hold_followup(args: argparse.Namespace) -> int:
    from breakwater_qec.hold import followup as hf

    st = args.study
    if args.step == "protocol":
        print(hf.protocol_bytes(st).decode().rstrip())
        print(f"\nprotocol sha256 {hf.protocol_sha256(st)}")
        print(f"driver   sha256 {hf.driver_sha256()}")
        return 0
    if args.step == "timing":
        t = hf.timing(hf.Simulator(args.simulator), st, args.distance or 9, args.timing_shots)
        print(
            f"d = {t['distance']}: setup {t['setup_s'] / 60:.1f} min, {t['seconds_per_shot'] * 1e3:.2f} ms/shot, "
            f"{t['impact_minutes']:.1f} min per impact, {t['distance_cpu_hours']:.1f} CPU-hours for the distance"
        )
        return 0
    out = Path(args.out or f"hold_{st}")
    if args.step == "analyze":
        r = hf.analyze(st, out)
        summary = {k: v for k, v in r.items() if k not in ("event_records",)}
        print(json.dumps(summary, indent=1, default=float))
        return 0
    if not args.registered:
        print("--registered COMMIT is required: the main commit that carries this protocol", file=sys.stderr)
        return 2
    try:
        reg = hf.check_registration(st, args.registered)
    except hf.NotRegistered as e:
        print(f"not registered: {e}", file=sys.stderr)
        return 2
    if args.distance is None:
        print(f"{args.step} needs --distance", file=sys.stderr)
        return 2
    sim = hf.Simulator(args.simulator)
    if args.step == "calibrate":
        if st != "trigger":
            print("only the trigger study has a calibration step", file=sys.stderr)
            return 2
        c = hf.calibrate(st, out, reg, sim, args.distance, args.basis)
        print(
            f"d = {args.distance} {args.basis}: threshold {c['threshold']}, quiet false trigger {c['quiet_false_trigger_per_gate']:.4f}"
        )
        return 0
    part, parts = (int(x) for x in args.shard.split("/"))
    s = hf.run(st, out, reg, sim, args.distance, part - 1, parts, args.max_minutes)
    print(
        f"{st} d = {args.distance} shard {part}/{parts}: {len(s['rows'])} impacts done, complete={s['complete']}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="breakwater", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")
    research = sub.add_parser(
        "research",
        help="PACER research workflows: archive verification, frozen protocols and the decision report",
        description="Commands that reproduce and extend PACER's own studies. Most need PACER's archived data "
        "(BREAKWATER_PACER_ARCHIVE) and some need its private simulator. Each also runs without the "
        "'research' prefix, for scripts written before v0.12.",
    )
    rsub = research.add_subparsers(dest="research_command", required=True, metavar="command")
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
    ex = sub.add_parser("exposure", help="static exposure maps of annotated lattice-surgery operations")
    ex.add_argument("--operation", action="append", help="cnot, parity2, parity3, ... (default: all four)")
    ex.add_argument("--distance", type=int, action="append", help="code distance (default: 9 and 13)")
    ex.add_argument("--w", type=int, default=5, help="typed band width")
    ex.add_argument("--annotation", help="write the annotation JSON of the first operation and distance here")
    ex.add_argument("--out", help="write the markdown report here")
    ex.set_defaults(func=_exposure)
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
    pr = sub.add_parser("presets", help="published burst presets, in physical units, with sources")
    pr.set_defaults(func=_presets)
    rn = sub.add_parser("run", help="run an experiment file (JSON or YAML) and write its result bundle")
    rn.add_argument("spec")
    rn.add_argument("--out", help="write the result bundle here")
    rn.set_defaults(func=_run)
    nw = sub.add_parser("new", help="print a starting experiment file for a task")
    nw.add_argument(
        "task",
        choices=[
            "exposure",
            "reliability",
            "plan",
            "burst_failure",
            "diagnose",
            "optimize",
            "decide",
            "sensitivity",
            "compare_decoders",
            "stress_test",
            "diagnose_archive",
            "streaming_benchmark",
        ],
    )
    nw.set_defaults(func=_new)
    rl = sub.add_parser("reliability", help="probability a computation survives bursts and background errors")
    rl.add_argument("--cycle-time-us", type=float, required=True)
    rl.add_argument("--duration", required=True, help="e.g. 3600, 10min, 1h, 2d")
    rl.add_argument("--rate", help="bursts per second: a number, or EVENTS/SECONDS as measured")
    rl.add_argument("--preset", help="take the burst rate from a published preset (breakwater presets)")
    rl.add_argument("--area-cm2", type=float, help="chip area, for presets that give a rate per area")
    rl.add_argument("--burst-failure", help="P(logical failure | one burst): a number or FAILURES/TRIALS")
    rl.add_argument("--design", action="append", help="NAME=FAILURE, repeatable, to compare layouts")
    rl.add_argument(
        "--background", default="0", help="logical error rate per round: a number or FAILURES/ROUNDS"
    )
    rl.add_argument("--flagged", type=float, default=0.0, help="share of burst failures that are detected")
    rl.add_argument("--target", type=float, default=0.99, help="P(success) target for the budget rows")
    rl.add_argument("--seed", type=int, default=0)
    rl.set_defaults(func=_reliability)
    pw = sub.add_parser("power", help="data needed to resolve a ratio, a burst rate or a holdout test")
    pw.add_argument("what", choices=["ratio", "rate", "holdout"])
    pw.add_argument("--p-a", type=float)
    pw.add_argument("--p-b", type=float)
    pw.add_argument("--alpha", type=float, default=0.05)
    pw.add_argument("--power", type=float, default=0.8)
    pw.add_argument("--rate", type=float, help="bursts per unit (rate)")
    pw.add_argument("--unit", default="round")
    pw.add_argument("--rel-width", type=float, default=0.25)
    pw.add_argument("--tau-ratio", type=float, default=1.5)
    pw.add_argument("--sims", type=int, default=60)
    pw.set_defaults(func=_power)
    fb = sub.add_parser("fit-bursts", help="find and measure bursts in detection events (time-ordered shots)")
    fb.add_argument("circuit", help="Stim circuit with qubit and detector coordinates")
    fb.add_argument("events", help="detection events, Stim b8 or 01 format, shots in acquisition order")
    fb.add_argument("--cycle-time-us", type=float)
    fb.add_argument("--unit-mm", type=float)
    fb.add_argument("--out", help="write the summary JSON here (default: print)")
    fb.set_defaults(func=_fit_bursts)
    mo = sub.add_parser(
        "monitor",
        help="find bursts in qubit-array monitoring data (per-qubit error traces, muon/sensor times)",
    )
    mo.add_argument(
        "record",
        nargs="?",
        help=".npz (flips or outcomes, coords_mm, round_time_s, "
        "sensor_times_s) or a .npy/.csv/.txt rounds x qubits 0/1 matrix",
    )
    mo.add_argument("--round-time-us", type=float, help="monitoring round time (if not in the file)")
    mo.add_argument("--coords", help="qubit coordinates in mm (.npy or .csv, qubits x 2)")
    mo.add_argument("--sensors", help="particle-detector times in seconds from round 0 (.txt/.csv/.npy)")
    mo.add_argument(
        "--mode",
        choices=["level", "change"],
        help="raw outcomes: a 1 is an error (level) or a change is (change)",
    )
    mo.add_argument("--z", type=float, default=6.0, help="burst threshold in standard errors (default 6)")
    mo.add_argument("--window", type=int, default=3, help="smoothing window in rounds (default 3)")
    mo.add_argument(
        "--affected-z", type=float, default=3.0, help="a qubit is raised above this z (default 3)"
    )
    mo.add_argument(
        "--coincidence-us", type=float, default=100.0, help="sensor coincidence window (default 100 us)"
    )
    mo.add_argument("--cycle-time-us", type=float, help="also print the preset for a circuit with this cycle")
    mo.add_argument("--synthetic", action="store_true", help="try it on a synthetic Li et al.-shaped record")
    mo.add_argument("--seed", type=int, default=0)
    mo.add_argument("--out", help="write catalogue.json and catalogue.md here")
    mo.set_defaults(func=_monitor)
    ig = rsub.add_parser(
        "ingest", help="check certificates in a results tree and regenerate every result page"
    )
    ig.add_argument("results", help="checkout of the results branch (or a folder with its layout)")
    ig.add_argument("--out", help="where to write pages (default: docs/results of this checkout)")
    ig.add_argument("--recompute", action="store_true", help="re-run each certified analysis from its inputs")
    ig.add_argument("--open-run", help="open-model run folder (default: newest under open_model/)")
    ig.add_argument("--hal-run", help="HAL-RISE run folder (default: newest under hal_rise/)")
    ig.set_defaults(func=_ingest)
    be = sub.add_parser("bench", help="burst-robustness benchmark for protection layouts (open model)")
    bsub = be.add_subparsers(dest="bench_cmd", required=True)
    br = bsub.add_parser("run", help="score a layout policy")
    br.add_argument("--policy", required=True, help="module:function, or builtin:typed|shallow|universal")
    br.add_argument("--tier", default="quick", choices=("quick", "full"))
    br.add_argument("--split", default="dev", choices=("dev", "test"))
    br.add_argument("--scenario", action="append", help="limit to these scenarios (repeatable)")
    br.add_argument("--out", required=True)
    br.set_defaults(func=_bench_run)
    bd = bsub.add_parser("run-decoder", help="score a decoder (decoder track)")
    bd.add_argument("--decoder", required=True, help="module:factory, or builtin:E|D0")
    bd.add_argument("--tier", default="quick", choices=("quick", "full"))
    bd.add_argument("--split", default="dev", choices=("dev", "test"))
    bd.add_argument("--scenario", action="append")
    bd.add_argument("--out", required=True)
    bd.set_defaults(func=_bench_run_decoder)
    bv = bsub.add_parser("validate", help="recompute a run's scores from its per-event results")
    bv.add_argument("run")
    bv.set_defaults(func=_bench_validate)
    bl = bsub.add_parser("leaderboard", help="ranked tables of valid full-tier test-split runs")
    bl.add_argument("runs", nargs="+")
    bl.set_defaults(func=_bench_leaderboard)
    bt = bsub.add_parser("table", help="markdown table of finished runs")
    bt.add_argument("runs", nargs="+")
    bt.set_defaults(func=_bench_table)
    from .byod import register as register_byod

    register_byod(bsub)
    ce = sub.add_parser("certify", help="write a hash-linked evidence certificate for a result folder")
    ce.add_argument("folder")
    ce.add_argument("--kind", required=True, choices=("open_model", "m3"))
    ce.add_argument(
        "--no-recompute", action="store_true", help="digest the stored result instead of re-running"
    )
    ce.set_defaults(func=_certify)
    ve = sub.add_parser("check", help="check a result folder against its evidence certificate")
    ve.add_argument("folder")
    ve.add_argument("--recompute", action="store_true", help="also re-run the analysis from the inputs")
    ve.set_defaults(func=_check_cert)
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
    hr = sub.add_parser("hal-rise", help="HAL-RISE: static burst exposure of placed code layouts")
    hr.add_argument("layouts", help="directory of PlacedCode JSON files (exported from EQuS HAL)")
    hr.add_argument("--out", required=True)
    hr.add_argument(
        "--require-routed",
        action="store_true",
        help="fail if there is no original HAL layout with a valid routed complexity",
    )
    hr.add_argument("--common-grid", action="store_true", help="use a shared impact grid per code and radius")
    hr.add_argument(
        "--grid-divisions", type=int, default=4, help="number of impact-grid steps per qubit pitch"
    )
    hr.set_defaults(func=_hal_rise)
    ho = sub.add_parser(
        "hold",
        help="hold the merge: burst-aware lattice-surgery CNOT scheduling and the flagship result",
        description="Hold a lattice-surgery CNOT's ZZ merge while a radiation burst decays (Kim 2026).",
    )
    hsub = ho.add_subparsers(dest="hold_command", required=True, metavar="command")
    hp = hsub.add_parser(
        "plan", help="the held and standard schedules, the hold's cost and the tested regime"
    )
    hp.add_argument("--distance", "-d", type=int, required=True)
    hp.add_argument("--hold", type=int, default=50, help="extra ZZ-merge rounds (default 50)")
    hp.add_argument("--tau", type=float, default=30.0, help="burst decay time in rounds (default 30)")
    hp.add_argument("--onset", type=int, default=None, help="burst onset round (default d - 1)")
    hp.add_argument("--q-phi", type=float, default=0.02, help="burst phase error per round (default 0.02)")
    hp.add_argument(
        "--amplitude", type=float, default=1.0, help="burst amplitude / modelled plateau (default 1)"
    )
    hp.add_argument("--bursts-per-minute", type=float, default=1.0)
    hp.add_argument("--false-triggers", type=float, default=0.0, help="false triggers per real burst")
    hp.add_argument("--cycle-us", type=float, default=1.0, help="syndrome cycle in microseconds")
    hp.set_defaults(func=_hold_plan)
    hr2 = hsub.add_parser(
        "reproduce", help="recompute the flagship result (Lambda 6.3 vs flat) from the published counts"
    )
    hr2.add_argument("--out", help="write hold_flagship.json and .md (and .png with --plot) here")
    hr2.add_argument("--plot", action="store_true", help="draw Fig. 2a (needs matplotlib)")
    hr2.add_argument("--replicates", type=int, default=20000, help="post-hoc Lambda bootstrap replicates")
    hr2.add_argument("--seed", type=int, default=0, help="post-hoc Lambda bootstrap seed")
    hr2.set_defaults(func=_hold_reproduce)
    hr3 = hsub.add_parser(
        "rerun", help="re-simulate one published impact with the released PACER simulator and compare"
    )
    hr3.add_argument("--distance", "-d", type=int, required=True, choices=[9, 11, 13, 15])
    hr3.add_argument("--impact", type=int, required=True, help="impact 0-63 in the published order")
    hr3.add_argument("--simulator", help="lattice-surgery-burst-protection checkout or its pacer_simulator/")
    hr3.add_argument("--alpha", type=float, default=0.01, help="level of the consistency test (default 0.01)")
    hr3.add_argument("--out", help="write the comparison as JSON")
    hr3.set_defaults(func=_hold_rerun)
    ha = hsub.add_parser(
        "assess",
        help="would the hold have helped on your device? find bursts in your detection counts, calibrate the "
        "trigger and replay bursts like yours under both schedules",
    )
    ha.add_argument(
        "--events", help="per-round counts (.npy/.npz/.txt/.csv) or Stim detection events (with --circuit)"
    )
    ha.add_argument(
        "--circuit", help="Stim circuit of the detection-event file (detector time coordinates give rounds)"
    )
    ha.add_argument("--format", default="b8", choices=["b8", "01"], help="detection-event file format")
    ha.add_argument("--quiet", help="separate burst-free record for the baseline and trigger calibration")
    ha.add_argument("--detectors-per-round", type=int, help="syndrome detectors per round (counts files)")
    ha.add_argument(
        "--synthetic", action="store_true", help="try it on synthetic counts with 30-round bursts"
    )
    ha.add_argument("--seed", type=int, default=0, help="seed of --synthetic")
    ha.add_argument("--distance", "-d", type=int, default=9, help="CNOT distance to replay (default 9)")
    ha.add_argument("--hold", type=int, default=50)
    ha.add_argument(
        "--false-trigger", type=float, default=0.01, help="quiet false triggers per gate (default 1%%)"
    )
    ha.add_argument("--z", type=float, default=6.0, help="burst threshold in standard errors (default 6)")
    ha.add_argument("--no-replay", action="store_true", help="skip the simulation (no Stim needed)")
    ha.add_argument("--p", type=float, default=1e-3, help="background error rate of the replay")
    ha.add_argument("--shots", type=int, default=2000, help="replay shots per burst, basis and schedule")
    ha.add_argument("--max-bursts", type=int, default=24)
    ha.add_argument(
        "--length-mm", type=float, default=20.0, help="replayed burst footprint (default: whole CNOT)"
    )
    ha.add_argument("--q-phi", type=float, default=0.0, help="extra burst dephasing per round at the peak")
    ha.add_argument("--out", help="write hold_assessment.json and .md here")
    ha.set_defaults(func=_hold_assess)
    hdp = hsub.add_parser(
        "decoders",
        help="run PyMatching, BP+OSD or your own decoder on the same bursts under the standard and held schedules",
    )
    hdp.add_argument(
        "--decoder",
        action="append",
        help="D0 (PyMatching, burst-unaware), F (oracle told the burst), BPOSD (needs ldpc), or package.module:attr "
        "(a sinter-style decoder or a factory taking a stim.DetectorErrorModel); repeat; the first is the reference",
    )
    hdp.add_argument(
        "--assessment", help="hold_assessment.json from `breakwater hold assess`: replay those bursts"
    )
    hdp.add_argument(
        "--tau", type=float, default=30.0, help="burst decay time in rounds (without --assessment)"
    )
    hdp.add_argument(
        "--peak-excess", type=float, default=0.15, help="peak excess detection probability per detector"
    )
    hdp.add_argument("--bursts", type=int, default=8, help="bursts to sample (without --assessment)")
    hdp.add_argument("--max-bursts", type=int, default=24)
    hdp.add_argument("--distance", "-d", type=int, default=9)
    hdp.add_argument("--hold", type=int, default=50)
    hdp.add_argument("--p", type=float, default=1e-3)
    hdp.add_argument("--shots", type=int, default=2000, help="shots per burst, basis and schedule")
    hdp.add_argument("--length-mm", type=float, default=20.0)
    hdp.add_argument("--q-phi", type=float, default=0.0)
    hdp.add_argument("--out", help="write the comparison as JSON")
    hdp.set_defaults(func=_hold_decoders)
    hc = hsub.add_parser(
        "confirm",
        help="the pre-registered confirmation of Lambda at d = 9-17: protocol, select, run, analyze",
    )
    hc.add_argument("step", choices=["protocol", "select", "run", "analyze", "timing"])
    hc.add_argument(
        "--registered", help="commit of Noro-Official/breakwater main that first carried the protocol"
    )
    hc.add_argument("--out", default="hold_confirm", help="study folder (default hold_confirm)")
    hc.add_argument("--distance", "-d", type=int, choices=[9, 11, 13, 15, 17])
    hc.add_argument("--shard", default="1/1", help="k/n: run every n-th impact starting at k (default 1/1)")
    hc.add_argument("--max-minutes", type=float, help="stop cleanly after this long; rerun to resume")
    hc.add_argument("--simulator", help="lattice-surgery-burst-protection checkout or its pacer_simulator/")
    hc.add_argument(
        "--timing-shots",
        type=int,
        default=200,
        help="shots per basis and schedule for `timing` (non-study seeds)",
    )
    hc.set_defaults(func=_hold_confirm)
    hf = hsub.add_parser(
        "followup",
        help="pre-registered follow-ups: dose-matched onset-amplitude test and held-out trigger test",
    )
    hf.add_argument("step", choices=["protocol", "calibrate", "run", "analyze", "timing"])
    hf.add_argument("--study", required=True, choices=["onset", "trigger"])
    hf.add_argument(
        "--registered", help="commit of Noro-Official/breakwater main that first carried the protocol"
    )
    hf.add_argument("--out", help="study folder (default hold_<study>)")
    hf.add_argument("--distance", "-d", type=int, choices=[9, 11, 13, 15])
    hf.add_argument("--basis", choices=["Z", "X"], default="Z", help="basis for `calibrate`")
    hf.add_argument("--shard", default="1/1", help="k/n: run every n-th impact starting at k (default 1/1)")
    hf.add_argument("--max-minutes", type=float, help="stop cleanly after this long; rerun to resume")
    hf.add_argument("--simulator", help="lattice-surgery-burst-protection checkout or its pacer_simulator/")
    hf.add_argument("--timing-shots", type=int, default=200)
    hf.set_defaults(func=_hold_followup)
    hs = hsub.add_parser(
        "sweep",
        help="standard, held and split-and-wait CNOTs at several hold lengths, against the theory's prediction",
    )
    hs.add_argument("--distance", "-d", type=int, default=9)
    hs.add_argument(
        "--holds", default="10,20,30,50", help="comma-separated extra rounds (default 10,20,30,50)"
    )
    hs.add_argument("--p", type=float, default=1e-3, help="background error strength (default 1e-3)")
    hs.add_argument("--shots", type=int, default=4096)
    hs.add_argument("--basis", choices=["Z", "X"], default="Z")
    hs.add_argument("--no-report-channel", action="store_true", help="background only (no T6 report flips)")
    hs.add_argument(
        "--uncorrelated", action="store_true", help="plain matching instead of correlated matching"
    )
    hs.add_argument("--seed", type=int, default=2026121501)
    hs.add_argument("--out", help="write the result as JSON")
    hs.set_defaults(func=_hold_sweep)
    hn = hsub.add_parser(
        "need", help="how many merge reports a recovering seam needs (isolated-track theory)"
    )
    hn.add_argument("--distance", "-d", type=int, default=9)
    hn.add_argument("--tracks", type=int, help="number of seam tracks (default d + 1)")
    hn.add_argument("--eps", type=float, nargs="+", default=[1e-3, 1e-6])
    hn.add_argument("--profile", choices=["t6", "exponential", "power"], default="t6")
    hn.add_argument("--q0", type=float, default=0.5)
    hn.add_argument("--tau", type=float, default=30.0)
    hn.add_argument("--t0", type=float, default=0.0)
    hn.add_argument("--c", type=float, default=1.0)
    hn.add_argument("--beta", type=float, default=1.0)
    hn.add_argument("--b0", type=float, default=0.0)
    hn.add_argument("--p-seam", type=float, help="hidden seam data-fault rate per pair per round")
    hn.set_defaults(func=_hold_need)
    r = rsub.add_parser("regenerate", help="rerun sampled archived tasks through the native PACER simulator")
    r.add_argument(
        "--sim", required=True, help="checkout of the PACER research repository (scripts/, src/, configs/)"
    )
    r.add_argument("--archive", help="path to the reproducibility repo or its data/p1_archive folder")
    r.add_argument("--events", type=int, default=8, help="events sampled from stratum 0, in bank order")
    r.add_argument("--alpha", type=float, default=0.001, help="significance level of each statistical test")
    r.add_argument("--out", help="write the full report as JSON")
    r.set_defaults(func=_regenerate)
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in RESEARCH_COMMANDS:
        argv = ["research", *argv]
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
