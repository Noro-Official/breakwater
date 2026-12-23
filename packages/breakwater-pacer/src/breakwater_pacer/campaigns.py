"""Run M3 and either form of M4 on one machine, resumably (`breakwater m3`, `breakwater m4`,
`breakwater status`). Every step writes its output once and is skipped if the output exists, so the same
command can be repeated after an interruption.

    breakwater m3 STEP --bundle BUNDLE --out OUT [--pilot] [--workers 2]
    breakwater m4 STEP --form fabricate|sensing [--program NAME] --bundle BUNDLE --out OUT
    breakwater status --out OUT

STEP is check, events, quiet, blocks or analyze. BUNDLE holds lattice-surgery-burst-protection/ and
pacer-research/ (the pinned simulator tree). OUT receives events, quiet counts, one JSON per finished
block, results and logs, under one folder per protocol and program.

M4 runs only in the form M3's frozen decision selects; `blocks` refuses the other form.
"""

import argparse
import json
import multiprocessing as mp
import os
import platform
import sys
import time
from concurrent.futures import as_completed
from pathlib import Path

import numpy as np

PROTOCOL_DIR = Path(__file__).resolve().parent / "protocols"
PROTOCOLS = {"m3": "m3_chain3_d9.json", "fabricate": "m4_fabricate_once.json", "sensing": "m4_sensing.json"}
M3 = json.loads((PROTOCOL_DIR / PROTOCOLS["m3"]).read_text())
_W: dict = {}


def load(kind: str) -> dict:
    return json.loads((PROTOCOL_DIR / PROTOCOLS[kind]).read_text())


def run_spec(kind: str, pilot: bool) -> dict:
    """The fields a run needs: M3's for M3 and sensing (same events, layouts and trajectories), the M4
    protocol's for fabricate-once."""
    q = dict(M3 if kind in ("m3", "sensing") else load(kind))
    if pilot:
        q.update({k: M3["pilot"][k] for k in ("shots", "seed_base")})
        q["events"] = {**q["events"], **{k: M3["pilot"][k] for k in ("pool_seed", "n_pool", "alloc")}}
        q["name"] = q["name"] + "_pilot"
    if kind == "sensing":
        s = load("sensing")
        q.update(
            {
                "name": s["name"] + ("_pilot" if pilot else ""),
                "arms": s["arms"],
                "sigma_mm": s["sigma_mm"],
                "estimate_seed": s["estimate_seed"],
                "decoders": ["D0", "F"],
            }
        )
    return q


def folder(out: Path, kind: str, program: str, pilot: bool) -> Path:
    return out / (kind + ("_pilot" if pilot else "")) / program


def events_path(out: Path, kind: str, pilot: bool) -> Path:
    q = run_spec("m3" if kind == "sensing" else kind, pilot)
    ev = q["events"]
    return (
        out
        / "events"
        / f"{q['name']}_seed{ev['pool_seed']}_n{ev['n_pool']}_{'-'.join(map(str, ev['alloc']))}.npz"
    )


def setup(bundle: Path, out: Path, program: str):
    if ("chain", program) not in _W:
        from breakwater_pacer.chain_campaign import Chain
        from breakwater_pacer.regenerate import prepare_simulator

        if "env" not in _W:
            _W["env"] = prepare_simulator(
                bundle / "lattice-surgery-burst-protection/data/count_sweep", bundle / "pacer-research"
            )
        _W[("chain", program)] = Chain(_W["env"], M3["d"], M3["schedule"], out / "cache", program)
    return _W[("chain", program)]


def env_info() -> dict:
    import pymatching
    import stim

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "stim": stim.__version__,
        "pymatching": pymatching.__version__,
        "cpus": os.cpu_count(),
    }


def m3_decision(out: Path) -> str | None:
    f = out / "m3" / "m3" / "result.json"
    return json.loads(f.read_text())["decision"] if f.exists() else None


# ----------------------------------------------------------------------------------------------- steps
def step_check(bundle, out, program):
    from breakwater_pacer.chain_campaign import describe_masks, impact_summary

    chain = setup(bundle, out, program)
    f = out / f"check_{program}.json"
    if f.exists():
        print(f.read_text())
        return
    t = time.perf_counter()
    masks = chain.masks(M3)
    res = {
        "environment": env_info(),
        "program": program,
        "phases_rounds": len(chain.phases()),
        "merge_windows": chain.merge_windows(),
        "geometry": impact_summary(chain),
        "masks": describe_masks(chain, masks),
    }
    td = chain.typed_depth()
    res["typed_band_sites"] = int(((td >= 0) & (td <= M3["layouts"]["typed_w"])).sum())
    for basis in ("Z", "X"):
        P = chain.prepared(basis)
        tpl0 = chain.cs.template_chain(chain.d, 3, basis, P["phases"], 0.0)
        det, obs = tpl0.compile_detector_sampler(seed=1).sample(256, separate_observables=True)
        res[f"deterministic_{basis}"] = bool(not det.any() and not obs.any())
        res[f"detectors_{basis}"] = int(P["background"].num_detectors)
        res[f"observables_{basis}"] = list(P["observables"])
        res[f"graphlike_distance_{basis}"] = len(P["background"].shortest_graphlike_error())
        if program == "m3":  # the generalised preparation must reproduce pacer_three_patch.prepared exactly
            s = M3["schedule"]
            ref = chain.tp.prepared(basis, s["pre"], s["post"], chain.d, s["gap"])
            res[f"matches_pacer_three_patch_{basis}"] = bool(
                ref["phases"] == P["phases"] and str(ref["background"]) == str(P["background"])
            )
    if program == "m3":
        sc = chain.tp.check(5)
        res["pacer_three_patch_check_d5"] = {
            "V1": sc["V1"],
            "V2_all_pass": all(c["pass"] for c in sc["V2"]),
            "V2_cases": len(sc["V2"]),
            "V3": sc["V3"],
            "V4": sc["V4"],
        }
    res["seconds"] = time.perf_counter() - t
    f.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def step_events(bundle, out, kind, pilot):
    chain = setup(bundle, out, "m3")
    q = run_spec("m3" if kind == "sensing" else kind, pilot)
    ev = q["events"]
    t = time.perf_counter()
    f = chain.build_events(ev["pool_seed"], ev["n_pool"], tuple(ev["alloc"]), events_path(out, kind, pilot))
    print(f, f"{time.perf_counter() - t:.0f} s")


def step_quiet(bundle, out, kind, program):
    chain = setup(bundle, out, program)
    q = run_spec(kind, False)
    d = folder(out, kind, program, False)
    d.mkdir(parents=True, exist_ok=True)
    f = d / "quiet.json"
    if f.exists():
        print(f.read_text())
        return
    t = time.perf_counter()
    qq = q["quiet"]
    res = {b: chain.quiet(b, qq["shots_per_basis"], qq["seed"] + i) for i, b in enumerate(("Z", "X"))}
    res["seconds"] = time.perf_counter() - t
    f.write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


def _sensing_rows(chain, q, masks, events, items, basis):
    """M3 trajectories (same seeds) decoded by D0, F and F built from estimated impact positions."""
    from breakwater_pacer.chain_campaign import task_seed

    P, C, FT = chain.worker_setup(basis)
    rows = []
    for e in items:
        onset = chain.onset_of(float(events["u_onset"][e]))
        seed = task_seed(q["seed_base"], e, basis)
        rng = np.random.default_rng([q["estimate_seed"], int(e)])
        est_xy = {s: events["xy"][e] + rng.normal(0.0, s, size=2) for s in q["sigma_mm"]}
        est_x0 = {
            s: chain.deliver(est_xy[s][None, :], events["energy_keV"][e : e + 1])[0] for s in q["sigma_mm"]
        }
        for arm in q["arms"]:
            t = time.perf_counter()
            weak = masks[arm]
            ch = chain.channels(P, events["x0_fp1"][e], weak, onset)
            est = {f"Fest_{s:g}": chain.channels(P, est_x0[s], weak, onset) for s in q["sigma_mm"]}
            hist = chain.run_trajectories(
                P, C, FT, ch, int(q["shots"]), seed, ("D0", "F", *est), estimates=est
            )
            rows.append(
                {
                    "arm": arm,
                    "e": int(e),
                    "mode": basis,
                    "shots": int(q["shots"]),
                    "onset": onset,
                    "hist": hist,
                    "joint": chain.last_joint,
                    "sec": time.perf_counter() - t,
                    "estimate_error_mm": {
                        f"{s:g}": float(np.hypot(*(est_xy[s] - events["xy"][e]))) for s in q["sigma_mm"]
                    },
                }
            )
    return rows


def _block(args):
    bundle, out, kind, program, pilot, name, items, basis = args
    from breakwater_pacer.chain_campaign import run_block

    chain = setup(Path(bundle), Path(out), program)
    q = run_spec(kind, pilot)
    key = ("events", kind, pilot)
    if key not in _W:
        _W[key] = dict(np.load(events_path(Path(out), kind, pilot)))
    if ("masks",) not in _W:
        _W[("masks",)] = chain.masks(M3)
    masks = {a: _W[("masks",)][a] for a in q["arms"]}
    t = time.perf_counter()
    if kind == "sensing":
        rows = _sensing_rows(chain, q, masks, _W[key], items, basis)
    else:
        rows = run_block(chain, q, masks, _W[key], items, basis)
    return name, {"rows": rows, "seconds": time.perf_counter() - t}


def step_blocks(bundle, out, kind, program, pilot, workers, limit, shard=0, of=1):
    if kind != "m3" and not pilot:
        dec = m3_decision(out)
        if dec is None:
            raise SystemExit("M3 has no result yet; M4's form is chosen by M3's decision")
        wanted = "fabricate" if dec.startswith("typed advantage present") else "sensing"
        if kind != wanted:
            raise SystemExit(f"M3 decided: {dec!r}. Only the {wanted} form of M4 runs.")
    chain = setup(bundle, out, program)
    q = run_spec(kind, pilot)
    with np.load(events_path(out, kind, pilot)) as z:
        n = int(z["stratum"].shape[0])
    d = folder(out, kind, program, pilot) / "blocks"
    d.mkdir(parents=True, exist_ok=True)
    be = int(q["block_events"])
    jobs = [
        (str(bundle), str(out), kind, program, pilot, f"{b}_{k // be:04d}", list(range(k, min(n, k + be))), b)
        for b in ("Z", "X")
        for k in range(0, n, be)
        if not (d / f"{b}_{k // be:04d}.json").exists()
    ]
    jobs = [j for i, j in enumerate(jobs) if i % of == shard] if of > 1 else jobs
    jobs = jobs[:limit] if limit else jobs
    for basis in ("Z", "X"):  # fast tables are built once, before the workers start
        chain.worker_setup(basis)
    print(
        f"{q['name']} [{program}]: {len(jobs)} of {2 * ((n + be - 1) // be)} blocks to run, {workers} workers",
        flush=True,
    )
    t0, done = time.perf_counter(), 0
    from breakwater_qec.parallel import pool as _pool

    with _pool(workers, mp.get_context("spawn")) as pool:
        futs = [pool.submit(_block, j) for j in jobs]
        for fu in as_completed(futs):
            name, res = fu.result()
            tmp = d / f"{name}.tmp"
            tmp.write_text(json.dumps(res))
            tmp.replace(d / f"{name}.json")
            done += 1
            el = time.perf_counter() - t0
            per = sum(r["sec"] for r in res["rows"]) / max(1, len(res["rows"]))
            print(
                f"{time.strftime('%H:%M:%S')} {done}/{len(jobs)} {name} {per:.2f} s/task, "
                f"eta {(len(jobs) - done) * el / done / 60:.0f} min",
                flush=True,
            )
    print(f"finished {done} blocks in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


def step_analyze(out, kind, program, pilot, workers):
    from breakwater_pacer import m3_analysis, m4_analysis

    if pilot:  # cost read-out only; the projection is per program for the fabricate-once form
        res = m3_analysis.pilot_cost(
            run_spec(kind, False), folder(out, kind, program, True) / "blocks", workers
        )
        print(json.dumps(res, indent=1))
        return
    if kind == "m3":
        d = folder(out, "m3", "m3", False)
        r = m3_analysis.analyze(M3, events_path(out, "m3", False), d / "quiet.json", d / "blocks")
        (d / "result.json").write_text(json.dumps(r, indent=1))
        (d / "result.md").write_text(m3_analysis.report_markdown(r))
    elif kind == "fabricate":
        p = load("fabricate")
        r = m4_analysis.certificate(
            p,
            events_path(out, "fabricate", False),
            {g: folder(out, "fabricate", g, False) / "quiet.json" for g in p["programs"]},
            {g: folder(out, "fabricate", g, False) / "blocks" for g in p["programs"]},
        )
        (out / "fabricate" / "result.json").write_text(json.dumps(r, indent=1))
    else:
        d = folder(out, "sensing", "m3", False)
        r = m4_analysis.sensing(
            load("sensing"),
            events_path(out, "m3", False),
            folder(out, "m3", "m3", False) / "quiet.json",
            d / "blocks",
        )
        (d / "result.json").write_text(json.dumps(r, indent=1))
    print(json.dumps({k: r[k] for k in r if k in ("decision", "certificate", "valid", "failures")}, indent=1))


def status(out: Path) -> dict:
    """What has run, what is left, and which M4 form M3 has unlocked."""
    out = Path(out)
    rep: dict = {"out": str(out), "runs": []}
    for kind in ("m3", "fabricate", "sensing"):
        for pilot in (True, False):
            q = run_spec(kind, pilot)
            n = int(sum(q["events"]["alloc"]))
            be = int(q["block_events"])
            programs = load("fabricate")["programs"] if (kind == "fabricate" and not pilot) else ["m3"]
            for prog in programs:
                d = folder(out, kind, prog, pilot) / "blocks"
                done = len(list(d.glob("*.json"))) if d.exists() else 0
                total = 2 * ((n + be - 1) // be)
                secs = []
                for f in list(d.glob("*.json"))[:50] if d.exists() else []:
                    secs += [r["sec"] for r in json.loads(f.read_text())["rows"]]
                per_block = (np.mean(secs) * be * len(q["arms"])) if secs else None
                rep["runs"].append(
                    {
                        "run": f"{kind}{'_pilot' if pilot else ''}",
                        "program": prog,
                        "blocks_done": done,
                        "blocks_total": total,
                        "seconds_per_task": float(np.mean(secs)) if secs else None,
                        "cpu_hours_left": (total - done) * per_block / 3600 if per_block else None,
                    }
                )
    dec = m3_decision(out)
    rep["m3_decision"] = dec
    rep["m4_form_unlocked"] = (
        None if dec is None else ("fabricate" if dec.startswith("typed advantage present") else "sensing")
    )
    return rep


def status_text(rep: dict) -> str:
    lines = [f"Breakwater campaigns in {rep['out']}", ""]
    for r in rep["runs"]:
        if r["blocks_done"] == 0 and r["run"].endswith("_pilot"):
            continue
        left = "" if r["cpu_hours_left"] is None else f", about {r['cpu_hours_left']:.1f} CPU-hours left"
        lines.append(
            f"  {r['run']:<16} {r['program']:<13} {r['blocks_done']:>4}/{r['blocks_total']} blocks{left}"
        )
    lines += [
        "",
        f"M3 decision: {rep['m3_decision'] or 'not yet'}",
        f"M4 form unlocked: {rep['m4_form_unlocked'] or 'none until M3 decides'}",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="breakwater-campaign")
    ap.add_argument("bundle")
    ap.add_argument("out")
    ap.add_argument("step")
    ap.add_argument("--protocol", default="m3", choices=sorted(PROTOCOLS))
    ap.add_argument("--program", default="m3")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    a = ap.parse_args(argv)
    return run_step(
        a.bundle, a.out, a.step, a.protocol, a.program, a.pilot, a.workers, a.limit, a.shard, a.of
    )


def run_step(
    bundle, out, step, kind="m3", program="m3", pilot=False, workers=2, limit=0, shard=0, of=1
) -> int:
    b, o = Path(bundle).resolve() if bundle else None, Path(out).resolve()
    o.mkdir(parents=True, exist_ok=True)
    if step == "check":
        step_check(b, o, program)
    elif step == "events":
        step_events(b, o, kind, pilot)
    elif step == "quiet":
        step_quiet(b, o, kind, program)
    elif step == "blocks":
        step_blocks(b, o, kind, program, pilot, workers, limit, shard, of)
    elif step == "analyze":
        step_analyze(o, kind, program, pilot, workers)
    else:
        raise SystemExit(f"unknown step {step}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
