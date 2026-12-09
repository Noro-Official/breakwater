"""Frozen analysis of the M3 chain study (protocols/m3_chain3_d9.json) and the cost read-out of its pilot.

Inputs are the files `research/experiments/m3/run_m3.py` writes: the event bank (.npz), `quiet.json`, and one JSON
per finished block. Nothing here samples trajectories. The decision follows the protocol's frozen rule on
the primary comparison; everything else is reported but decides nothing.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .bootstrap import StratifiedEventBootstrap, interval
from .estimands import MODES, QuietBaseline, decoder_contrast, excess_risk
from .events import EventBank
from .protocol_analysis import compare, decide
from .records import TaskTable


def load_table(block_dir: str | Path, n: int) -> tuple[TaskTable, list[str], dict]:
    """TaskTable from block files, with integrity failures and per-arm seconds per task."""
    table = TaskTable._empty(n)
    failures: list[str] = []
    seconds: dict[str, list[float]] = {}
    files = sorted(Path(block_dir).glob("*.json"))
    if not files:
        failures.append(f"no block files in {block_dir}")
    for f in files:
        for r in json.loads(f.read_text())["rows"]:
            seconds.setdefault(r["arm"], []).append(float(r["sec"]))
            for dec, hist in r["hist"].items():
                try:
                    table._put(
                        (r["arm"], dec, r["mode"]), int(r["e"]), [int(x) for x in hist], int(r["shots"])
                    )
                except Exception as exc:  # duplicate task or count mismatch: a defect, never silently merged
                    failures.append(f"{f.name}: {exc}")
            for pair, cells in r.get("joint", {}).items():
                a, b = pair.split("|")
                try:
                    table._put_joint(r["arm"], a, b, r["mode"], int(r["e"]), cells)
                except Exception as exc:
                    failures.append(f"{f.name}: {exc}")
    return table, failures, {a: float(np.mean(v)) for a, v in seconds.items()}


def quiet_baseline(
    quiet_file: str | Path, decoders: tuple[str, ...], seed: int, n_boot: int
) -> tuple[QuietBaseline, dict]:
    q = json.loads(Path(quiet_file).read_text())
    counts = {m: (int(q[m]["fails"]), int(q[m]["shots"])) for m in MODES}
    return QuietBaseline.shared(counts, decoders, jeffreys_seed=seed, n_boot=n_boot), counts


def analyze(protocol: dict, events_file: str | Path, quiet_file: str | Path, block_dir: str | Path) -> dict:
    a = protocol["analysis"]
    bank = EventBank.from_npz(events_file)
    table, failures, sec = load_table(block_dir, bank.n)
    decoders = tuple(protocol["decoders"])
    for arm in protocol["arms"]:
        for dec in decoders:
            for m in MODES:
                k = (arm, dec, m)
                if k not in table.shots:
                    failures.append(f"no tasks for {k}")
                elif not table.complete(k):
                    failures.append(f"{k}: {int((table.shots[k] == 0).sum())} events missing")
    expected = int(protocol["shots"])
    for k, s in table.shots.items():
        if ((s != 0) & (s != expected)).any():
            failures.append(f"{k}: shot counts differ from the protocol's {expected}")
    boot = StratifiedEventBootstrap(bank, n_boot=a["bootstrap"]["n_boot"], seed=a["bootstrap"]["seed"])
    baseline, qcounts = quiet_baseline(quiet_file, decoders, seed=81004, n_boot=a["bootstrap"]["n_boot"])
    out: dict = {
        "protocol": protocol["name"],
        "n_events": bank.n,
        "events_sha256": bank.sha256,
        "quiet": {m: {"fails": c[0], "shots": c[1]} for m, c in qcounts.items()},
        "seconds_per_task": sec,
        "failures": failures,
        "valid": not failures,
    }
    if failures:
        out["decision"] = "not evaluated: the inputs failed integrity checks"
        out["comparisons"], out["arms"] = [], {}
        return out
    within = a["bootstrap"]["within_event"]
    arms = {}
    for arm in protocol["arms"]:
        for dec in decoders:
            point = excess_risk(table, boot, arm, dec, baseline)
            reps = excess_risk(table, boot, arm, dec, baseline, replicates=True, within_event=within)
            arms[f"{arm}|{dec}"] = {"excess": point, "ci95": interval(reps)}
    rows = compare(table, boot, baseline, [a["primary"]] + a["secondary"], within_event=within)
    dec_rows = []
    if len(decoders) >= 2:
        for arm in protocol["arms"]:
            paired = all((arm, decoders[0], decoders[1], m) in table.joint for m in MODES)
            c = decoder_contrast(
                table,
                boot,
                arm,
                decoders[0],
                decoders[1],
                baseline,
                within_event="paired" if paired else within,
            )
            dec_rows.append(
                {
                    "arm": arm,
                    "comparison": f"{decoders[0]} - {decoders[1]}",
                    "diff": c.diff,
                    "diff_ci95": c.diff_ci,
                    "resampling": c.within_event,
                    "deployable": c.deployable,
                }
            )
    out["decoder_comparisons"] = dec_rows
    out["decision"] = decide(a["decision"], rows[0])
    out["typed_advantage_present"] = bool(rows[0]["diff_ci95"][0] > 0)
    out["comparisons"], out["arms"] = rows, arms
    return out


def pilot_cost(protocol: dict, block_dir: str | Path, workers: int) -> dict:
    """Projected wall time of the full study from the pilot's measured seconds per task."""
    rows = [r for f in sorted(Path(block_dir).glob("*.json")) for r in json.loads(f.read_text())["rows"]]
    if not rows:
        return {"tasks": 0}
    per = float(np.mean([r["sec"] for r in rows]))
    n = int(sum(protocol["events"]["alloc"]))
    tasks = n * len(protocol["arms"]) * 2
    return {
        "pilot_tasks": len(rows),
        "seconds_per_task": per,
        "study_tasks": tasks,
        "cpu_hours": tasks * per / 3600,
        "wall_hours": tasks * per / 3600 / max(1, workers),
        "workers": workers,
    }


def report_markdown(result: dict) -> str:
    lines = [
        f"# {result['protocol']}: result",
        "",
        f"Decision (frozen rule, primary comparison): {result['decision']}",
        "",
        f"{result['n_events']} fresh events; events file SHA-256 `{result['events_sha256'][:16]}`. "
        f"Valid: {result['valid']}. Quiet baseline: "
        + ", ".join(f"{m} {q['fails']}/{q['shots']}" for m, q in result["quiet"].items())
        + ".",
        "",
    ]
    if result["failures"]:
        return "\n".join(lines + ["Failures: " + "; ".join(result["failures"]), ""])
    lines += ["| layout | decoder | excess risk (95%) |", "|---|---|---|"]
    for k, v in result["arms"].items():
        arm, dec = k.split("|")
        lines.append(
            f"| {arm} | {dec}{'' if dec != 'F' else ' (oracle)'} | {v['excess']:.2e} ({v['ci95'][0]:.2e}, {v['ci95'][1]:.2e}) |"
        )
    lines += [
        "",
        "| comparison | decoder | ratio (95%) | difference (95%) | difference (Bonferroni) |",
        "|---|---|---|---|---|",
    ]
    for c in result["comparisons"]:
        dec = c["decoder"] + ("" if c["deployable"] else " (oracle)") + (", primary" if c["primary"] else "")
        ratio = (
            "—"
            if c["ratio"] is None
            else f"{c['ratio']:.2f} ({c['ratio_ci95'][0]:.2f}–{c['ratio_ci95'][1]:.2f})"
        )
        lines.append(
            f"| {c['comparison']} | {dec} | {ratio} | {c['diff']:.2e} ({c['diff_ci95'][0]:.2e}, {c['diff_ci95'][1]:.2e}) "
            f"| ({c['diff_ci_bonferroni'][0]:.2e}, {c['diff_ci_bonferroni'][1]:.2e}) |"
        )
    if result.get("decoder_comparisons"):
        lines += [
            "",
            "Decoder against decoder (informational; the oracle F is not deployable):",
            "",
            "| layout | comparison | difference (95%) | resampling |",
            "|---|---|---|---|",
        ]
        for d in result["decoder_comparisons"]:
            lines.append(
                f"| {d['arm']} | {d['comparison']} | {d['diff']:.2e} ({d['diff_ci95'][0]:.2e}, {d['diff_ci95'][1]:.2e}) | {d['resampling']} |"
            )
    return "\n".join(lines) + "\n"
