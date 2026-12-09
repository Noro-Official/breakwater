"""Burst-robustness benchmark for lattice-surgery protection layouts, on the open model.

The question it scores: given a budget of B ancillas you may harden against impact bursts (B = the size of the
typed band), which ancillas should you choose? A submission is a Python callable

    policy(op: breakwater_qec.operations.Operation, budget: int) -> Iterable[int]

returning at most `budget` site ids from `op.protectable`. It is run on frozen scenarios (operation, burst
model, impact events) next to the reference layouts typed, shallow and none, with common random numbers: every
layout of an event sees the same impact, onset and sampler seed, so differences are paired.

Score per scenario: the fraction of the burst excess (unprotected failures minus quiet failures, decoder D0,
both logical bases) that the layout removes,

    removed = (fail_none - fail_layout) / (fail_none - fail_quiet),

with a 95% paired event-bootstrap interval. The headline is the mean over scenarios. Typed and shallow are
scored the same way, so a submission's row reads directly against them. Each scenario's dev events (seed
listed in SCENARIOS) are for development; the test events use seed + 1 and are what a reported score must use.

    breakwater bench run --policy mypkg.layouts:my_policy --tier quick --out bench_out
    breakwater bench run --policy builtin:typed --tier full --split test --out bench_typed
    breakwater bench table bench_out bench_typed ...

Decoder track: a submission is a factory

    make_decoder(experiment, arm: str, basis: str) -> object with decode_batch(detection_events) -> predictions

that may use the circuit, the background noise, the layout and the burst model's form (all design-time
knowledge) but never the realised event. It is scored on the typed layout by the share of the gap between
D0 and the oracle F that it closes, (fail_D0 - fail_sub) / (fail_D0 - fail_F), with the same paired bootstrap.
`builtin:E` is the estimated-event decoder of open_model/decoders.py.

    breakwater bench run-decoder --decoder mypkg.dec:make_decoder --tier quick --out bench_dec
    breakwater bench validate bench_out          # recomputes every score from the per-event results
    breakwater bench leaderboard runs/*          # full tier, test split only
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from .. import operations as ops
from . import study
from .experiment import events, layouts

FORMAT = "breakwater-bench/1"
REFERENCES = ("typed", "shallow", "none")

# name: (study configuration, overrides)
SCENARIOS: dict[str, tuple[str, dict]] = {
    "cnot_central": ("cnot_d5_central", {}),
    "cnot_small_footprint": ("cnot_d5_short_footprint", {}),
    "cnot_large_footprint": ("cnot_d5_long_footprint", {}),
    "cnot_reports_only": ("cnot_d5_report_only", {}),
    "cnot_long_burst": ("cnot_d5_long_burst", {}),
    "cnot_phase_errors": ("cnot_d5_phase_errors", {}),
    "parity3_central": ("parity3_d5_central", {}),
}

TIERS = {
    # quick: a laptop check in a few minutes. full: the reported benchmark.
    "quick": {"d": 3, "w": 1, "events": 24, "shots": 256, "quiet_shots": 50_000},
    "full": {"d": 5, "w": 2, "events": 120, "shots": 1024, "quiet_shots": 200_000},
}


def builtin(name: str) -> Callable[[ops.Operation, int], Iterable[int]]:
    def policy(op: ops.Operation, budget: int) -> Iterable[int]:
        return layouts(op, _w_of(op, budget))[name]

    policy.__name__ = name
    return policy


def _w_of(op: ops.Operation, budget: int) -> int:
    for w in range(1, op.distance + 1):
        if len(ops.typed_band(op, w)) == budget:
            return w
    raise ValueError("budget does not match a typed band width")


def load_policy(spec: str) -> Callable[[ops.Operation, int], Iterable[int]]:
    if spec.startswith("builtin:"):
        return builtin(spec.split(":", 1)[1])
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)


def source_sha256(spec: str) -> str | None:
    """SHA-256 of the file defining a submission, so a published score names the exact code."""
    if spec.startswith("builtin:"):
        from . import experiment

        mod = experiment
    else:
        try:
            mod = importlib.import_module(spec.split(":")[0])
        except ImportError:
            return None
    f = getattr(mod, "__file__", None)
    return hashlib.sha256(Path(f).read_bytes()).hexdigest() if f else None


def scenario_config(name: str, tier: str, split: str) -> dict:
    base, over = SCENARIOS[name]
    cfg = copy.deepcopy(study.CONFIGS[base])
    cfg.update(over)
    t = TIERS[tier]
    cfg.update(d=t["d"], w=t["w"], events=t["events"], shots=t["shots"])
    cfg["seed"] = int(cfg["seed"]) + (1 if split == "test" else 0) + 1000 * list(SCENARIOS).index(name)
    return cfg


def _layout_hash(sites: frozenset) -> str:
    return hashlib.sha256(json.dumps(sorted(int(s) for s in sites)).encode()).hexdigest()[:16]


def run(
    policy_spec: str,
    out: str | Path,
    tier: str = "quick",
    split: str = "dev",
    scenarios: Iterable[str] | None = None,
) -> dict:
    policy = load_policy(policy_spec)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    from .. import __version__

    result: dict = {
        "format": FORMAT,
        "track": "layout",
        "policy": policy_spec,
        "tier": tier,
        "split": split,
        "source_sha256": source_sha256(policy_spec),
        "breakwater_qec": __version__,
        "scenarios": {},
    }
    for name in scenarios or SCENARIOS:
        cfg = scenario_config(name, tier, split)
        ex = study.build(cfg)
        budget = len(ex.layouts["typed"])
        chosen = frozenset(int(s) for s in policy(ex.op, budget))
        bad = chosen - frozenset(ex.op.protectable)
        if bad or len(chosen) > budget:
            raise ValueError(
                f"{name}: policy returned {len(chosen)} sites for budget {budget}"
                + (f", {len(bad)} not protectable" if bad else "")
            )
        ex.layouts = {"submission": chosen, **{k: ex.layouts[k] for k in REFERENCES}}
        ev = events(ex.op, int(cfg["events"]), int(cfg["seed"]))
        t0 = time.perf_counter()
        quiet = {b: ex.quiet(b, TIERS[tier]["quiet_shots"]) for b in ("Z", "X")}
        fails = {arm: np.zeros(len(ev["onset"])) for arm in ex.layouts}
        for e in range(len(ev["onset"])):
            for b in ("Z", "X"):
                for arm in ex.layouts:
                    r = ex.task(e, ev["xy"][e], ev["onset"][e], arm, b)
                    fails[arm][e] += r["hist"]["D0"][1] / r["shots"] / 2.0  # mean over the two bases
        q = sum(quiet[b]["fails"] / quiet[b]["shots"] for b in ("Z", "X")) / 2.0
        result["scenarios"][name] = {
            "config": cfg,
            "budget": budget,
            "layout_sha": _layout_hash(chosen),
            "layout": sorted(chosen),
            "quiet": q,
            "per_event": {k: v.tolist() for k, v in fails.items()},
            "seconds": time.perf_counter() - t0,
            "score": score(fails, q),
        }
        (out / "bench.json").write_text(json.dumps(result, indent=1))
    result["headline"] = headline(result)
    (out / "bench.json").write_text(json.dumps(result, indent=1))
    return result


def load_decoder(spec: str):
    if spec == "builtin:E":
        from .decoders import EstimatedEventDecoder

        return lambda ex, arm, basis: EstimatedEventDecoder(ex, arm, basis)
    if spec == "builtin:D0":
        return lambda ex, arm, basis: ex.d0(basis)
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)


def run_decoder(
    decoder_spec: str,
    out: str | Path,
    tier: str = "quick",
    split: str = "dev",
    scenarios: Iterable[str] | None = None,
) -> dict:
    """Decoder track: the submitted decoder, D0 and the oracle F on the same shots, typed layout."""
    from dataclasses import replace as _replace

    import pymatching

    from .. import __version__
    from .experiment import _seed
    from .noise import add_noise

    make = load_decoder(decoder_spec)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    result: dict = {
        "format": FORMAT,
        "track": "decoder",
        "policy": decoder_spec,
        "tier": tier,
        "split": split,
        "source_sha256": None if decoder_spec.startswith("builtin:") else source_sha256(decoder_spec),
        "breakwater_qec": __version__,
        "scenarios": {},
    }
    for name in scenarios or SCENARIOS:
        cfg = scenario_config(name, tier, split)
        ex = study.build(cfg)
        ev = events(ex.op, int(cfg["events"]), int(cfg["seed"]))
        t0 = time.perf_counter()
        decs = {b: make(ex, "typed", b) for b in ("Z", "X")}
        fails = {k: np.zeros(len(ev["onset"])) for k in ("submission", "D0", "F")}
        for e in range(len(ev["onset"])):
            for b in ("Z", "X"):
                burst = _replace(
                    ex.burst,
                    x_mm=float(ev["xy"][e][0]),
                    y_mm=float(ev["xy"][e][1]),
                    onset=int(ev["onset"][e]),
                    protected=ex.layouts["typed"],
                    data_sites=ex.data_sites,
                )
                c = add_noise(ex.compiled[b], ex.p, burst)
                det, obs = c.compile_detector_sampler(seed=_seed(ex.seed, e, b)).sample(
                    ex.shots, separate_observables=True
                )
                f = pymatching.Matching.from_detector_error_model(
                    c.detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)
                )
                for k, m in (("submission", decs[b]), ("D0", ex.d0(b)), ("F", f)):
                    fails[k][e] += (np.asarray(m.decode_batch(det)) != obs).any(1).mean() / 2.0
        result["scenarios"][name] = {
            "config": cfg,
            "per_event": {k: v.tolist() for k, v in fails.items()},
            "seconds": time.perf_counter() - t0,
            "score": decoder_score(fails),
        }
        (out / "bench.json").write_text(json.dumps(result, indent=1))
    result["headline"] = _headline_from({k: v["score"] for k, v in result["scenarios"].items()}, "decoder")
    (out / "bench.json").write_text(json.dumps(result, indent=1))
    return result


RESOLVED_LEVEL = 0.025  # a ratio is reported only if its denominator is positive in 97.5% of resamples
EPS = 1e-12  # "positive" means above rounding error; real failure rates are far larger


def _ratio(num_pt: float, den_pt: float, num_bs: np.ndarray, den_bs: np.ndarray) -> dict:
    """num / den with a bootstrap interval, or unresolved: never a clamped denominator. Unresolved when the
    denominator's point estimate is not positive or more than 2.5% of its resamples are not, because then
    the ratio is unbounded or changes sign within the data's uncertainty."""
    out = {
        "resolved": False,
        "value": None,
        "lo": None,
        "hi": None,
        "denominator": float(den_pt),
        "denominator_ci95": [float(np.percentile(den_bs, 2.5)), float(np.percentile(den_bs, 97.5))],
    }
    if den_pt > EPS and np.mean(den_bs <= EPS) <= RESOLVED_LEVEL:
        r = num_bs / den_bs
        out.update(
            resolved=True,
            value=float(num_pt / den_pt),
            lo=float(np.percentile(r, 2.5)),
            hi=float(np.percentile(r, 97.5)),
        )
    return out


def decoder_score(fails: dict[str, np.ndarray], n_boot: int = 4000, seed: int = 7) -> dict:
    """Share of the gap between quiet matching (D0) and realised-event matching (F) the submission closes.

    F is matching with the realised burst's error model: a reference, not a bound. A decoder may beat it
    (scores above 1), since MWPM with the true model is not the Bayes-optimal decoder."""
    rng = np.random.default_rng(seed)
    n = len(fails["D0"])
    idx = rng.integers(0, n, size=(n_boot, n))
    d0, f, s = (fails[k] for k in ("D0", "F", "submission"))
    r = _ratio(float((d0 - s).mean()), float((d0 - f).mean()), (d0 - s)[idx].mean(-1), (d0 - f)[idx].mean(-1))
    return {
        "gap_closed": r["value"],
        "lo": r["lo"],
        "hi": r["hi"],
        "resolved": r["resolved"],
        "gap_D0_minus_F": r["denominator"],
        "gap_ci95": r["denominator_ci95"],
        "fail_D0": float(d0.mean()),
        "fail_F": float(f.mean()),
        "fail_submission": float(s.mean()),
    }


def _close(a, b) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))
    return a == b


def validate(path: str | Path) -> dict:
    """Recompute a run from its stored per-event results and check it against the frozen benchmark.

    Checked: the format; each scenario's configuration against the frozen one; the number of events per
    layout or decoder; every stored score, interval and resolution flag against a recomputation; for layout
    runs, the budget against the typed band of the scenario's operation, the layout against its hash, the
    budget and the operation's protectable sites; completeness (all scenarios present). The recomputed
    scores are returned, and the leaderboard ranks those, never stored headlines."""
    r = json.loads((Path(path) / "bench.json").read_text())
    problems: list[str] = []
    recomputed: dict = {}
    if r.get("format") != FORMAT:
        problems.append(f"unknown format {r.get('format')!r}")
    track = r.get("track", "layout")
    for name, s in r.get("scenarios", {}).items():
        if name not in SCENARIOS:
            problems.append(f"{name}: not a benchmark scenario")
            continue
        cfg = scenario_config(name, r["tier"], r["split"])
        if s.get("config") != cfg:
            problems.append(f"{name}: configuration differs from the frozen scenario")
        pe = {k: np.asarray(v, float) for k, v in s.get("per_event", {}).items()}
        need = ("submission", "D0", "F") if track == "decoder" else ("submission",) + REFERENCES
        if set(need) - set(pe):
            problems.append(f"{name}: per-event results missing for {sorted(set(need) - set(pe))}")
            continue
        if any(len(v) != int(cfg["events"]) for v in pe.values()):
            problems.append(f"{name}: per-event results do not have {cfg['events']} events")
            continue
        if track == "decoder":
            got = decoder_score(pe)
        else:
            op, _ = study.operation(cfg)
            budget = len(ops.typed_band(op, int(cfg["w"])))
            if s.get("budget") != budget:
                problems.append(f"{name}: recorded budget {s.get('budget')} is not the typed band's {budget}")
            lay = frozenset(int(q) for q in s.get("layout", []))
            if "layout" not in s:
                problems.append(f"{name}: no recorded layout")
            elif _layout_hash(lay) != s.get("layout_sha"):
                problems.append(f"{name}: layout does not match its hash")
            if len(lay) > budget:
                problems.append(f"{name}: layout exceeds the budget")
            if lay - frozenset(op.protectable):
                problems.append(f"{name}: layout protects sites that are not protectable")
            got = score(pe, float(s["quiet"]))
        if not _close(got, s.get("score")):
            problems.append(f"{name}: stored scores or intervals do not follow from the per-event results")
        recomputed[name] = got
    missing = sorted(set(SCENARIOS) - set(r.get("scenarios", {})))
    return {
        "valid": not problems,
        "complete": not missing,
        "missing_scenarios": missing,
        "problems": problems,
        "track": track,
        "tier": r.get("tier"),
        "split": r.get("split"),
        "scores": recomputed,
        "headline": _headline_from(recomputed, track),
    }


def _headline_from(scores: dict, track: str) -> dict:
    key = "gap_closed" if track == "decoder" else None
    vals = []
    for s in scores.values():
        v = s.get(key) if key else s["submission"]["value"]
        if v is not None:
            vals.append(v)
    return {
        "submission": float(np.mean(vals)) if vals else None,
        "scenarios_resolved": len(vals),
        "scenarios": len(scores),
    }


def leaderboard(paths: Iterable[str | Path]) -> str:
    """Ranked tables of valid, complete, full-tier test-split runs, one per track, ranked by scores
    recomputed from each run's per-event results (stored headlines are ignored)."""
    rows: dict[str, list] = {"layout": [], "decoder": []}
    skipped = []
    for p in paths:
        p = Path(p)
        if not (p / "bench.json").exists():
            continue
        v = validate(p)
        r = json.loads((p / "bench.json").read_text())
        if not (v["valid"] and v["complete"] and r["tier"] == "full" and r["split"] == "test"):
            skipped.append(
                f"{p.name} ({'invalid' if not v['valid'] else 'incomplete' if not v['complete'] else r['tier'] + '/' + r['split']})"
            )
            continue
        h = v["headline"]
        if h["submission"] is None:
            skipped.append(f"{p.name} (no scenario resolved)")
            continue
        rows[v["track"]].append(
            (
                h["submission"],
                r["policy"],
                (r.get("source_sha256") or "builtin")[:12],
                p.name,
                f"{h['scenarios_resolved']} of {h['scenarios']}",
            )
        )
    out = [
        "# Benchmark leaderboard",
        "",
        "Full tier, test split, validated runs only; scores recomputed from the "
        "stored per-event results. A score is the mean over the scenarios where it is resolved.",
        "",
    ]
    for track, label in (
        ("layout", "mean fraction of burst excess removed"),
        ("decoder", "mean share of the gap between quiet matching and realised-event matching"),
    ):
        out += [
            f"## {track.capitalize()} track ({label})",
            "",
            "| rank | submission | score | scenarios resolved | source | run |",
            "|---|---|---|---|---|---|",
        ]
        for i, (sc, pol, sha, name, res) in enumerate(sorted(rows[track], reverse=True), 1):
            out.append(f"| {i} | {pol} | {sc:.3f} | {res} | {sha} | {name} |")
        out.append("")
    if skipped:
        out += ["Not ranked: " + ", ".join(skipped) + ".", ""]
    return "\n".join(out)


def score(fails: dict[str, np.ndarray], quiet: float, n_boot: int = 4000, seed: int = 7) -> dict:
    """Fraction of the burst excess removed, (fail_none - fail_layout) / (fail_none - fail_quiet), with a
    paired event-bootstrap interval; unresolved (value None) when the burst excess is not clearly positive."""
    rng = np.random.default_rng(seed)
    n = len(fails["none"])
    idx = rng.integers(0, n, size=(n_boot, n))
    none = fails["none"]
    den_bs = none[idx].mean(-1) - quiet
    out: dict = {}
    for arm, f in fails.items():
        if arm == "none":
            continue
        out[arm] = _ratio(
            float((none - f).mean()), float(none.mean() - quiet), (none - f)[idx].mean(-1), den_bs
        )
        out[arm]["removed"] = out[arm]["value"]
    d = fails["submission"] - fails["typed"]
    bd = d[idx].mean(-1)
    out["submission_minus_typed"] = {
        "failure": float(d.mean()),
        "lo": float(np.percentile(bd, 2.5)),
        "hi": float(np.percentile(bd, 97.5)),
    }
    return out


def headline(result: dict) -> dict:
    """Mean of each arm's resolved scenario scores (None if none resolved), with the count resolved."""
    arms = ("submission", "typed", "shallow")
    out: dict = {}
    for a in arms:
        v = [
            s["score"][a]["removed"]
            for s in result["scenarios"].values()
            if s["score"][a]["removed"] is not None
        ]
        out[a] = float(np.mean(v)) if v else None
        out[f"{a}_resolved"] = len(v)
    return out


def table(paths: Iterable[str | Path]) -> str:
    """Markdown table of runs, from scores recomputed from each run's per-event results."""
    rows = []
    for p in paths:
        v = validate(p)
        r = json.loads((Path(p) / "bench.json").read_text())
        rows.append((r, v))
    names = list(dict.fromkeys(n for r, _ in rows for n in r["scenarios"]))
    lines = [
        "| policy | tier / split | valid | mean | " + " | ".join(names) + " |",
        "|---|---|---|---|" + "---|" * len(names),
    ]

    def cell(sc):
        if sc is None:
            return ""
        if not sc.get("resolved", True) or sc.get("value", sc.get("gap_closed")) is None:
            return "unresolved"
        val = sc.get("value", sc.get("gap_closed"))
        return f"{val:.2f} ({sc['lo']:.2f}-{sc['hi']:.2f})"

    for r, v in rows:
        h = v["headline"]
        cells = []
        for n in names:
            sc = v["scores"].get(n)
            cells.append(cell(None if sc is None else (sc if v["track"] == "decoder" else sc["submission"])))
        mean = (
            "unresolved"
            if h["submission"] is None
            else f"{h['submission']:.2f} ({h['scenarios_resolved']} of {h['scenarios']})"
        )
        lines.append(
            f"| {r['policy']} | {r['tier']} / {r['split']} | {'yes' if v['valid'] else 'NO'} | {mean} | "
            + " | ".join(cells)
            + " |"
        )
    lines += [
        "",
        "Each cell: the layout track's fraction of the burst excess removed under decoder D0, or the "
        "decoder track's share of the D0-to-realised-event-matching gap, with a 95% paired event-bootstrap "
        "interval; 'unresolved' where the denominator is not clearly positive. Scores are recomputed from "
        "stored per-event results.",
    ]
    return "\n".join(lines)
