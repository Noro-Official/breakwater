"""Open-model layout study: does the typed layout beat the shallow one under the open burst model?

`run(config, out)` writes an event bank, a quiet baseline and one block file per event (Breakwater's block
format); `analyze(out)` applies the same paired, event-stratified statistics as PACER's studies.
Configurations are named in CONFIGS so every run is reproducible from its name.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .. import operations as ops
from .experiment import Experiment, events
from .noise import Burst

CNOT_BASES = {"prep": {"A": "X"}, "measure": {"A": "Z"}}
BASE = {
    "op": "cnot",
    "d": 5,
    "w": 2,
    "p": 1e-3,
    "shots": 1024,
    "events": 240,
    "seed": 91001,
    "burst": {
        "length_mm": 2.0,
        "tau_rounds": 5.0,
        "duration_rounds": 25,
        "p_data": 0.2,
        "p_ancilla": 0.3,
        "p_report": 0.3,
        "p_phase": 0.0,
    },
}


def _cfg(**kw) -> dict:
    c = json.loads(json.dumps(BASE))
    for k, v in kw.items():
        if k in c["burst"]:
            c["burst"][k] = v
        else:
            c[k] = v
    return c


CONFIGS = {
    "cnot_d5_central": _cfg(),
    "cnot_d5_short_footprint": _cfg(length_mm=1.0),
    "cnot_d5_long_footprint": _cfg(length_mm=4.0),
    "cnot_d5_report_only": _cfg(p_ancilla=0.0, p_data=0.0, p_report=0.4),
    "cnot_d5_no_reports": _cfg(p_report=0.0),
    "cnot_d5_long_burst": _cfg(tau_rounds=20.0),
    "cnot_d7_central": _cfg(d=7, w=3, events=160),
    "parity3_d5_central": _cfg(op="parity3"),
    # measured mechanism missing from PACER: phase errors that protection does not remove (Kurilovich et al. 2025)
    "cnot_d5_phase_errors": _cfg(p_phase=0.2),
    "cnot_d5_phase_only": _cfg(p_phase=0.3, p_ancilla=0.0, p_data=0.0, p_report=0.0),
    # deployable burst-aware decoding: E estimates the burst from the syndrome (open_model/decoders.py)
    "cnot_d5_estimated": _cfg(decoders=("D0", "F", "E"), events=160),
    # PACER's headline distance
    "cnot_d9_central": _cfg(d=9, w=4, events=120, shots=1024),
    # gap-engineered T1 bursts are short (about 10-35 rounds at 1 us): a short burst
    "cnot_d5_short_burst": _cfg(tau_rounds=2.0, duration_rounds=10),
}


def operation(cfg: dict):
    """The configuration's annotated operation, and extra Experiment arguments (no circuit compiled)."""
    d = int(cfg["d"])
    if cfg["op"] == "cnot":
        return ops.cnot(d, pre=d, post=d), CNOT_BASES
    if cfg["op"].startswith("parity"):
        return ops.parity_measurement(d, int(cfg["op"][6:]), pre=d, post=d), {}
    raise KeyError(cfg["op"])


def build(cfg: dict) -> Experiment:
    op, kw = operation(cfg)
    return Experiment(
        op,
        Burst(0.0, 0.0, 0, **cfg["burst"]),
        p=cfg["p"],
        w=cfg["w"],
        shots=cfg["shots"],
        seed=cfg["seed"],
        decoders=tuple(cfg.get("decoders", ("D0", "F"))),
        **kw,
    )


def run(name: str, out: str | Path, shard: int = 0, of: int = 1) -> None:
    cfg = CONFIGS[name]
    out = Path(out) / name
    (out / "blocks").mkdir(parents=True, exist_ok=True)
    ex = build(cfg)
    ev = events(ex.op, int(cfg["events"]), int(cfg["seed"]))
    np.savez(out / "events.npz", **ev)
    (out / "config.json").write_text(json.dumps({"name": name, **cfg, "describe": ex.describe()}, indent=1))
    if shard == 0 and not (out / "quiet.json").exists():
        (out / "quiet.json").write_text(json.dumps({b: ex.quiet(b, 200_000) for b in ("Z", "X")}))
    for e in range(shard, len(ev["onset"]), of):
        f = out / "blocks" / f"e{e:05d}.json"
        if f.exists():
            continue
        t = time.perf_counter()
        rows = [ex.task(e, ev["xy"][e], ev["onset"][e], arm, b) for b in ("Z", "X") for arm in ex.layouts]
        f.write_text(json.dumps({"rows": rows, "seconds": time.perf_counter() - t}))


def analyze(folder: str | Path, n_boot: int = 4000) -> dict:
    from ..bootstrap import StratifiedEventBootstrap
    from ..estimands import QuietBaseline, contrast, decoder_contrast, excess_risk
    from ..events import EventBank
    from ..m3_analysis import load_table

    folder = Path(folder)
    z = np.load(folder / "events.npz")
    bank = EventBank(stratum=z["stratum"], pool_counts=z["pool_counts"], sha256="open-model")
    table, failures, sec = load_table(folder / "blocks", bank.n)
    q = json.loads((folder / "quiet.json").read_text())
    base = QuietBaseline.shared(
        {m: (q[m]["fails"], q[m]["shots"]) for m in ("Z", "X")},
        ("D0", "F"),
        jeffreys_seed=91004,
        n_boot=n_boot,
    )
    has_e = all("E" in q[m] for m in ("Z", "X"))
    if has_e:  # E: its own baseline, pooled over layouts (quiet failures counted on the same quiet shots)
        rng = np.random.default_rng(91006)
        for m in ("Z", "X"):
            fe, ne = sum(q[m]["E"].values()), q[m]["shots"] * len(q[m]["E"])
            base.point[("E", m)] = fe / ne
            base.draws[("E", m)] = rng.beta(fe + 0.5, ne - fe + 0.5, size=n_boot)
    boot = StratifiedEventBootstrap(bank, n_boot=n_boot, seed=91005)
    done = sorted({e for k, s in table.shots.items() for e in np.nonzero(s)[0]})
    out = {
        "config": json.loads((folder / "config.json").read_text()),
        "events_done": len(done),
        "failures": failures,
        "seconds_per_task": sec,
    }
    if failures or len(done) < bank.n:
        out["note"] = "incomplete"
        return out
    decs = ("D0", "F", "E") if has_e else ("D0", "F")
    out["excess"] = {
        f"{a}|{d}": excess_risk(table, boot, a, d, base)
        for a in ("typed", "shallow", "none", "universal")
        for d in decs
    }
    rows = []
    comps = [
        ("shallow - typed", "D0"),
        ("none - typed", "D0"),
        ("typed - universal", "D0"),
        ("shallow - typed", "F"),
    ]
    if has_e:
        comps += [("shallow - typed", "E"), ("none - typed", "E")]
    for comp, dec in comps:
        a, b = [x.strip() for x in comp.split("-")]
        c = contrast(table, boot, a, b, dec, base, within_event="binomial")
        rows.append(
            {
                "comparison": comp,
                "decoder": dec,
                "diff": c.diff,
                "diff_ci95": c.diff_ci,
                "ratio": c.ratio,
                "ratio_ci95": c.ratio_ci,
            }
        )
    out["comparisons"] = rows
    dc = decoder_contrast(table, boot, "typed", "D0", "F", base, within_event="paired")
    out["oracle_gain_typed"] = {"diff": dc.diff, "diff_ci95": dc.diff_ci}
    if has_e:
        out["estimated_gain"] = {}
        for arm in ("typed", "shallow", "none"):
            g = decoder_contrast(table, boot, arm, "D0", "E", base, within_event="paired")
            o = decoder_contrast(table, boot, arm, "D0", "F", base, within_event="paired")
            out["estimated_gain"][arm] = {
                "D0_minus_E": g.diff,
                "ci95": g.diff_ci,
                "deployable": g.deployable,
                "share_of_oracle_gain": g.diff / o.diff if o.diff > 0 else None,
            }
    return out
