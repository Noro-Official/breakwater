"""Frozen analyses of the two M4 forms (protocols/m4_fabricate_once.json, protocols/m4_sensing.json).

Exactly one form runs, chosen by M3's decision. Neither samples anything here; inputs are the block files
the runner writes, one TaskTable per program (fabricate-once) or one table with extra decoders (sensing).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from breakwater_qec.bootstrap import StratifiedEventBootstrap, interval
from breakwater_qec.estimands import excess_risk
from breakwater_qec.events import EventBank

from .m3_analysis import load_table, quiet_baseline


def certificate(protocol: dict, events_file: str | Path, quiet_files: dict, block_dirs: dict) -> dict:
    """Fabricate-once certificate: per program, typed against each budget-matched alternative.

    quiet_files and block_dirs map program -> path. Programs differ in their circuits, so each has its own
    quiet baseline; all share one event bank and the bootstrap draws (common random numbers).
    """
    a = protocol["analysis"]
    bank = EventBank.from_npz(events_file)
    boot = StratifiedEventBootstrap(bank, n_boot=a["bootstrap"]["n_boot"], seed=a["bootstrap"]["seed"])
    programs = protocol["programs"]
    alts = [x for x in ("shallow", "memory") if x in protocol["arms"]]
    n_cmp = len(programs) * len(alts)
    level = 1 - 0.05 / n_cmp
    failures: list[str] = []
    rows, retained = [], []
    for prog in programs:
        table, f, _sec = load_table(block_dirs[prog], bank.n)
        failures += [f"{prog}: {x}" for x in f]
        if f:
            continue
        baseline, _ = quiet_baseline(quiet_files[prog], ("D0",), seed=82004, n_boot=a["bootstrap"]["n_boot"])

        def ex(arm, reps=False, table=table, baseline=baseline):
            return excess_risk(
                table,
                boot,
                arm,
                "D0",
                baseline,
                replicates=reps,
                within_event=a["bootstrap"]["within_event"],
            )

        t, tr = ex("typed"), ex("typed", True)
        for alt in alts:
            v, vr = ex(alt), ex(alt, True)
            lo, hi = interval(tr - vr, level)
            ok = hi < 0 or hi < 0.10 * v
            rows.append(
                {
                    "program": prog,
                    "comparison": f"typed - {alt}",
                    "typed": t,
                    "alternative": v,
                    "diff": t - v,
                    "diff_ci_adjusted": [lo, hi],
                    "passes": bool(ok),
                    "how": "typed lower" if hi < 0 else ("within the 10% margin" if ok else "fails"),
                }
            )
        if "universal" in protocol["arms"] and "memory" in protocol["arms"]:
            m, mr = ex("memory"), ex("memory", True)
            u, ur = ex("universal"), ex("universal", True)
            with np.errstate(divide="ignore", invalid="ignore"):
                share_reps = (mr - tr) / (mr - ur)
            retained.append(
                {
                    "program": prog,
                    "share": (m - t) / (m - u) if m != u else None,
                    "ci_adjusted": interval(share_reps, 1 - 0.05 / len(programs)),
                }
            )
    valid = not failures and len(rows) == n_cmp
    return {
        "protocol": protocol["name"],
        "valid": valid,
        "failures": failures,
        "comparisons": rows,
        "retained_universal_benefit": retained,
        "level": level,
        "certificate": (
            "passes" if valid and all(r["passes"] for r in rows) else "fails" if valid else "not evaluated"
        ),
        "conditional_on": a["certificate"]["says_nothing_about"],
    }


def sensing(protocol: dict, events_file: str | Path, quiet_file: str | Path, block_dir: str | Path) -> dict:
    """Share of the oracle gain an estimated-event decoder keeps, per layout and localisation error."""
    a = protocol["analysis"]
    bank = EventBank.from_npz(events_file)
    boot = StratifiedEventBootstrap(bank, n_boot=a["bootstrap"]["n_boot"], seed=a["bootstrap"]["seed"])
    table, failures, _ = load_table(block_dir, bank.n)
    decs = tuple(protocol["decoders"])
    baseline, _ = quiet_baseline(quiet_file, decs, seed=83004, n_boot=a["bootstrap"]["n_boot"])
    out = {"protocol": protocol["name"], "failures": failures, "valid": not failures, "curves": {}}
    if failures:
        return out
    for arm in protocol["arms"]:

        def ex(dec, reps=False, arm=arm):
            return excess_risk(
                table,
                boot,
                arm,
                dec,
                baseline,
                replicates=reps,
                within_event=a["bootstrap"]["within_event"],
            )

        d0, d0r, f, fr = ex("D0"), ex("D0", True), ex("F"), ex("F", True)
        curve, requirement = [], None
        for s in protocol["sigma_mm"]:
            name = f"Fest_{s:g}"
            e, er = ex(name), ex(name, True)
            with np.errstate(divide="ignore", invalid="ignore"):
                reps = (d0r - er) / (d0r - fr)
            ci = interval(reps)
            share = (d0 - e) / (d0 - f) if d0 != f else None
            curve.append({"sigma_mm": s, "excess": e, "share_of_oracle_gain": share, "ci95": ci})
            if ci[0] > 0.5:
                requirement = s
        out["curves"][arm] = {"D0": d0, "F": f, "points": curve, "largest_sigma_keeping_half": requirement}
    return out
