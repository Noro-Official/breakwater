"""Two pre-registered follow-ups to the hold-the-merge studies: `breakwater hold followup`.

``onset``    HOLD_ONSET_DOSE_MATCHED_01. Study MB's 64 dose-matched impacts per distance (d = 9 to 15), run
             again with the burst channels read at the onset round instead of the plateau (the weaker
             amplitude convention of F1/BQ1). Does the hold's growth with distance survive the weaker bursts,
             and if not, where does the benefit stop?
``trigger``  HOLD_TRIGGER_HELDOUT_01. Fresh 256-impact banks at d = 9 and 11 with the burst onset drawn at
             random for every impact. The standard, always-hold and detection-count-triggered schedules are
             scored on the same impacts. Replaces TI9's 27% [2%, 64%] retained-benefit figure.

Each study's protocol (``protocols/<NAME>.json``) is registered by merging it to main of
Noro-Official/breakwater; every step checks that commit over the GitHub API, as ``hold confirm`` does.

    breakwater hold followup protocol  --study onset
    breakwater hold followup calibrate --study trigger --registered SHA -d 9 --basis Z   # quiet shots only
    breakwater hold followup run       --study onset   --registered SHA -d 15 --shard 3/16
    breakwater hold followup analyze   --study onset
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from breakwater_qec.hold import confirm as _c

REPO = _c.REPO
STUDIES = {"onset": "HOLD_ONSET_DOSE_MATCHED_01.json", "trigger": "HOLD_TRIGGER_HELDOUT_01.json"}
NotRegistered = _c.NotRegistered
_write, _refuse, _now, _when = _c._write, _c._refuse, _c._now, _c._when


def protocol_bytes(study: str) -> bytes:
    return resources.files("breakwater_qec.hold").joinpath("protocols", STUDIES[study]).read_bytes()


def protocol(study: str) -> dict:
    return json.loads(protocol_bytes(study))


def protocol_sha256(study: str) -> str:
    return hashlib.sha256(protocol_bytes(study)).hexdigest()


def driver_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def check_registration(study: str, commit: str, fetch=_c._get) -> dict:
    """``commit`` must be on main of the public repository and hold this study's protocol byte for byte."""
    p = protocol(study)
    if "PENDING" in json.dumps(p["analysis"]):
        raise NotRegistered("the protocol still has a pending choice; it cannot be registered")
    path = "src/breakwater_qec/hold/protocols/" + STUDIES[study]
    raw = fetch(f"https://raw.githubusercontent.com/{REPO}/{commit}/{path}")
    if hashlib.sha256(raw).hexdigest() != protocol_sha256(study):
        raise NotRegistered(f"the protocol at {commit[:12]} differs from this installation's")
    info = json.loads(fetch(f"https://api.github.com/repos/{REPO}/commits/{commit}"))
    cmp = json.loads(fetch(f"https://api.github.com/repos/{REPO}/compare/{commit}...main"))
    if cmp.get("status") not in ("ahead", "identical"):
        raise NotRegistered(f"{commit[:12]} is not on main")
    return {
        "repository": REPO,
        "commit": info["sha"],
        "committed_at": info["commit"]["committer"]["date"],
        "protocol_sha256": protocol_sha256(study),
    }


# ------------------------------------------------------------------------------------------ simulator


class Simulator:
    """The released PACER simulator under the MB freeze, with both amplitude conventions and the TI9 trigger.

    ``onset`` is the simulator's own ``finite_distance_crossover.event_channels`` (amplitude read at the onset
    round), captured before ``load('mb')`` swaps that module attribute for the plateau version."""

    def __init__(self, path: str | Path | None = None):
        from breakwater_qec.hold.simulator import find_simulator  # noqa: PLC0415

        sim = find_simulator(path)
        if sim is None:
            raise FileNotFoundError("PACER simulator not found (lattice-surgery-burst-protection checkout)")
        self.root = sim
        if str(sim) not in sys.path:
            sys.path.insert(0, str(sim))
        import pinned_env  # type: ignore[import-not-found]  # noqa: PLC0415

        self.pinned = pinned_env.activate("P4_MB_FREEZE.json")
        import p4_flagship_studies as m  # type: ignore[import-not-found]  # noqa: PLC0415

        onset = m.fdc.event_channels
        if onset is m.r2.plateau_event_channels or onset.__module__ != m.fdc.__name__:
            raise RuntimeError(
                "finite_distance_crossover.event_channels was already replaced in this process"
            )
        self.m = m
        self.mb_freeze, self.context = m.load("mb")
        self.channels = {"onset": onset, "plateau": m.r2.plateau_event_channels}

    def base(self, d: int) -> dict:
        return self.m.configure(self.context, d)

    def pool(self, d: int, specs: list) -> tuple[np.ndarray, str]:
        xs, _labels, meta = self.m.bank(self.mb_freeze, self.base(d), specs)
        return np.asarray(xs, float), meta["sha256"]

    def models(self, d: int) -> dict:
        return self.m.upstream.prepare_models(self.base(d))

    def geometry(self, model: dict, d: int) -> dict:
        return self.m.trigger_geometry(model, d)

    def sample(
        self,
        model: dict,
        convention: str,
        x0: np.ndarray | None,
        onset: int,
        tau: int,
        q_phi: float,
        shots: int,
        seed: int,
        geo: dict | None = None,
    ) -> dict:
        """Per-shot D0C failures (and the trigger statistic ``wmax`` when ``geo`` is given). ``x0 = None``
        samples burst-free shots (TI9's zeroed channels)."""
        if x0 is None:
            ch = self.m.quiet_channels(model)
        else:
            ch = self.channels[convention](model, x0, int(onset), int(tau), float(q_phi))
        return self.m.run_shots(model, ch, shots, seed, ("D0C",), geo)

    def task_seed(self, *parts) -> int:
        return int(self.m.p.task_seed(*parts))


# ------------------------------------------------------------------------------------------ statistics


def label(ci: list) -> str:
    return "BENEFIT" if ci[1] < 1 else ("HARM" if ci[0] > 1 else "UNRESOLVED")


def paired_ratio(num: np.ndarray, den: np.ndarray, draws: np.ndarray) -> dict:
    """sum(num) / sum(den) with a percentile interval over impact resamples; a zero sum counts 0.5."""
    ns, ds = np.maximum(num[draws].sum(1), 0.5), np.maximum(den[draws].sum(1), 0.5)
    r = ns / ds
    return {
        "ratio": float(max(num.sum(), 0.5) / max(den.sum(), 0.5)),
        "ratio_95pct": [float(v) for v in np.percentile(r, [2.5, 97.5])],
        "numerator_failures": int(num.sum()),
        "denominator_failures": int(den.sum()),
    }


def draws_for(n: int, reps: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(reps, n))


def log_ratio_slope(ds: list[int], num: dict, den: dict, reps: int, seed: int) -> dict:
    """Least-squares slope of log(sum held / sum standard) on d, with independent impact resamples per
    distance (a zero sum counts 0.5), as MB's trend but without dropping replicates."""
    rng = np.random.default_rng(seed)
    x = np.asarray(ds, float)
    xc = x - x.mean()
    L = np.empty((reps, len(ds)))
    pt = np.empty(len(ds))
    for j, d in enumerate(ds):
        n = len(den[d])
        dr = rng.integers(0, n, size=(reps, n))
        L[:, j] = np.log(np.maximum(num[d][dr].sum(1), 0.5) / np.maximum(den[d][dr].sum(1), 0.5))
        pt[j] = np.log(max(num[d].sum(), 0.5) / max(den[d].sum(), 0.5))
    slopes = (L - L.mean(1, keepdims=True)) @ xc / (xc @ xc)
    lo, hi = (float(v) for v in np.percentile(slopes, [2.5, 97.5]))
    cross_bt = np.asarray([_crossing(x, row) for row in L])
    found = np.isfinite(cross_bt)
    return {
        "distances": list(ds),
        "slope": float((pt - pt.mean()) @ xc / (xc @ xc)),
        "slope_95pct": [lo, hi],
        "label": "GROWS" if hi < 0 else ("SHRINKS" if lo > 0 else "UNRESOLVED"),
        "crossover_distance": _crossing(x, pt) if np.isfinite(_crossing(x, pt)) else None,
        "crossover_found_fraction": float(found.mean()),
        "crossover_95pct": [float(v) for v in np.percentile(cross_bt[found], [2.5, 97.5])]
        if found.sum() >= 100
        else None,
    }


def _crossing(x: np.ndarray, logr: np.ndarray) -> float:
    """Distance where the log ratio first goes from >= 0 to < 0, linear between adjacent distances."""
    for j in range(len(x) - 1):
        a, c = logr[j], logr[j + 1]
        if a >= 0 > c:
            return float(x[j] + a * (x[j + 1] - x[j]) / (a - c))
    return float("nan")


# ------------------------------------------------------------------------------------------ onset study


def _onset_impacts(sim: Any, p: dict, d: int) -> np.ndarray:
    """MB's chosen impacts at distance d, regenerated and checked against the published selection."""
    sel = json.loads(
        resources.files("breakwater_qec.hold").joinpath("data", "p4_mb_selection.json").read_bytes()
    )
    ps = sel["per_distance"][str(d)]
    xs, _h = sim.pool(d, p["impacts"]["pools"][str(d)])
    idx = np.asarray(ps["chosen_indices"], int)
    ld = _c.log10_peak(xs)[idx]
    target = np.asarray(sel["target_log10_peak_dose"])
    gap = float(np.max(np.abs(ld - target)))
    if (
        abs(float(np.median(ld)) - ps["median_log10_peak_dose"]) > 1e-9
        or abs(gap - ps["max_abs_log10_dose_gap"]) > 1e-9
    ):
        raise RuntimeError(
            f"d = {d}: the regenerated MB impacts do not match the published selection's doses"
        )
    return xs[idx]


def _onset_task(p: dict, sim: Any, d: int):
    xs = _onset_impacts(sim, p, d)
    b = p["burst_model"]
    ls = p["logical_sampling"]
    shots = int(ls["shots_per_impact_basis_schedule"][str(d)])
    models = sim.models(d)

    def cell(i: int, basis: str, action: str, c: int, n: int) -> dict:
        seed = sim.task_seed(int(ls["trajectory_seed_base"]), p["study_id"], d, i, basis, c)
        o = sim.sample(
            models[(basis, action)],
            b["convention"],
            xs[i],
            d - 1,
            int(b["tau_rounds"]),
            float(b["q_phi"]),
            n,
            seed,
        )
        return {"D0C": int(o["D0C"].sum())}

    return len(xs), shots, cell, {}


# ------------------------------------------------------------------------------------------ trigger study


def onsets(p: dict, d: int, zz_start: int, n: int) -> np.ndarray:
    """Per-impact onset rounds, uniform on 0 .. zz_start + d - 1 (the last round of the standard ZZ merge)."""
    o = p["burst_model"]["onset"]
    return np.random.default_rng(int(o["seed"]) + d).integers(0, zz_start + d, size=n)


def calibrate(study: str, out: str | Path, registration: dict, sim: Any, distance: int, basis: str) -> dict:
    """Quiet (burst-free) standard-schedule shots: the smallest threshold with P(wmax >= T) <= the frozen
    false-trigger rate. No burst impact is drawn."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"calibration_d{distance}_{basis}.json"
    _refuse(path)
    p = protocol(study)
    cal = p["trigger"]["calibration"]
    m = sim.models(distance)[(basis, "base")]
    geo = sim.geometry(m, distance)
    chunks = []
    for k in range(int(cal["shots_per_distance_basis"]) // int(cal["chunk"])):
        seed = sim.task_seed(int(cal["seed_base"]), p["study_id"], "cal", distance, basis, k)
        chunks.append(sim.sample(m, "plateau", None, 0, 30, 0.0, int(cal["chunk"]), seed, geo)["wmax"])
    w = np.concatenate(chunks)
    hist = np.bincount(w)
    tail = hist[::-1].cumsum()[::-1] / len(w)
    cap = float(cal["max_false_trigger_per_gate"])
    T = next(t for t in range(len(tail) + 1) if t >= len(tail) or tail[t] <= cap)
    res = {
        "study_id": p["study_id"],
        "protocol_sha256": protocol_sha256(study),
        "driver_sha256": driver_sha256(),
        "registration": registration,
        "distance": distance,
        "basis": basis,
        "threshold": int(T),
        "quiet_false_trigger_per_gate": float(tail[T]) if T < len(tail) else 0.0,
        "shots": len(w),
        "wmax_histogram": hist.tolist(),
        "decision_round": int(geo["decision_round"]),
        "zz_start": int(geo["zz_start"]),
        "written_at": _now(),
    }
    _write(path, res)
    return res


def _trigger_task(p: dict, sim: Any, d: int, out: Path):
    thr = {}
    for basis in ("Z", "X"):
        f = out / f"calibration_d{d}_{basis}.json"
        if not f.is_file():
            raise RuntimeError(f"{f.name} missing: run calibrate first")
        cal = json.loads(f.read_text())
        if cal["protocol_sha256"] != protocol_sha256("trigger"):
            raise RuntimeError(f"{f.name} was made under a different protocol")
        thr[basis] = int(cal["threshold"])
    xs, pool_sha = sim.pool(d, p["impacts"]["pools"][str(d)])
    n_exp = int(p["impacts"]["events_per_distance"])
    if len(xs) != n_exp:
        raise RuntimeError("event count")
    b = p["burst_model"]
    ls = p["logical_sampling"]
    shots = int(ls["shots_per_impact_basis_schedule"][str(d)])
    models = sim.models(d)
    geo = {k: sim.geometry(models[(k, "base")], d) for k in ("Z", "X")}
    z0 = geo["Z"]["zz_start"]
    on = onsets(p, d, z0, len(xs))

    def cell(i: int, basis: str, action: str, c: int, n: int) -> dict:
        seed = sim.task_seed(int(ls["trajectory_seed_base"]), p["study_id"], d, i, basis, c)
        m = models[(basis, action)]
        o = sim.sample(
            m,
            "plateau",
            xs[i],
            int(on[i]),
            int(b["tau_rounds"]),
            float(b["q_phi"]),
            n,
            seed,
            sim.geometry(m, d),
        )
        fired = o["wmax"] >= thr[basis]
        return {
            "D0C": int(o["D0C"].sum()),
            "fired": int(fired.sum()),
            "D0C_fired": int(o["D0C"][fired].sum()),
            "D0C_not_fired": int(o["D0C"][~fired].sum()),
        }

    extra = {
        "thresholds": thr,
        "pool_sha256_informational": pool_sha,
        "onsets": on.tolist(),
        "zz_start": int(z0),
        "decision_round": int(geo["Z"]["decision_round"]),
    }
    return len(xs), shots, cell, extra


# ------------------------------------------------------------------------------------------ run


def run(
    study: str,
    out: str | Path,
    registration: dict,
    sim: Any,
    distance: int,
    shard: int = 0,
    shards: int = 1,
    max_minutes: float | None = None,
) -> dict:
    """Per-impact counts for one distance and one shard of its impacts, saved after every chunk (resumable)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    p = protocol(study)
    if distance not in p["circuit"]["distances"]:
        raise ValueError(f"d = {distance} is not in this study")
    n, shots, cell, extra = (
        _onset_task(p, sim, distance) if study == "onset" else _trigger_task(p, sim, distance, out)
    )
    chunk = int(p["logical_sampling"]["chunk_shots"])
    mine = [i for i in range(n) if i % shards == shard]
    path = out / f"counts_d{distance}_shard{shard}of{shards}.json"
    ident = {
        "study": study,
        "protocol_sha256": protocol_sha256(study),
        "distance": distance,
        "shard": shard,
        "shards": shards,
    }
    state = json.loads(path.read_text()) if path.exists() else None
    if state and state["identity"] != ident:
        raise RuntimeError(f"{path.name} belongs to a different run")
    if not state:
        state = {
            "identity": ident,
            "registration": registration,
            "driver_sha256": driver_sha256(),
            "started_at": _now(),
            "context": extra,
            "rows": [],
        }
    if _when(state["started_at"]) < _when(registration["committed_at"]):
        raise NotRegistered("this run started before the protocol was registered")
    t0 = time.time()
    done = {r["impact"] for r in state["rows"]}
    part = state.get("partial") or {}
    stopped = False
    n_chunks = -(-shots // chunk)
    for i in mine:
        if i in done:
            continue
        if part.get("impact") != i:
            part = {"impact": i}
        row: dict = {"impact": i}
        if study == "trigger":
            row["onset"] = int(extra["onsets"][i])
        for basis in ("Z", "X"):
            for action in ("base", "hold50"):
                key = f"{basis}_{action}"
                c, acc = part.get(key, [0, {}])
                while c < n_chunks:
                    if max_minutes is not None and (time.time() - t0) / 60 > max_minutes:
                        stopped = True
                        break
                    got = cell(i, basis, action, c, min(chunk, shots - c * chunk))
                    acc = {k: acc.get(k, 0) + v for k, v in got.items()}
                    c += 1
                    part[key] = [c, acc]
                    state["partial"] = part
                    state["updated_at"] = _now()
                    _write(path, state)
                if stopped:
                    break
                row[key] = acc
            if stopped:
                break
        if stopped:
            break
        state["rows"].append(row)
        state["partial"] = None
        state["updated_at"] = _now()
        _write(path, state)
    state["complete"] = len(state["rows"]) == len(mine)
    _write(path, state)
    return state


def gather(study: str, out: str | Path) -> dict[int, list[dict]]:
    out = Path(out)
    p = protocol(study)
    k = int(p["impacts"]["events_per_distance"])
    res = {}
    for d in p["circuit"]["distances"]:
        rows = {}
        for f in sorted(out.glob(f"counts_d{d}_shard*of*.json")):
            s = json.loads(f.read_text())
            if s["identity"]["protocol_sha256"] != protocol_sha256(study):
                raise RuntimeError(f"{f.name}: different protocol")
            for r in s["rows"]:
                rows[r["impact"]] = r
        if sorted(rows) != list(range(k)):
            raise RuntimeError(f"d = {d}: {len(rows)} of {k} impacts done")
        res[d] = [rows[i] for i in range(k)]
    return res


def _tot(rows: list[dict], action: str, key: str = "D0C") -> np.ndarray:
    return np.asarray([r[f"Z_{action}"][key] + r[f"X_{action}"][key] for r in rows], float)


# ------------------------------------------------------------------------------------------ analysis


def analyze_onset(rows: dict[int, list[dict]], p: dict) -> dict:
    a = p["analysis"]
    reps, seed = int(a["bootstrap_replicates"]), int(a["bootstrap_seed"])
    shots = {int(d): int(v) for d, v in p["logical_sampling"]["shots_per_impact_basis_schedule"].items()}
    ds = sorted(rows)
    per, num, den, usable = {}, {}, {}, []
    for d in ds:
        bb, hh = _tot(rows[d], "base"), _tot(rows[d], "hold50")
        r = paired_ratio(hh, bb, draws_for(len(bb), reps, seed + d))
        enough = bb.sum() >= int(a["min_standard_failures"])
        per[d] = r | {
            "label": label(r["ratio_95pct"]) if enough else "TOO_FEW_FAILURES",
            "standard_failure_rate": float(bb.sum() / (2 * len(bb) * shots[d])),
            "held_failure_rate": float(hh.sum() / (2 * len(hh) * shots[d])),
        }
        num[d], den[d] = hh, bb
        if enough:
            usable.append(d)
    trend = (
        log_ratio_slope(usable, num, den, reps, seed + 1)
        if len(usable) >= 3
        else {
            "distances": usable,
            "label": "UNRESOLVED",
            "reason": "fewer than 3 distances with enough failures",
        }
    )
    largest = max(ds)
    survives = trend["label"] == "GROWS" and per[largest]["label"] == "BENEFIT"
    benefit_from = None
    for d in sorted(ds, reverse=True):
        if per[d]["label"] != "BENEFIT":
            break
        benefit_from = d
    lam = _c.lambdas(
        {d: {"normal": den[d], "held": num[d]} for d in ds}, shots, reps, int(a["bootstrap_seed"]) + 2
    )
    return {
        "per_distance": per,
        "trend": trend,
        "outcome": "SURVIVES" if survives else "BOUNDARY",
        "benefit_at_and_above_distance": benefit_from,
        "lambda_secondary": lam,
    }


def analyze_trigger(rows: dict[int, list[dict]], p: dict, cals: dict) -> dict:
    a = p["analysis"]
    reps, seed = int(a["bootstrap_replicates"]), int(a["bootstrap_seed"])
    shots = {int(d): int(v) for d, v in p["logical_sampling"]["shots_per_impact_basis_schedule"].items()}
    res = {}
    for d in sorted(rows):
        r = rows[d]
        N, H = _tot(r, "base"), _tot(r, "hold50")
        T = _tot(r, "hold50", "D0C_fired") + _tot(r, "base", "D0C_not_fired")
        dr = draws_for(len(N), reps, seed + d)
        always, trig, vs = paired_ratio(H, N, dr), paired_ratio(T, N, dr), paired_ratio(T, H, dr)
        Ns, Hs, Ts = N[dr].sum(1), H[dr].sum(1), T[dr].sum(1)
        ok = Ns > Hs
        ret = (Ns[ok] - Ts[ok]) / (Ns[ok] - Hs[ok])
        ret_ci = [float(v) for v in np.percentile(ret, [2.5, 97.5])] if ok.sum() >= 100 else None
        point = float((N.sum() - T.sum()) / (N.sum() - H.sum())) if N.sum() > H.sum() else None
        always_lab = label(always["ratio_95pct"])
        if always_lab != "BENEFIT" or ret_ci is None:
            ret_lab = "NO_ALWAYS_HOLD_BENEFIT"
        elif ret_ci[0] >= float(a["retained_majority"]):
            ret_lab = "KEEPS_MOST"
        elif ret_ci[1] < float(a["retained_majority"]):
            ret_lab = "KEEPS_LESS_THAN_HALF"
        else:
            ret_lab = "UNRESOLVED"
        fired = (_tot(r, "base", "fired") + _tot(r, "hold50", "fired")) / (4 * shots[d])
        on = np.asarray([x["onset"] for x in r])
        dec = cals[d]["Z"]["decision_round"]
        sub = {}
        for name, m in (("onset_at_or_before_decision", on <= dec), ("onset_after_decision", on > dec)):
            if m.sum() >= 2:
                sub[name] = {
                    "impacts": int(m.sum()),
                    "standard": int(N[m].sum()),
                    "always_hold": int(H[m].sum()),
                    "triggered": int(T[m].sum()),
                    "mean_fired_fraction": float(fired[m].mean()),
                }
        res[d] = {
            "always_hold_over_standard": always | {"label": always_lab},
            "triggered_over_standard": trig | {"label": label(trig["ratio_95pct"])},
            "triggered_over_always_hold": vs,
            "benefit_retained": {
                "point": point,
                "95pct": ret_ci,
                "label": ret_lab,
                "replicates_with_always_hold_gain": float(ok.mean()),
                "interval_width": (ret_ci[1] - ret_ci[0]) if ret_ci else None,
            },
            "mean_fired_fraction_on_burst_shots": float(fired.mean()),
            "thresholds": {b: cals[d][b]["threshold"] for b in ("Z", "X")},
            "quiet_false_trigger_per_gate": {
                b: cals[d][b]["quiet_false_trigger_per_gate"] for b in ("Z", "X")
            },
            "by_onset": sub,
        }
    return {"per_distance": res}


def analyze(study: str, out: str | Path) -> dict:
    out = Path(out)
    path = out / "verdict.json"
    _refuse(path)
    p = protocol(study)
    rows = gather(study, out)
    if study == "onset":
        body = analyze_onset(rows, p)
    else:
        cals = {
            d: {b: json.loads((out / f"calibration_d{d}_{b}.json").read_text()) for b in ("Z", "X")}
            for d in rows
        }
        body = analyze_trigger(rows, p, cals)
    res = {
        "study_id": p["study_id"],
        "protocol_sha256": protocol_sha256(study),
        "driver_sha256": driver_sha256(),
        "decision_rule": p["analysis"]["decision_rule_text"],
        **body,
        "event_records": {d: r for d, r in rows.items()},
        "written_at": _now(),
    }
    _write(path, res)
    return res


def timing(sim: Any, study: str, distance: int, shots: int = 200, seed: int = 1) -> dict:
    """Seconds per shot at one distance on a pool and seeds outside the study."""
    p = protocol(study)
    study_seeds = {s["seed"] for v in p["impacts"]["pools"].values() for s in v}
    if seed in study_seeds:
        raise ValueError("timing must not use a study seed")
    t0 = time.time()
    xs, _h = sim.pool(distance, [{"events": 1, "seed": seed}])
    models = sim.models(distance)
    setup = time.time() - t0
    t1 = time.time()
    for basis in ("Z", "X"):
        for action in ("base", "hold50"):
            m = models[(basis, action)]
            sim.sample(m, "plateau", xs[0], distance - 1, 30, 0.02, shots, seed, sim.geometry(m, distance))
    per_shot = (time.time() - t1) / (4 * shots)
    full = int(p["logical_sampling"]["shots_per_impact_basis_schedule"][str(distance)])
    k = int(p["impacts"]["events_per_distance"])
    return {
        "distance": distance,
        "setup_s": setup,
        "seconds_per_shot": per_shot,
        "impact_minutes": per_shot * 4 * full / 60,
        "distance_cpu_hours": per_shot * 4 * full * k / 3600,
    }
