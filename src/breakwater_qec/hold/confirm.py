"""The pre-registered confirmation of the hold's suppression factor: `breakwater hold confirm`.

Study MB (Kim 2026) found that with a 50-round hold, failures of burst-hit CNOTs fell by Lambda = 6.3 per
distance step and did not fall without it, but chose Lambda after the run. This module runs the confirmation
frozen in ``protocols/HOLD_CONFIRM_LAMBDA_01.json``: fresh dose-matched impacts at d = 9 to 17, the released
PACER simulator, and a decision rule fixed before any impact is drawn.

Steps, each refusing to overwrite a finished one:

    breakwater hold confirm protocol                   # the protocol and its SHA-256
    breakwater hold confirm select  --registered SHA   # impact pools and the dose-matched selection
    breakwater hold confirm run     --registered SHA -d 17 --shard 3/16    # per-impact counts, resumable
    breakwater hold confirm analyze                    # Lambda for both schedules and the verdict

Registration: ``select`` and ``run`` need the commit of Noro-Official/breakwater whose main branch first
carried this exact protocol. They check, over the GitHub API, that the commit is on main and holds the
protocol byte for byte, and they record its date; an outcome file written before that date is impossible
by construction. A protocol whose decision rule is still pending is refused.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.request
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

PROTOCOL = "HOLD_CONFIRM_LAMBDA_01.json"
REPO = "Noro-Official/breakwater"
PROTOCOL_PATH = "src/breakwater_qec/hold/protocols/" + PROTOCOL


def protocol_bytes() -> bytes:
    return resources.files("breakwater_qec.hold").joinpath("protocols", PROTOCOL).read_bytes()


def protocol() -> dict:
    return json.loads(protocol_bytes())


def protocol_sha256() -> str:
    return hashlib.sha256(protocol_bytes()).hexdigest()


def driver_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class NotRegistered(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------ registration


def _get(url: str) -> bytes:
    req = urllib.request.Request(
        url, headers={"User-Agent": "breakwater-qec", "Accept": "application/vnd.github+json"}
    )
    tok = os.environ.get("GITHUB_TOKEN")
    if tok and url.startswith("https://api.github.com/"):
        req.add_header("Authorization", f"Bearer {tok}")
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def check_registration(commit: str, fetch=_get) -> dict:
    """Verify that ``commit`` is on main of the public repository and holds this protocol byte for byte.
    Returns the registration record (commit, date, protocol hash)."""
    p = protocol()
    if "PENDING" in str(p["analysis"].get("decision_rule", "")):
        raise NotRegistered("the protocol's decision rule is still pending; it cannot be registered")
    raw = fetch(f"https://raw.githubusercontent.com/{REPO}/{commit}/{PROTOCOL_PATH}")
    if hashlib.sha256(raw).hexdigest() != protocol_sha256():
        raise NotRegistered(f"the protocol at {commit[:12]} differs from this installation's")
    info = json.loads(fetch(f"https://api.github.com/repos/{REPO}/commits/{commit}"))
    cmp = json.loads(fetch(f"https://api.github.com/repos/{REPO}/compare/{commit}...main"))
    if cmp.get("status") not in ("ahead", "identical"):
        raise NotRegistered(f"{commit[:12]} is not on main")
    return {
        "repository": REPO,
        "commit": info["sha"],
        "committed_at": info["commit"]["committer"]["date"],
        "protocol_sha256": protocol_sha256(),
    }


# ------------------------------------------------------------------------------------------ simulator


class Simulator:
    """The released PACER simulator, set up in-process with its pinned files checked against the MB freeze."""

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

        self.m = m
        self.mb_freeze, self.context = m.load("mb")

    def base(self, d: int) -> dict:
        return self.m.configure(self.context, d)

    def pool(self, d: int, specs: list) -> tuple[np.ndarray, str]:
        xs, _labels, meta = self.m.bank(self.mb_freeze, self.base(d), specs)
        return np.asarray(xs, float), meta["sha256"]

    def models(self, d: int) -> dict:
        return self.m.upstream.prepare_models(self.base(d))

    def failures(
        self, model: dict, x0: np.ndarray, d: int, tau: int, q_phi: float, shots: int, seed: int
    ) -> int:
        ch = self.m.r2.plateau_event_channels(model, x0, d - 1, tau, q_phi)
        return int(self.m.run_shots(model, ch, shots, seed, ("D0C",), None)["D0C"].sum())

    def task_seed(self, *parts) -> int:
        return int(self.m.p.task_seed(*parts))


# ------------------------------------------------------------------------------------------ steps


def _refuse(path: Path) -> None:
    if path.exists():
        raise RuntimeError(f"{path} exists; refusing to overwrite a finished step")


def _write(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.replace(path)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _when(stamp: str) -> datetime:
    t = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def log10_peak(xs: np.ndarray) -> np.ndarray:
    return np.log10(np.maximum(xs.max(axis=1), 1e-300))


def select(out: str | Path, registration: dict, sim: Any) -> dict:
    """Draw the impact pools and choose 64 dose-matched impacts per distance (doses only)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "selection.json"
    _refuse(path)
    p = protocol()
    sel = p["selection"]
    logdose, hashes = {}, {}
    for d in p["circuit"]["distances"]:
        xs, h = sim.pool(d, sel["pools"][str(d)])
        logdose[d], hashes[d] = log10_peak(xs), h
    res = choose(logdose, int(sel["events_per_distance"]))
    for d in res["per_distance"]:
        res["per_distance"][d]["pool_sha256_informational"] = hashes[int(d)]
    res |= {
        "study_id": p["study_id"],
        "protocol_sha256": protocol_sha256(),
        "driver_sha256": driver_sha256(),
        "registration": registration,
        "written_at": _now(),
    }
    _write(path, res)
    return res


def choose(logdose: dict[int, np.ndarray], k: int) -> dict:
    """MB's rule: pooled quantile targets, nearest unused candidate per target, in target order."""
    pooled = np.concatenate([logdose[d] for d in logdose])
    target = np.quantile(pooled, (np.arange(k) + 0.5) / k)
    per = {}
    for d, ld in logdose.items():
        free = np.ones(len(ld), bool)
        chosen = []
        for t in target:
            cand = np.flatnonzero(free)
            j = int(cand[np.argmin(np.abs(ld[cand] - t))])
            free[j] = False
            chosen.append(j)
        per[str(d)] = {
            "chosen_indices": chosen,
            "chosen_log10_peak_dose": ld[chosen].tolist(),
            "max_abs_log10_dose_gap": float(np.max(np.abs(ld[chosen] - target))),
        }
    return {"target_log10_peak_dose": target.tolist(), "per_distance": per}


def run(
    out: str | Path,
    registration: dict,
    sim: Any,
    distance: int,
    shard: int = 0,
    shards: int = 1,
    max_minutes: float | None = None,
) -> dict:
    """Per-impact failure counts for one distance and one shard of its impacts (resumable)."""
    out = Path(out)
    p = protocol()
    sel = json.loads((out / "selection.json").read_text())
    if sel["protocol_sha256"] != protocol_sha256():
        raise RuntimeError("selection.json was made under a different protocol")
    ps = sel["per_distance"][str(distance)]
    xs, _h = sim.pool(distance, p["selection"]["pools"][str(distance)])
    idx = np.asarray(ps["chosen_indices"], int)
    got = log10_peak(xs)[idx]
    if not np.allclose(got, ps["chosen_log10_peak_dose"], rtol=0, atol=1e-9):
        raise RuntimeError("the regenerated impacts do not match the selection's doses")
    mine = [i for i in range(len(idx)) if i % shards == shard]
    path = out / f"counts_d{distance}_shard{shard}of{shards}.json"
    state = json.loads(path.read_text()) if path.exists() else None
    ident = {"protocol_sha256": protocol_sha256(), "distance": distance, "shard": shard, "shards": shards}
    if state and state["identity"] != ident:
        raise RuntimeError(f"{path.name} belongs to a different run")
    if not state:
        state = {
            "identity": ident,
            "registration": registration,
            "driver_sha256": driver_sha256(),
            "started_at": _now(),
            "rows": [],
        }
    if _when(state["started_at"]) < _when(registration["committed_at"]):
        raise NotRegistered("this run started before the protocol was registered")
    b = p["burst_model"]
    ls = p["logical_sampling"]
    shots = int(ls["shots_per_event_basis_action"][str(distance)])
    chunk = int(ls["chunk_shots"])
    models = sim.models(distance)
    t0 = time.time()
    done = {r["impact"] for r in state["rows"]}
    # progress inside an unfinished impact, saved after every chunk: {"impact": i, "<basis>_<action>": [chunks, failures]}
    part = state.get("partial") or {}
    stopped = False
    for i in mine:
        if i in done:
            continue
        if part.get("impact") != i:
            part = {"impact": i}
        row: dict = {"impact": i, "pool_index": int(idx[i])}
        for basis in ("Z", "X"):
            for action in ("base", "hold50"):
                key = f"{basis}_{action}"
                c, tot = part.get(key, [0, 0])
                n_chunks = -(-shots // chunk)
                while c < n_chunks:
                    if max_minutes is not None and (time.time() - t0) / 60 > max_minutes:
                        stopped = True
                        break
                    n = min(chunk, shots - c * chunk)
                    seed = sim.task_seed(
                        int(ls["trajectory_seed_base"]), p["study_id"], distance, i, basis, c
                    )
                    tot += sim.failures(
                        models[(basis, action)],
                        xs[idx[i]],
                        distance,
                        int(b["tau_rounds"]),
                        float(b["q_phi"]),
                        n,
                        seed,
                    )
                    c += 1
                    part[key] = [c, tot]
                    state["partial"] = part
                    state["updated_at"] = _now()
                    _write(path, state)
                if stopped:
                    break
                row[key] = tot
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


def timing(sim: Any, distance: int, shots: int = 200, seed: int = 1) -> dict:
    """Time circuit setup and sampling at one distance on a pool and seeds outside the study (no registration
    needed, no study impact drawn), and project one impact's cost at the protocol's shot count."""
    p = protocol()
    study_seeds = {s["seed"] for v in p["selection"]["pools"].values() for s in v}
    if seed in study_seeds or seed == p["logical_sampling"]["trajectory_seed_base"]:
        raise ValueError("timing must not use a study seed")
    t0 = time.time()
    xs, _h = sim.pool(distance, [{"events": 1, "seed": seed}])
    models = sim.models(distance)
    setup = time.time() - t0
    b = p["burst_model"]
    t1 = time.time()
    for basis in ("Z", "X"):
        for action in ("base", "hold50"):
            sim.failures(
                models[(basis, action)], xs[0], distance, int(b["tau_rounds"]), float(b["q_phi"]), shots, seed
            )
    per_shot = (time.time() - t1) / (4 * shots)
    full = int(p["logical_sampling"]["shots_per_event_basis_action"][str(distance)])
    k = int(p["selection"]["events_per_distance"])
    return {
        "distance": distance,
        "setup_s": setup,
        "seconds_per_shot": per_shot,
        "impact_minutes": per_shot * 4 * full / 60,
        "distance_cpu_hours": per_shot * 4 * full * k / 3600,
    }


def gather(out: str | Path) -> dict[int, dict[str, np.ndarray]]:
    """Per-distance arrays of failures per impact (Z + X) for both schedules, from every shard."""
    out = Path(out)
    p = protocol()
    k = int(p["selection"]["events_per_distance"])
    res = {}
    for d in p["circuit"]["distances"]:
        rows = {}
        for f in sorted(out.glob(f"counts_d{d}_shard*of*.json")):
            s = json.loads(f.read_text())
            if s["identity"]["protocol_sha256"] != protocol_sha256():
                raise RuntimeError(f"{f.name}: different protocol")
            for r in s["rows"]:
                rows[r["impact"]] = r
        if sorted(rows) != list(range(k)):
            raise RuntimeError(f"d = {d}: {len(rows)} of {k} impacts done")
        normal = np.asarray([rows[i]["Z_base"] + rows[i]["X_base"] for i in range(k)], float)
        held = np.asarray([rows[i]["Z_hold50"] + rows[i]["X_hold50"] for i in range(k)], float)
        res[d] = {"normal": normal, "held": held}
    return res


def lambdas(counts: dict[int, dict[str, np.ndarray]], shots: dict[int, int], reps: int, seed: int) -> dict:
    """Lambda for both schedules with the protocol's bootstrap, and Lambda_hold / Lambda_normal."""
    ds = sorted(counts)
    x = np.asarray(ds, float)
    n = {d: len(counts[d]["normal"]) * 2 * shots[d] for d in ds}
    rng = np.random.default_rng(seed)
    R = {k: np.empty((reps, len(ds))) for k in ("normal", "held")}
    for j, d in enumerate(ds):
        m = len(counts[d]["normal"])
        dr = rng.integers(0, m, size=(reps, m))
        for k in R:
            R[k][:, j] = np.maximum(counts[d][k][dr].sum(1), 0.5) / n[d]
    out: dict[str, Any] = {}
    lam = {}
    for k in R:
        pt = np.asarray([max(counts[d][k].sum(), 0.5) / n[d] for d in ds])
        point = float(np.exp(-2 * np.polyfit(x, np.log(pt), 1)[0]))
        lam[k] = np.exp(-2 * np.polyfit(x, np.log(R[k]).T, 1)[0])
        out[k] = {
            "lambda": point,
            "lambda_95pct": [float(v) for v in np.percentile(lam[k], [2.5, 97.5])],
            "rate_per_distance": {d: float(pt[j]) for j, d in enumerate(ds)},
        }
    ratio = lam["held"] / lam["normal"]
    out["held_over_normal"] = {
        "ratio": out["held"]["lambda"] / out["normal"]["lambda"],
        "ratio_95pct": [float(v) for v in np.percentile(ratio, [2.5, 97.5])],
    }
    return out


def decide(rule: str, lam: dict) -> str:
    """Apply the protocol's decision rule (one of the three options offered when it was frozen)."""
    h, n, r = lam["held"], lam["normal"], lam["held_over_normal"]
    if rule == "hold_lower_ge_3_and_ratio_above_1":
        ok = h["lambda_95pct"][0] >= 3 and r["ratio_95pct"][0] > 1
    elif rule == "hold_lower_ge_3_and_normal_upper_lt_2":
        ok = h["lambda_95pct"][0] >= 3 and n["lambda_95pct"][1] < 2
    elif rule == "points_hold_ge_3_and_normal_lt_2":
        ok = h["lambda"] >= 3 and n["lambda"] < 2
    else:
        raise ValueError(f"unknown decision rule {rule!r}")
    return "CONFIRMED" if ok else "NOT CONFIRMED"


def analyze(out: str | Path) -> dict:
    out = Path(out)
    path = out / "verdict.json"
    _refuse(path)
    p = protocol()
    a = p["analysis"]
    counts = gather(out)
    shots = {int(d): int(v) for d, v in p["logical_sampling"]["shots_per_event_basis_action"].items()}
    lam = lambdas(counts, shots, int(a["bootstrap_replicates"]), int(a["bootstrap_seed"]))
    rule = a["decision_rule"]
    res = {
        "study_id": p["study_id"],
        "protocol_sha256": protocol_sha256(),
        "driver_sha256": driver_sha256(),
        "decision_rule": rule,
        "lambda": lam,
        "verdict": decide(rule, lam),
        "failures": {d: {k: int(v.sum()) for k, v in c.items()} for d, c in counts.items()},
        "written_at": _now(),
    }
    _write(path, res)
    return res
