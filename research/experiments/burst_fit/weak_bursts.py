"""WEAK_BURSTS_01: bursts below the reporting level, and the X/Z split, in Google's 2024 d = 29 archive.

The protocol is WEAK_BURSTS_01.json beside this file; every setting comes from it.

    python research/experiments/burst_fit/weak_bursts.py run ROOT --out OUT --workers 20
    python research/experiments/burst_fit/weak_bursts.py analyze OUT

`run` does every pass the protocol needs and can be repeated after an interruption: each (pass, experiment)
writes one JSON file under OUT/passes/ and is skipped when it exists. Passes: `data` (the archive as recorded),
`shift1..3` (cross-detector coincidences broken, each detector's own time series kept), `sim` (simulated quiet
shots, 10% of each experiment) and `inject` (bursts of known strength added to real shots). `analyze` reads
OUT/passes and writes OUT/result.json and OUT/result.md under the protocol's frozen rules.

ROOT is the extracted archive (X/sample_00 ... Z/sample_99, each with circuit_noisy_si1000.stim,
circuit_ideal.stim and detection_events.b8).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from breakwater_qec.burst_fit import BurstFinder, DetectorGrid, FitConfig, inject_stream, iter_01, iter_b8

HERE = Path(__file__).resolve().parent
PROTOCOL_PATH = HERE / "WEAK_BURSTS_01.json"


def protocol() -> dict:
    return json.loads(PROTOCOL_PATH.read_text())


def protocol_sha256() -> str:
    return hashlib.sha256(PROTOCOL_PATH.read_bytes()).hexdigest()


def config(p: dict) -> FitConfig:
    s = p["search"]
    return FitConfig(
        window=s["window"],
        persist=s["persist"],
        neighbourhood=s["neighbourhood_spacings"],
        detector_cap=s["detector_cap"],
        merge_gap=s["merge_gap"],
        context_after=s["context_after"],
        z_threshold=s["z_low"],
    )


# ------------------------------------------------------------------------------------------ discovery


def experiments(root: Path) -> list[dict]:
    out = []
    for d in sorted(
        {p.parent for p in root.rglob("detection_events.b8")}
        | {p.parent for p in root.rglob("detection_events.01")}
    ):
        noisy = sorted(d.glob("*noisy*.stim")) or sorted(d.glob("*.stim"))
        ideal = sorted(d.glob("*ideal*.stim"))
        ev = sorted(list(d.glob("detection_events.b8")) + list(d.glob("detection_events.01")))
        if noisy and ev:
            rel = d.relative_to(root).as_posix()
            out.append(
                {
                    "name": rel,
                    "basis": rel.split("/")[0],
                    "dir": str(d),
                    "noisy": str(noisy[0]),
                    "ideal": str(ideal[0]) if ideal else None,
                    "events": str(ev[0]),
                }
            )
    return out


def _chunks(ex: dict, num_detectors: int, chunk_shots: int, limit: int | None = None):
    p = Path(ex["events"])
    it = iter_b8(p, num_detectors, chunk_shots) if p.suffix == ".b8" else iter_01(p, chunk_shots)
    seen = 0
    for ch in it:
        if limit is not None and seen >= limit:
            return
        if limit is not None:
            ch = ch[: limit - seen]
        seen += len(ch)
        yield ch


# ------------------------------------------------------------------------------------------ transforms


def shift_groups(grid: DetectorGrid, groups: int, seed: int) -> list[np.ndarray]:
    """Detector indices of each group: spatial detectors assigned at random (balanced) to `groups`."""
    S = grid.xy.shape[0]
    gid = np.random.default_rng(seed).permutation(S) % groups
    out = []
    for g in range(groups):
        cols = grid.index[:, gid == g].ravel()
        out.append(np.sort(cols[cols >= 0]))
    return out


def shifted(chunks, cols: list[np.ndarray], shift: int):
    """Roll group g by g * shift shots inside each chunk: coincidences across groups are broken, and every
    detector keeps its own sequence of shots."""
    for ch in chunks:
        ch = ch.copy()
        for g, c in enumerate(cols):
            if g and len(c):
                ch[:, c] = np.roll(ch[:, c], g * shift, axis=0)
        yield ch


def simulated(circuit, shots: int, chunk_shots: int, seed: int):
    sampler = circuit.compile_detector_sampler(seed=seed)
    left = shots
    while left > 0:
        n = min(chunk_shots, left)
        yield sampler.sample(n).astype(np.uint8)
        left -= n


# ------------------------------------------------------------------------------------------ passes


def _event_row(e) -> dict:
    return {
        "start": int(e.start),
        "peak_z": float(e.peak_z),
        "affected": e.affected,
        "tau_rounds": e.tau_rounds,
        "peak_probability": e.peak_probability,
        "length": e.length,
        "fit_r2": e.fit_r2,
        "centre": list(e.centre) if e.centre is not None else None,
    }


def search_pass(job) -> dict:
    """One experiment under one pass (data, shift<r> or sim). Returns the events and the rounds searched."""
    import stim

    ex, kind, p = job
    s = p["search"]
    cfg = config(p)
    c = stim.Circuit.from_file(ex["noisy"])
    g = DetectorGrid.from_circuit(c)
    t0 = time.time()
    if kind == "data":
        chunks = _chunks(ex, c.num_detectors, s["chunk_shots"])
    elif kind.startswith("shift"):
        r = int(kind[5:])
        sh = p["nulls"]["shift"]
        cols = shift_groups(g, sh["groups"], sh["seeds"][r - 1])
        chunks = shifted(_chunks(ex, c.num_detectors, s["chunk_shots"]), cols, sh["shift_shots"])
    elif kind == "sim":
        rec = (c.num_detectors + 7) // 8
        n_data = Path(ex["events"]).stat().st_size // rec
        n = int(round(p["nulls"]["sim"]["fraction"] * n_data))
        chunks = simulated(c, n, s["chunk_shots"], seed=int(ex["index"]))
    else:
        raise ValueError(kind)
    f = BurstFinder(g, cfg)
    shots = 0
    for ch in chunks:
        if ch.shape[1] != c.num_detectors:
            raise SystemExit(
                f"{ex['events']}: {ch.shape[1]} detectors per shot, circuit has {c.num_detectors}"
            )
        f.feed(ch)
        shots += len(ch)
    evs = f.finish()
    if len(evs) > s["max_events_per_experiment"]:
        raise SystemExit(f"{ex['name']} {kind}: {len(evs)} events, more than the protocol's cap")
    return {
        "experiment": ex["name"],
        "basis": ex["basis"],
        "pass": kind,
        "shots": shots,
        "rounds": f.total_rounds,
        "events": [_event_row(e) for e in evs],
        "seconds": time.time() - t0,
    }


def inject_pass(job) -> dict:
    """Injected bursts of one strength in one experiment's real shots: which were recovered, and how."""
    import stim

    from breakwater_qec.stim_burst import Burst

    ex, strength, p = job
    inj, s = p["injection"], p["search"]
    cfg = config(p)
    if not ex["ideal"]:
        raise SystemExit(f"{ex['dir']}: injection needs circuit_ideal.stim")
    c, ci = stim.Circuit.from_file(ex["noisy"]), stim.Circuit.from_file(ex["ideal"])
    g = DetectorGrid.from_circuit(c)
    R = g.rounds
    xy = g.xy
    dd = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
    nn = float(np.median(np.where(dd > 0, dd, np.inf).min(1)))
    seed = int(hashlib.sha256(f"{inj['seed']}|{ex['name']}|{strength}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    shots, k = inj["shots_per_run"], inj["bursts_per_run"]
    gap = shots // (k + 1)
    onsets = [int(gap * (i + 1) * R + rng.integers(R)) for i in range(k)]
    tau = inj["tau_rounds"]
    bursts = []
    for o in onsets:
        cx, cy = xy[int(rng.integers(len(xy)))]
        bursts.append(
            Burst(
                x=float(cx),
                y=float(cy),
                onset=float(o),
                length=inj["length_spacings"] * nn,
                tau=tau,
                p_depol=float(strength),
            )
        )
    stats: dict = {}
    f = BurstFinder(g, cfg)
    chunks = _chunks(ex, c.num_detectors, s["chunk_shots"], limit=shots)
    for ch in inject_stream(chunks, ci, bursts, seed=seed + 1, stats=stats):
        f.feed(ch)
    if not stats.get("flips"):
        raise SystemExit(f"{ex['name']} p={strength}: injection added no flips")
    evs = f.finish()
    lead = cfg.window * cfg.persist
    rows = []
    for o in onsets:
        hits = [e for e in evs if o - lead <= e.start <= o + tau]
        best = max(hits, key=lambda e: e.peak_z) if hits else None
        rows.append(
            {
                "onset": o,
                "recovered": best is not None,
                "event": _event_row(best) if best is not None else None,
            }
        )
    other = [_event_row(e) for e in evs if not any(o - lead <= e.start <= o + tau for o in onsets)]
    return {
        "experiment": ex["name"],
        "basis": ex["basis"],
        "pass": "inject",
        "p_depol": float(strength),
        "nn_spacing": nn,
        "injected": rows,
        "other_events": other,
        "flips_added": int(stats["flips"]),
    }


def run(a) -> int:
    p = protocol()
    out = Path(a.out)
    (out / "passes").mkdir(parents=True, exist_ok=True)
    (out / "protocol_sha256.txt").write_text(protocol_sha256() + "\n")
    exs = experiments(Path(a.root))
    if not exs:
        sys.exit("no experiment folders (detection_events.b8 beside a .stim circuit) under ROOT")
    for i, ex in enumerate(exs):
        ex["index"] = i
    if a.limit:
        exs = exs[: a.limit]
    names = {e["name"] for e in exs}
    passes = ["data"] + [f"shift{r}" for r in range(1, p["nulls"]["shift"]["replicas"] + 1)] + ["sim"]
    if a.only:
        passes = [x for x in passes if x in a.only.split(",")]
    jobs, files = [], []
    for kind in passes:
        for ex in exs:
            fp = out / "passes" / kind / (ex["name"].replace("/", "__") + ".json")
            if not fp.exists():
                jobs.append((ex, kind, p))
                files.append(fp)
    inj = p["injection"]
    if not a.only or "inject" in a.only.split(","):
        for name in inj["experiments"]:
            if name not in names and not a.limit:
                sys.exit(f"injection experiment {name} not found under ROOT")
            ex = next((e for e in exs if e["name"] == name), None)
            if ex is None:
                continue
            for sp in inj["strengths_p_depol"]:
                fp = out / "passes" / "inject" / f"{name.replace('/', '__')}__p{sp:g}.json"
                if not fp.exists():
                    jobs.append((ex, sp, p))
                    files.append(fp)
    print(
        f"{len(jobs)} jobs to run ({len(exs)} experiments; passes {', '.join(passes)}"
        f"{', inject' if not a.only or 'inject' in a.only else ''})",
        flush=True,
    )

    def save(k, fp, res):
        fp.parent.mkdir(parents=True, exist_ok=True)
        tmp = fp.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, default=float))
        tmp.replace(fp)  # a pass file exists only when complete, so an interrupted run resumes cleanly
        print(f"[{k}/{len(jobs)}] {fp.parent.name}/{fp.name}", flush=True)

    def job_fn(j):
        return inject_pass if isinstance(j[1], float) else search_pass

    if a.workers <= 1:
        for k, (j, fp) in enumerate(zip(jobs, files, strict=True), 1):
            save(k, fp, job_fn(j)(j))
        return 0
    from concurrent.futures import ProcessPoolExecutor, as_completed

    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        fut = {pool.submit(job_fn(j), j): fp for j, fp in zip(jobs, files, strict=True)}
        for k, f in enumerate(as_completed(fut), 1):
            save(k, fut[f], f.result())
    return 0


# ------------------------------------------------------------------------------------------ analysis


def _load(out: Path, kind: str) -> list[dict]:
    d = out / "passes" / kind
    return [json.loads(f.read_text()) for f in sorted(d.glob("*.json"))] if d.exists() else []


def _count(results: list[dict], lo: float, hi: float = math.inf, basis: str | None = None, broad=True) -> int:
    return sum(
        1
        for r in results
        if basis in (None, r["basis"])
        for e in r["events"]
        if lo <= e["peak_z"] < hi and (not broad or (e.get("affected") or 0) >= 8)
    )


def _poisson_sf(k: int, mu: float) -> float:
    from scipy.stats import poisson

    return float(poisson.sf(k - 1, mu)) if k > 0 else 1.0


def _pois_ci(k: int) -> list[float]:
    from scipy.stats import chi2

    lo = 0.0 if k == 0 else chi2.ppf(0.025, 2 * k) / 2
    return [float(lo), float(chi2.ppf(0.975, 2 * k + 2) / 2)]


def _binom(k: int, n: int, p0: float) -> float:
    from scipy.stats import binomtest

    return float(binomtest(k, n, p0, alternative="two-sided").pvalue) if n else 1.0


def null_count(
    shift: list[list[dict]], sim: list[dict], frac: float, lo: float, hi: float, basis: str | None = None
) -> dict:
    """Combined null for a band of peak z: max(shift mean + 2 SE, sim scaled + 2 SE)."""
    sc = [_count(r, lo, hi, basis) for r in shift]
    out = {"shift_counts": sc}
    cands = []
    if sc:
        R = len(sc)
        m = sum(sc) / R
        se = math.sqrt(sum(sc)) / R
        out.update(shift_mean=m, shift_upper=m + 2 * se)
        cands.append(m + 2 * se)
    if sim:
        k = _count(sim, lo, hi, basis)
        out.update(sim_count=k, sim_scaled=k / frac, sim_upper=(k + 2 * math.sqrt(k)) / frac)
        cands.append((k + 2 * math.sqrt(k)) / frac)
    out["null"] = max(cands) if cands else math.nan
    return out


def efficiency(inject: list[dict], z: float, basis: str | None = None) -> dict:
    """Share of injected bursts recovered with peak_z >= z in the broad class, per strength."""
    by: dict[float, list[bool]] = {}
    for r in inject:
        if basis not in (None, r["basis"]):
            continue
        for row in r["injected"]:
            e = row["event"]
            ok = bool(row["recovered"] and e["peak_z"] >= z and (e.get("affected") or 0) >= 8)
            by.setdefault(r["p_depol"], []).append(ok)
    return {sp: (sum(v) / len(v) if v else math.nan) for sp, v in sorted(by.items())}


def analyze(a) -> int:
    p = protocol()
    out = Path(a.out)
    s = p["search"]
    z_ref, grid = s["reference_threshold"], s["z_grid"]
    data = _load(out, "data")
    shift = [_load(out, f"shift{r}") for r in range(1, p["nulls"]["shift"]["replicas"] + 1)]
    shift = [x for x in shift if x]
    sim = _load(out, "sim")
    inject = _load(out, "inject")
    frac = p["nulls"]["sim"]["fraction"]
    if not data:
        sys.exit("no data pass results")
    rounds = sum(r["rounds"] for r in data)
    res: dict = {
        "protocol": p["id"],
        "protocol_sha256": protocol_sha256(),
        "experiments": len(data),
        "rounds": rounds,
        "null_replicas": len(shift),
        "sim_experiments": len(sim),
    }

    # Q1 ---------------------------------------------------------------------------------------------
    rows, ps = [], []
    for z in grid:
        n_all = _count(data, z)
        nul_all = null_count(shift, sim, frac, z, math.inf)
        row = {
            "z": z,
            "broad_data_at_or_above": n_all,
            "null_at_or_above": nul_all["null"],
            "purity": (1 - nul_all["null"] / n_all) if n_all else None,
        }
        if z < z_ref:
            D = _count(data, z, z_ref)
            nb = null_count(shift, sim, frac, z, z_ref)
            pv = _poisson_sf(D, nb["null"])
            row.update(band=[z, z_ref], band_data=D, band_null=nb, p_value=pv)
            ps.append(pv)
        rows.append(row)
    res["Q1_counts"] = rows
    alpha = 0.05 / 3
    detected = any(pv < alpha for pv in ps)
    res["Q1_detected"] = detected
    res["Q1_alpha_each"] = alpha
    effs = {z: efficiency(inject, z) for z in (z_ref, s["z_low"])}
    res["efficiency_broad"] = {str(z): {str(k): v for k, v in e.items()} for z, e in effs.items()}
    res["efficiency_by_basis"] = {
        b: {str(z): {str(k): v for k, v in efficiency(inject, z, b).items()} for z in grid}
        for b in ("X", "Z")
    }
    low = next(r for r in rows if r["z"] == s["z_low"])
    est = None
    if "band_data" in low and inject:
        e_low, e_ref = effs[s["z_low"]], effs[z_ref]
        p_lo = next((sp for sp, v in e_low.items() if v >= 0.5), None)
        p_hi = next((sp for sp, v in e_ref.items() if v >= 0.9), None)
        E = low["band_data"] - low["band_null"]["null"]
        ci = [c - low["band_null"]["null"] for c in _pois_ci(low["band_data"])]
        est = {"excess": E, "excess_ci95": ci, "p_lo": p_lo, "p_hi": p_hi}
        if p_lo is not None and p_hi is not None and p_lo < p_hi:
            m = float(np.mean([v for sp, v in e_low.items() if p_lo <= sp < p_hi]))
            est.update(
                mean_efficiency=m,
                rate_per_1e10=E / m / rounds * 1e10,
                rate_ci95_per_1e10=[max(0.0, c) / m / rounds * 1e10 for c in ci],
            )
        else:
            est["note"] = "p_lo >= p_hi (or missing): the efficiency-corrected rate is not estimated"
    res["Q1_estimate"] = est

    # Q2 ---------------------------------------------------------------------------------------------
    cat_x = sum(
        1
        for r in data
        for e in r["events"]
        if e["peak_z"] >= z_ref and r["basis"] == "X" and e.get("tau_rounds") is not None
    )
    cat_n = sum(
        1 for r in data for e in r["events"] if e["peak_z"] >= z_ref and e.get("tau_rounds") is not None
    )
    from breakwater_qec.burst_presets import catalogue

    # The 25 Nov events; this run's own count at 6.06 is reported beside them.
    frozen = catalogue("willow_repetition_2024")["events"]
    q2a_k, q2a_n = sum(e["experiment"].startswith("X/") for e in frozen), len(frozen)
    res["Q2_a"] = {
        "X": q2a_k,
        "n": q2a_n,
        "p_value": _binom(q2a_k, q2a_n, 0.5),
        "rerun_at_reference": {"X": cat_x, "n": cat_n},
    }
    zstar = next(
        (
            r["z"]
            for r in sorted(rows, key=lambda r: r["z"])
            if r["broad_data_at_or_above"] and r["null_at_or_above"] <= 0.1 * r["broad_data_at_or_above"]
        ),
        None,
    )
    q2b: dict = {"z_star": zstar}
    if zstar is not None:
        kx, kz = _count(data, zstar, basis="X"), _count(data, zstar, basis="Z")
        p_lo = (est or {}).get("p_lo")
        ex_, ez_ = efficiency(inject, zstar, "X"), efficiency(inject, zstar, "Z")
        keep = [sp for sp in ex_ if p_lo is None or sp >= p_lo]
        mx = float(np.nanmean([ex_[sp] for sp in keep])) if keep else math.nan
        mz = float(np.nanmean([ez_.get(sp, math.nan) for sp in keep])) if keep else math.nan
        p0 = mx / (mx + mz) if (mx + mz) > 0 else 0.5
        q2b.update(
            X=kx,
            Z=kz,
            eff_X=mx,
            eff_Z=mz,
            p0=p0,
            p_value=_binom(kx, kx + kz, p0),
            null_X=null_count(shift, sim, frac, zstar, math.inf, "X")["null"],
            null_Z=null_count(shift, sim, frac, zstar, math.inf, "Z")["null"],
        )
        q2b["resolved"] = q2b["p_value"] < 0.05
        from scipy.stats import mannwhitneyu

        px = [
            e["peak_probability"]
            for r in data
            if r["basis"] == "X"
            for e in r["events"]
            if e["peak_z"] >= zstar
            and (e.get("affected") or 0) >= 8
            and e.get("peak_probability") is not None
        ]
        pz = [
            e["peak_probability"]
            for r in data
            if r["basis"] == "Z"
            for e in r["events"]
            if e["peak_z"] >= zstar
            and (e.get("affected") or 0) >= 8
            and e.get("peak_probability") is not None
        ]
        if px and pz:
            q2b["peak_probability"] = {
                "X_median": float(np.median(px)),
                "Z_median": float(np.median(pz)),
                "mann_whitney_p": float(mannwhitneyu(px, pz).pvalue),
            }
    else:
        q2b["resolved"] = False
        q2b["note"] = "no z in the grid reaches 90% purity: test b is not run"
    res["Q2_b"] = q2b
    res["by_sample"] = {r["experiment"]: _count([r], zstar or z_ref) for r in data}
    (out / "result.json").write_text(json.dumps(res, indent=1, default=float))
    (out / "result.md").write_text(report(res, p))
    print(report(res, p))
    return 0


def report(res: dict, p: dict) -> str:
    L = [
        f"# {p['id']}: {p['title']}",
        "",
        f"Protocol sha256 `{res['protocol_sha256'][:16]}…`; "
        f"{res['experiments']} experiments, {res['rounds']:.4g} rounds; {res['null_replicas']} shift nulls; "
        f"{res['sim_experiments']} simulated experiments.",
        "",
        "## Q1: broad events below the reporting level",
        "",
        "| z | broad data ≥ z | null ≥ z | band [z, 6.06): data | null | p |",
        "|---|---|---|---|---|---|",
    ]
    for r in res["Q1_counts"]:
        band = (
            f"{r['band_data']} | {r['band_null']['null']:.1f} | {r['p_value']:.2g}"
            if "band_data" in r
            else "– | – | –"
        )
        L.append(f"| {r['z']:g} | {r['broad_data_at_or_above']} | {r['null_at_or_above']:.1f} | {band} |")
    L += [
        "",
        f"Sub-threshold bursts **{'DETECTED' if res['Q1_detected'] else 'NOT DETECTED'}** "
        f"(each band at α = {res['Q1_alpha_each']:.3g}).",
        "",
    ]
    e = res.get("Q1_estimate") or {}
    if e:
        L.append(
            f"Excess at z = 4.5: {e['excess']:.1f} (95% {e['excess_ci95'][0]:.1f} to {e['excess_ci95'][1]:.1f})."
        )
        if "rate_per_1e10" in e:
            L.append(
                f"Efficiency-corrected rate for p_depol {e['p_lo']:g} to {e['p_hi']:g}: "
                f"{e['rate_per_1e10']:.3g} per 1e10 rounds (95% {e['rate_ci95_per_1e10'][0]:.3g} to "
                f"{e['rate_ci95_per_1e10'][1]:.3g}), mean efficiency {e['mean_efficiency']:.2f}."
            )
        else:
            L.append(e.get("note", ""))
    L += ["", "Efficiency (broad, recovered with peak z ≥ z), by injected p_depol:", ""]
    for z, row in res["efficiency_broad"].items():
        L.append(f"- z ≥ {z}: " + ", ".join(f"{k}: {v:.2f}" for k, v in row.items()))
    a, b = res["Q2_a"], res["Q2_b"]
    L += [
        "",
        "## Q2: X/Z split",
        "",
        f"(a) Frozen 10 events: X {a['X']} of {a['n']}, exact binomial p = {a['p_value']:.2g} "
        f"(rerun at 6.06: X {a['rerun_at_reference']['X']} of {a['rerun_at_reference']['n']}).",
        "",
    ]
    if b.get("z_star") is not None:
        L.append(
            f"(b) Broad events with peak z ≥ {b['z_star']:g}: X {b['X']}, Z {b['Z']}; efficiency X "
            f"{b['eff_X']:.2f}, Z {b['eff_Z']:.2f}; expected X share {b['p0']:.2f}; p = {b['p_value']:.2g} → "
            f"**{'RESOLVED' if b['resolved'] else 'not resolved'}**. Null X {b['null_X']:.1f}, Z {b['null_Z']:.1f}."
        )
        if "peak_probability" in b:
            pp = b["peak_probability"]
            L.append(
                f"Peak detection probability: X median {pp['X_median']:.3f}, Z {pp['Z_median']:.3f}, "
                f"Mann-Whitney p = {pp['mann_whitney_p']:.2g}."
            )
    else:
        L.append("(b) " + b.get("note", ""))
    L += ["", "Results follow WEAK_BURSTS_01's frozen rules; anything else here is descriptive."]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run every pass the protocol needs (resumable)")
    r.add_argument("root")
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--limit", type=int, default=0, help="first N experiments only (a trial; not the study)")
    r.add_argument("--only", default="", help="comma list of passes: data,shift1,shift2,shift3,sim,inject")
    r.set_defaults(func=run)
    an = sub.add_parser("analyze", help="apply the frozen analysis to OUT/passes")
    an.add_argument("out")
    an.set_defaults(func=analyze)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
