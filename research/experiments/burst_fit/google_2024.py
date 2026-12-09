"""Fit the burst model to Google's 2024 below-threshold data (Zenodo 10.5281/zenodo.13273331).

    python experiments/burst_fit/google_2024.py EXTRACTED_DIR --out fit_out [--cycle-time-us 1.1]

EXTRACTED_DIR is an unzipped archive from the record, e.g. google_72Q_repetition_code_d29.zip (65 GB),
which the paper reports holds six correlated bursts over 2e10 cycles, decaying with a time constant of
369 +/- 6 us for the example burst of Fig. 3d (the supplement's fits give 400-700 us) over neighbourhoods
of roughly 30 qubits (Acharya et al., arXiv:2408.13687).

The archive layout is documented only in its own README, so this script discovers experiments: every
folder holding a Stim circuit (*.stim) and a detection-event file (detection_events*.b8 or *.01). It
prefers a circuit whose name contains 'noisy' when there are several. Folders are processed in sorted
order and shots inside a file in stored order, both taken as acquisition order (check the README). It
stops with a message, rather than guessing, if a folder's circuit and event file do not match in size.

Writes fit_out/summary.json (all experiments pooled), fit_out/per_experiment.json, fit_out/fit.md, and
fit_out/burst_model.json (a stim_burst.Burst for the fit, on the first experiment's circuit: with calibration's
corrected decay time and footprint unless --no-calibrate, and marked "calibrated" either way), and
burst_model_raw.json (the uncorrected fit). Decoding (--decode) uses the same model as burst_model.json.
"""

from __future__ import annotations

import argparse
import math
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from breakwater_qec.burst_fit import (BurstEvent, BurstFinder, DetectorGrid, FitConfig, iter_01, iter_b8,
                                      null_threshold, summarize, to_burst)

PUBLISHED = {"events": 6, "cycles": 2e10, "tau_us": "369 +/- 6 (one burst, Fig. 3d); 400-700 (SI V.A fits)", "neighbourhood_qubits": "roughly 30",
             "source": "Acharya et al., Quantum error correction below the surface code threshold, arXiv:2408.13687"}


def experiments(root: Path):
    for d in sorted({p.parent for p in root.rglob("*.stim")}):
        circuits = sorted(d.glob("*.stim"))
        if len(circuits) > 1:
            noisy = [c for c in circuits if "noisy" in c.name]
            circuits = noisy or circuits
        events = sorted(list(d.glob("detection_events*.b8")) + list(d.glob("detection_events*.01")))
        if events:
            yield d, circuits[0], events[0]


def process(job):
    import stim
    d, cpath, epath, cfg, chunk_shots, cycle_us, unit_mm = job
    c = stim.Circuit.from_file(str(cpath))
    grid = DetectorGrid.from_circuit(c)
    if epath.suffix == ".b8":
        rec = (c.num_detectors + 7) // 8
        if epath.stat().st_size % rec:
            raise SystemExit(f"{epath}: size is not a whole number of {rec}-byte shots for {cpath.name}")
        chunks = iter_b8(epath, c.num_detectors, chunk_shots)
    else:
        chunks = iter_01(epath, chunk_shots)
    t0 = time.time()
    f = BurstFinder(grid, cfg)
    n = 0
    for ch in chunks:
        if ch.shape[1] != c.num_detectors:
            raise SystemExit(f"{epath}: {ch.shape[1]} detectors per shot, circuit has {c.num_detectors}")
        f.feed(ch)
        n += len(ch)
    evs = [e for e in f.finish() if e.tau_rounds is not None]
    s = summarize(evs, f.total_rounds, n, grid, f.p0, cycle_us * 1e-6, unit_mm)
    s.update(folder=str(d), circuit=cpath.name, events_file=epath.name, seconds=time.time() - t0)
    print(f"{d.name}: {n} shots, {f.total_rounds} rounds, {len(evs)} bursts ({time.time() - t0:.0f} s)", flush=True)
    return s, [asdict(e) for e in evs], f.total_rounds, n


def _obs_file(folder: Path):
    f = sorted(list(folder.glob("obs_flips_actual*.b8")) + list(folder.glob("obs_flips_actual*.01")))
    return f[0] if f else None


def decode_bursts(jobs, results, pooled, quiet_sample: int, seed: int = 0) -> dict:
    """Shots overlapping each burst (and a random burst-free sample) decoded with D0 and E."""
    import stim
    from dataclasses import replace as _r
    from breakwater_qec.burst_decode import BurstAwareDecoder
    from breakwater_qec.burst_fit import read_shots
    tot = {"burst": {"D0": 0, "E": 0}, "quiet": {"D0": 0, "E": 0}, "burst_shots": 0, "quiet_shots": 0, "skipped": []}
    rng = np.random.default_rng(seed)
    for (d, cpath, epath), (s1, evs, rounds, n) in zip(jobs, results):
        if not evs:
            continue
        ofile = _obs_file(d)
        if ofile is None:
            tot["skipped"].append(f"{d.name}: no obs_flips_actual file")
            continue
        c = stim.Circuit.from_file(str(cpath))
        R = DetectorGrid.from_circuit(c).rounds
        tpl = _r(to_burst(pooled, c, onset=10), x=0.0, y=0.0, onset=0.0)
        dec = BurstAwareDecoder(c, tpl, calibration_shots=4000)
        span = int(math.ceil(5 * tpl.tau / R)) + 1
        burst_idx = sorted({k for e in evs for k in range(e["start"] // R - 1, e["start"] // R + span)})
        near = set(burst_idx) | {k + j for k in burst_idx for j in range(-3, 4)}
        quiet_idx = [int(k) for k in rng.choice(n, size=min(quiet_sample, n), replace=False) if int(k) not in near]
        for label, idx in (("burst", burst_idx), ("quiet", quiet_idx)):
            det = read_shots(epath, c.num_detectors, idx)
            obs = read_shots(ofile, c.num_observables, idx)
            for name, m in (("D0", dec.quiet), ("E", dec)):
                tot[label][name] += int((np.asarray(m.decode_batch(det)) != obs).any(1).sum())
            tot[f"{label}_shots"] += len(idx)
    return tot


def inject_test(job, cfg, a) -> dict:
    """Inject bursts shaped like the published ones into real shots and count how many the search finds."""
    import stim
    from breakwater_qec.burst_fit import inject_stream
    from breakwater_qec.stim_burst import Burst
    d, cpath, epath = job
    ideal = sorted(p for p in d.glob("*.stim") if "ideal" in p.name)
    if not ideal:
        raise SystemExit(f"{d}: --inject-test needs a noiseless circuit (*ideal*.stim) beside {cpath.name}")
    c, ci = stim.Circuit.from_file(str(cpath)), stim.Circuit.from_file(str(ideal[0]))
    g = DetectorGrid.from_circuit(c)
    R = g.rounds
    xy = g.xy
    dd = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
    nn = float(np.median(np.where(dd > 0, dd, np.inf).min(1)))
    tau = 369e-6 / (a.cycle_time_us * 1e-6)
    rng = np.random.default_rng(7)
    shots = a.inject_shots
    gap = shots // (a.inject_test + 1)
    onsets = [int((gap * (i + 1)) * R + rng.integers(R)) for i in range(a.inject_test)]
    qxy = np.array([q[:2] for q in ci.get_final_qubit_coordinates().values()], float)

    def length_at(cx, cy):
        if a.inject_length is not None:
            return a.inject_length * nn
        dist = np.sort(np.hypot(qxy[:, 0] - cx, qxy[:, 1] - cy))
        return float(dist[min(a.inject_qubits, len(dist)) - 1])
    out = {"tau_rounds": tau, "window": cfg.window, "threshold": cfg.z_threshold, "shots": shots, "onsets": onsets,
           "footprint": (f"{a.inject_length} spacings" if a.inject_length is not None
                         else f"{a.inject_qubits} qubits within one decay length"),
           "ideal_circuit": ideal[0].name, "by_strength": []}
    for p in [float(v) for v in a.inject_strengths.split(",")]:
        bursts = []
        for o in onsets:
            cx, cy = xy[int(rng.integers(len(xy)))]
            bursts.append(Burst(x=float(cx), y=float(cy), onset=float(o), length=length_at(cx, cy), tau=tau,
                                p_depol=p))
        chunks = iter_b8(epath, c.num_detectors, a.chunk_shots) if epath.suffix == ".b8" else iter_01(epath, a.chunk_shots)

        def limited(it, n=shots):
            seen = 0
            for ch in it:
                if seen >= n:
                    return
                yield ch[: n - seen]
                seen += len(ch)
        f = BurstFinder(g, cfg)
        stats: dict = {}
        for ch in inject_stream(limited(chunks), ci, bursts, seed=int(rng.integers(1 << 30)), stats=stats):
            f.feed(ch)
        if not stats.get("flips"):
            raise SystemExit(f"injection at p_depol {p} added no detection flips: the bursts never reached the "
                             "data, so the test would measure nothing")
        evs = f.finish()
        lead = f.W * f.P                         # a qualifying score may start up to this long before the onset
        hit = sum(any(o - lead <= e.start <= o + tau for e in evs) for o in onsets)
        other = sum(not any(o - lead <= e.start <= o + tau for o in onsets) for e in evs)
        out["by_strength"].append({"p_depol": p, "injected": len(onsets), "recovered": hit, "other_events": other,
                                   "lengths_units": [round(b.length, 3) for b in bursts],
                                   "flips_added": stats.get("flips", 0), "shots_touched": stats.get("shots", 0)})
    return out


def _threshold_source(out: Path) -> str:
    t = json.loads((out / "threshold.json").read_text())
    vals = {k: t[k]["threshold"] for k in ("data", "simulated") if k in t}
    if not vals:
        return "source not recorded"
    used = max(vals, key=lambda k: vals[k])
    what = {"data": "extrapolated from this data's own score tail",
            "simulated": "extrapolated from simulated quiet data"}[used]
    return what + ("" if len(vals) == 1 else f", the larger of {len(vals)}")


def _strip(summary: dict) -> dict:
    """A summary without each event's excess curve (those go to event_curves.npz, in event_list order)."""
    s = dict(summary)
    if "event_list" in s:
        s["event_list"] = [{k: v for k, v in e.items() if k != "curve"} for e in s["event_list"]]
    return s


def holdout(results, jobs, out: Path, seed: int, cycle_us: float) -> list[str]:
    """Fit on half the experiments (stratified by circuit), write the prediction, then score it on the rest."""
    from breakwater_qec import burst_holdout as bh
    names = [str(d) for d, _, _ in jobs]
    fit_i, test_i = bh.split(names, [c.name for _, c, _ in jobs], seed=seed)
    if not test_i:
        return ["## Holdout prediction", "", "Not run: every circuit has only one experiment.", ""]

    def half(ix):
        return [BurstEvent(**e) for i in ix for e in results[i][1]], sum(results[i][2] for i in ix)
    fe, fr = half(fit_i)
    pred = bh.predict(fe, fr, seed=seed)
    pred["fit_experiments"] = [names[i] for i in fit_i]
    pred["test_experiments"] = [names[i] for i in test_i]
    (out / "holdout_prediction.json").write_text(json.dumps(pred, indent=1, default=float))
    te, tr = half(test_i)
    res = bh.evaluate(pred, te, tr, fe, seed=seed + 1)
    res["test_rounds"] = tr
    (out / "holdout.json").write_text(json.dumps(res, indent=1, default=float))
    return bh.to_markdown(pred, res, cycle_time_us=cycle_us).split("\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cycle-time-us", type=float, default=1.1)
    ap.add_argument("--unit-mm", type=float, default=None, help="mm per circuit coordinate unit, if known")
    ap.add_argument("--chunk-shots", type=int, default=500)
    ap.add_argument("--limit", type=int, default=0, help="process only this many experiments (for a trial)")
    ap.add_argument("--workers", type=int, default=1, help="experiment folders processed in parallel")
    ap.add_argument("--window", type=int, default=50,
                    help="search window in rounds; 50 recovered all published-size injected bursts at p_depol >= 0.2 "
                         "on X/sample_00 with no false alarms (trial 4), 10 needed 0.3")
    ap.add_argument("--z-threshold", type=float, default=None,
                    help="search threshold; default: set from the noisy circuit for --false-alarms expected false events")
    ap.add_argument("--null-shots", type=int, default=20000, help="simulated quiet shots for the threshold")
    ap.add_argument("--false-alarms", type=float, default=0.05, help="expected false events over the whole dataset")
    ap.add_argument("--decode", action="store_true",
                    help="re-decode the shots around each burst with quiet (D0) and burst-aware (E) matching, "
                         "scored against the recorded logical outcomes (obs_flips_actual*)")
    ap.add_argument("--quiet-sample", type=int, default=20000, help="burst-free shots decoded as a control")
    ap.add_argument("--no-calibrate", action="store_true", help="skip the simulation-based bias correction")
    ap.add_argument("--calibration-reps", type=int, default=6)
    ap.add_argument("--score", choices=["window", "matched"], default="window",
                    help="window sums, or the matched filter for exponentially decaying bursts")
    ap.add_argument("--matched-taus", default=None,
                    help="decay times in rounds for --score matched (default: the published 369 us)")
    ap.add_argument("--persist", type=int, default=FitConfig.persist,
                    help="consecutive non-overlapping windows that must all exceed the threshold")
    ap.add_argument("--neighbourhood", type=float, default=5.0,
                    help="search radius in detector spacings (published bursts span about 30 qubits)")
    ap.add_argument("--detector-cap", type=float, default=3.0,
                    help="cap on each detector's z inside a neighbourhood sum, so a 2-3 detector excursion "
                         "cannot pass as a burst; 0 turns it off (the plain sum)")
    ap.add_argument("--threshold-source", choices=["max", "data", "simulated"], default="max",
                    help="threshold from the data's own tail, from simulated quiet data, or the larger")
    ap.add_argument("--threshold-rounds", type=float, default=2e7, help="rounds of real data for the data threshold")
    ap.add_argument("--max-events-per-experiment", type=int, default=100,
                    help="stop if one experiment yields more: the search is finding something other than bursts")
    ap.add_argument("--calibration-max-events", type=int, default=50)
    ap.add_argument("--inject-test", type=int, default=0,
                    help="positive control: add this many simulated bursts to the first experiment's real data and "
                         "count how many the search recovers (needs circuit_ideal.stim beside the noisy circuit)")
    ap.add_argument("--inject-strengths", default="0.05,0.1,0.2,0.3", help="p_depol values for the injected bursts")
    ap.add_argument("--inject-shots", type=int, default=20000)
    ap.add_argument("--inject-qubits", type=int, default=30,
                    help="injected footprint: the decay length is the distance from the impact to its N-th nearest "
                         "qubit, so about N qubits see at least 1/e of the peak (published: about 30)")
    ap.add_argument("--inject-length", type=float, default=None,
                    help="override: decay length in nearest-neighbour spacings, the same at every impact")
    ap.add_argument("--holdout", action="store_true",
                    help="also fit half the experiments and test the prediction on the other half")
    ap.add_argument("--holdout-seed", type=int, default=0)
    a = ap.parse_args()
    import stim
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    readmes = sorted(p for p in Path(a.root).rglob("README*") if p.is_file())
    if readmes:
        (out / "README_from_archive.txt").write_text(readmes[0].read_text(errors="replace")[:20000])
    jobs = list(experiments(Path(a.root)))[: a.limit or None]
    if not jobs:
        sys.exit("no experiment folders found (a *.stim circuit beside a detection_events.b8/.01 file)")
    taus = (tuple(float(v) for v in a.matched_taus.split(",")) if a.matched_taus else
            ((369e-6 / (a.cycle_time_us * 1e-6),) if a.score == "matched" else ()))
    cfg = FitConfig(window=a.window, persist=a.persist, context_after=3000, neighbourhood=a.neighbourhood,
                    score=a.score, matched_taus=taus,
                    detector_cap=a.detector_cap or None)
    if a.z_threshold is None:
        c0 = stim.Circuit.from_file(str(jobs[0][1]))
        g0 = DetectorGrid.from_circuit(c0)
        rec = (c0.num_detectors + 7) // 8
        if a.limit:
            print("note: --limit set; the threshold still targets the whole archive's rounds", flush=True)
        all_jobs = list(experiments(Path(a.root)))
        total_rounds = sum(e.stat().st_size // rec for _, _, e in all_jobs) * g0.rounds
        thr = {"target_rounds": total_rounds, "false_alarms": a.false_alarms, "source": a.threshold_source}
        if a.threshold_source in ("max", "simulated"):
            thr["simulated"] = null_threshold(c0, total_rounds, a.false_alarms, a.null_shots, cfg)
        if a.threshold_source in ("max", "data"):
            from breakwater_qec.burst_fit import data_threshold
            d0, _, e0 = jobs[0]
            chunks = iter_b8(e0, c0.num_detectors, a.chunk_shots) if e0.suffix == ".b8" else iter_01(e0, a.chunk_shots)
            thr["data"] = data_threshold(g0, chunks, total_rounds, a.false_alarms, cfg, max_rounds=a.threshold_rounds)
            thr["data"]["from"] = str(d0)
        thr["threshold"] = max(v["threshold"] for k, v in thr.items() if k in ("simulated", "data"))
        (out / "threshold.json").write_text(json.dumps(thr, indent=1, default=float))
        print(f"threshold {thr['threshold']:.2f} ({a.threshold_source}) for {a.false_alarms} expected false alarms "
              f"in {total_rounds:.3g} rounds", flush=True)
        cfg.z_threshold = thr["threshold"]
    else:
        cfg.z_threshold = a.z_threshold
    from concurrent.futures import ProcessPoolExecutor
    if a.inject_test:
        res = inject_test(jobs[0], cfg, a)
        (out / "inject_test.json").write_text(json.dumps(res, indent=1, default=float))
        for r in res["by_strength"]:
            print(f"injected p_depol {r['p_depol']}: recovered {r['recovered']} of {r['injected']}, "
                  f"{r['other_events']} other events ({r['flips_added']} flips added over "
                  f"{r['shots_touched']} shots)", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for r in pool.map(process, [(d, c, e, cfg, a.chunk_shots, a.cycle_time_us, a.unit_mm) for d, c, e in jobs]):
            results.append(r)
            if len(r[1]) > a.max_events_per_experiment:
                msg = (f"{r[0]['folder']}: {len(r[1])} events, more than --max-events-per-experiment "
                       f"{a.max_events_per_experiment}. Published bursts are about 1 per 3e9 rounds, so the search "
                       "is finding something else (see per_experiment.json). Stopped before the rest.")
                (out / "STOPPED.txt").write_text(msg + "\n")
                (out / "per_experiment.json").write_text(json.dumps([_strip(x[0]) for x in results], indent=1, default=float))
                pool.shutdown(cancel_futures=True)
                sys.exit(msg)
    per, all_events, rounds, shots = [], [], 0, 0
    for s1, evs, r, n in results:
        per.append(s1)
        all_events += [BurstEvent(**e) for e in evs]
        rounds += r
        shots += n
    first_circuit = stim.Circuit.from_file(str(jobs[0][1]))
    first = (first_circuit, DetectorGrid.from_circuit(first_circuit), None)
    pooled = summarize(all_events, rounds, shots, first[1], first[2], a.cycle_time_us * 1e-6, a.unit_mm)
    pooled["published"] = PUBLISHED
    curves = {f"e{i}": np.asarray(e["curve"], np.float32) for i, e in enumerate(pooled["event_list"])}
    np.savez_compressed(out / "event_curves.npz", **curves)
    (out / "summary.json").write_text(json.dumps(_strip(pooled), indent=1, default=float))
    (out / "per_experiment.json").write_text(json.dumps([_strip(p) for p in per], indent=1, default=float))
    cal = None
    model_summary = pooled
    if pooled["events"] >= 2 and not a.no_calibrate:
        from breakwater_qec.burst_fit import calibrate, calibrated_summary
        cal = calibrate(pooled, first[0], reps=a.calibration_reps, max_events=a.calibration_max_events)
        (out / "calibration.json").write_text(json.dumps(cal, indent=1, default=float))
        model_summary = calibrated_summary(pooled, cal)
        (out / "summary_calibrated.json").write_text(json.dumps(_strip(model_summary), indent=1, default=float))

    def write_model(name, summ, calibrated):
        b = to_burst(summ, first[0], onset=10)
        d = {k: (sorted(v) if isinstance(v, frozenset) else v) for k, v in asdict(b).items()}
        d["calibrated"] = calibrated
        (out / name).write_text(json.dumps(d, indent=1, default=float))
    if pooled["events"]:
        # burst_model.json is the model to use: calibrated when calibration ran, raw (and marked so) otherwise
        write_model("burst_model_raw.json", pooled, False)
        write_model("burst_model.json", model_summary, cal is not None)
    if a.decode and pooled["events"]:
        dec = decode_bursts(jobs, results, model_summary, a.quiet_sample)
        dec["model_calibrated"] = cal is not None
        (out / "decode.json").write_text(json.dumps(dec, indent=1, default=float))
    us = a.cycle_time_us
    tau = pooled.get("tau_pooled_us")
    tci = pooled.get("tau_pooled_us_ci95")
    rci = pooled.get("events_per_round_ci95") or [math.nan, math.nan]
    ts = pooled.get("timescales") or {}
    ctau = (cal or {}).get("tau_rounds")
    lines = ["# Burst fit to Google's 2024 data", "",
             f"Experiments: {len(per)}; shots: {shots}; rounds: {rounds:.3g}; bursts found: {pooled['events']}.", "",
             "| quantity | this fit | published |", "|---|---|---|",
             f"| bursts | {pooled['events']} in {rounds:.3g} rounds (rate 95%: {rci[0] * 1e10:.2f} to "
             f"{rci[1] * 1e10:.2f} per 10^10) | 6 in 2e10 cycles |",
             f"| decay time, pooled fit | {'–' if tau is None else f'{tau:.0f} us'}"
             + (f" (event bootstrap {tci[0]:.0f} to {tci[1]:.0f})" if tci else "") + " | 369 +/- 6 us (one burst); 400-700 us (SI fits) |",
             f"| decay time, calibrated | " + ("–" if not ctau else
                                               f"{ctau['corrected'] * us:.0f} us ({ctau['ci95'][0] * us:.0f} to "
                                               f"{ctau['ci95'][1] * us:.0f})") + " | 369 +/- 6 us (one burst); 400-700 us (SI fits) |",
             f"| one or two decay times (pooled curve) | {ts.get('preferred', '–')}"
             + (f" (fast {ts['two']['tau_fast'] * us:.0f} us, slow {ts['two']['tau_slow'] * us:.0f} us, "
                f"fast share {ts['two']['share_fast']:.0%}, BIC gain {ts['delta_bic']:.0f})"
                if ts.get("preferred") == "two" else "") + " | one exponential |",
             f"| detectors affected (median) | {(pooled['affected_detectors'] or {}).get('median', '–')} | roughly 30 qubits |",
             f"| peak detection probability (median) | {(pooled['peak_probability'] or {}).get('median', '–')} | – |", "",
             "Excess by detector type: " + json.dumps(pooled["excess_share"]), "",
             f"Search threshold z = {cfg.z_threshold:.2f}"
             + (f" ({_threshold_source(out)}; see threshold.json)" if a.z_threshold is None else " (given)"), "",
             "| event | first round | peak z | decay (rounds) | detectors affected | centre |", "|---|---|---|---|---|---|"]
    for i, e in enumerate(pooled["event_list"]):
        lines.append(f"| {i} | {e['start']} | {e['peak_z']:.1f} | {e['tau_rounds']:.0f} | {e['affected']} | {e['centre']} |")
    lines += ["", "Events whose peak z is close to the threshold are the likeliest false alarms.", ""]
    if (out / "decode.json").exists():
        dj = json.loads((out / "decode.json").read_text())
        lines += ["## Re-decoding the burst shots", "",
                  "Matching with the circuit's own error model (D0) against burst-aware matching (E, built from the",
                  "fitted burst model), scored against the recorded logical outcomes. Both are plain matching, so this",
                  "measures what burst awareness adds, not how either compares with Google's own decoders.", "",
                  "| shots | D0 failures | E failures |", "|---|---|---|",
                  f"| around bursts ({dj['burst_shots']}) | {dj['burst']['D0']} | {dj['burst']['E']} |",
                  f"| burst-free sample ({dj['quiet_shots']}) | {dj['quiet']['D0']} | {dj['quiet']['E']} |", ""]
    if a.holdout:
        lines += holdout(results, jobs, out, a.holdout_seed, a.cycle_time_us)
    (out / "fit.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
