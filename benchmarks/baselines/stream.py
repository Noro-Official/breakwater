"""StreamDecoder against decoders that judge each shot alone, for bursts that outlast a shot.

    python benchmarks/baselines/stream.py --out benchmarks/baselines/stream.json     # about 40 minutes, 2 cores
    python benchmarks/baselines/stream.py --table benchmarks/baselines/stream.json

Each record is a run of consecutive surface-code memory shots of 3d rounds: three ordinary shots, then a burst that
decays over 470 rounds (517 us at 1.1 us a round, Breakwater's fit to Google's Willow archive). The burst starts at a
random time within its first shot, at one of 12 random places. Every decoder sees the same shots. Only the reference is
told the burst. Intervals and p-values resample whole records, because shots of one record share a burst.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

NOISE = dict(after_clifford_depolarization=1e-3, before_measure_flip_probability=1e-3)
LEAD, TAU, PLACES = 3, 470.0, 12
RECORDS = {5: 6000, 7: 12000}
# strength, footprint in qubit spacings, and what the burst does: (depolarising, phase, readout) shares of the strength
BURSTS = {
    "relaxation, strong": (0.05, 1.8, (1, 0, 0)),
    "relaxation, weak and wide": (0.02, 3.3, (1, 0, 0)),
    "phase": (0.05, 1.8, (0, 1, 0)),
}
DECODERS = ("matching_corr", "single", "stream", "offline", "told")


def run_case(args) -> dict:
    import stim

    import breakwater_qec as bw
    from breakwater_qec.stim_burst import Burst, add_burst

    d, name, seed, records = args
    p, size, share = BURSTS[name]
    rounds = 3 * d
    c = stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=rounds, **NOISE)
    dec = bw.StreamDecoder(c)
    model, unit = dec.model, bw.drop_in.neighbour_spacing(c)
    xy = model.positions()
    lo, hi = xy.min(0), xy.max(0)
    rng = np.random.default_rng(seed)
    shots = LEAD + int(np.ceil(2 * TAU / rounds))
    n = records // PLACES
    fails = {k: [] for k in DECODERS}
    secs = dict.fromkeys(DECODERS, 0.0)
    recognised = []
    for _ in range(PLACES):
        at = rng.uniform(lo, hi)
        b0 = Burst(
            x=float(at[0]), y=float(at[1]), onset=LEAD * rounds + float(rng.integers(rounds)), length=size * unit,
            tau=TAU, p_depol=p * share[0], p_phase=p * share[1], p_meas=p * share[2],
        )  # fmt: skip
        bursts = [b0.shifted(i * rounds) if i >= LEAD else None for i in range(shots)]
        det, obs = [], []
        for b in bursts:
            s = (add_burst(c, b) if b else c).compile_detector_sampler(seed=int(rng.integers(2**31)))
            x, o = s.sample(n, separate_observables=True)
            det.append(x), obs.append(o)
        det, obs = np.stack(det, 1), np.stack(obs, 1)

        def told(x, bursts=bursts):
            out = [model.matching(b, correlated=True).decode_batch(x[:, i]) for i, b in enumerate(bursts)]
            return np.stack([np.asarray(o).reshape(n, -1) for o in out], 1)

        for k, f in (
            ("matching_corr", lambda x: dec.single.quiet.decode_batch(x.reshape(-1, x.shape[2]))),
            ("single", lambda x: dec.single.decode_batch(x.reshape(-1, x.shape[2]))),
            ("stream", dec.decode_batch),
            ("offline", lambda x: dec.decode_batch(x, offline=True)),
            ("told", told),
        ):
            dec.reset()
            t = time.perf_counter()
            pred = np.asarray(f(det)).reshape(obs.shape)
            secs[k] += time.perf_counter() - t
            fails[k].append((pred != obs).any(2)[:, LEAD:].sum(1))
            if k == "stream":
                recognised.append((dec.last_choice >= 0)[:, LEAD:])
    per = {k: np.concatenate(v) for k, v in fails.items()}
    total = len(per["told"]) * (shots - LEAD)
    boot = np.random.default_rng(1)
    draws = np.stack(
        [
            np.bincount(boot.integers(0, len(per["told"]), len(per["told"])), minlength=len(per["told"]))
            for _ in range(1000)
        ]
    )
    sums = {k: draws @ v for k, v in per.items()}

    def span(x):
        return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]

    seen = np.concatenate(recognised).mean(0)
    return dict(
        d=d, burst=name, records=len(per["told"]), shots=total,
        failures={k: int(v.sum()) for k, v in per.items()},
        interval={k: span(v / total) for k, v in sums.items()},
        ratio={
            f"{a}/{b}": [float(per[a].sum() / max(per[b].sum(), 1)), *span(sums[a] / np.maximum(sums[b], 1))]
            for a, b in (("matching_corr", "stream"), ("single", "stream"), ("single", "offline"), ("stream", "told"), ("offline", "told"))
        },
        recognised_by_shot=[round(float(x), 3) for x in seen[:12]],
        us_per_shot={k: 1e6 * v / (n * shots * PLACES) for k, v in secs.items()},
    )  # fmt: skip


def quiet_case(args) -> dict:
    """Ordinary shots: how often the memory raises an alarm, and what that costs."""
    import stim

    import breakwater_qec as bw

    d, shots, seed = args
    c = stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=3 * d, **NOISE)
    dec = bw.StreamDecoder(c)
    fails, alarms, done, secs = (
        {"matching_corr": 0, "single": 0, "stream": 0, "offline": 0},
        {"stream": 0, "offline": 0},
        0,
        {},
    )
    secs = dict.fromkeys(fails, 0.0)
    sampler = c.compile_detector_sampler(seed=seed)
    while done < shots:
        det, obs = sampler.sample(200_000, separate_observables=True)
        for k, f in (
            ("matching_corr", dec.single.quiet.decode_batch),
            ("single", dec.single.decode_batch),
            ("stream", dec.decode_batch),
            ("offline", lambda x: dec.decode_batch(x, offline=True)),
        ):
            dec.reset()
            t = time.perf_counter()
            pred = np.asarray(f(det)).reshape(obs.shape)
            secs[k] += time.perf_counter() - t
            fails[k] += int((pred != obs).any(1).sum())
            if k in alarms:
                alarms[k] += int((dec.last_choice >= 0).sum())
        done += len(det)
    return dict(
        d=d,
        shots=done,
        failures=fails,
        alarms=alarms,
        us_per_shot={k: 1e6 * v / done for k, v in secs.items()},
    )


LABELS = {
    "matching_corr": "PyMatching, correlated",
    "single": "Breakwater, one shot at a time",
    "stream": "**StreamDecoder**",
    "offline": "**StreamDecoder, offline**",
    "told": "told the burst (reference)",
}


def table(rows) -> str:
    out = ["| d | burst | " + " | ".join(LABELS.values()) + " |", "|---" * (2 + len(LABELS)) + "|"]
    for r in rows:
        cells = [
            f"{100 * r['failures'][k] / r['shots']:.3g}% ({100 * lo:.3g}–{100 * hi:.3g})"
            for k in LABELS
            for lo, hi in [r["interval"][k]]
        ]
        out.append(f"| {r['d']} | {r['burst']} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--table", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--quiet-shots", type=int, default=2_000_000)
    a = ap.parse_args()
    if a.table:
        print(table(json.loads(a.table.read_text())["bursts"]))
        return
    jobs = [(d, b, 20261225 + 100 * d + i, RECORDS[d]) for d in RECORDS for i, b in enumerate(BURSTS)]
    done = {"bursts": [], "quiet": []}
    with ProcessPoolExecutor(a.workers) as ex:
        quiet = ex.map(quiet_case, [(5, a.quiet_shots, 99), (7, a.quiet_shots // 2, 98)])
        for key, results in (("bursts", ex.map(run_case, jobs)), ("quiet", quiet)):
            for r in results:
                done[key].append(r)
                print(json.dumps(r), flush=True)
                if a.out:
                    a.out.write_text(json.dumps(done, indent=1) + "\n")


if __name__ == "__main__":
    main()
