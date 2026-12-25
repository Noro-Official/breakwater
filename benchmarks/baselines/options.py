"""Measure three decoder features: recheck=, burst_lasts= and the default search.

    python benchmarks/baselines/options.py recheck 5 --burst 30000 --ordinary 4000000 --out recheck5.json
    python benchmarks/baselines/options.py recheck 7 --burst 12000 --ordinary 2000000 --out recheck7.json
    python benchmarks/baselines/options.py linked 5 --bursts 150 --out linked5.json
    python benchmarks/baselines/options.py search 5 --burst 60000 --out search5.json
    python benchmarks/baselines/options.py search 7 --burst 40000 --out search7.json

Each takes 10 to 60 minutes on one core. The tables in docs/DECODERS.md come from these files. Bursts are drawn as in the leaderboard's tasks, with
new random seeds: a random place, start, size, decay and strength, 20 shots each. Burst and burst-free shots are
decoded by every setting, so the comparisons are paired.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import stim

import breakwater_qec as bw
from breakwater_qec.burst_decode import default_candidates, default_templates

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "leaderboard"))
import make as board  # noqa: E402

PER_BURST = 20
GAPS = (1.0, 2.0, 3.0, 5.0)


def circuit(d):
    return stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=3 * d, **board.NOISE)


def draw(rng, c, d, model, unit, **fixed):
    spec = board.TASKS[f"surface_d{d}"]
    xy = model.positions()
    x, y = rng.uniform(xy.min(0), xy.max(0))
    b = bw.Burst(
        x=float(x),
        y=float(y),
        onset=int(rng.integers(0, 2 * d)),
        length=unit * float(rng.uniform(*spec["length"])),
        tau=float(np.exp(rng.uniform(*np.log(spec["tau"])))),
        p_depol=float(rng.uniform(*spec["p_depol"])),
    )
    return replace(b, **fixed)


def sample(c, burst, n, rng):
    noisy = bw.add_bursts(c, burst=burst) if burst else c
    det, obs = noisy.compile_detector_sampler(seed=int(rng.integers(2**62))).sample(
        n, separate_observables=True
    )
    return det.astype(np.uint8), obs


def told(model, burst, det, obs):
    return int((model.matching(burst, correlated=True).decode_batch(det) != obs).any(1).sum())


def recheck(d, n_burst, n_ordinary, seed, engine="tesseract"):
    c, rng = circuit(d), np.random.default_rng(seed)
    model, unit = bw.drop_in.burst_model(c), bw.drop_in.neighbour_spacing(c)
    base = bw.BurstAwareDecoder(c)
    # One pass with the widest gap; the narrower ones are read off it.
    dec = bw.BurstAwareDecoder(c, recheck=engine, recheck_gap=max(GAPS)).decoder
    out = {"kind": "recheck", "d": d, "engine": engine, "rows": []}

    def measure(name, batches, reference=None):
        n, blind, plain, slow_s, plain_s = 0, 0, 0, 0.0, 0.0
        tally = {g: [0, 0, 0, 0] for g in GAPS}  # failures, newly right, newly wrong, shots decoded again
        for det, obs in batches:
            blind += int((base.quiet.decode_batch(det) != obs).any(1).sum())
            t = time.perf_counter()
            p0 = base.decode_batch(det)
            plain_s += time.perf_counter() - t
            t = time.perf_counter()
            p1 = dec.decode_batch(det)
            slow_s += time.perf_counter() - t
            gap = np.full(len(det), np.inf)
            for k in np.unique(dec.last_choice):
                r = np.nonzero(dec.last_choice == k)[0]
                burst = None if k < 0 else dec._burst(dec.candidates[k])
                m = dec._kept(
                    dec._gap_matchers,
                    int(k),
                    lambda b=burst: bw.recheck.GapMatcher(dec.model.detector_error_model(b)),
                )
                gap[r] = m.gaps(det[r], p0[r])
            f0, f1 = (p0 != obs).any(1), (p1 != obs).any(1)
            n += len(det)
            plain += int(f0.sum())
            for g in GAPS:
                f = np.where(gap < g, f1, f0)
                for i, v in enumerate((f, f0 & ~f, ~f0 & f, gap < g)):
                    tally[g][i] += int(v.sum())
        row = {"shots": name, "n": n, "blind": blind, "breakwater": plain, "told": reference}
        row["gaps"] = {
            str(g): dict(zip(("fail", "fixed", "broken", "again"), v, strict=True)) for g, v in tally.items()
        }
        row["us_per_shot"] = {"breakwater": 1e6 * plain_s / n, f"gap {max(GAPS):g}": 1e6 * slow_s / n}
        out["rows"].append(row)
        print(json.dumps(row), flush=True)

    det, obs, ref = [], [], 0
    for _ in range(n_burst // PER_BURST):
        b = draw(rng, c, d, model, unit)
        x, y = sample(c, b, PER_BURST, rng)
        ref += told(model, b, x, y)
        det.append(x)
        obs.append(y)
    measure("burst", [(np.concatenate(det), np.concatenate(obs))], ref)
    step = 200_000
    measure("ordinary", (sample(c, None, step, rng) for _ in range(n_ordinary // step)))
    return out


def linked(d, bursts, seed, runs=25, before=40, after=24, lasts=30):
    """Many consecutive short shots around one burst that fades over 470 rounds, as in a 517 us recovery."""
    c, rng = circuit(d), np.random.default_rng(seed)
    model, unit = bw.drop_in.burst_model(c), bw.drop_in.neighbour_spacing(c)
    r, decs = (
        model.rounds(),
        {"breakwater": bw.BurstAwareDecoder(c), "linked": bw.BurstAwareDecoder(c, burst_lasts=lasts)},
    )
    names = ("blind", "told", *decs)
    fails, found, alarms = [], dict.fromkeys(decs, 0), dict.fromkeys(decs, 0)
    for _ in range(bursts):
        b = draw(rng, c, d, model, unit, tau=470.0, p_depol=float(rng.uniform(0.03, 0.12)))
        b = replace(b, length=unit * float(rng.uniform(1, 3)))
        start, ref = int(rng.integers(0, r)), 0
        x, y = sample(c, None, runs * before, rng)
        dets, answers = [x.reshape(runs, before, -1)], [y.reshape(runs, before, -1)]
        for s in range(after):
            now = replace(b, onset=start - s * r)
            x, y = sample(c, now, runs, rng)
            ref += told(model, now, x, y)
            dets.append(x[:, None])
            answers.append(y[:, None])
        det, obs = np.concatenate(dets, 1), np.concatenate(answers, 1)
        count = {"told": ref, "blind": int((decs["breakwater"].quiet.decode_batch(det[:, before:].reshape(runs * after, -1)) != obs[:, before:].reshape(runs * after, -1)).any(1).sum())}  # fmt: skip
        for name, dec in decs.items():
            count[name] = 0
            for x, y in zip(det, obs, strict=True):
                wrong = (dec.decode_batch(x) != y).any(1)
                on = dec.last_choice >= 0
                count[name] += int(wrong[before:].sum())
                found[name] += int(on[before:].sum())
                alarms[name] += int(on[:before].sum())
        fails.append([count[k] for k in names])
    f = np.array(fails)
    diff = f[:, names.index("linked")] - f[:, names.index("breakwater")]
    return {
        "kind": "linked",
        "d": d,
        "bursts": bursts,
        "burst_shots": bursts * runs * after,
        "ordinary_shots": bursts * runs * before,
        "fail": dict(zip(names, f.sum(0).tolist(), strict=True)),
        "linked_minus_breakwater": [int(diff.sum()), float(diff.std() * len(diff) ** 0.5)],
        "found": found,
        "false_alarms": alarms,
    }


def search(d, n_burst, seed):
    """The three default templates against the four used before, which also had a small, short burst."""
    c, rng = circuit(d), np.random.default_rng(seed)
    model, unit = bw.drop_in.burst_model(c), bw.drop_in.neighbour_spacing(c)
    small, short, long = default_templates(model)
    four = [replace(small, tau=short.tau), small, short, long]
    decs = {
        name: bw.burst_decode.BurstAwareDecoder(
            c,
            t,
            candidates=default_candidates(model, t),
            model=model,
            correlated=True,
            confirm=True,
            quiet_switch_rate=1e-4,
        )
        for name, t in (("four", four), ("three", [small, short, long]))
    }
    out = {
        "kind": "search",
        "d": d,
        "candidates": {k: len(v.candidates) for k, v in decs.items()},
        "rows": [],
    }
    kinds = {"tiny": (0.3, 1.0), "small": (1.0, 2.0), "medium": (2.0, 4.0), "large": (4.0, 8.0)}
    for kind, (lo, hi) in kinds.items():
        det, obs = [], []
        for _ in range(n_burst // PER_BURST):
            b = draw(rng, c, d, model, unit, length=unit * float(rng.uniform(lo, hi)))
            if kind == "tiny":
                b = replace(b, p_depol=float(rng.uniform(0.2, 0.6)))
            x, y = sample(c, b, PER_BURST, rng)
            det.append(x)
            obs.append(y)
        x, y = np.concatenate(det), np.concatenate(obs)
        wrong, seconds = {}, {}
        for name, dec in decs.items():
            dec._matchers.clear()  # so that each kind pays for its own matchers
            t = time.perf_counter()
            wrong[name] = (dec.decode_batch(x) != y).any(1)
            seconds[name] = round(time.perf_counter() - t, 2)
        a, b = wrong["four"], wrong["three"]
        row = {"bursts": kind, "size": [lo, hi], "n": len(x), "four": int(a.sum()), "three": int(b.sum())}
        row |= {"newly_wrong": int((b & ~a).sum()), "newly_right": int((a & ~b).sum()), "seconds": seconds}
        out["rows"].append(row)
        print(json.dumps(row), flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    for name in ("recheck", "linked", "search"):
        s = sub.add_parser(name)
        s.add_argument("d", type=int)
        s.add_argument("--seed", type=int, default=2026)
        s.add_argument("--out", type=Path, required=True)
        if name == "linked":
            s.add_argument("--bursts", type=int, default=150)
        else:
            s.add_argument("--burst", type=int, default=20_000)
        if name == "recheck":
            s.add_argument("--ordinary", type=int, default=1_000_000)
    a = p.parse_args()
    if a.what == "recheck":
        out = recheck(a.d, a.burst, a.ordinary, a.seed)
    elif a.what == "linked":
        out = linked(a.d, a.bursts, a.seed)
    else:
        out = search(a.d, a.burst, a.seed)
    a.out.write_text(json.dumps(out | {"seed": a.seed}, indent=1) + "\n")
    print(json.dumps(out)[:600])


if __name__ == "__main__":
    main()
