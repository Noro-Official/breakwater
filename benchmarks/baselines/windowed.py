"""Speed and accuracy of the compiled windowed decoder, on one core.

    python benchmarks/baselines/windowed.py --out benchmarks/baselines/windowed.json

Same circuits and centre-of-patch burst as run.py. "live" feeds one round at a time through
`WindowedDecoder.push` and times every call, Python overhead included.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
from run import NOISE, interval


def measure(d: int, p_depol: float, shots: int, live_shots: int = 300) -> dict:
    import stim

    import breakwater_qec as bw
    from breakwater_qec.stim_burst import Burst
    from breakwater_qec.windowed import WindowedDecoder

    rounds = 3 * d
    c = stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=rounds, **NOISE)
    b = Burst(x=d, y=d, onset=0, length=1.8 * 2**0.5, tau=rounds / 2, p_depol=p_depol)
    det, obs = (
        bw.add_bursts(c, burst=b).compile_detector_sampler(seed=7).sample(shots, separate_observables=True)
    )
    quiet, _ = c.compile_detector_sampler(seed=8).sample(shots, separate_observables=True)
    win = WindowedDecoder(c, burst=b)
    decoders = {
        "PyMatching, correlated": bw.burst_matching(c),
        "BurstAwareMatching": bw.BurstAwareMatching(c, burst=b),
        "WindowedDecoder, no burst model": WindowedDecoder(c),
        "WindowedDecoder": win,
    }
    out = {}
    for name, m in decoders.items():
        t = time.perf_counter()
        fails = int((np.asarray(m.decode_batch(det)) != obs).any(1).sum())
        t1 = time.perf_counter()
        m.decode_batch(quiet)
        out[name] = {
            "failures": fails,
            "shots": shots,
            "burst_us_per_round": 1e6 * (t1 - t) / shots / rounds,
            "quiet_us_per_round": 1e6 * (time.perf_counter() - t1) / shots / rounds,
        }
    closing = []
    for shot in det[:live_shots]:
        win.reset()
        for ids in win.round_detectors:
            ev = shot[ids]
            t = time.perf_counter()
            if win.push(ev) is not None:
                closing.append(1e6 * (time.perf_counter() - t))
    return {
        "d": d,
        "rounds": rounds,
        "p_depol": p_depol,
        "window": win.window,
        "commit": win.commit,
        "candidates": len(win.candidates),
        "decoders": out,
        "live_window_us": {q: float(np.quantile(closing, float(q))) for q in ("0.5", "0.99", "1.0")},
    }


def table(rows: list[dict]) -> str:
    out = [
        "| d | decoder | failure under the burst | µs per round, burst | µs per round, quiet |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        for name, v in r["decoders"].items():
            lo, hi = interval(v["failures"], v["shots"])
            out.append(
                f"| {r['d']} | {name} | {100 * v['failures'] / v['shots']:.3g}% ({100 * lo:.2g}–{100 * hi:.2g}) "
                f"| {v['burst_us_per_round']:.2g} | {v['quiet_us_per_round']:.2g} |"
            )
    out += [
        "",
        "| d | window, commit (rounds) | live: µs to close a window, median / 99% / max |",
        "|---|---|---|",
    ]
    for r in rows:
        q = r["live_window_us"]
        out.append(
            f"| {r['d']} | {r['window']}, {r['commit']} | {q['0.5']:.0f} / {q['0.99']:.0f} / {q['1.0']:.0f} |"
        )
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [
        measure(3, 0.1, 40_000),
        measure(5, 0.1, 40_000),
        measure(7, 0.1, 40_000),
        measure(9, 0.1, 40_000),
    ]
    Path(a.out).write_text(
        json.dumps({"rows": rows, "platform": platform.platform(), "processor": platform.machine()}, indent=1)
        + "\n"
    )
    print(table(rows))
