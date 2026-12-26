"""Breakwater against decoders that know nothing about bursts, on the same shots.

    python benchmarks/baselines/run.py --out benchmarks/baselines/results.json      # about an hour, 2 cores
    python benchmarks/baselines/run.py --table benchmarks/baselines/results.json    # markdown tables

Each case is a circuit and a burst strength. Every decoder sees the same shots, pooled over three impact
points (centre, halfway to a corner, corner). "told" decoders are given where and when the burst hit and are
references, not deployable. Sampling stops at `max_shots`, or once the best decoder has `target` failures.
Tesseract is slow under bursts, so it sees only the first `slow_shots` shots of each point.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np

NOISE = dict(after_clifford_depolarization=1e-3, before_measure_flip_probability=1e-3)
SURFACE = ["matching", "matching_corr", "bw", "bw_named", "bw_eager", "told"]
EAGER = 0.02  # the false-alarm rate before 0.15
HYPER = ["bposd", "bw_bposd", "told_bposd"]


def cases() -> list[dict]:
    out = [
        dict(code="surface", d=d, rounds=3 * d, p_depol=p, decoders=SURFACE, max_shots=m, slow_shots=300)
        for d, m in ((5, 60_000), (7, 200_000), (9, 200_000))
        for p in (0.02, 0.05, 0.1)
    ]
    out += [
        dict(
            code="color",
            d=5,
            rounds=10,
            p_depol=p,
            decoders=[*HYPER, "tesseract", "told_tesseract"],
            max_shots=6000,
            slow_shots=200,
        )
        for p in (0.02, 0.05)
    ]
    out.append(dict(code="bb72", d=6, rounds=6, p_depol=0.1, decoders=HYPER, max_shots=6000, slow_shots=0))
    return out


def circuit(case):
    import stim

    if case["code"] == "bb72":
        from bb_code import memory_z

        return memory_z(case["rounds"], 5e-4)
    task = {"surface": "surface_code:rotated_memory_x", "color": "color_code:memory_xyz"}[case["code"]]
    return stim.Circuit.generated(task, distance=case["d"], rounds=case["rounds"], **NOISE)


def run_case(case: dict) -> dict:
    import breakwater_qec as bw
    from breakwater_qec.stim_burst import Burst

    c = circuit(case)
    model = bw.drop_in.burst_model(c)
    xy = model.positions()
    lo, hi = xy.min(0), xy.max(0)
    mid = (lo + hi) / 2
    unit = bw.drop_in.neighbour_spacing(c)
    template = Burst(
        x=mid[0], y=mid[1], onset=0, length=1.8 * unit, tau=case["rounds"] / 2, p_depol=case["p_depol"]
    )
    build = {
        "matching": lambda: model.matching(None),
        "matching_corr": lambda: model.matching(None, correlated=True),
        "bw": lambda: bw.BurstAwareMatching(c),
        "bw_named": lambda: bw.BurstAwareMatching(c, burst=template),
        "bw_eager": lambda: bw.BurstAwareMatching(c, burst=template, quiet_switch_rate=EAGER),
        "tesseract": lambda: model.decoder(None, "tesseract"),
        "bposd": lambda: model.decoder(None, "bposd"),
        "bw_bposd": lambda: bw.BurstAwareDecoder(c, decoder="bposd", burst=template, quiet_switch_rate=EAGER),
        "bw_tesseract": lambda: bw.BurstAwareDecoder(
            c, decoder="tesseract", burst=template, quiet_switch_rate=EAGER
        ),
    }
    shared = {k: build[k]() for k in case["decoders"] if k in build}
    fails = {k: 0 for k in case["decoders"]}
    shots = dict(fails)
    secs = {k: 0.0 for k in fails}
    points = [mid, (lo + 3 * mid) / 4, lo]
    batch = min(case["max_shots"] // 3, 20_000)
    done = 0
    while done < case["max_shots"]:
        for i, pt in enumerate(points):
            b = Burst(**{**template.__dict__, "x": float(pt[0]), "y": float(pt[1])})
            sampler = bw.add_bursts(c, burst=b).compile_detector_sampler(
                seed=case.get("seed", 0) + 1000 * done + i
            )
            det, obs = sampler.sample(batch, separate_observables=True)
            for k in case["decoders"]:
                n = batch
                if "tesseract" in k:
                    n = case["slow_shots"] if done == 0 else 0
                if not n:
                    continue
                if k in shared:
                    dec = shared[k]
                elif k == "told":
                    dec = model.matching(b, correlated=True)
                else:
                    dec = model.decoder(b, k.removeprefix("told_"))
                t = time.perf_counter()
                pred = np.asarray(dec.decode_batch(det[:n]))
                secs[k] += time.perf_counter() - t
                fails[k] += int((pred != obs[:n]).any(1).sum())
                shots[k] += n
        done += 3 * batch
        if min(v for k, v in fails.items() if "tesseract" not in k) >= 200:
            break
    return {
        **{k: v for k, v in case.items() if k != "decoders"},
        "burst": {k: float(getattr(template, k)) for k in ("length", "tau", "p_depol")},
        "results": {
            k: {"failures": fails[k], "shots": shots[k], "us_per_shot": 1e6 * secs[k] / max(shots[k], 1)}
            for k in fails
        },
    }


def interval(k: int, n: int) -> tuple[float, float]:
    """95% Wilson interval."""
    z, p = 1.96, k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (mid - half if k else 0.0), mid + half


LABELS = {
    "matching": "PyMatching",
    "matching_corr": "PyMatching, correlated",
    "bw": "**Breakwater, no settings**",
    "bw_named": "Breakwater, told the kind of burst",
    "bw_eager": "same, 2% false alarms",
    "told": "told the burst (reference)",
    "tesseract": "Tesseract",
    "bposd": "BP+OSD",
    "bw_bposd": "**Breakwater, BP+OSD**",
    "told_bposd": "BP+OSD, told (reference)",
    "bw_tesseract": "**Breakwater, Tesseract**",
    "told_tesseract": "Tesseract, told (reference)",
}


def table(res: dict) -> str:
    out = []
    for code in dict.fromkeys(r["code"] for r in res["cases"]):
        rows = [r for r in res["cases"] if r["code"] == code]
        names = list(rows[0]["results"])
        out += [
            "",
            f"### {code}",
            "",
            "| d | burst strength | " + " | ".join(LABELS[n] for n in names) + " |",
            "|---|---|" + "---|" * len(names),
        ]
        for r in rows:
            cells = []
            for n in names:
                v = r["results"][n]
                lo, hi = interval(v["failures"], v["shots"])
                cells.append(f"{100 * v['failures'] / v['shots']:.3g}% ({100 * lo:.2g}–{100 * hi:.2g})")
            out.append(f"| {r['d']} | {r['p_depol']:g} | " + " | ".join(cells) + " |")
    return "\n".join(out).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--table")
    ap.add_argument("--code", help="only surface, color or bb72")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.table:
        print(table(json.loads(Path(a.table).read_text())))
        return
    t = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(run_case, [c for c in cases() if a.code in (None, c["code"])]))
    pk = ("breakwater-qec", "stim", "pymatching", "ldpc", "tesseract-decoder", "numpy")
    res = {
        "cases": rows,
        "versions": {k: version(k) for k in pk},
        "platform": platform.platform(),
        "python": platform.python_version(),
        "seconds": round(time.time() - t),
    }
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(table(res))


if __name__ == "__main__":
    main()
