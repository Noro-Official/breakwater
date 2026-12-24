"""Decoding speed of the no-settings decoder against PyMatching's correlated matching, on one core.

    python benchmarks/baselines/speed.py --out benchmarks/baselines/speed.json

Times are per shot, for 20,000 shots of the distance-d, 3d-round surface code of run.py. "burst, first batch"
includes building a matcher for each burst model the shots call for; "again" is the same batch a second time.
"""

import argparse
import json
import platform
import time

from run import NOISE


def measure(d: int, shots: int = 20_000) -> dict:
    import stim

    import breakwater_qec as bw

    r = 3 * d
    c = stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=r, **NOISE)
    b = bw.Burst(x=d, y=d, onset=1, length=2.5, tau=r / 2, p_depol=0.1)
    quiet = c.compile_detector_sampler(seed=1).sample(shots)
    burst = bw.add_bursts(c, burst=b).compile_detector_sampler(seed=1).sample(shots)

    def us(f, x):
        t = time.perf_counter()
        f(x)
        return 1e6 * (time.perf_counter() - t) / shots

    t = time.perf_counter()
    dec = bw.BurstAwareDecoder(c)
    out = {"d": d, "setup_s": time.perf_counter() - t, "candidates": len(dec.candidates)}
    dec.decode_batch(quiet)  # warm up
    out["pymatching_quiet_us"] = min(us(dec.quiet.decode_batch, quiet) for _ in range(3))
    out["quiet_us"] = min(us(dec.decode_batch, quiet) for _ in range(3))
    out["pymatching_burst_us"] = min(us(dec.quiet.decode_batch, burst) for _ in range(3))
    out["burst_first_us"] = us(dec.decode_batch, burst)
    out["burst_again_us"] = min(us(dec.decode_batch, burst) for _ in range(2))
    return out


def table(rows) -> str:
    head = (
        "| d | setup | ordinary shots: PyMatching | Breakwater | burst shots: PyMatching | Breakwater, first batch | again |\n"
        "|---|---|---|---|---|---|---|"
    )
    keys = ("pymatching_quiet_us", "quiet_us", "pymatching_burst_us", "burst_first_us", "burst_again_us")
    return "\n".join(
        [head]
        + [
            f"| {r['d']} | {r['setup_s']:.1f} s | " + " | ".join(f"{r[k]:.3g} µs" for k in keys) + " |"
            for r in rows
        ]
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [measure(d) for d in (3, 5, 7, 9)]
    with open(a.out, "w") as f:
        json.dump({"rows": rows, "platform": platform.platform()}, f, indent=1)
        f.write("\n")
    print(table(rows))
