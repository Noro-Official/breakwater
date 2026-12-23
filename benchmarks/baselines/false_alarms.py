"""What burst awareness costs on ordinary shots, and how common bursts must be for it to pay.

    python benchmarks/baselines/false_alarms.py --out benchmarks/baselines/false_alarms.json

Distance-5 surface code, 15 rounds, background noise 1e-3, no-settings decoder at three false-alarm rates.
Every decoder sees the same shots. The burst is that of run.py at strength 0.1, at random places and times.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from run import NOISE

RATES = (0.02, 1e-3, 1e-4)


def part(job):
    import stim

    import breakwater_qec as bw

    kind, seed, shots = job
    d, r = 5, 15
    c = stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=r, **NOISE)
    decs = [bw.BurstAwareMatching(c, quiet_switch_rate=q, calibration_shots=100_000) for q in RATES]
    out = np.zeros(len(RATES) + 1, int)
    rng = np.random.default_rng(seed)
    done = 0
    while done < shots:
        n = 50_000 if kind == "quiet" else 5000
        circ = c
        if kind == "burst":
            x, y = rng.uniform(1, 9, 2)
            t = float(rng.uniform(-2, 9))
            b = bw.Burst(x=float(x), y=float(y), onset=t, length=1.8 * 2**0.5, tau=r / 2, p_depol=0.1)
            circ = bw.add_bursts(c, burst=b)
        s = circ.compile_detector_sampler(seed=int(rng.integers(2**60)))
        det, obs = s.sample(n, separate_observables=True)
        for i, m in enumerate([decs[0].quiet, *decs]):
            out[i] += int((np.asarray(m.decode_batch(det)) != obs).any(1).sum())
        done += n
    return kind, done, out.tolist()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = [("quiet", s, 2_000_000) for s in (1, 2)] + [("burst", s, 100_000) for s in (3, 4)]
    with ProcessPoolExecutor(2) as ex:
        parts = list(ex.map(part, jobs))
    res = {"rates": RATES}
    for k in ("quiet", "burst"):
        res[k] = {
            "shots": sum(p[1] for p in parts if p[0] == k),
            "failures": np.sum([p[2] for p in parts if p[0] == k], 0).tolist(),
        }
    print(json.dumps(res))
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
        f.write("\n")
