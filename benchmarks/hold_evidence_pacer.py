"""The evidence trigger on PACER's own simulator: does it beat the detection-count trigger there too?

    python benchmarks/hold_evidence_pacer.py --simulator lattice-surgery-burst-protection --out runs/pacer

Needs a checkout of Noro-Official/lattice-surgery-burst-protection. The first run builds the circuits (about eight
minutes). The simulator rebuilds its readout tables when they are absent and refuses ones built elsewhere, so a second
run needs the .npz files of the first moved out of its cache folder. There is no pause here, because the released simulator has only the standard and 50-round held circuits:
each trigger decides once, two rounds before the ZZ merge would end, at a false-hold rate of 1% and 0.1%.

The bank of bursts is learned, not assumed: detection rates are sampled for training impacts drawn from one seed, and
the triggers are scored on impacts drawn from another. Bursts follow HOLD_TRIGGER_HELDOUT_01: plateau amplitude,
30-round decay, phase errors of 0.02, start round uniform up to the end of the standard ZZ merge.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from breakwater_qec.hold.followup import Simulator
from breakwater_qec.hold.policy import threshold

TRAIN, TEST, QUIET = 2026122601, 2026122602, 2026122603
RATES = (1e-2, 1e-3)


class Arm:
    """One compiled PACER circuit: sampling, decoding and the detectors the decision may use."""

    def __init__(self, sim, model, d):
        self.sim, self.model, self.geo = sim, model, sim.geometry(model, d)
        g = self.geo
        self.use = np.flatnonzero(g["syndrome"] & (g["rounds"] <= g["decision_round"]))

    def sample(self, x0, onset, shots, seed):
        from src.analysis import pacer_fast_runtime as fr  # type: ignore[import-not-found]
        from src.analysis import pacer_surgery_continuous as sx  # type: ignore[import-not-found]

        m = self.model
        if x0 is None:
            ch = self.sim.m.quiet_channels(m)
        else:
            ch = self.sim.channels["plateau"](m, x0, int(onset), 30, 0.02)
        gd, qd, ga, qa, pr, e0, e1 = ch
        circ = fr.fast_fill(m["P"], m["C"], m["FT"], gd, qd, ga, qa, pr)
        full, obs, _ = sx.sample(circ, shots, seed, m["P"]["records"], e0, e1)
        return full, obs

    def wrong(self, full, obs):
        dec = self.sim.m.p.background_correlated(self.model["P"])
        return (dec.decode_batch(full, enable_correlations=True) != obs).any(1)

    def count(self, full):
        return self.sim.m.window_max(full, self.geo).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--simulator", required=True)
    ap.add_argument("-d", "--distance", type=int, default=9)
    ap.add_argument("--train", type=int, default=64)
    ap.add_argument("--train-shots", type=int, default=1000)
    ap.add_argument("--impacts", type=int, default=128)
    ap.add_argument("--shots", type=int, default=256)
    ap.add_argument("--quiet", type=int, default=100_000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = time.time()
    sim = Simulator(a.simulator)
    models = sim.models(a.distance)
    print(f"models {time.time() - t:.0f} s", flush=True)
    for basis in ("Z", "X"):
        run(a, sim, models, basis)


def run(a, sim, models, basis: str) -> None:
    d = a.distance
    std, held = (Arm(sim, models[(basis, k)], d) for k in ("base", "hold50"))
    last = std.geo["zz_start"] + d - 1

    t, k = time.time(), basis == "X"
    quiet, counts = [], []
    for i in range(0, a.quiet, 5000):
        full, _ = std.sample(None, 0, 5000, QUIET + 2 * i + k)
        quiet.append(np.packbits(full[:, std.use], axis=1))
        counts.append(std.count(full))
    n = len(std.use)
    p0 = sum(np.unpackbits(q, axis=1, count=n).sum(0, dtype=np.int64) for q in quiet)
    p0 = np.clip((p0 + 0.5) / (a.quiet + 1), 1e-6, 0.4)
    print(f"quiet {time.time() - t:.0f} s", flush=True)

    # training impacts: the strongest of a fresh pool, each at a few start rounds
    t = time.time()
    pool, _ = sim.pool(d, [{"events": 256, "seed": TRAIN}])
    pick = np.argsort(-pool.max(1))[: a.train]
    rates = []
    for j, i in enumerate(pick):
        for onset in range(0, std.geo["decision_round"], 4):
            full, _ = std.sample(pool[i], onset, a.train_shots, TRAIN + 100 * j + onset + 50 * k)
            # shrink towards the quiet rate: a rate from a thousand shots is noisy
            rates.append((full[:, std.use].sum(0) + 50 * p0) / (a.train_shots + 50))
    p1 = np.clip(np.array(rates), 1e-6, 0.6)
    w = np.asarray(np.log(p1 / p0) - np.log((1 - p1) / (1 - p0)), np.float32)
    b = np.asarray(np.log((1 - p1) / (1 - p0)).sum(1), np.float32)
    evidence = lambda x: (x.astype(np.float32) @ w.T + b).max(1)  # noqa: E731
    q = {
        "evidence": np.concatenate([evidence(np.unpackbits(x, axis=1, count=n)) for x in quiet]),
        "count": np.concatenate(counts),
    }
    cut = {(s, r): threshold(v, r) for s, v in q.items() for r in RATES}
    print(f"training {time.time() - t:.0f} s, {len(w)} bursts, thresholds {cut}", flush=True)

    pool, sha = sim.pool(d, [{"events": a.impacts, "seed": TEST}])
    onsets = np.random.default_rng(TEST + d).integers(0, last + 1, size=a.impacts)
    rows, t = [], time.time()
    for i in range(a.impacts):
        row = {"onset": int(onsets[i])}
        for name, arm in (("standard", std), ("held", held)):
            full, obs = arm.sample(pool[i], onsets[i], a.shots, TEST + 10 * i + 2 * (name == "held") + k)
            bad = arm.wrong(full, obs)
            row[name] = int(bad.sum())
            stat = {"evidence": evidence(full[:, arm.use]), "count": arm.count(full)}
            for (s, r), c in cut.items():
                go = (stat[s] >= c) == (name == "held")
                row[f"{s} @{r:g}"] = row.get(f"{s} @{r:g}", 0) + int((bad & go).sum())
        rows.append(row)
        if i % 16 == 15:
            print(f"{i + 1} impacts, {time.time() - t:.0f} s", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"distance": d, "basis": basis, "shots": a.shots, "pool_sha256": sha, "quiet_shots": a.quiet,
           "bank": len(w), "impacts": rows}  # fmt: skip
    (out / f"pacer_d{d}_{basis}.json").write_text(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
